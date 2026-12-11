from __future__ import annotations

import re
from itertools import combinations
from typing import Any

from app.labeling import ALLOWED_LABELS, has_complete_labels


REVIEWER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,39}$")


def normalize_reviewer_id(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Reviewer code must be text.")
    reviewer = value.strip().casefold()
    if not REVIEWER_PATTERN.fullmatch(reviewer):
        raise ValueError("Reviewer code must be 3–40 characters using letters, numbers, dot, underscore or hyphen.")
    return reviewer


def latest_independent_review_records(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Keep the latest revision per example, reviewer and exact context."""
    latest = {}
    for row in rows:
        try:
            reviewer = normalize_reviewer_id(row.get("reviewer_id"))
        except ValueError:
            continue
        example_id = row.get("example_id")
        signature = row.get("context_signature")
        if (
            not isinstance(example_id, str) or not example_id.strip()
            or not isinstance(signature, str) or len(signature) != 64
            or not has_complete_labels({"labels": row.get("labels")})
        ):
            continue
        latest[(example_id.strip(), reviewer, signature)] = row
    return latest


def _cohen_kappa(left: list[str], right: list[str], allowed: set[str]) -> dict[str, Any]:
    count = len(left)
    if not count or count != len(right):
        return {"examples": count, "raw_agreement": None, "cohen_kappa": None}
    observed = sum(a == b for a, b in zip(left, right)) / count
    left_counts = {label: sum(value == label for value in left) for label in allowed}
    right_counts = {label: sum(value == label for value in right) for label in allowed}
    expected = sum(left_counts[label] / count * right_counts[label] / count for label in allowed)
    kappa = (observed - expected) / (1.0 - expected) if expected < 1.0 else None
    return {
        "examples": count,
        "raw_agreement": round(observed, 4),
        "cohen_kappa": round(kappa, 4) if kappa is not None else None,
        "expected_agreement": round(expected, 4),
    }


def summarize_independent_agreement(
    rows: list[dict[str, Any]],
    current_context_signatures: dict[str, str],
) -> dict[str, Any]:
    """Report pairwise agreement for current blind reviews; revisions count once."""
    latest = latest_independent_review_records(rows)
    current: dict[str, dict[str, dict[str, str]]] = {}
    stale = 0
    for (example_id, reviewer, signature), row in latest.items():
        if current_context_signatures.get(example_id) != signature:
            stale += 1
            continue
        current.setdefault(example_id, {})[reviewer] = row["labels"]

    reviewers = sorted({reviewer for items in current.values() for reviewer in items})
    reviewer_counts = {
        reviewer: sum(reviewer in items for items in current.values())
        for reviewer in reviewers
    }
    pairwise = []
    for left, right in combinations(reviewers, 2):
        shared = [items for items in current.values() if left in items and right in items]
        fields = {
            field: _cohen_kappa(
                [items[left][field] for items in shared],
                [items[right][field] for items in shared],
                allowed,
            )
            for field, allowed in ALLOWED_LABELS.items()
        }
        pairwise.append({
            "reviewer_a": left,
            "reviewer_b": right,
            "shared_examples": len(shared),
            "per_field": fields,
        })

    return {
        "schema": "visual-recognizer.independent-review-agreement.v1",
        "review_events": len(rows),
        "current_reviewed_examples": len(current),
        "examples_with_multiple_reviewers": sum(len(items) >= 2 for items in current.values()),
        "reviewers": reviewers,
        "reviewer_example_counts": reviewer_counts,
        "pairwise_agreement": pairwise,
        "stale_context_reviews_excluded": stale,
        "note": (
            "Raw agreement and Cohen's kappa compare independent submissions for the same current context. "
            "Revisions by one reviewer count once. Kappa is undefined when expected agreement is 1.0. "
            "Reviewer codes are self-declared, not authenticated accounts; use different codes for genuinely separate people."
        ),
    }
