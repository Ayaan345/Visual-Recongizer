from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from app.labeling import ALLOWED_LABELS, has_complete_labels
from app.selection import HINGLISH_WORDS, normalize_text


WORD = re.compile(r"[a-zA-Z']+")


def summarize_quality(examples: list[dict[str, Any]]) -> dict[str, Any]:
    sentiment = Counter()
    intent = Counter()
    sarcasm = Counter()
    platforms = Counter()
    comment_kinds = Counter()
    comment_texts = Counter()
    splits = Counter()
    post_groups = defaultdict(set)
    contexts_by_text: dict[str, set[str]] = defaultdict(set)
    low_ocr = 0
    roman_urdu = 0
    contextual = 0

    for example in examples:
        comment = example.get("comment", {})
        conversation = example.get("conversation", {})
        source = example.get("source", {})
        text = str(comment.get("text", ""))
        normalized = normalize_text(text)
        if normalized:
            comment_texts[normalized] += 1
            caption = normalize_text(example.get("post", {}).get("caption", ""))
            if caption:
                contexts_by_text[normalized].add(caption)

        platforms[source.get("platform", "unknown")] += 1
        comment_kinds[conversation.get("kind", "unknown")] += 1
        splits[example.get("split", "unassigned")] += 1
        if example.get("post_group_id"):
            post_groups[example["post_group_id"]].add(example.get("split", "unassigned"))

        confidence = comment.get("ocr_confidence")
        if confidence is not None and confidence < 0.80:
            low_ocr += 1

        words = {word.lower() for word in WORD.findall(text)}
        if words & HINGLISH_WORDS:
            roman_urdu += 1
        if conversation.get("kind") == "reply" or conversation.get("parent_comment"):
            contextual += 1

        labels = example.get("labels", {})
        if has_complete_labels(example):
            sentiment[labels["sentiment"]] += 1
            intent[labels["intent"]] += 1
            sarcasm[labels["sarcasm"]] += 1

    total = len(examples)
    labeled = sum(sentiment.values())
    duplicate_groups = sum(1 for count in comment_texts.values() if count > 1)
    duplicate_excess = sum(count - 1 for count in comment_texts.values() if count > 1)
    contrastive_groups = sum(1 for contexts in contexts_by_text.values() if len(contexts) > 1)

    return {
        "total_examples": total,
        "labeled_examples": labeled,
        "pending_examples": total - labeled,
        "label_coverage": round(labeled / total, 4) if total else 0,
        "sentiment": dict(sentiment),
        "intent": dict(intent),
        "sarcasm": dict(sarcasm),
        "platforms": dict(platforms),
        "comment_kinds": dict(comment_kinds),
        "splits": dict(splits),
        "post_groups_crossing_splits": sum(1 for group_splits in post_groups.values() if len(group_splits) > 1),
        "signals": {
            "low_ocr_confidence": low_ocr,
            "hinglish_or_roman_urdu_markers": roman_urdu,
            "replies_with_context": contextual,
            "exact_text_duplicate_groups": duplicate_groups,
            "duplicate_examples_beyond_first": duplicate_excess,
            "same_text_different_post_context_groups": contrastive_groups,
        },
    }


def summarize_annotation_history(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize saved human-review history without treating revisions as independent votes.

    The app stores append-only annotation snapshots. A changed label is a revision
    of the same example, not evidence of inter-annotator disagreement.
    """
    latest_complete: dict[str, bool] = {}
    previous_complete: dict[str, dict[str, str]] = {}
    invalidated_since_review: set[str] = set()
    relabeled_after_invalidation: set[str] = set()
    revised_examples: set[str] = set()
    changed_fields = Counter()
    seen_examples: set[str] = set()

    annotation_events = 0
    complete_review_events = 0
    partial_review_events = 0
    context_invalidation_events = 0
    label_revision_events = 0
    invalid_label_values = Counter()

    for row in rows:
        example_id = row.get("example_id")
        if not isinstance(example_id, str) or not example_id.strip():
            continue

        example_id = example_id.strip()
        seen_examples.add(example_id)
        annotation_events += 1

        if row.get("invalidated_reason"):
            context_invalidation_events += 1
            invalidated_since_review.add(example_id)
            latest_complete[example_id] = False
            previous_complete.pop(example_id, None)
            continue

        labels = row.get("labels")
        if not isinstance(labels, dict):
            labels = {
                field: row[field]
                for field in ALLOWED_LABELS
                if field in row
            }

        for field, allowed in ALLOWED_LABELS.items():
            value = labels.get(field)
            if value is not None and (not isinstance(value, str) or value not in allowed):
                invalid_label_values[field] += 1

        if has_complete_labels({"labels": labels}):
            complete_review_events += 1
            latest_complete[example_id] = True
            if example_id in invalidated_since_review:
                relabeled_after_invalidation.add(example_id)

            previous = previous_complete.get(example_id)
            if previous is not None:
                changed = [
                    field for field in ALLOWED_LABELS
                    if previous.get(field) != labels.get(field)
                ]
                if changed:
                    label_revision_events += 1
                    revised_examples.add(example_id)
                    for field in changed:
                        changed_fields[field] += 1
            previous_complete[example_id] = {
                field: labels[field] for field in ALLOWED_LABELS
            }
        else:
            partial_review_events += 1
            latest_complete[example_id] = False
            previous_complete.pop(example_id, None)

    unique_examples = len(seen_examples)
    latest_labeled = sum(latest_complete.values())
    return {
        "annotation_events": annotation_events,
        "unique_examples_with_history": unique_examples,
        "complete_review_events": complete_review_events,
        "partial_or_invalid_review_events": partial_review_events,
        "latest_complete_examples": latest_labeled,
        "latest_incomplete_examples": unique_examples - latest_labeled,
        "examples_with_label_revisions": len(revised_examples),
        "label_revision_events": label_revision_events,
        "changed_label_fields": dict(changed_fields),
        "context_invalidation_events": context_invalidation_events,
        "examples_relabelled_after_context_change": len(relabeled_after_invalidation),
        "invalid_label_values": dict(invalid_label_values),
        "note": (
            "Revision counts compare successive complete snapshots for the same example. "
            "They show label changes over time, not agreement between independent reviewers. "
            "The app does not currently record separate reviewer identities."
        ),
    }

