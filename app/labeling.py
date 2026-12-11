from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ALLOWED_LABELS = {
    "sentiment": {"positive", "negative", "neutral", "mixed"},
    "intent": {"praise", "complaint", "question", "purchase_intent", "spam", "other"},
    "sarcasm": {"yes", "no", "uncertain"},
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL on line {line_number}: {path.name}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object on line {line_number}: {path.name}")
            records.append(record)
    return records


def latest_annotation_records(path: Path) -> dict[str, dict[str, Any]]:
    """Return the latest annotation row per example, including optional model predictions.

    Older app versions wrote sentiment/intent/sarcasm at the top level. Normalize
    those rows on read so existing user labels remain usable after the schema upgrade.
    """
    latest: dict[str, dict[str, Any]] = {}
    for original in read_jsonl(path):
        example_id = original.get("example_id")
        if not isinstance(example_id, str):
            continue

        annotation = dict(original)
        labels = annotation.get("labels")
        if not isinstance(labels, dict):
            legacy = {
                field: annotation[field]
                for field in ALLOWED_LABELS
                if field in annotation
            }
            if legacy:
                annotation["labels"] = legacy

        if isinstance(annotation.get("labels"), dict):
            latest[example_id] = annotation
    return latest


def latest_annotations(path: Path) -> dict[str, dict[str, Any]]:
    return {
        example_id: annotation["labels"]
        for example_id, annotation in latest_annotation_records(path).items()
    }


def apply_annotations(
    examples: list[dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = []
    for example in examples:
        item = dict(example)
        if example.get("example_id") in annotations:
            item["labels"] = annotations[example["example_id"]]
        merged.append(item)
    return merged


def has_complete_labels(example: dict[str, Any]) -> bool:
    labels = example.get("labels")
    return isinstance(labels, dict) and all(
        labels.get(field) in allowed for field, allowed in ALLOWED_LABELS.items()
    )
