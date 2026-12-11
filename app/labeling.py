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


def latest_annotations(path: Path) -> dict[str, dict[str, Any]]:
    latest = {}
    for annotation in read_jsonl(path):
        example_id = annotation.get("example_id")
        labels = annotation.get("labels")
        if isinstance(example_id, str) and isinstance(labels, dict):
            latest[example_id] = labels
    return latest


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
