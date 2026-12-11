from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


MAX_STATE_CHARS = 1300

QUESTIONS = {
    "sentiment": {
        "type": "choice",
        "instructions": "What is the overall sentiment expressed by this comment in the context of the post and conversation?",
        "criteria": {
            "positive": "Clearly favorable, approving, appreciative, or supportive.",
            "negative": "Clearly unfavorable, dissatisfied, angry, disappointed, or critical.",
            "neutral": "Primarily factual, conversational, or neither favorable nor unfavorable.",
            "mixed": "Contains meaningful positive and negative sentiment together.",
        },
    },
    "intent": {
        "type": "choice",
        "instructions": "What is the primary communicative intent of this comment in context?",
        "criteria": {
            "praise": "Compliments, thanks, appreciation, or approval.",
            "complaint": "Reports a problem, dissatisfaction, criticism, or a request to fix an issue.",
            "question": "Asks for information, clarification, or an explanation.",
            "purchase_intent": "Shows intent to buy, order, book, subscribe, or asks how to purchase.",
            "spam": "Promotional spam, repetitive junk, scams, or irrelevant link-bait.",
            "other": "A relevant intent that does not fit the other categories.",
        },
    },
    "sarcasm": {
        "type": "choice",
        "instructions": "Is the comment sarcastic or ironic in context? Choose uncertain when the text and available context do not provide enough evidence.",
        "criteria": {
            "yes": "Sarcasm or irony is clearly intended; literal wording differs from the intended meaning.",
            "no": "The comment is literal or there is not enough positive evidence to identify sarcasm.",
            "uncertain": "The available text and post/thread context are insufficient to decide reliably.",
        },
    },
}


def _clip(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    marker = " [truncated]"
    if limit <= len(marker):
        return text[:limit]
    return text[: limit - len(marker)].rstrip() + marker


def build_model_state(example: dict[str, Any]) -> str:
    """Build a compact, context-preserving state shared by Laya and Kev."""
    source = example.get("source") or {}
    post = example.get("post") or {}
    conversation = example.get("conversation") or {}
    comment = example.get("comment") or {}

    ancestors = conversation.get("ancestors") or []
    thread_text = " -> ".join(
        _clip(item.get("text", ""), 110)
        for item in ancestors[-3:]
        if item.get("text")
    )
    parent = conversation.get("parent_comment") or {}
    if parent.get("text") and (
        not ancestors or ancestors[-1].get("text") != parent.get("text")
    ):
        thread_text = " -> ".join(part for part in (thread_text, _clip(parent["text"], 180)) if part)

    hashtags = " ".join(
        _clip(tag, 32)
        for tag in (post.get("hashtags") or [])[:8]
        if str(tag).strip()
    )

    fields = {
        "Platform": _clip(source.get("platform", "unknown"), 30),
        "Post": _clip(post.get("caption", ""), 260),
        "Hashtags": hashtags,
        "Thread": _clip(thread_text, 300),
        "Comment": _clip(comment.get("text", ""), 480),
    }

    def render() -> str:
        return "\n".join(f"{name}: {value}" for name, value in fields.items() if value)

    state = render()
    for name in ("Hashtags", "Thread", "Post", "Comment"):
        if len(state) <= MAX_STATE_CHARS:
            break
        overflow = len(state) - MAX_STATE_CHARS
        fields[name] = _clip(fields[name], max(0, len(fields[name]) - overflow - 1))
        state = render()
    return state[:MAX_STATE_CHARS]


def _expected_labels(example: dict[str, Any]) -> dict[str, str]:
    labels = example.get("labels") or {}
    output = {}
    for field, question in QUESTIONS.items():
        value = labels.get(field)
        if value not in question["criteria"]:
            raise ValueError(f"Example {example.get('example_id')} has invalid {field} label: {value!r}")
        output[field] = value
    return output


def to_laya_record(example: dict[str, Any]) -> dict[str, Any]:
    """Laya JSONL: questions plus a separate expected answer object."""
    labels = _expected_labels(example)
    return {
        "state": build_model_state(example),
        "questions": QUESTIONS,
        "expected": labels,
    }


def to_kev_record(example: dict[str, Any]) -> dict[str, Any]:
    """Kev JSONL: each typed question contains its own label."""
    labels = _expected_labels(example)
    questions = {
        question_id: {**spec, "label": labels[question_id]}
        for question_id, spec in QUESTIONS.items()
    }
    return {
        "state": build_model_state(example),
        "questions": questions,
    }


def _jsonl(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def _bundle_readme(model: str, manifest: dict[str, Any]) -> str:
    if model == "laya":
        usage = (
            "Install Laya in a compatible Python environment with "
            "python -m pip install -U laya. Extract this ZIP, then run the included launcher "
            "from the Visual Recognizer source checkout:\n\n"
            "    python -m training.train_laya --data ./extracted-bundle "
            "--output ./runs/laya-checkpoint --base multilingual --eval-split validation --dry-run\n"
            "    python -m training.train_laya --data ./extracted-bundle "
            "--output ./runs/laya-checkpoint --base multilingual --eval-split validation --epochs 4\n\n"
            "The launcher validates train.jsonl and validation.jsonl before invoking the official "
            "laya-train command. Keep test.jsonl untouched until the final evaluation. The Laya "
            "JSONL format uses expected for labels and questions for typed decision definitions."
        )
    else:
        usage = (
            "The Kev JSONL format places label inside each typed question. The partitions are named "
            "train.jsonl, calibration.jsonl, and development.jsonl, preserving Visual Recognizer's "
            "post-level split.\n\n"
            "For local/Kaggle training, clone the official Kev repository and install its dependencies "
            "with uv sync (Python 3.12 or 3.13). Then run the Visual Recognizer launcher:\n\n"
            "    python -m training.train_kev --kev-repo ./kev --data ./extracted-bundle "
            "--output ./runs/kev-social-comments --device cuda --precision fp32 --dry-run\n"
            "    python -m training.train_kev --kev-repo ./kev --data ./extracted-bundle "
            "--output ./runs/kev-social-comments --device cuda --precision fp32 --epochs 1\n\n"
            "Use --precision bf16 only on a CUDA GPU with BF16 support. The launcher trains only on "
            "train.jsonl; calibration.jsonl and development.jsonl remain held out and are benchmarked "
            "separately after training, with reports written under evaluation-calibration and "
            "evaluation-development. Modal is an optional hosted route, not required for the local CLI."
        )
    return (
        f"# Visual Recognizer {model.title()} dataset\n\n"
        f"Examples: {manifest['examples']}\n\n"
        f"Partitions:\n{json.dumps(manifest['partitions'], indent=2)}\n\n"
        f"## Training format\n\n{usage}\n\n"
        "## Important\n\n"
        "- Only human-confirmed comment/reply regions with all three reviewed labels are included.\n"
        "- Each state contains platform, post caption, hashtags, available thread context, and current comment.\n"
        "- Usernames are not added as metadata.\n"
        "- Sarcasm has yes, no, and uncertain options; uncertain is never coerced into a binary answer.\n"
        "- All examples from one post remain in one split.\n"
        "- Each partition has an index_<partition>.jsonl sidecar with row, example_id and post_group_id for evaluation alignment.\n"
        "- Check manifest.json for label balance and empty partitions before training.\n"
    )


def export_decision_dataset(
    examples: list[dict[str, Any]],
    model: str,
    output_path: Path,
) -> dict[str, Any]:
    """Write a model-specific ZIP while keeping the shared post-level split intact."""
    if model not in {"laya", "kev"}:
        raise ValueError("model must be 'laya' or 'kev'")
    if not examples:
        raise ValueError("No fully labeled, human-confirmed comment examples are available yet. Label examples first.")

    converter = to_laya_record if model == "laya" else to_kev_record
    split_map = (
        {"train": "train", "validation": "validation", "test": "test"}
        if model == "laya"
        else {"train": "train", "validation": "calibration", "test": "development"}
    )
    partitions: dict[str, list[dict[str, Any]]] = {
        destination: [] for destination in split_map.values()
    }
    index_partitions: dict[str, list[dict[str, Any]]] = {
        destination: [] for destination in split_map.values()
    }
    group_splits: dict[str, str] = {}
    label_counts = {field: Counter() for field in QUESTIONS}

    for example in examples:
        split = example.get("split")
        if split not in split_map:
            raise ValueError(f"Example {example.get('example_id')} has unknown split {split!r}")
        group_id = str(example.get("post_group_id") or "")
        if group_id:
            previous = group_splits.setdefault(group_id, split)
            if previous != split:
                raise ValueError(f"Post group {group_id} appears in multiple splits.")

        converted = converter(example)
        if not converted["state"].strip():
            raise ValueError(f"Example {example.get('example_id')} has an empty model state.")
        if model == "kev":
            converted["_meta"] = {
                "split": split_map[split],
                "post_group_id": group_id or None,
                "example_id": example.get("example_id"),
            }
        partitions[split_map[split]].append(converted)
        index_partitions[split_map[split]].append({
            "row": len(index_partitions[split_map[split]]) + 1,
            "example_id": example.get("example_id"),
            "post_group_id": group_id or None,
        })
        labels = (
            converted["expected"]
            if model == "laya"
            else {field: question["label"] for field, question in converted["questions"].items()}
        )
        for field, value in labels.items():
            label_counts[field][value] += 1

    manifest = {
        "schema_version": f"visual-recognizer.{model}.v1",
        "model": model,
        "examples": sum(len(rows) for rows in partitions.values()),
        "partitions": {name: len(rows) for name, rows in partitions.items()},
        "index_files": {name: f"index_{name}.jsonl" for name in partitions},
        "label_counts": {field: dict(counter) for field, counter in label_counts.items()},
        "max_state_chars": MAX_STATE_CHARS,
        "questions": QUESTIONS,
        "split_policy": (
            "80/10/10 post-level deterministic split from Visual Recognizer; comments from one post remain together."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, rows in partitions.items():
            archive.writestr(f"{name}.jsonl", _jsonl(rows))
            archive.writestr(
                f"index_{name}.jsonl",
                _jsonl(index_partitions[name]),
            )
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        archive.writestr("questions.json", json.dumps(QUESTIONS, indent=2, ensure_ascii=False) + "\n")
        archive.writestr("README.md", _bundle_readme(model, manifest))

    return manifest


MIN_TRAIN_EXAMPLES_PER_LABEL = 5


def summarize_training_readiness(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Report split integrity and per-split class coverage before training."""
    expected_values = {
        field: set(question["criteria"])
        for field, question in QUESTIONS.items()
    }
    split_names = ("train", "validation", "test")
    split_counts = Counter()
    groups_by_split: dict[str, set[str]] = {
        split: set() for split in split_names
    }
    groups_to_splits: dict[str, set[str]] = {}
    label_counts = {field: Counter() for field in QUESTIONS}
    label_counts_by_split = {
        split: {field: Counter() for field in QUESTIONS}
        for split in split_names
    }
    example_ids = Counter()

    for index, example in enumerate(examples):
        split = example.get("split")
        split_key = split if split in split_names else str(split)
        split_counts[split_key] += 1

        group_id = str(example.get("post_group_id") or example.get("example_id") or f"row-{index}")
        if split in groups_by_split:
            groups_by_split[split].add(group_id)
            groups_to_splits.setdefault(group_id, set()).add(split)

        example_ids[str(example.get("example_id") or f"row-{index}")] += 1
        labels = example.get("labels") or {}
        for field in QUESTIONS:
            value = labels.get(field)
            if value in expected_values[field]:
                label_counts[field][value] += 1
                if split in label_counts_by_split:
                    label_counts_by_split[split][field][value] += 1

    missing_splits = [
        split for split in split_names
        if split_counts.get(split, 0) == 0
    ]
    missing_label_values = {
        field: sorted(expected_values[field] - set(counter))
        for field, counter in label_counts.items()
        if expected_values[field] - set(counter)
    }
    missing_training_label_values = {
        field: sorted(expected_values[field] - set(label_counts_by_split["train"][field]))
        for field in QUESTIONS
        if expected_values[field] - set(label_counts_by_split["train"][field])
    }
    low_training_label_counts = {
        field: {
            label: count
            for label, count in sorted(label_counts_by_split["train"][field].items())
            if 0 < count < MIN_TRAIN_EXAMPLES_PER_LABEL
        }
        for field in QUESTIONS
        if any(
            0 < count < MIN_TRAIN_EXAMPLES_PER_LABEL
            for count in label_counts_by_split["train"][field].values()
        )
    }
    leaking_groups = sorted(
        group_id for group_id, splits in groups_to_splits.items() if len(splits) > 1
    )
    duplicate_ids = sorted(
        example_id for example_id, count in example_ids.items() if count > 1
    )

    blockers = []
    if split_counts.get("train", 0) == 0:
        blockers.append("The training partition is empty.")
    if leaking_groups:
        blockers.append("At least one post group appears in more than one split.")
    warnings = []
    if any(split != "train" for split in missing_splits):
        warnings.append("One or more held-out partitions are empty; collect more distinct posts.")
    if missing_label_values:
        warnings.append("Some label categories have no reviewed examples anywhere in the dataset.")
    if missing_training_label_values:
        warnings.append("The training partition is missing one or more label categories; those classes cannot be learned from this data.")
    if low_training_label_counts:
        warnings.append(
            f"Some training label categories have fewer than {MIN_TRAIN_EXAMPLES_PER_LABEL} examples; "
            "class estimates may be unstable."
        )
    if duplicate_ids:
        warnings.append("Duplicate example IDs were found.")

    structurally_ready = not blockers and not missing_splits
    return {
        "status": (
            "blocked" if blockers
            else "ready_for_experiment" if structurally_ready
            else "collect_more_data"
        ),
        "total_examples": len(examples),
        "split_counts": {
            split: split_counts.get(split, 0)
            for split in split_names
        },
        "unique_post_groups": {
            split: len(groups_by_split[split])
            for split in split_names
        },
        "label_counts": {
            field: dict(counter)
            for field, counter in label_counts.items()
        },
        "label_counts_by_split": {
            split: {
                field: dict(counter)
                for field, counter in fields.items()
            }
            for split, fields in label_counts_by_split.items()
        },
        "minimum_training_examples_per_label": MIN_TRAIN_EXAMPLES_PER_LABEL,
        "missing_splits": missing_splits,
        "missing_label_values": missing_label_values,
        "missing_training_label_values": missing_training_label_values,
        "low_training_label_counts": low_training_label_counts,
        "post_groups_crossing_splits": leaking_groups,
        "duplicate_example_ids": duplicate_ids,
        "blockers": blockers,
        "warnings": warnings,
        "note": (
            "Ready means the partitions are structurally usable, not that the dataset is large "
            "or representative enough for production. Check per-split class coverage and evaluate "
            "on a genuinely held-out set before deploying a model."
        ),
    }
