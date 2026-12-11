from __future__ import annotations

import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from training.run_manifest import write_run_manifest

from app.model_exports import MAX_STATE_CHARS


def read_laya_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Laya partition not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def validate_laya_partitions(data_dir: Path, eval_split: str = "validation") -> dict[str, Any]:
    """Validate Laya expected-label JSONL before starting a GPU run."""
    if eval_split not in {"validation", "test"}:
        raise ValueError("eval_split must be 'validation' or 'test'")

    train = read_laya_jsonl(data_dir / "train.jsonl")
    evaluation = read_laya_jsonl(data_dir / f"{eval_split}.jsonl")
    if not train:
        raise ValueError("train.jsonl is empty; label more comments before training")
    if not evaluation:
        raise ValueError(f"{eval_split}.jsonl is empty; collect more distinct posts")

    question_signature = None
    counts = {"train": len(train), eval_split: len(evaluation)}
    label_counts = {}
    for split_name, rows in (("train", train), (eval_split, evaluation)):
        for row_index, row in enumerate(rows, start=1):
            state = row.get("state")
            questions = row.get("questions")
            expected = row.get("expected")
            if not isinstance(state, str) or not state.strip():
                raise ValueError(f"{split_name}.jsonl:{row_index}: state must be non-empty text")
            if len(state) > MAX_STATE_CHARS:
                raise ValueError(
                    f"{split_name}.jsonl:{row_index}: state exceeds {MAX_STATE_CHARS} characters"
                )
            if not isinstance(questions, dict) or not questions:
                raise ValueError(f"{split_name}.jsonl:{row_index}: questions must be a non-empty object")
            if not isinstance(expected, dict) or set(expected) != set(questions):
                raise ValueError(
                    f"{split_name}.jsonl:{row_index}: expected must contain one label per question"
                )

            signature = json.dumps(questions, ensure_ascii=False, sort_keys=True)
            if question_signature is None:
                question_signature = signature
            elif signature != question_signature:
                raise ValueError(
                    f"{split_name}.jsonl:{row_index}: question definitions differ between rows"
                )

            for question_id, question in questions.items():
                if question.get("type") != "choice":
                    raise ValueError(f"{question_id}: this launcher expects choice questions")
                criteria = question.get("criteria")
                if not isinstance(criteria, dict) or len(criteria) < 2:
                    raise ValueError(f"{question_id}: choice criteria must have at least two options")
                label = expected[question_id]
                if label not in criteria:
                    raise ValueError(
                        f"{split_name}.jsonl:{row_index}: {question_id} label {label!r} is not an option"
                    )
                label_counts.setdefault(question_id, Counter())[label] += 1

    return {
        "train_examples": len(train),
        "evaluation_examples": len(evaluation),
        "evaluation_split": eval_split,
        "questions": list(train[0]["questions"]),
        "label_counts": {question: dict(counts) for question, counts in label_counts.items()},
    }


def train_laya(
    data_dir: Path,
    output_dir: Path,
    base: str = "multilingual",
    eval_split: str = "validation",
    epochs: int | None = None,
    device: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    data_dir = data_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    report = validate_laya_partitions(data_dir, eval_split)

    executable = shutil.which("laya-train")
    if executable is None:
        raise RuntimeError(
            "laya-train was not found. Install the official Laya package in this training environment."
        )

    command = [
        executable,
        "--data", str(data_dir / "train.jsonl"),
        "--eval-data", str(data_dir / f"{eval_split}.jsonl"),
        "--base", base,
        "--out", str(output_dir),
    ]
    if epochs is not None:
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        command.extend(["--epochs", str(epochs)])
    if device:
        if device not in {"auto", "cuda", "mps", "cpu"}:
            raise ValueError("device must be auto, cuda, mps, or cpu")
        command.extend(["--device", device])
    if dry_run:
        command.append("--dry-run")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    report["command"] = command
    report["mode"] = "dry_run" if dry_run else "training"
    completed = subprocess.run(command, check=False)
    report["returncode"] = completed.returncode
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)
    if dry_run:
        return report

    partitions = ("train", "validation", "test")
    manifest_path = write_run_manifest(
        output_dir=output_dir,
        model="laya",
        data_dir=data_dir,
        partitions=partitions,
        config={
            "base": base,
            "eval_split": eval_split,
            "epochs": epochs,
            "device": device,
        },
        command=command,
        evaluations={eval_split: {"file": str(data_dir / f"{eval_split}.jsonl")}},
    )
    report["experiment_manifest"] = str(manifest_path)
    return report
