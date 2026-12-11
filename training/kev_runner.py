from __future__ import annotations

import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from training.run_manifest import write_run_manifest


DEFAULT_BASE = "Qwen/Qwen3.5-0.8B-Base"
DEFAULT_BASE_REVISION = "dc7cdfe2"
DEFAULT_INIT_FROM = "jaredpalmer/kev-0.8b"


def read_kev_jsonl(path: Path, required: bool = True) -> list[dict[str, Any]]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Kev partition not found: {path}")
        return []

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

    if required and not rows:
        raise ValueError(f"{path.name} is empty; collect and label more examples.")
    return rows


def validate_kev_partitions(data_dir: Path) -> dict[str, Any]:
    """Check Kev labelled-request shape, label options, partition coverage and post isolation."""
    partition_files = {
        "train": "train.jsonl",
        "calibration": "calibration.jsonl",
        "development": "development.jsonl",
    }
    partitions = {
        name: read_kev_jsonl(data_dir / filename, required=(name == "train"))
        for name, filename in partition_files.items()
    }

    question_signature = None
    group_splits: dict[str, str] = {}
    label_counts: dict[str, Counter] = {}
    example_counts = Counter()

    for split_name, rows in partitions.items():
        for row_number, row in enumerate(rows, start=1):
            state = row.get("state")
            questions = row.get("questions")
            if not isinstance(state, str) or not state.strip():
                raise ValueError(f"{split_name}.jsonl:{row_number}: state must be non-empty text")
            if len(state) > 1300:
                raise ValueError(f"{split_name}.jsonl:{row_number}: state exceeds 1300 characters")
            if not isinstance(questions, dict) or set(questions) != {"sentiment", "intent", "sarcasm"}:
                raise ValueError(
                    f"{split_name}.jsonl:{row_number}: expected sentiment, intent and sarcasm questions"
                )
            meta = row.get("_meta") or {}
            declared_split = meta.get("split")
            if declared_split and declared_split != split_name:
                raise ValueError(
                    f"{split_name}.jsonl:{row_number}: record declares split {declared_split!r}"
                )

            signature = json.dumps(
                {
                    key: {
                        field: value
                        for field, value in question.items()
                        if field in {"type", "instructions", "criteria"}
                    }
                    for key, question in questions.items()
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            if question_signature is None:
                question_signature = signature
            elif signature != question_signature:
                raise ValueError(f"{split_name}.jsonl:{row_number}: question definitions differ between rows")

            for question_id, question in questions.items():
                if question.get("type") != "choice":
                    raise ValueError(f"{question_id}: this launcher expects choice questions")
                criteria = question.get("criteria")
                if not isinstance(criteria, dict) or len(criteria) < 2:
                    raise ValueError(f"{question_id}: choice criteria must have at least two options")
                label = question.get("label")
                if label not in criteria:
                    raise ValueError(f"{split_name}.jsonl:{row_number}: {question_id} label {label!r} is not an option")
                label_counts.setdefault(question_id, Counter())[label] += 1

            group_id = meta.get("post_group_id") or meta.get("group_id")
            if group_id:
                previous = group_splits.setdefault(str(group_id), split_name)
                if previous != split_name:
                    raise ValueError(
                        f"Post group {group_id} appears in both {previous} and {split_name}."
                    )
            example_counts[split_name] += 1

    return {
        "partitions": {name: example_counts[name] for name in partition_files},
        "label_counts": {
            question_id: dict(counts)
            for question_id, counts in label_counts.items()
        },
        "questions": list(partitions["train"][0]["questions"]),
        "base_model": DEFAULT_BASE,
        "base_revision": DEFAULT_BASE_REVISION,
        "adapter_init": DEFAULT_INIT_FROM,
        "train_file": "train.jsonl",
        "held_out_files": ["calibration.jsonl", "development.jsonl"],
    }


def train_kev(
    kev_repo: Path,
    data_dir: Path,
    output_dir: Path,
    epochs: int = 1,
    learning_rate: float = 2e-5,
    batch_size: int = 1,
    accumulation: int = 8,
    device: str = "auto",
    precision: str = "fp32",
    checkpointing: bool = True,
    base_model: str = DEFAULT_BASE,
    base_revision: str = DEFAULT_BASE_REVISION,
    init_from: str = DEFAULT_INIT_FROM,
    dry_run: bool = False,
) -> dict[str, Any]:
    kev_repo = kev_repo.expanduser().resolve()
    data_dir = data_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()

    if not (kev_repo / "kev" / "train.py").is_file():
        raise FileNotFoundError(
            f"{kev_repo} is not a Kev repository checkout (kev/train.py is missing)."
        )
    if not (kev_repo / "pyproject.toml").is_file():
        raise FileNotFoundError(f"Kev project metadata is missing from {kev_repo}.")
    if not (data_dir / "train.jsonl").is_file():
        raise FileNotFoundError(f"Kev training data not found: {data_dir / 'train.jsonl'}")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(
            f"Output directory already contains a run: {output_dir}. Choose a new output path."
        )
    if epochs < 1 or batch_size < 1 or accumulation < 1:
        raise ValueError("epochs, batch_size and accumulation must be positive.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if device not in {"auto", "cuda", "cpu", "mps"}:
        raise ValueError("device must be auto, cuda, cpu, or mps.")
    if precision not in {"fp32", "bf16"}:
        raise ValueError("precision must be fp32 or bf16.")
    if precision == "bf16" and device != "cuda":
        raise ValueError("BF16 requires --device cuda in Kev; use fp32 for auto/CPU devices.")

    report = validate_kev_partitions(data_dir)
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError(
            "uv was not found. Install the official Kev environment with uv sync."
        )

    command = [
        uv, "run", "python", "-m", "kev.train",
        "--data", str(data_dir / "train.jsonl"),
        "--base", base_model,
        "--base_revision", base_revision,
        "--init_from", init_from,
        "--epochs", str(epochs),
        "--lr", str(learning_rate),
        "--batch", str(batch_size),
        "--accum", str(accumulation),
        "--dtype", precision,
        "--weights_dtype", "fp32",
        "--checkpointing", "1" if checkpointing else "0",
        "--device", device,
        "--out", str(output_dir),
        "--max_state", "1024",
    ]

    evaluation_commands = {}
    for split_name in ("calibration", "development"):
        if report["partitions"][split_name] == 0:
            continue
        evaluation_commands[split_name] = [
            uv, "run", "python", "-m", "kev.benchmark",
            "--run", str(output_dir),
            "--data", str(data_dir / f"{split_name}.jsonl"),
            "--out", str(output_dir / f"evaluation-{split_name}"),
            "--device", device,
        ]

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    report["command"] = command
    report["evaluation_commands"] = evaluation_commands
    report["mode"] = "dry_run" if dry_run else "training"
    if dry_run:
        return report

    completed = subprocess.run(command, cwd=kev_repo, check=False)
    report["returncode"] = completed.returncode
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)

    report["evaluations"] = {}
    for split_name, evaluation_command in evaluation_commands.items():
        evaluated = subprocess.run(evaluation_command, cwd=kev_repo, check=False)
        if evaluated.returncode:
            raise subprocess.CalledProcessError(evaluated.returncode, evaluation_command)
        report["evaluations"][split_name] = {
            "returncode": evaluated.returncode,
            "output_dir": str(output_dir / f"evaluation-{split_name}"),
        }

    manifest_path = write_run_manifest(
        output_dir=output_dir,
        model="kev-0.8b",
        data_dir=data_dir,
        partitions=("train", "calibration", "development"),
        config={
            "base_model": base_model,
            "base_revision": base_revision,
            "init_from": init_from,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "accumulation": accumulation,
            "device": device,
            "precision": precision,
            "checkpointing": checkpointing,
            "max_state_tokens": 1024,
        },
        command=command,
        evaluations=report["evaluations"],
    )
    report["experiment_manifest"] = str(manifest_path)
    return report
