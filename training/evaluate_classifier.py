from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

from training.evaluation import evaluate_predictions


def read_jsonl_text(content: str, name: str) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name}:{line_number}: invalid JSONL") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{name}:{line_number}: expected an object")
        records.append(record)
    return records


def load_held_out_examples(bundle: Path, model: str):
    partition = "test" if model == "laya" else "development"
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())
        data_name = f"{partition}.jsonl"
        index_name = f"index_{partition}.jsonl"
        if data_name not in names or index_name not in names:
            raise ValueError(
                f"{bundle.name} is missing {data_name} or {index_name}; re-export it from the latest app version."
            )
        examples = read_jsonl_text(archive.read(data_name).decode("utf-8"), data_name)
        index = read_jsonl_text(archive.read(index_name).decode("utf-8"), index_name)

    if len(examples) != len(index):
        raise ValueError("Held-out data and index files have different row counts.")

    for row, (example, identity) in enumerate(zip(examples, index), start=1):
        if identity.get("row") != row:
            raise ValueError(f"{index_name}:{row}: row number is out of order.")
        example["example_id"] = identity.get("example_id")
        if not example["example_id"]:
            raise ValueError(f"{index_name}:{row}: missing example_id.")
    return examples, partition


def load_bundle_fingerprints(bundle: Path, model: str) -> dict[str, str]:
    """Fingerprint bundle metadata and held-out records/index without copying text."""
    if model not in {"laya", "kev"}:
        raise ValueError("model must be 'laya' or 'kev'.")
    partition = "test" if model == "laya" else "development"
    member_names = (
        "manifest.json",
        "questions.json",
        f"{partition}.jsonl",
        f"index_{partition}.jsonl",
    )
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())
        missing = [name for name in member_names if name not in names]
        if missing:
            raise ValueError(
                f"{bundle.name} is missing fingerprint inputs: " + ", ".join(missing)
            )
        content = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in member_names
        }

    return {
        "manifest_sha256": content["manifest.json"],
        "questions_sha256": content["questions.json"],
        "held_out_records_sha256": content[f"{partition}.jsonl"],
        "held_out_index_sha256": content[f"index_{partition}.jsonl"],
    }


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    predictions = {}
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSONL") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path.name}:{line_number}: expected a prediction object.")
            example_id = str(item.get("example_id") or "")
            if not example_id:
                raise ValueError(f"{path.name}:{line_number}: example_id is required.")
            if example_id in predictions:
                raise ValueError(f"{path.name}:{line_number}: duplicate example_id {example_id}.")
            predictions[example_id] = item
    return predictions


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate one Laya or Kev classifier on its held-out post-level test partition."
    )
    parser.add_argument("--model", choices=["laya", "kev"], required=True)
    parser.add_argument("--bundle", type=Path, required=True, help="Laya or Kev training ZIP exported by Visual Recognizer.")
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL predictions keyed by example_id.")
    parser.add_argument("--output", type=Path, default=Path("evaluation-report.json"))
    args = parser.parse_args()

    if not args.bundle.is_file():
        parser.error(f"Bundle not found: {args.bundle}")
    if not args.predictions.is_file():
        parser.error(f"Predictions not found: {args.predictions}")
    return args


def main() -> None:
    args = parse_args()
    examples, partition = load_held_out_examples(args.bundle, args.model)
    predictions = load_predictions(args.predictions)
    report = evaluate_predictions(examples, predictions, args.model)
    report["held_out_partition"] = partition
    report["dataset_fingerprints"] = load_bundle_fingerprints(
        args.bundle,
        args.model,
    )
    report["held_out_ids_sha256"] = hashlib.sha256(
        "\\n".join(example["example_id"] for example in examples).encode("utf-8")
    ).hexdigest()
    report["bundle"] = str(args.bundle)
    report["predictions_file"] = str(args.predictions)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
