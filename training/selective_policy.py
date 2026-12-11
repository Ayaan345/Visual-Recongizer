from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path
from typing import Any

from training.evaluation import fingerprint_example_ids
from training.evaluate_classifier import load_predictions, read_jsonl_text


TASKS = ("sentiment", "intent", "sarcasm")
PARTITIONS = {"laya": "validation", "kev": "calibration"}


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    """Wilson score interval lower bound for a binomial precision estimate."""
    if isinstance(successes, bool) or isinstance(total, bool):
        raise ValueError("successes and total must be integers.")
    if not isinstance(successes, int) or not isinstance(total, int):
        raise ValueError("successes and total must be integers.")
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Wilson counts must satisfy total > 0 and 0 <= successes <= total.")
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(float(z)) or z <= 0:
        raise ValueError("z must be a finite positive number.")
    rate = successes / total
    z_squared = float(z) ** 2
    denominator = 1.0 + z_squared / total
    center = rate + z_squared / (2.0 * total)
    margin = float(z) * math.sqrt(
        rate * (1.0 - rate) / total + z_squared / (4.0 * total * total)
    )
    return max(0.0, (center - margin) / denominator)


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _load_validation_bundle(
    bundle_path: Path,
    bundle_format: str,
) -> tuple[list[dict[str, Any]], dict[str, list[str]], str, dict[str, str]]:
    if bundle_format not in PARTITIONS:
        raise ValueError("bundle_format must be 'laya' or 'kev'.")
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Dataset bundle not found: {bundle_path}")

    partition = PARTITIONS[bundle_format]
    data_name = f"{partition}.jsonl"
    index_name = f"index_{partition}.jsonl"
    with zipfile.ZipFile(bundle_path) as archive:
        names = set(archive.namelist())
        required = ("manifest.json", "questions.json", data_name, index_name)
        missing = [name for name in required if name not in names]
        if missing:
            raise ValueError("Bundle is missing validation inputs: " + ", ".join(missing))
        manifest_bytes = archive.read("manifest.json")
        questions_bytes = archive.read("questions.json")
        records_bytes = archive.read(data_name)
        index_bytes = archive.read(index_name)
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        questions = json.loads(questions_bytes.decode("utf-8"))
        records = read_jsonl_text(records_bytes.decode("utf-8"), data_name)
        index = read_jsonl_text(index_bytes.decode("utf-8"), index_name)

    if not isinstance(manifest, dict) or manifest.get("model") != bundle_format:
        raise ValueError("Bundle manifest model does not match the requested bundle format.")
    if not isinstance(questions, dict):
        raise ValueError("questions.json must contain an object.")
    if len(records) != len(index):
        raise ValueError("Validation records and index sidecar have different row counts.")
    if not records:
        raise ValueError("Validation partition is empty.")

    classes = {}
    for task in TASKS:
        question = questions.get(task)
        criteria = question.get("criteria") if isinstance(question, dict) else None
        if not isinstance(criteria, dict) or len(criteria) < 2:
            raise ValueError(f"questions.json is missing valid {task} class definitions.")
        classes[task] = list(criteria)

    seen = set()
    for row_number, (record, identity) in enumerate(zip(records, index), start=1):
        if identity.get("row") != row_number:
            raise ValueError(f"{index_name}:{row_number}: row numbering is not sequential.")
        example_id = identity.get("example_id")
        if not isinstance(example_id, str) or not example_id.strip():
            raise ValueError(f"{index_name}:{row_number}: example_id is required.")
        if example_id in seen:
            raise ValueError(f"{index_name}:{row_number}: duplicate example_id.")
        seen.add(example_id)
        record["example_id"] = example_id

        if bundle_format == "laya":
            labels = record.get("expected")
        else:
            raw_questions = record.get("questions")
            labels = {
                task: item.get("label")
                for task, item in raw_questions.items()
                if isinstance(item, dict)
            } if isinstance(raw_questions, dict) else None
        if not isinstance(labels, dict):
            raise ValueError(f"{data_name}:{row_number}: reviewed labels are required.")
        for task in TASKS:
            if labels.get(task) not in classes[task]:
                raise ValueError(f"{data_name}:{row_number}: invalid {task} label.")

    fingerprints = {
        "manifest_sha256": _sha256_bytes(manifest_bytes),
        "questions_sha256": _sha256_bytes(questions_bytes),
        "validation_records_sha256": _sha256_bytes(records_bytes),
        "validation_index_sha256": _sha256_bytes(index_bytes),
    }
    return records, classes, partition, fingerprints


def _gold_labels(example: dict[str, Any], bundle_format: str) -> dict[str, str]:
    if bundle_format == "laya":
        labels = example.get("expected")
        return {task: labels[task] for task in TASKS}
    questions = example.get("questions")
    return {task: questions[task]["label"] for task in TASKS}


def _prediction_confidence(
    prediction_row: dict[str, Any],
    example_id: str,
    task: str,
    classes: list[str],
) -> tuple[str, float]:
    tasks = prediction_row.get("predictions")
    item = tasks.get(task) if isinstance(tasks, dict) else None
    if not isinstance(item, dict):
        raise ValueError(f"Prediction {example_id} is missing {task}.")
    label = item.get("label")
    probabilities = item.get("probabilities")
    if not isinstance(label, str) or label not in classes:
        raise ValueError(f"Prediction {example_id} has an invalid {task} label.")
    if not isinstance(probabilities, dict) or set(probabilities) != set(classes):
        raise ValueError(f"Prediction {example_id} has an incomplete {task} probability distribution.")
    values = {}
    for class_name in classes:
        raw = probabilities[class_name]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Prediction {example_id} has an invalid {task} probability.")
        value = float(raw)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Prediction {example_id} has an out-of-range {task} probability.")
        values[class_name] = value
    total = sum(values.values())
    if total <= 0 or abs(total - 1.0) > 0.03:
        raise ValueError(f"Prediction {example_id} has a malformed {task} distribution.")
    return label, values[label] / total


def fit_task_threshold(
    observations: list[tuple[float, bool]],
    target_precision: float = 0.90,
    minimum_accepted_examples: int = 30,
    wilson_z: float = 1.96,
) -> dict[str, Any]:
    """Choose maximum validation coverage meeting a Wilson lower precision bound."""
    if not 0.5 < target_precision < 1.0:
        raise ValueError("target_precision must be greater than 0.5 and less than 1.")
    if isinstance(minimum_accepted_examples, bool) or not isinstance(minimum_accepted_examples, int) or minimum_accepted_examples < 1:
        raise ValueError("minimum_accepted_examples must be a positive integer.")
    if not observations:
        raise ValueError("At least one validation prediction is required.")

    normalized = []
    for confidence, correct in observations:
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(float(confidence))
            or not 0 <= float(confidence) <= 1
            or not isinstance(correct, bool)
        ):
            raise ValueError("Validation confidence observations are invalid.")
        normalized.append((float(confidence), correct))

    total = len(normalized)
    best = None
    for threshold in sorted({confidence for confidence, _ in normalized}):
        selected = [correct for confidence, correct in normalized if confidence >= threshold]
        accepted = len(selected)
        if accepted < minimum_accepted_examples:
            continue
        successes = sum(selected)
        lower = wilson_lower_bound(successes, accepted, wilson_z)
        if lower >= target_precision:
            candidate = {
                "enabled": True,
                "abstain_all": False,
                "threshold": round(threshold, 6),
                "accepted_validation_examples": accepted,
                "validation_precision": round(successes / accepted, 4),
                "wilson_lower_95": round(lower, 4),
                "validation_coverage": round(accepted / total, 4),
                "reason": None,
            }
            if best is None or accepted > best["accepted_validation_examples"]:
                best = candidate
    if best is not None:
        return best

    best_lower = max((
        wilson_lower_bound(
            sum(correct for confidence, correct in normalized if confidence >= threshold),
            sum(confidence >= threshold for confidence, _ in normalized),
            wilson_z,
        )
        for threshold in {confidence for confidence, _ in normalized}
        if sum(confidence >= threshold for confidence, _ in normalized) > 0
    ), default=None)
    if total < minimum_accepted_examples:
        reason = (
            f"Only {total} validation examples are available; at least "
            f"{minimum_accepted_examples} accepted examples are required."
        )
    else:
        reason = (
            f"No confidence threshold met the {target_precision:.1%} target "
            f"Wilson lower precision bound with at least {minimum_accepted_examples} examples."
        )
    return {
        "enabled": False,
        "abstain_all": True,
        "threshold": None,
        "accepted_validation_examples": 0,
        "validation_precision": None,
        "wilson_lower_95": round(best_lower, 4) if best_lower is not None else None,
        "validation_coverage": 0.0,
        "reason": reason,
    }


def build_selective_policy(
    bundle_path: Path,
    predictions_path: Path,
    bundle_format: str,
    provider: str,
    model_revision: str,
    target_precision: float = 0.90,
    minimum_accepted_examples: int = 30,
    wilson_z: float = 1.96,
) -> dict[str, Any]:
    """Build provider-specific selective thresholds from validation only."""
    if provider not in {"laya", "kev", "baseline"}:
        raise ValueError("provider must be 'laya', 'kev', or 'baseline'.")
    if not isinstance(model_revision, str) or not model_revision.strip() or len(model_revision) > 128:
        raise ValueError("model_revision must be a non-empty string of at most 128 characters.")
    examples, classes_by_task, partition, fingerprints = _load_validation_bundle(bundle_path, bundle_format)
    predictions = load_predictions(predictions_path)
    expected_ids = [example["example_id"] for example in examples]
    if set(predictions) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(predictions))
        extra = sorted(set(predictions) - set(expected_ids))
        raise ValueError(
            f"Validation predictions must exactly cover the validation IDs "
            f"(missing={len(missing)}, extra={len(extra)})."
        )

    gold_by_task = {
        task: [_gold_labels(example, bundle_format)[task] for example in examples]
        for task in TASKS
    }
    tasks_report = {}
    for task in TASKS:
        support = {
            label: sum(value == label for value in gold_by_task[task])
            for label in classes_by_task[task]
        }
        observations = []
        for example_id, gold in zip(expected_ids, gold_by_task[task]):
            predicted_label, confidence = _prediction_confidence(
                predictions[example_id], example_id, task, classes_by_task[task]
            )
            observations.append((confidence, predicted_label == gold))

        if sum(count > 0 for count in support.values()) < 2:
            result = {
                "enabled": False,
                "abstain_all": True,
                "threshold": None,
                "accepted_validation_examples": 0,
                "validation_precision": None,
                "wilson_lower_95": None,
                "validation_coverage": 0.0,
                "reason": "At least two distinct gold classes must appear in the validation partition.",
            }
        else:
            result = fit_task_threshold(
                observations,
                target_precision,
                minimum_accepted_examples,
                wilson_z,
            )
        result["validation_class_support"] = support
        result["validation_examples"] = len(examples)
        result["target_precision"] = target_precision
        result["minimum_accepted_examples"] = minimum_accepted_examples
        result["wilson_z"] = wilson_z
        tasks_report[task] = result

    return {
        "schema": "visual-recognizer.selective-policy.v1",
        "provider": provider,
        "model_revision": model_revision.strip(),
        "bundle_format": bundle_format,
        "validation_partition": partition,
        "validation_examples": len(examples),
        "validation_ids_sha256": fingerprint_example_ids(expected_ids),
        "validation_fingerprints": fingerprints,
        "predictions_sha256": _sha256_bytes(predictions_path.read_bytes()),
        "selection_method": "max_coverage_subject_to_wilson_precision_lower_bound",
        "thresholds_use_validation_only": True,
        "held_out_partition_used": False,
        "tasks": tasks_report,
        "notes": [
            "Thresholds are selected using validation predictions and labels only.",
            "Reported validation precision is in-sample for threshold selection.",
            "Evaluate the untouched test/development partition once after the policy is fixed.",
            "If evidence is insufficient, the task is configured to abstain on every example.",
            "A policy is valid only for the exact model revision recorded here.",
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build validation-only per-task abstention thresholds for a local decision model."
    )
    parser.add_argument("--provider", choices=["laya", "kev", "baseline"], required=True)
    parser.add_argument("--bundle-format", choices=["laya", "kev"], required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--output", type=Path, default=Path("selective-policy.json"))
    parser.add_argument("--target-precision", type=float, default=0.90)
    parser.add_argument("--minimum-accepted-examples", type=int, default=30)
    parser.add_argument("--wilson-z", type=float, default=1.96)
    args = parser.parse_args()
    if not args.bundle.is_file():
        parser.error(f"Bundle not found: {args.bundle}")
    if not args.predictions.is_file():
        parser.error(f"Predictions not found: {args.predictions}")
    if not 0.5 < args.target_precision < 1:
        parser.error("--target-precision must be greater than 0.5 and less than 1.")
    if args.minimum_accepted_examples < 1:
        parser.error("--minimum-accepted-examples must be positive.")
    if not math.isfinite(args.wilson_z) or args.wilson_z <= 0:
        parser.error("--wilson-z must be finite and positive.")
    return args


def main() -> None:
    args = parse_args()
    policy = build_selective_policy(
        args.bundle,
        args.predictions,
        args.bundle_format,
        args.provider,
        args.model_revision,
        args.target_precision,
        args.minimum_accepted_examples,
        args.wilson_z,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(policy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(policy, indent=2, ensure_ascii=False))
    print(f"Selective policy saved to {args.output}")


if __name__ == "__main__":
    main()
