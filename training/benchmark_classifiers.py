from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import zipfile
from itertools import combinations
from pathlib import Path
from typing import Any

from app.baseline_predictor import load_baseline_model_file
from training.compare_classifiers import compare_reports
from training.evaluate_classifier import (
    load_bundle_fingerprints,
    load_held_out_examples,
    load_predictions,
    read_jsonl_text,
)
from training.evaluation import evaluate_predictions, fingerprint_example_ids


TASKS = ("sentiment", "intent", "sarcasm")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _index_groups(bundle: Path, model: str) -> dict[str, str]:
    partition = "test" if model == "laya" else "development"
    index_name = f"index_{partition}.jsonl"
    with zipfile.ZipFile(bundle) as archive:
        if index_name not in set(archive.namelist()):
            raise ValueError(f"{bundle.name} is missing {index_name}.")
        rows = read_jsonl_text(archive.read(index_name).decode("utf-8"), index_name)

    groups = {}
    for row_number, row in enumerate(rows, start=1):
        example_id = row.get("example_id")
        if not isinstance(example_id, str) or not example_id.strip():
            raise ValueError(f"{index_name}:{row_number}: example_id is required.")
        if example_id in groups:
            raise ValueError(f"{index_name}:{row_number}: duplicate example_id.")
        group_id = row.get("post_group_id")
        groups[example_id] = (
            group_id.strip()
            if isinstance(group_id, str) and group_id.strip()
            else example_id
        )
    return groups


def _require_complete_predictions(
    name: str,
    examples: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    report: dict[str, Any],
) -> None:
    if report.get("missing_or_incomplete_predictions") != 0:
        raise ValueError(f"{name} predictions are missing or incomplete for held-out examples.")
    if report.get("extra_prediction_ids"):
        raise ValueError(f"{name} predictions include IDs outside the held-out partition.")
    expected = {example["example_id"] for example in examples}
    if set(predictions) != expected:
        raise ValueError(f"{name} predictions do not exactly cover the held-out example IDs.")
    if report.get("prediction_coverage") != 1.0:
        raise ValueError(f"{name} prediction coverage must be 100 percent.")


def _evaluate(
    examples: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    model: str,
    partition: str,
    engine: str,
    fingerprints: dict[str, str],
) -> dict[str, Any]:
    report = evaluate_predictions(examples, predictions, model)
    report["engine"] = engine
    report["held_out_partition"] = partition
    report["held_out_ids_sha256"] = fingerprint_example_ids(
        [example["example_id"] for example in examples]
    )
    report["dataset_fingerprints"] = fingerprints
    if engine == "hashed_multinomial_naive_bayes":
        report["classifier"] = engine
    return report


def _gold_for_task(example: dict[str, Any], model: str, task: str) -> str:
    if model == "laya":
        labels = example.get("expected")
        value = labels.get(task) if isinstance(labels, dict) else None
    else:
        questions = example.get("questions")
        question = questions.get(task) if isinstance(questions, dict) else None
        value = question.get("label") if isinstance(question, dict) else None
    if not isinstance(value, str) or not value:
        raise ValueError(f"Held-out example is missing its reviewed {task} label.")
    return value


def _predicted_for_task(
    predictions: dict[str, dict[str, Any]],
    example_id: str,
    task: str,
) -> str:
    item = predictions[example_id]
    tasks = item.get("predictions")
    prediction = tasks.get(task) if isinstance(tasks, dict) else None
    label = prediction.get("label") if isinstance(prediction, dict) else None
    if not isinstance(label, str) or not label:
        raise ValueError(f"Prediction {example_id} is missing its {task} label.")
    return label


def _classification_metrics(
    gold: list[str],
    predicted: list[str],
    classes: list[str],
) -> dict[str, Any]:
    confusion = {label: {guess: 0 for guess in classes} for label in classes}
    for actual, guess in zip(gold, predicted):
        if actual not in confusion or guess not in confusion:
            raise ValueError("Bootstrap labels must match the configured task classes.")
        confusion[actual][guess] += 1

    support_classes = []
    per_class = {}
    correct = 0
    for label in classes:
        tp = confusion[label][label]
        fp = sum(confusion[actual][label] for actual in classes if actual != label)
        fn = sum(confusion[label][guess] for guess in classes if guess != label)
        support = sum(confusion[label].values())
        correct += tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if recall is not None and precision + recall
            else (0.0 if recall is not None else None)
        )
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        if support:
            support_classes.append(label)

    macro_f1 = (
        sum(per_class[label]["f1"] for label in support_classes) / len(support_classes)
        if support_classes else 0.0
    )
    return {
        "accuracy": correct / len(gold) if gold else 0.0,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("Cannot compute a percentile from an empty sample.")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _interval(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"lower_95": None, "upper_95": None, "defined_replicates": 0}
    return {
        "lower_95": round(_percentile(values, 0.025), 4),
        "upper_95": round(_percentile(values, 0.975), 4),
        "defined_replicates": len(values),
    }


def post_cluster_bootstrap(
    examples: list[dict[str, Any]],
    predictions_by_provider: dict[str, dict[str, dict[str, Any]]],
    groups_by_id: dict[str, str],
    model_for_gold: str,
    classes_by_task: dict[str, list[str]],
    samples: int = 2000,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Calculate paired cluster-bootstrap intervals with posts as the sampling unit."""
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 100:
        raise ValueError("bootstrap samples must be an integer of at least 100.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("bootstrap seed must be an integer.")
    if not examples:
        raise ValueError("Cannot bootstrap an empty held-out partition.")

    groups: dict[str, list[int]] = {}
    for index, example in enumerate(examples):
        example_id = example["example_id"]
        group_id = groups_by_id.get(example_id, example_id)
        groups.setdefault(group_id, []).append(index)
    group_ids = sorted(groups)

    base = {
        "method": "paired_percentile_cluster_bootstrap",
        "resampling_unit": "post_group",
        "cluster_count": len(group_ids),
        "example_count": len(examples),
        "samples": samples,
        "seed": seed,
        "confidence_level": 0.95,
        "notes": [
            "All comments/replies from a sampled post are resampled together.",
            "The same sampled post clusters are used for every model, making model differences paired.",
            "Intervals describe sampling uncertainty and do not correct dataset or annotation bias.",
            "Very few independent post groups produce unstable intervals.",
        ],
    }
    if len(group_ids) < 2:
        base["available"] = False
        base["reason"] = "At least two distinct post groups are required for cluster bootstrap intervals."
        base["tasks"] = {}
        return base

    gold_by_task = {
        task: [_gold_for_task(example, model_for_gold, task) for example in examples]
        for task in TASKS
    }
    predicted_by_task = {
        task: {
            provider: [
                _predicted_for_task(prediction_map, example["example_id"], task)
                for example in examples
            ]
            for provider, prediction_map in predictions_by_provider.items()
        }
        for task in TASKS
    }
    metrics: dict[str, dict[str, dict[str, list[float]]]] = {
        task: {
            provider: {"accuracy": [], "macro_f1": []}
            for provider in predictions_by_provider
        }
        for task in TASKS
    }
    class_metrics: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {
        task: {
            provider: {
                label: {"precision": [], "recall": [], "f1": []}
                for label in classes_by_task[task]
            }
            for provider in predictions_by_provider
        }
        for task in TASKS
    }

    rng = random.Random(seed)
    for _ in range(samples):
        sampled_groups = [rng.choice(group_ids) for _ in group_ids]
        sampled_indices = [
            index
            for group_id in sampled_groups
            for index in groups[group_id]
        ]
        for task in TASKS:
            gold = [gold_by_task[task][index] for index in sampled_indices]
            classes = classes_by_task[task]
            for provider in predictions_by_provider:
                predicted = [
                    predicted_by_task[task][provider][index]
                    for index in sampled_indices
                ]
                result = _classification_metrics(gold, predicted, classes)
                metrics[task][provider]["accuracy"].append(result["accuracy"])
                metrics[task][provider]["macro_f1"].append(result["macro_f1"])
                for label, scores in result["per_class"].items():
                    for metric in ("precision", "recall", "f1"):
                        value = scores[metric]
                        if value is not None:
                            class_metrics[task][provider][label][metric].append(value)

    tasks_report = {}
    provider_names = tuple(predictions_by_provider)
    for task in TASKS:
        provider_report = {}
        for provider in provider_names:
            provider_report[provider] = {
                metric: _interval(values)
                for metric, values in metrics[task][provider].items()
            }
            provider_report[provider]["per_class"] = {
                label: {
                    metric: _interval(values)
                    for metric, values in class_metrics[task][provider][label].items()
                }
                for label in classes_by_task[task]
            }

        paired = {}
        for left, right in combinations(provider_names, 2):
            paired[f"{left}_minus_{right}"] = {
                metric: _interval([
                    left_value - right_value
                    for left_value, right_value in zip(
                        metrics[task][left][metric],
                        metrics[task][right][metric],
                    )
                ])
                for metric in ("accuracy", "macro_f1")
            }
        tasks_report[task] = {
            "models": provider_report,
            "paired_differences": paired,
        }

    base["available"] = True
    base["tasks"] = tasks_report
    return base


def build_benchmark(
    laya_bundle: Path,
    kev_bundle: Path,
    laya_predictions_path: Path,
    kev_predictions_path: Path,
    baseline_model_path: Path | None = None,
    baseline_predictions_path: Path | None = None,
    bootstrap_samples: int = 2000,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Build a lineage-checked three-model benchmark and paired uncertainty report."""
    paths = [laya_bundle, kev_bundle, laya_predictions_path, kev_predictions_path]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required benchmark inputs not found: " + ", ".join(missing))
    if (baseline_model_path is None) != (baseline_predictions_path is None):
        raise ValueError("Provide both --baseline-model and --baseline-predictions, or neither.")
    if baseline_model_path is not None:
        if not baseline_model_path.is_file() or not baseline_predictions_path.is_file():
            raise FileNotFoundError("Baseline model and prediction files must both exist.")

    laya_examples, laya_partition = load_held_out_examples(laya_bundle, "laya")
    kev_examples, kev_partition = load_held_out_examples(kev_bundle, "kev")
    laya_fingerprints = load_bundle_fingerprints(laya_bundle, "laya")
    kev_fingerprints = load_bundle_fingerprints(kev_bundle, "kev")
    laya_ids = [example["example_id"] for example in laya_examples]
    kev_ids = [example["example_id"] for example in kev_examples]

    if laya_ids != kev_ids:
        raise ValueError("Laya and Kev bundles do not contain the same ordered held-out examples.")
    if laya_fingerprints["held_out_index_sha256"] != kev_fingerprints["held_out_index_sha256"]:
        raise ValueError("Laya and Kev bundles do not share the exact held-out index sidecar.")
    if laya_fingerprints["questions_sha256"] != kev_fingerprints["questions_sha256"]:
        raise ValueError("Laya and Kev bundles have different question definitions.")

    laya_groups = _index_groups(laya_bundle, "laya")
    kev_groups = _index_groups(kev_bundle, "kev")
    if set(laya_groups) != set(laya_ids) or set(kev_groups) != set(kev_ids):
        raise ValueError("Held-out index sidecars do not cover exactly the held-out examples.")
    if laya_groups != kev_groups:
        raise ValueError("Laya and Kev held-out post-group assignments do not match.")

    laya_predictions = load_predictions(laya_predictions_path)
    kev_predictions = load_predictions(kev_predictions_path)
    laya_report = _evaluate(
        laya_examples, laya_predictions, "laya", laya_partition, "laya", laya_fingerprints
    )
    kev_report = _evaluate(
        kev_examples, kev_predictions, "kev", kev_partition, "kev", kev_fingerprints
    )
    _require_complete_predictions("Laya", laya_examples, laya_predictions, laya_report)
    _require_complete_predictions("Kev", kev_examples, kev_predictions, kev_report)

    prediction_maps = {"laya": laya_predictions, "kev": kev_predictions}
    reports = {"laya": laya_report, "kev": kev_report}
    input_hashes = {
        "laya_bundle_sha256": _sha256(laya_bundle),
        "kev_bundle_sha256": _sha256(kev_bundle),
        "laya_predictions_sha256": _sha256(laya_predictions_path),
        "kev_predictions_sha256": _sha256(kev_predictions_path),
    }

    if baseline_model_path is not None:
        baseline_model, baseline_revision = load_baseline_model_file(baseline_model_path)
        baseline_bundle_model = baseline_model["bundle_model"]
        reference_examples = laya_examples if baseline_bundle_model == "laya" else kev_examples
        reference_fingerprints = laya_fingerprints if baseline_bundle_model == "laya" else kev_fingerprints
        expected_partition = "test" if baseline_bundle_model == "laya" else "development"
        saved_fingerprints = baseline_model.get("dataset_fingerprints", {})
        saved_partition = saved_fingerprints.get("partitions", {}).get("held_out", {})
        if (
            saved_fingerprints.get("manifest_sha256") != reference_fingerprints["manifest_sha256"]
            or saved_fingerprints.get("questions_sha256") != reference_fingerprints["questions_sha256"]
            or saved_partition.get("records_sha256") != reference_fingerprints["held_out_records_sha256"]
            or saved_partition.get("index_sha256") != reference_fingerprints["held_out_index_sha256"]
        ):
            raise ValueError("Baseline model dataset fingerprints do not match the supplied bundle.")
        if [row["example_id"] for row in reference_examples] != laya_ids:
            raise ValueError("Baseline bundle does not share the Laya/Kev held-out example order.")

        baseline_predictions = load_predictions(baseline_predictions_path)
        baseline_report = _evaluate(
            reference_examples,
            baseline_predictions,
            baseline_bundle_model,
            expected_partition,
            "hashed_multinomial_naive_bayes",
            reference_fingerprints,
        )
        _require_complete_predictions("Baseline", reference_examples, baseline_predictions, baseline_report)
        prediction_maps["baseline"] = baseline_predictions
        reports["baseline"] = baseline_report
        input_hashes["baseline_model_sha256"] = baseline_revision
        input_hashes["baseline_predictions_sha256"] = _sha256(baseline_predictions_path)

    comparison = compare_reports(laya_report, kev_report, reports.get("baseline"))
    classes_by_task = {
        task: list(laya_examples[0]["questions"][task]["criteria"])
        for task in TASKS
    }
    uncertainty = post_cluster_bootstrap(
        laya_examples,
        prediction_maps,
        laya_groups,
        "laya",
        classes_by_task,
        bootstrap_samples,
        seed,
    )

    return {
        "schema": "visual-recognizer.benchmark.v1",
        "held_out_examples": len(laya_examples),
        "held_out_ids_sha256": fingerprint_example_ids(laya_ids),
        "lineage_verified": comparison["dataset_fingerprints"]["shared_index_verified"],
        "partitions": {"laya": laya_partition, "kev": kev_partition},
        "inputs": input_hashes,
        "point_estimates": {
            provider: {task: report["tasks"][task] for task in TASKS}
            for provider, report in reports.items()
        },
        "model_comparison": comparison,
        "uncertainty": uncertainty,
        "selection_guidance": (
            "Choose using validation ablation and validation model selection. "
            "Use this held-out benchmark once after choices are fixed; do not tune from these results."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a lineage-checked Laya/Kev/CPU benchmark with post-cluster bootstrap intervals."
    )
    parser.add_argument("--laya-bundle", type=Path, required=True)
    parser.add_argument("--kev-bundle", type=Path, required=True)
    parser.add_argument("--laya-predictions", type=Path, required=True)
    parser.add_argument("--kev-predictions", type=Path, required=True)
    parser.add_argument("--baseline-model", type=Path)
    parser.add_argument("--baseline-predictions", type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmark-report.json"))
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    required = (args.laya_bundle, args.kev_bundle, args.laya_predictions, args.kev_predictions)
    if any(not path.is_file() for path in required):
        parser.error("All Laya/Kev bundle and prediction input files must exist.")
    if (args.baseline_model is None) != (args.baseline_predictions is None):
        parser.error("Provide both --baseline-model and --baseline-predictions, or neither.")
    if args.baseline_model is not None and (
        not args.baseline_model.is_file() or not args.baseline_predictions.is_file()
    ):
        parser.error("Both baseline input files must exist.")
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be at least 100.")
    return args


def main() -> None:
    args = parse_args()
    report = build_benchmark(
        args.laya_bundle,
        args.kev_bundle,
        args.laya_predictions,
        args.kev_predictions,
        args.baseline_model,
        args.baseline_predictions,
        args.bootstrap_samples,
        args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Benchmark saved to {args.output}")


if __name__ == "__main__":
    main()
