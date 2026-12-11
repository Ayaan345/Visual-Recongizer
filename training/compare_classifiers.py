from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _numeric_difference(kev_value: Any, laya_value: Any) -> float | None:
    try:
        kev_number = float(kev_value)
        laya_number = float(laya_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(kev_number) or not math.isfinite(laya_number):
        return None
    return round(kev_number - laya_number, 4)


def _per_class_comparison(
    laya_metrics: dict[str, Any],
    kev_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    laya_classes = laya_metrics.get("per_class") or {}
    kev_classes = kev_metrics.get("per_class") or {}
    baseline_classes = (baseline_metrics or {}).get("per_class") or {}
    comparison = {}
    for label in sorted(
        set(laya_classes) | set(kev_classes) | set(baseline_classes)
    ):
        laya_class = laya_classes.get(label) or {}
        kev_class = kev_classes.get(label) or {}
        baseline_class = baseline_classes.get(label) or {}
        item = {
            "laya": {
                metric: laya_class.get(metric)
                for metric in ("precision", "recall", "f1", "support")
            },
            "kev": {
                metric: kev_class.get(metric)
                for metric in ("precision", "recall", "f1", "support")
            },
            "kev_minus_laya": {
                metric: _numeric_difference(kev_class.get(metric), laya_class.get(metric))
                for metric in ("precision", "recall", "f1")
            },
        }
        if baseline_metrics is not None:
            item["baseline"] = {
                metric: baseline_class.get(metric)
                for metric in ("precision", "recall", "f1", "support")
            }
            item["baseline_minus_laya"] = {
                metric: _numeric_difference(
                    baseline_class.get(metric),
                    laya_class.get(metric),
                )
                for metric in ("precision", "recall", "f1")
            }
            item["baseline_minus_kev"] = {
                metric: _numeric_difference(
                    baseline_class.get(metric),
                    kev_class.get(metric),
                )
                for metric in ("precision", "recall", "f1")
            }
        comparison[label] = item
    return comparison


def _calibration_difference(laya_calibration: Any, kev_calibration: Any) -> dict[str, float | None] | None:
    if not isinstance(laya_calibration, dict) or not isinstance(kev_calibration, dict):
        return None
    return {
        metric: _numeric_difference(
            kev_calibration.get(metric),
            laya_calibration.get(metric),
        )
        for metric in ("multiclass_brier", "expected_calibration_error")
    }


def compare_reports(
    laya: dict[str, Any],
    kev: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if laya.get("model") != "laya" or kev.get("model") != "kev":
        raise ValueError("Provide one Laya report and one Kev report.")
    if laya.get("held_out_partition") != "test":
        raise ValueError("The Laya report must use the held-out test partition.")
    if kev.get("held_out_partition") != "development":
        raise ValueError("The Kev report must use the held-out development partition.")

    laya_count = laya.get("held_out_examples")
    kev_count = kev.get("held_out_examples")
    if (
        isinstance(laya_count, bool)
        or not isinstance(laya_count, int)
        or laya_count < 0
        or isinstance(kev_count, bool)
        or not isinstance(kev_count, int)
        or kev_count < 0
        or laya_count != kev_count
    ):
        raise ValueError("The Laya and Kev reports must contain the same held-out example count.")

    digest = laya.get("held_out_ids_sha256")
    if not isinstance(digest, str) or not digest or digest != kev.get("held_out_ids_sha256"):
        raise ValueError(
            "The Laya and Kev reports were not evaluated on the exact same ordered example IDs."
        )

    laya_fingerprints = laya.get("dataset_fingerprints")
    kev_fingerprints = kev.get("dataset_fingerprints")
    laya_index_hash = (
        laya_fingerprints.get("held_out_index_sha256")
        if isinstance(laya_fingerprints, dict) else None
    )
    kev_index_hash = (
        kev_fingerprints.get("held_out_index_sha256")
        if isinstance(kev_fingerprints, dict) else None
    )
    if laya_index_hash and kev_index_hash and laya_index_hash != kev_index_hash:
        raise ValueError(
            "The Laya and Kev reports use different held-out index sidecars, "
            "even though their example ID fingerprints match."
        )

    baseline_fingerprints = (
        baseline.get("dataset_fingerprints")
        if isinstance(baseline, dict) else None
    )
    baseline_index_hash = (
        baseline_fingerprints.get("held_out_index_sha256")
        if isinstance(baseline_fingerprints, dict) else None
    )
    for provider, index_hash in (("Laya", laya_index_hash), ("Kev", kev_index_hash)):
        if (
            baseline is not None
            and baseline_index_hash
            and index_hash
            and baseline_index_hash != index_hash
        ):
            raise ValueError(
                f"The baseline and {provider} reports use different held-out index sidecars."
            )

    index_hashes = [
        value for value in (
            laya_index_hash,
            kev_index_hash,
            baseline_index_hash if baseline is not None else None,
        )
        if value
    ]
    expected_index_count = 3 if baseline is not None else 2
    shared_index_verified = (
        len(index_hashes) == expected_index_count and len(set(index_hashes)) == 1
    )

    if baseline is not None:
        if (
            baseline.get("engine") != "hashed_multinomial_naive_bayes"
            or baseline.get("classifier") != "hashed_multinomial_naive_bayes"
        ):
            raise ValueError("The optional baseline report must come from the hashed Naive Bayes trainer.")
        if baseline.get("model") not in {"laya", "kev"}:
            raise ValueError("The baseline report must use a Laya or Kev bundle partition.")
        expected_baseline_partition = (
            "test" if baseline["model"] == "laya" else "development"
        )
        if baseline.get("held_out_partition") != expected_baseline_partition:
            raise ValueError(
                f"The baseline report must use its held-out {expected_baseline_partition} partition."
            )
        baseline_count = baseline.get("held_out_examples")
        if (
            isinstance(baseline_count, bool)
            or not isinstance(baseline_count, int)
            or baseline_count != laya_count
        ):
            raise ValueError("The baseline and Laya/Kev reports must contain the same held-out example count.")
        if baseline.get("held_out_ids_sha256") != digest:
            raise ValueError(
                "The baseline and Laya/Kev reports were not evaluated on the exact same ordered example IDs."
            )

    comparison = {}
    for task in ("sentiment", "intent", "sarcasm"):
        laya_metrics = laya.get("tasks", {}).get(task, {})
        kev_metrics = kev.get("tasks", {}).get(task, {})
        baseline_metrics = (baseline or {}).get("tasks", {}).get(task, {})
        task_comparison = {
            "laya": {
                "accuracy": laya_metrics.get("accuracy"),
                "macro_f1": laya_metrics.get("macro_f1"),
                "weighted_f1": laya_metrics.get("weighted_f1"),
                "calibration": laya_metrics.get("calibration"),
            },
            "kev": {
                "accuracy": kev_metrics.get("accuracy"),
                "macro_f1": kev_metrics.get("macro_f1"),
                "weighted_f1": kev_metrics.get("weighted_f1"),
                "calibration": kev_metrics.get("calibration"),
            },
            "accuracy_difference_kev_minus_laya": _numeric_difference(
                kev_metrics.get("accuracy"), laya_metrics.get("accuracy")
            ),
            "macro_f1_difference_kev_minus_laya": _numeric_difference(
                kev_metrics.get("macro_f1"), laya_metrics.get("macro_f1")
            ),
            "weighted_f1_difference_kev_minus_laya": _numeric_difference(
                kev_metrics.get("weighted_f1"), laya_metrics.get("weighted_f1")
            ),
            "per_class": _per_class_comparison(
                laya_metrics,
                kev_metrics,
                baseline_metrics if baseline is not None else None,
            ),
            "calibration_difference_kev_minus_laya": _calibration_difference(
                laya_metrics.get("calibration"), kev_metrics.get("calibration")
            ),
        }
        if baseline is not None:
            task_comparison["baseline"] = {
                "accuracy": baseline_metrics.get("accuracy"),
                "macro_f1": baseline_metrics.get("macro_f1"),
                "weighted_f1": baseline_metrics.get("weighted_f1"),
                "calibration": baseline_metrics.get("calibration"),
            }
            for metric in ("accuracy", "macro_f1", "weighted_f1"):
                task_comparison[f"{metric}_difference_baseline_minus_laya"] = (
                    _numeric_difference(
                        baseline_metrics.get(metric),
                        laya_metrics.get(metric),
                    )
                )
                task_comparison[f"{metric}_difference_baseline_minus_kev"] = (
                    _numeric_difference(
                        baseline_metrics.get(metric),
                        kev_metrics.get(metric),
                    )
                )
            task_comparison["calibration_difference_baseline_minus_laya"] = (
                _calibration_difference(
                    laya_metrics.get("calibration"),
                    baseline_metrics.get("calibration"),
                )
            )
            task_comparison["calibration_difference_baseline_minus_kev"] = (
                _calibration_difference(
                    kev_metrics.get("calibration"),
                    baseline_metrics.get("calibration"),
                )
            )
        comparison[task] = task_comparison

    result = {
        "schema": (
            "visual-recognizer.model-comparison.v2"
            if baseline is not None else "visual-recognizer.model-comparison.v1"
        ),
        "same_held_out_examples": True,
        "held_out_ids_sha256": laya.get("held_out_ids_sha256"),
        "dataset_fingerprints": {
            "laya": laya_fingerprints,
            "kev": kev_fingerprints,
            "baseline": baseline_fingerprints if baseline is not None else None,
            "shared_held_out_index_sha256": (
                laya_index_hash if shared_index_verified else None
            ),
            "shared_index_verified": shared_index_verified,
        },
        "held_out_examples": laya.get("held_out_examples"),
        "laya_partition": laya.get("held_out_partition"),
        "kev_partition": kev.get("held_out_partition"),
        "engines": {
            "laya": laya.get("engine", "Laya"),
            "kev": kev.get("engine", "Kev"),
        },
        "prediction_coverage": {
            "laya": laya.get("prediction_coverage"),
            "kev": kev.get("prediction_coverage"),
        },
        "task_prediction_coverage": {
            "laya": laya.get("task_prediction_coverage", {}),
            "kev": kev.get("task_prediction_coverage", {}),
        },
        "tasks": comparison,
        "selection_note": (
            "Compare per-task macro-F1, class-level recall and calibration. "
            "Do not choose a model from aggregate accuracy alone."
        ),
    }
    if baseline is not None:
        result["baseline_partition"] = baseline.get("held_out_partition")
        result["engines"]["baseline"] = baseline.get("engine")
        result["prediction_coverage"]["baseline"] = baseline.get("prediction_coverage")
        result["task_prediction_coverage"]["baseline"] = baseline.get(
            "task_prediction_coverage", {}
        )
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare Laya, Kev, and an optional CPU baseline on identical held-out examples."
    )
    parser.add_argument("--laya", type=Path, required=True)
    parser.add_argument("--kev", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Optional hashed Naive Bayes baseline held-out report.")
    parser.add_argument("--output", type=Path, default=Path("model-comparison.json"))
    args = parser.parse_args()
    if not args.laya.is_file() or not args.kev.is_file():
        parser.error("Both Laya and Kev evaluation report files must exist.")
    if args.baseline is not None and not args.baseline.is_file():
        parser.error(f"Baseline evaluation report not found: {args.baseline}")
    return args


def main() -> None:
    args = parse_args()
    laya = json.loads(args.laya.read_text(encoding="utf-8"))
    kev = json.loads(args.kev.read_text(encoding="utf-8"))
    baseline = (
        json.loads(args.baseline.read_text(encoding="utf-8"))
        if args.baseline is not None else None
    )
    report = compare_reports(laya, kev, baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2))
    print(f"Comparison saved to {args.output}")


if __name__ == "__main__":
    main()
