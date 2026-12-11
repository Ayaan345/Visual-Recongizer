from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def compare_reports(laya: dict[str, Any], kev: dict[str, Any]) -> dict[str, Any]:
    if laya.get("model") != "laya" or kev.get("model") != "kev":
        raise ValueError("Provide one Laya report and one Kev report.")
    if laya.get("held_out_ids_sha256") != kev.get("held_out_ids_sha256"):
        raise ValueError(
            "The Laya and Kev reports were not evaluated on the exact same ordered example IDs."
        )

    comparison = {}
    for task in ("sentiment", "intent", "sarcasm"):
        laya_metrics = laya.get("tasks", {}).get(task, {})
        kev_metrics = kev.get("tasks", {}).get(task, {})
        comparison[task] = {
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
            "macro_f1_difference_kev_minus_laya": round(
                float(kev_metrics.get("macro_f1", 0)) -
                float(laya_metrics.get("macro_f1", 0)),
                4,
            ),
        }

    return {
        "schema": "visual-recognizer.model-comparison.v1",
        "same_held_out_examples": True,
        "held_out_ids_sha256": laya.get("held_out_ids_sha256"),
        "held_out_examples": laya.get("held_out_examples"),
        "laya_partition": laya.get("held_out_partition"),
        "kev_partition": kev.get("held_out_partition"),
        "prediction_coverage": {
            "laya": laya.get("prediction_coverage"),
            "kev": kev.get("prediction_coverage"),
        },
        "tasks": comparison,
        "selection_note": (
            "Compare per-task macro-F1, class-level recall and calibration. "
            "Do not choose a model from aggregate accuracy alone."
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare Laya and Kev reports evaluated on the same held-out examples."
    )
    parser.add_argument("--laya", type=Path, required=True)
    parser.add_argument("--kev", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("model-comparison.json"))
    args = parser.parse_args()
    if not args.laya.is_file() or not args.kev.is_file():
        parser.error("Both evaluation report files must exist.")
    return args


def main() -> None:
    args = parse_args()
    laya = json.loads(args.laya.read_text(encoding="utf-8"))
    kev = json.loads(args.kev.read_text(encoding="utf-8"))
    report = compare_reports(laya, kev)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2))
    print(f"Comparison saved to {args.output}")


if __name__ == "__main__":
    main()
