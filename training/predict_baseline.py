from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from app.baseline_predictor import (
    BaselineUnavailableError,
    baseline_probability_note,
    load_baseline_model_file,
    predict_baseline_state,
)
from training.evaluation import fingerprint_example_ids


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def predict_file(
    model_path: Path,
    input_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Predict sentiment, intent and sarcasm for JSONL states with a local model."""
    model_path = model_path.expanduser().resolve()
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    metadata_path = output_path.with_suffix(output_path.suffix + ".meta.json")

    if not model_path.is_file():
        raise FileNotFoundError(f"Baseline model file not found: {model_path}")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSONL file not found: {input_path}")
    if output_path in {model_path, input_path} or metadata_path in {model_path, input_path}:
        raise ValueError("Output and metadata files must not overwrite the model or input.")

    model, model_revision = load_baseline_model_file(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")

    input_digest = hashlib.sha256()
    seen_ids: set[str] = set()
    ordered_ids: list[str] = []
    example_count = 0

    try:
        with input_path.open("rb") as source, temporary.open("w", encoding="utf-8") as output:
            for line_number, raw_line in enumerate(source, start=1):
                input_digest.update(raw_line)
                if not raw_line.strip():
                    continue
                try:
                    row = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"{input_path.name}:{line_number}: invalid UTF-8 JSONL."
                    ) from exc

                if not isinstance(row, dict):
                    raise ValueError(
                        f"{input_path.name}:{line_number}: expected a JSON object."
                    )
                example_id = row.get("example_id")
                if not isinstance(example_id, str) or not example_id.strip():
                    raise ValueError(
                        f"{input_path.name}:{line_number}: example_id is required."
                    )
                example_id = example_id.strip()
                if example_id in seen_ids:
                    raise ValueError(
                        f"{input_path.name}:{line_number}: duplicate example_id {example_id}."
                    )
                state = row.get("state")
                if not isinstance(state, str) or not state.strip():
                    raise ValueError(
                        f"{input_path.name}:{line_number}: state must be a non-empty string."
                    )

                predictions = predict_baseline_state(state, model)
                output_row = {
                    "example_id": example_id,
                    "predictions": predictions,
                }
                output.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                seen_ids.add(example_id)
                ordered_ids.append(example_id)
                example_count += 1

        if example_count == 0:
            raise ValueError("Input JSONL contains no prediction examples.")

        temporary.replace(output_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    calibration = {
        task: {
            "applied": (model["tasks"][task].get("calibration") or {}).get("applied", False),
            "temperature": model["tasks"][task].get("temperature", 1.0),
            "validation_examples": (model["tasks"][task].get("calibration") or {}).get(
                "validation_examples", 0
            ),
            "validation_partition": (model["tasks"][task].get("calibration") or {}).get(
                "validation_partition"
            ),
            "validation_ids_sha256": (model["tasks"][task].get("calibration") or {}).get(
                "validation_ids_sha256"
            ),
        }
        for task in ("sentiment", "intent", "sarcasm")
    }
    metadata = {
        "schema": "visual-recognizer.baseline-predictions.v1",
        "engine": "hashed_multinomial_naive_bayes",
        "feature_normalization": model.get("feature_normalization", "legacy_lower_v1"),
        "model_file": model_path.name,
        "model_revision": model_revision,
        "input_file": input_path.name,
        "input_sha256": input_digest.hexdigest(),
        "input_examples": example_count,
        "prediction_ids_sha256": fingerprint_example_ids(ordered_ids),
        "output_file": output_path.name,
        "output_sha256": _file_sha256(output_path),
        "calibration": calibration,
        "probability_note": baseline_probability_note(model),
        "notes": [
            "Predictions are suggestions and are not human-reviewed training labels.",
            "No source state text is copied into this metadata file.",
        ],
    }
    _write_json_atomic(metadata_path, metadata)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the local hashed Naive Bayes baseline over new JSONL states."
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to baseline-model.json produced by training.train_baseline.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSONL rows with example_id and prebuilt state fields.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output prediction JSONL compatible with training.evaluate_classifier.",
    )
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Baseline model file not found: {args.model}")
    if not args.input.is_file():
        parser.error(f"Input JSONL file not found: {args.input}")
    return args


def main() -> None:
    args = parse_args()
    try:
        metadata = predict_file(args.model, args.input, args.output)
    except (BaselineUnavailableError, FileNotFoundError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"Predictions saved to {args.output}")
    print(f"Metadata saved to {args.output.with_suffix(args.output.suffix + '.meta.json')}")


if __name__ == "__main__":
    main()
