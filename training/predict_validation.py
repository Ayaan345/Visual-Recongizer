from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from app.baseline_predictor import (
    baseline_probability_note,
    load_baseline_model_file,
    predict_baseline_state,
)
from training.evaluation import fingerprint_example_ids
from training.selective_policy import _load_validation_bundle


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def predict_validation_file(
    provider: str,
    bundle_path: Path,
    bundle_format: str,
    output_path: Path,
    baseline_model_path: Path | None = None,
) -> dict[str, Any]:
    """Run one configured provider over validation states without passing gold labels."""
    if provider not in {"laya", "kev", "baseline"}:
        raise ValueError("provider must be laya, kev, or baseline.")
    if provider == "laya" and bundle_format != "laya":
        raise ValueError("Laya predictions require a Laya-format validation bundle.")
    if provider == "kev" and bundle_format != "kev":
        raise ValueError("Kev predictions require a Kev-format validation bundle.")
    if (provider == "baseline") != (baseline_model_path is not None):
        raise ValueError("Only baseline predictions require --baseline-model.")
    if baseline_model_path is not None and not baseline_model_path.is_file():
        raise FileNotFoundError(f"Baseline model not found: {baseline_model_path}")

    examples, _, validation_partition, fingerprints = _load_validation_bundle(
        bundle_path,
        bundle_format,
    )
    if provider == "baseline":
        model, model_revision = load_baseline_model_file(baseline_model_path)
        if model["bundle_model"] != bundle_format:
            raise ValueError("Baseline model bundle format does not match the supplied validation bundle.")
        probability_note = baseline_probability_note(model)
    elif provider == "laya":
        from app.laya_predictor import suggest_state
        predict_state = suggest_state
        model_revision = None
        probability_note = None
    else:
        from app.kev_predictor import suggest_state
        predict_state = suggest_state
        model_revision = None
        probability_note = None

    predictions = []
    ordered_ids = []
    for example in examples:
        example_id = example["example_id"]
        state = example.get("state")
        if not isinstance(state, str) or not state.strip():
            raise ValueError(f"Validation example {example_id} has no prebuilt state.")

        if provider == "baseline":
            suggestions = predict_baseline_state(state, model)
            result_revision = model_revision
        else:
            result = predict_state(state)
            suggestions = result.get("suggestions")
            result_revision = result.get("model_revision")
            if not isinstance(suggestions, dict):
                raise ValueError(f"{provider} returned invalid suggestions for {example_id}.")
        if not isinstance(result_revision, str) or not result_revision:
            raise ValueError(f"{provider} did not provide a stable model revision.")
        if model_revision is None:
            model_revision = result_revision
        elif result_revision != model_revision:
            raise RuntimeError("Model revision changed during validation inference; aborting the prediction file.")

        predictions.append({
            "example_id": example_id,
            "predictions": suggestions,
        })
        ordered_ids.append(example_id)

    bundle_resolved = bundle_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    metadata_path = output_path.with_suffix(output_path.suffix + ".meta.json")
    protected_inputs = {bundle_resolved}
    if baseline_model_path is not None:
        protected_inputs.add(baseline_model_path.expanduser().resolve())
    if output_path in protected_inputs or metadata_path in protected_inputs:
        raise ValueError("Prediction output and metadata must not overwrite the dataset bundle or model file.")

    prediction_text = "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in predictions
    )
    _write_atomic(output_path, prediction_text)
    metadata = {
        "schema": "visual-recognizer.validation-predictions.v1",
        "provider": provider,
        "model_revision": model_revision,
        "bundle_format": bundle_format,
        "validation_partition": validation_partition,
        "validation_examples": len(predictions),
        "validation_ids_sha256": fingerprint_example_ids(ordered_ids),
        "validation_fingerprints": fingerprints,
        "predictions_sha256": _sha256_file(output_path),
        "probability_note": probability_note,
        "gold_labels_passed_to_model": False,
        "held_out_partition_used": False,
    }
    _write_atomic(
        metadata_path,
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-example validation predictions for selective threshold fitting."
    )
    parser.add_argument("--provider", choices=["laya", "kev", "baseline"], required=True)
    parser.add_argument("--bundle-format", choices=["laya", "kev"], required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--baseline-model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.bundle.is_file():
        parser.error(f"Dataset bundle not found: {args.bundle}")
    if (args.provider == "baseline") != (args.baseline_model is not None):
        parser.error("Pass --baseline-model only for provider=baseline.")
    if args.baseline_model is not None and not args.baseline_model.is_file():
        parser.error(f"Baseline model not found: {args.baseline_model}")
    return args


def main() -> None:
    args = parse_args()
    metadata = predict_validation_file(
        args.provider,
        args.bundle,
        args.bundle_format,
        args.output,
        args.baseline_model,
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"Validation predictions saved to {args.output}")


if __name__ == "__main__":
    main()
