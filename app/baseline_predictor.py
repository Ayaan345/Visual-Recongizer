from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from pathlib import Path
from typing import Any

from app.model_exports import QUESTIONS, build_model_state
from training.train_baseline import TASKS, extract_features, predict_task_features


MODEL_ENV = "VISUAL_RECOGNIZER_BASELINE_MODEL"
MODEL_NAME = "local hashed Naive Bayes baseline"
MODEL_SCHEMA = "visual-recognizer.hashed-naive-bayes.v1"

_LOCK = threading.RLock()
_MODEL: dict[str, Any] | None = None
_MODEL_PATH: str | None = None
_MODEL_REVISION: str | None = None


class BaselineUnavailableError(RuntimeError):
    """Raised when the optional local hashed Naive Bayes model is unavailable."""


def _configured_path() -> Path | None:
    value = os.getenv(MODEL_ENV, "").strip()
    return Path(value).expanduser().resolve() if value else None


def _file_revision(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def baseline_status() -> dict[str, Any]:
    path = _configured_path()
    revision = _file_revision(path)
    return {
        "enabled": revision is not None,
        "loaded": _MODEL is not None and _MODEL_PATH == str(path) and _MODEL_REVISION == revision and revision is not None,
        "provider": MODEL_NAME if revision else None,
        "revision": revision,
        "path_configured": path is not None,
    }


def _finite_number(value: Any, message: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BaselineUnavailableError(message)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BaselineUnavailableError(message) from exc
    if not math.isfinite(number):
        raise BaselineUnavailableError(message)
    return number


def _validate_model(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("schema") != MODEL_SCHEMA:
        raise BaselineUnavailableError("The baseline model file has an unsupported schema.")
    if payload.get("engine") != "hashed_multinomial_naive_bayes":
        raise BaselineUnavailableError("The baseline model file uses an unsupported classifier.")
    if payload.get("bundle_model") not in {"laya", "kev"}:
        raise BaselineUnavailableError("The baseline model must be trained from a Laya or Kev bundle.")

    raw_hash_buckets = payload.get("hash_buckets")
    raw_alpha = payload.get("alpha")
    if isinstance(raw_hash_buckets, bool) or not isinstance(raw_hash_buckets, int):
        raise BaselineUnavailableError("The baseline model configuration is invalid.")
    hash_buckets = raw_hash_buckets
    alpha = _finite_number(raw_alpha, "The baseline model configuration is invalid.")
    if hash_buckets < 1024 or alpha <= 0:
        raise BaselineUnavailableError("The baseline model configuration is invalid.")

    task_models = payload.get("tasks")
    if not isinstance(task_models, dict) or set(task_models) != set(TASKS):
        raise BaselineUnavailableError("The baseline model must include sentiment, intent and sarcasm heads.")

    training_examples = payload.get("training_examples")
    if training_examples is not None and (
        isinstance(training_examples, bool)
        or not isinstance(training_examples, int)
        or training_examples < 1
    ):
        raise BaselineUnavailableError("The baseline model training example count is invalid.")

    for task in TASKS:
        model = task_models[task]
        expected_classes = list(QUESTIONS[task]["criteria"])
        if (
            not isinstance(model, dict)
            or not isinstance(model.get("classes"), list)
            or model["classes"] != expected_classes
        ):
            raise BaselineUnavailableError(f"The baseline model has incompatible {task} classes.")

        class_documents = model.get("class_documents")
        feature_totals = model.get("feature_totals")
        feature_counts = model.get("feature_counts")
        if not isinstance(class_documents, dict) or set(class_documents) != set(expected_classes):
            raise BaselineUnavailableError(f"The baseline model has invalid {task} document counts.")
        if not isinstance(feature_totals, dict) or set(feature_totals) != set(expected_classes):
            raise BaselineUnavailableError(f"The baseline model has invalid {task} feature totals.")
        if not isinstance(feature_counts, dict) or set(feature_counts) != set(expected_classes):
            raise BaselineUnavailableError(f"The baseline model has invalid {task} feature counts.")

        vocabulary_size = model.get("vocabulary_size")
        documents = model.get("documents")
        if (
            isinstance(vocabulary_size, bool)
            or not isinstance(vocabulary_size, int)
            or not 1 <= vocabulary_size <= hash_buckets
        ):
            raise BaselineUnavailableError(f"The baseline model has invalid {task} vocabulary size.")
        if (
            isinstance(documents, bool)
            or not isinstance(documents, int)
            or documents < 1
        ):
            raise BaselineUnavailableError(f"The baseline model has no {task} training documents.")
        if training_examples is not None and documents != training_examples:
            raise BaselineUnavailableError(
                f"The baseline {task} document total does not match the training example count."
            )

        task_alpha = _finite_number(
            model.get("alpha", alpha),
            f"The baseline {task} smoothing value is invalid.",
        )
        if task_alpha <= 0 or not math.isclose(task_alpha, alpha):
            raise BaselineUnavailableError(f"The baseline {task} smoothing value is invalid.")

        document_sum = 0
        seen_buckets = set()
        for label in expected_classes:
            raw_document_count = class_documents[label]
            if (
                isinstance(raw_document_count, bool)
                or not isinstance(raw_document_count, int)
                or raw_document_count < 0
            ):
                raise BaselineUnavailableError(f"The baseline model has invalid {task} document counts.")
            document_sum += raw_document_count

            raw_feature_total = feature_totals[label]
            feature_total = _finite_number(
                raw_feature_total,
                f"The baseline model has invalid {task} feature totals.",
            )
            if feature_total < 0:
                raise BaselineUnavailableError(f"The baseline model has invalid {task} feature totals.")

            counts = feature_counts[label]
            if not isinstance(counts, dict):
                raise BaselineUnavailableError(f"The baseline model has invalid {task} feature counts.")
            observed_total = 0.0
            for raw_bucket, raw_count in counts.items():
                if not isinstance(raw_bucket, str):
                    raise BaselineUnavailableError(f"The baseline model has invalid {task} feature bucket IDs.")
                try:
                    bucket = int(raw_bucket)
                except (TypeError, ValueError) as exc:
                    raise BaselineUnavailableError(
                        f"The baseline model has invalid {task} feature bucket IDs."
                    ) from exc
                if str(bucket) != raw_bucket or not 0 <= bucket < hash_buckets:
                    raise BaselineUnavailableError(
                        f"The baseline model has an out-of-range {task} feature bucket ID."
                    )
                count = _finite_number(
                    raw_count,
                    f"The baseline model has invalid {task} feature counts.",
                )
                if count < 0:
                    raise BaselineUnavailableError(f"The baseline model has invalid {task} feature counts.")
                observed_total += count
                seen_buckets.add(bucket)

            if not math.isclose(observed_total, feature_total, rel_tol=1e-7, abs_tol=1e-6):
                raise BaselineUnavailableError(
                    f"The baseline {task} feature counts do not match their saved totals."
                )
            if raw_document_count == 0 and (feature_total != 0 or counts):
                raise BaselineUnavailableError(
                    f"The baseline {task} has features for a class with no training examples."
                )

        if document_sum != documents:
            raise BaselineUnavailableError(
                f"The baseline {task} class document counts do not match its training total."
            )
        if len(seen_buckets) != vocabulary_size:
            raise BaselineUnavailableError(
                f"The baseline {task} vocabulary size does not match its saved feature buckets."
            )

        temperature = _finite_number(
            model.get("temperature", 1.0),
            f"The baseline {task} temperature is invalid.",
        )
        if not 0.1 <= temperature <= 10.0:
            raise BaselineUnavailableError(f"The baseline {task} temperature is invalid.")

        calibration = model.get("calibration")
        if calibration is not None:
            if not isinstance(calibration, dict):
                raise BaselineUnavailableError(f"The baseline {task} calibration metadata is invalid.")
            if (
                calibration.get("method") != "validation_temperature_scaling"
                or not isinstance(calibration.get("applied"), bool)
            ):
                raise BaselineUnavailableError(f"The baseline {task} calibration metadata is invalid.")
            calibration_temperature = _finite_number(
                calibration.get("temperature"),
                f"The baseline {task} calibration temperature is invalid.",
            )
            if not math.isclose(calibration_temperature, temperature, rel_tol=1e-7):
                raise BaselineUnavailableError(
                    f"The baseline {task} calibration temperature does not match its model."
                )
            validation_examples = calibration.get("validation_examples")
            if (
                isinstance(validation_examples, bool)
                or not isinstance(validation_examples, int)
                or validation_examples < 0
            ):
                raise BaselineUnavailableError(f"The baseline {task} validation count is invalid.")
            partition = calibration.get("validation_partition")
            if partition not in {"validation", "calibration"}:
                raise BaselineUnavailableError(f"The baseline {task} validation partition is invalid.")
            digest = calibration.get("validation_ids_sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise BaselineUnavailableError(f"The baseline {task} validation fingerprint is invalid.")
            try:
                int(digest, 16)
            except ValueError as exc:
                raise BaselineUnavailableError(
                    f"The baseline {task} validation fingerprint is invalid."
                ) from exc

            if calibration["applied"]:
                if validation_examples < 20 or temperature == 1.0:
                    raise BaselineUnavailableError(
                        f"The baseline {task} calibration claims an invalid applied temperature."
                    )
                validation_support = calibration.get("validation_class_support")
                if (
                    not isinstance(validation_support, dict)
                    or set(validation_support) != set(expected_classes)
                ):
                    raise BaselineUnavailableError(
                        f"The baseline {task} validation class support is invalid."
                    )
                support_sum = 0
                observed_validation_classes = 0
                for label in expected_classes:
                    count = validation_support[label]
                    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                        raise BaselineUnavailableError(
                            f"The baseline {task} validation class support is invalid."
                        )
                    support_sum += count
                    observed_validation_classes += int(count > 0)
                if support_sum != validation_examples or observed_validation_classes < 2:
                    raise BaselineUnavailableError(
                        f"The baseline {task} validation class support is inconsistent."
                    )
                before = _finite_number(
                    calibration.get("nll_before"),
                    f"The baseline {task} calibration loss metadata is invalid.",
                )
                after = _finite_number(
                    calibration.get("nll_after"),
                    f"The baseline {task} calibration loss metadata is invalid.",
                )
                if after >= before:
                    raise BaselineUnavailableError(
                        f"The baseline {task} calibration loss metadata is invalid."
                    )
            elif temperature != 1.0:
                raise BaselineUnavailableError(
                    f"The baseline {task} skipped calibration but has a non-default temperature."
                )

    payload["hash_buckets"] = hash_buckets
    payload["alpha"] = alpha
    return payload


def load_baseline_model_file(path: Path) -> tuple[dict[str, Any], str]:
    """Load and validate an explicit baseline artifact for app or CLI inference."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise BaselineUnavailableError(f"Baseline model file was not found: {path}")

    revision = _file_revision(path)
    if revision is None:
        raise BaselineUnavailableError("The baseline model file could not be read.")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = _validate_model(payload)
    except BaselineUnavailableError:
        raise
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise BaselineUnavailableError(f"Could not load the baseline model: {exc}") from exc

    return model, revision


def predict_baseline_state(state: str, model: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Predict all three labels from one prebuilt state and a validated model."""
    if not isinstance(state, str) or not state.strip():
        raise BaselineUnavailableError("The model state must be a non-empty string.")

    hash_buckets = model["hash_buckets"]
    features = extract_features(state, hash_buckets)
    suggestions = {}
    for task in TASKS:
        prediction = predict_task_features(model["tasks"][task], features)
        probabilities = prediction["probabilities"]
        suggestions[task] = {
            "label": prediction["label"],
            "probability": probabilities[prediction["label"]],
            "probabilities": probabilities,
        }
    return suggestions


def baseline_probability_note(model: dict[str, Any]) -> str:
    """Describe which task posteriors use validation-fitted temperatures."""
    calibrated_tasks = [
        task for task in TASKS
        if (model["tasks"][task].get("calibration") or {}).get("applied") is True
    ]
    uncalibrated_tasks = [
        task for task in TASKS
        if task not in calibrated_tasks
    ]
    if calibrated_tasks:
        validation_sizes = {
            int((model["tasks"][task].get("calibration") or {}).get("validation_examples", 0))
            for task in calibrated_tasks
        }
        validation_count = min(validation_sizes) if validation_sizes else 0
        probability_note = (
            "Validation temperature scaling was applied to " +
            ", ".join(calibrated_tasks) +
            f" using at least {validation_count} validation examples. "
            "This is a probability adjustment fitted on the validation split, not a guarantee "
            "of calibration on new data."
        )
        if uncalibrated_tasks:
            probability_note += (
                " Uncalibrated tasks: " + ", ".join(uncalibrated_tasks) + "."
            )
    else:
        probability_note = (
            "Uncalibrated Naive Bayes posterior. Treat these percentages as model scores, "
            "not validated confidence estimates. The validation split did not meet the "
            "minimum requirements for temperature scaling."
        )
    return probability_note


def _load_model() -> tuple[dict[str, Any], str]:
    global _MODEL, _MODEL_PATH, _MODEL_REVISION

    path = _configured_path()
    if path is None:
        raise BaselineUnavailableError(
            f"Local baseline is not configured. Set {MODEL_ENV} to baseline-model.json."
        )
    if not path.is_file():
        raise BaselineUnavailableError(f"Baseline model file was not found: {path}")

    revision = _file_revision(path)
    if revision is None:
        raise BaselineUnavailableError("The baseline model file could not be read.")

    path_key = str(path)
    if (
        _MODEL is not None
        and _MODEL_PATH == path_key
        and _MODEL_REVISION == revision
    ):
        return _MODEL, revision

    model, loaded_revision = load_baseline_model_file(path)
    if loaded_revision != revision:
        raise BaselineUnavailableError("The baseline model file changed while it was being loaded.")

    _MODEL = model
    _MODEL_PATH = path_key
    _MODEL_REVISION = revision
    return model, revision


def predict_baseline_state(state: str, model: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Predict all three labels from one prebuilt state and a validated model."""
    if not isinstance(state, str) or not state.strip():
        raise BaselineUnavailableError("The model state must be a non-empty string.")

    hash_buckets = model["hash_buckets"]
    features = extract_features(state, hash_buckets)
    suggestions = {}
    for task in TASKS:
        prediction = predict_task_features(model["tasks"][task], features)
        probabilities = prediction["probabilities"]
        suggestions[task] = {
            "label": prediction["label"],
            "probability": probabilities[prediction["label"]],
            "probabilities": probabilities,
        }
    return suggestions


def baseline_probability_note(model: dict[str, Any]) -> str:
    """Describe which task posteriors use validation-fitted temperatures."""
    calibrated_tasks = [
        task for task in TASKS
        if (model["tasks"][task].get("calibration") or {}).get("applied") is True
    ]
    uncalibrated_tasks = [task for task in TASKS if task not in calibrated_tasks]
    if calibrated_tasks:
        validation_sizes = {
            int((model["tasks"][task].get("calibration") or {}).get("validation_examples", 0))
            for task in calibrated_tasks
        }
        validation_count = min(validation_sizes) if validation_sizes else 0
        note = (
            "Validation temperature scaling was applied to " +
            ", ".join(calibrated_tasks) +
            f" using at least {validation_count} validation examples. "
            "This is a probability adjustment fitted on the validation split, not a guarantee "
            "of calibration on new data."
        )
        if uncalibrated_tasks:
            note += " Uncalibrated tasks: " + ", ".join(uncalibrated_tasks) + "."
        return note
    return (
        "Uncalibrated Naive Bayes posterior. Treat these percentages as model scores, "
        "not validated confidence estimates. The validation split did not meet the "
        "minimum requirements for temperature scaling."
    )


def suggest_baseline_labels(example: dict[str, Any]) -> dict[str, Any]:
    """Predict all three review labels with a locally trained hashed-NB model."""
    state = build_model_state(example)
    if not state.strip():
        raise BaselineUnavailableError("The selected example has no usable text context.")

    with _LOCK:
        model, revision = _load_model()
        suggestions = predict_baseline_state(state, model)

    return {
        "model": MODEL_NAME,
        "model_revision": revision,
        "probability_note": baseline_probability_note(model),
        "suggestions": suggestions,
        "requires_human_review": True,
    }
