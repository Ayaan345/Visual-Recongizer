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


def _validate_model(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("schema") != MODEL_SCHEMA:
        raise BaselineUnavailableError("The baseline model file has an unsupported schema.")
    if payload.get("engine") != "hashed_multinomial_naive_bayes":
        raise BaselineUnavailableError("The baseline model file uses an unsupported classifier.")
    if payload.get("bundle_model") not in {"laya", "kev"}:
        raise BaselineUnavailableError("The baseline model must be trained from a Laya or Kev bundle.")

    try:
        hash_buckets = int(payload.get("hash_buckets"))
        alpha = float(payload.get("alpha"))
    except (TypeError, ValueError) as exc:
        raise BaselineUnavailableError("The baseline model configuration is invalid.") from exc
    if hash_buckets < 1024 or alpha <= 0:
        raise BaselineUnavailableError("The baseline model configuration is invalid.")

    task_models = payload.get("tasks")
    if not isinstance(task_models, dict) or set(task_models) != set(TASKS):
        raise BaselineUnavailableError("The baseline model must include sentiment, intent and sarcasm heads.")

    for task in TASKS:
        model = task_models[task]
        expected_classes = set(QUESTIONS[task]["criteria"])
        if not isinstance(model, dict) or set(model.get("classes", [])) != expected_classes:
            raise BaselineUnavailableError(f"The baseline model has incompatible {task} classes.")
        if not isinstance(model.get("class_documents"), dict):
            raise BaselineUnavailableError(f"The baseline model has invalid {task} document counts.")
        if not isinstance(model.get("feature_totals"), dict):
            raise BaselineUnavailableError(f"The baseline model has invalid {task} feature totals.")
        if not isinstance(model.get("feature_counts"), dict):
            raise BaselineUnavailableError(f"The baseline model has invalid {task} feature counts.")
        if not isinstance(model.get("vocabulary_size"), int) or model["vocabulary_size"] < 1:
            raise BaselineUnavailableError(f"The baseline model has invalid {task} vocabulary size.")
        if not isinstance(model.get("documents"), int) or model["documents"] < 1:
            raise BaselineUnavailableError(f"The baseline model has no {task} training documents.")
        temperature = model.get("temperature", 1.0)
        if isinstance(temperature, bool):
            raise BaselineUnavailableError(f"The baseline {task} temperature is invalid.")
        try:
            temperature = float(temperature)
        except (TypeError, ValueError) as exc:
            raise BaselineUnavailableError(f"The baseline {task} temperature is invalid.") from exc
        if not math.isfinite(temperature) or temperature <= 0:
            raise BaselineUnavailableError(f"The baseline {task} temperature is invalid.")
        calibration = model.get("calibration")
        if calibration is not None and not isinstance(calibration, dict):
            raise BaselineUnavailableError(f"The baseline {task} calibration metadata is invalid.")

        for label in model["classes"]:
            try:
                document_count = int(model["class_documents"][label])
                feature_total = float(model["feature_totals"][label])
                counts = model["feature_counts"][label]
            except (KeyError, TypeError, ValueError) as exc:
                raise BaselineUnavailableError(f"The baseline model has incomplete {task} counts.") from exc
            if document_count < 0 or feature_total < 0 or not isinstance(counts, dict):
                raise BaselineUnavailableError(f"The baseline model has invalid {task} counts.")

    payload["hash_buckets"] = hash_buckets
    payload["alpha"] = alpha
    return payload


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

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = _validate_model(payload)
    except BaselineUnavailableError:
        raise
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise BaselineUnavailableError(f"Could not load the baseline model: {exc}") from exc

    _MODEL = model
    _MODEL_PATH = path_key
    _MODEL_REVISION = revision
    return model, revision


def suggest_baseline_labels(example: dict[str, Any]) -> dict[str, Any]:
    """Predict all three review labels with a locally trained hashed-NB model."""
    state = build_model_state(example)
    if not state.strip():
        raise BaselineUnavailableError("The selected example has no usable text context.")

    with _LOCK:
        model, revision = _load_model()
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

    return {
        "model": MODEL_NAME,
        "model_revision": revision,
        "probability_note": probability_note,
        "suggestions": suggestions,
        "requires_human_review": True,
    }
