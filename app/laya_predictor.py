from __future__ import annotations

import importlib
import json
import math
import os
import threading
from pathlib import Path
from typing import Any

from app.model_exports import QUESTIONS, build_model_state
from app.model_revision import checkpoint_revision


_ALLOWED_LABELS = {
    question_id: set(question["criteria"])
    for question_id, question in QUESTIONS.items()
}
_LOCK = threading.RLock()
_AGENT: Any = None
_AGENT_PATH: str | None = None
_AGENT_QUESTIONS: dict[str, Any] | None = None
_AGENT_REVISION: str | None = None


class LayaUnavailableError(RuntimeError):
    """Raised when the optional local Laya runtime is not ready."""


def _checkpoint_revision() -> str | None:
    checkpoint = os.getenv("VISUAL_RECOGNIZER_LAYA_CHECKPOINT", "").strip()
    if not checkpoint:
        return None
    device = os.getenv("VISUAL_RECOGNIZER_LAYA_DEVICE", "auto").strip() or "auto"
    return checkpoint_revision(
        checkpoint,
        {
            "device": device,
            "manual_revision": os.getenv("VISUAL_RECOGNIZER_LAYA_REVISION", "").strip(),
        },
    )


def laya_status() -> dict[str, Any]:
    configured = bool(os.getenv("VISUAL_RECOGNIZER_LAYA_CHECKPOINT", "").strip())
    revision = _checkpoint_revision() if configured else None
    return {
        "enabled": configured,
        "loaded": _AGENT is not None and _AGENT_REVISION == revision and revision is not None,
        "provider": "local Laya checkpoint" if configured else None,
        "revision": revision,
    }


def _load_agent() -> tuple[Any, dict[str, Any]]:
    global _AGENT, _AGENT_PATH, _AGENT_QUESTIONS, _AGENT_REVISION

    checkpoint = os.getenv("VISUAL_RECOGNIZER_LAYA_CHECKPOINT", "").strip()
    if not checkpoint:
        raise LayaUnavailableError(
            "Local Laya is not configured. Set VISUAL_RECOGNIZER_LAYA_CHECKPOINT to a fine-tuned checkpoint directory."
        )

    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.is_dir():
        raise LayaUnavailableError(
            f"Laya checkpoint directory was not found: {checkpoint_path}"
        )
    questions_path = checkpoint_path / "questions.json"
    if not questions_path.is_file():
        raise LayaUnavailableError(
            f"The checkpoint is missing questions.json: {questions_path}"
        )

    checkpoint_key = str(checkpoint_path)
    revision = _checkpoint_revision()
    if revision is None:
        raise LayaUnavailableError("The Laya checkpoint could not be fingerprinted; check its files and permissions.")
    if (
        _AGENT is not None
        and _AGENT_PATH == checkpoint_key
        and _AGENT_REVISION == revision
        and _AGENT_QUESTIONS is not None
    ):
        return _AGENT, _AGENT_QUESTIONS

    try:
        questions = json.loads(questions_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LayaUnavailableError(f"Could not read Laya questions.json: {exc}") from exc

    if not isinstance(questions, dict) or set(questions) != set(QUESTIONS):
        raise LayaUnavailableError(
            "The checkpoint questions do not match Visual Recognizer's sentiment, intent, and sarcasm schema."
        )
    for question_id, question in questions.items():
        criteria = question.get("criteria") if isinstance(question, dict) else None
        if (
            not isinstance(question, dict)
            or question.get("type") != "choice"
            or not isinstance(criteria, dict)
            or set(criteria) != _ALLOWED_LABELS[question_id]
        ):
            raise LayaUnavailableError(
                f"The checkpoint has an incompatible {question_id} question definition."
            )

    try:
        laya = importlib.import_module("laya")
        device = os.getenv("VISUAL_RECOGNIZER_LAYA_DEVICE", "auto").strip() or "auto"
        agent = laya.load(str(checkpoint_path), device=device)
    except Exception as exc:
        raise LayaUnavailableError(f"Could not load the local Laya checkpoint: {exc}") from exc

    _AGENT = agent
    _AGENT_PATH = checkpoint_key
    _AGENT_QUESTIONS = questions
    _AGENT_REVISION = revision
    return agent, questions


def format_suggestions(answers: dict[str, Any]) -> dict[str, Any]:
    """Validate Laya's typed answers before returning them to the review UI."""
    suggestions = {}
    for question_id, allowed in _ALLOWED_LABELS.items():
        answer = answers.get(question_id)
        if not isinstance(answer, dict) or answer.get("type") != "choice":
            raise LayaUnavailableError(f"Laya returned an invalid {question_id} answer.")

        label = answer.get("choice")
        if label not in allowed:
            raise LayaUnavailableError(f"Laya returned an unknown {question_id} label.")

        raw_probabilities = answer.get("probabilities")
        if not isinstance(raw_probabilities, dict):
            raise LayaUnavailableError(f"Laya returned no {question_id} probabilities.")

        probabilities = {}
        for option in allowed:
            value = raw_probabilities.get(option)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise LayaUnavailableError(f"Laya returned an invalid probability for {question_id}.{option}.")
            probability = float(value)
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise LayaUnavailableError(f"Laya returned an out-of-range probability for {question_id}.{option}.")
            probabilities[option] = round(probability, 6)

        total = sum(probabilities.values())
        if total <= 0 or abs(total - 1.0) > 0.03:
            raise LayaUnavailableError(f"Laya returned an invalid probability distribution for {question_id}.")

        suggestions[question_id] = {
            "label": label,
            "probability": probabilities[label],
            "probabilities": probabilities,
        }

    return suggestions


def suggest_labels(example: dict[str, Any]) -> dict[str, Any]:
    """Run one context-rich comment through a cached local Laya checkpoint."""
    return suggest_state(build_model_state(example))


def suggest_state(state: str) -> dict[str, Any]:
    """Run a prebuilt training/export state through the configured local Laya checkpoint."""
    if not isinstance(state, str) or not state.strip():
        raise LayaUnavailableError("The selected example has no usable text context.")

    # A single local model instance is shared by requests; serialize inference until
    # the installed Laya backend guarantees thread-safe concurrent prediction.
    with _LOCK:
        agent, questions = _load_agent()
        try:
            result = agent.predict(state, questions)
        except Exception as exc:
            raise LayaUnavailableError(f"Laya prediction failed: {exc}") from exc
        revision = _AGENT_REVISION

    if not isinstance(result, dict) or not isinstance(result.get("answers"), dict):
        raise LayaUnavailableError("Laya returned an invalid prediction response.")

    return {
        "model": "local Laya checkpoint",
        "model_revision": revision,
        "suggestions": format_suggestions(result["answers"]),
        "requires_human_review": True,
    }
