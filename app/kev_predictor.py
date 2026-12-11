from __future__ import annotations

import importlib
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
_TOKENIZER: Any = None
_MODEL: Any = None
_CHECKPOINT_PATH: str | None = None
_DEVICE: str | None = None
_MODEL_REVISION: str | None = None


class KevUnavailableError(RuntimeError):
    """Raised when the optional local Kev runtime is not ready."""


def _checkpoint_revision() -> str | None:
    checkpoint = os.getenv("VISUAL_RECOGNIZER_KEV_CHECKPOINT", "").strip()
    if not checkpoint:
        return None
    device = os.getenv("VISUAL_RECOGNIZER_KEV_DEVICE", "cpu").strip().lower() or "cpu"
    return checkpoint_revision(
        checkpoint,
        {
            "device": device,
            "manual_revision": os.getenv("VISUAL_RECOGNIZER_KEV_REVISION", "").strip(),
        },
    )


def _prediction_revision() -> str | None:
    checkpoint = os.getenv("VISUAL_RECOGNIZER_KEV_CHECKPOINT", "").strip()
    if not checkpoint:
        return None
    device = os.getenv("VISUAL_RECOGNIZER_KEV_DEVICE", "cpu").strip().lower() or "cpu"
    max_state = os.getenv("VISUAL_RECOGNIZER_KEV_MAX_STATE", "1024").strip() or "1024"
    return checkpoint_revision(
        checkpoint,
        {
            "device": device,
            "max_state": max_state,
            "manual_revision": os.getenv("VISUAL_RECOGNIZER_KEV_REVISION", "").strip(),
        },
    )


def kev_status() -> dict[str, Any]:
    configured = bool(os.getenv("VISUAL_RECOGNIZER_KEV_CHECKPOINT", "").strip())
    revision = _prediction_revision() if configured else None
    return {
        "enabled": configured,
        "loaded": _MODEL is not None and _MODEL_REVISION == _checkpoint_revision() and _MODEL_REVISION is not None,
        "provider": "local Kev checkpoint" if configured else None,
        "device": os.getenv("VISUAL_RECOGNIZER_KEV_DEVICE", "cpu"),
        "revision": revision,
    }


def _load_model() -> tuple[Any, Any]:
    global _TOKENIZER, _MODEL, _CHECKPOINT_PATH, _DEVICE, _MODEL_REVISION

    checkpoint = os.getenv("VISUAL_RECOGNIZER_KEV_CHECKPOINT", "").strip()
    if not checkpoint:
        raise KevUnavailableError(
            "Local Kev is not configured. Set VISUAL_RECOGNIZER_KEV_CHECKPOINT to a local checkpoint directory."
        )

    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.is_dir():
        raise KevUnavailableError(
            f"Kev checkpoint directory was not found: {checkpoint_path}"
        )

    device = os.getenv("VISUAL_RECOGNIZER_KEV_DEVICE", "cpu").strip().lower() or "cpu"
    if device not in {"cpu", "cuda", "mps"}:
        raise KevUnavailableError("VISUAL_RECOGNIZER_KEV_DEVICE must be cpu, cuda, or mps.")

    checkpoint_key = str(checkpoint_path)
    revision = _checkpoint_revision()
    if revision is None:
        raise KevUnavailableError("The Kev checkpoint could not be fingerprinted; check its files and permissions.")
    if (
        _MODEL is not None
        and _TOKENIZER is not None
        and _CHECKPOINT_PATH == checkpoint_key
        and _DEVICE == device
        and _MODEL_REVISION == revision
    ):
        return _TOKENIZER, _MODEL

    try:
        torch = importlib.import_module("torch")
        if device == "cuda" and not torch.cuda.is_available():
            raise KevUnavailableError("Kev was configured for CUDA, but PyTorch cannot see a CUDA GPU.")
        if device == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise KevUnavailableError("Kev was configured for MPS, but PyTorch MPS is unavailable.")

        checkpoint_module = importlib.import_module("kev.checkpoint")
        model_checkpoint = checkpoint_module.Checkpoint(str(checkpoint_path))
        tokenizer, model = model_checkpoint.load(device, checkpoint_module.LoadOptions())
    except KevUnavailableError:
        raise
    except ImportError as exc:
        raise KevUnavailableError(
            "Kev's optional Python dependencies are missing. Clone jaredpalmer/kev, install its "
            "Python 3.12/3.13 environment with uv sync, and run Visual Recognizer in that environment."
        ) from exc
    except Exception as exc:
        raise KevUnavailableError(f"Could not load the local Kev checkpoint: {exc}") from exc

    _TOKENIZER = tokenizer
    _MODEL = model
    _CHECKPOINT_PATH = checkpoint_key
    _DEVICE = device
    _MODEL_REVISION = revision
    return tokenizer, model


def _format_answers(answers: dict[str, Any]) -> dict[str, Any]:
    suggestions = {}
    for question_id, allowed in _ALLOWED_LABELS.items():
        answer = answers.get(question_id)
        if not isinstance(answer, dict) or answer.get("type") != "choice":
            raise KevUnavailableError(f"Kev returned an invalid {question_id} answer.")

        label = answer.get("choice")
        raw_probabilities = answer.get("probabilities")
        if label not in allowed or not isinstance(raw_probabilities, dict):
            raise KevUnavailableError(f"Kev returned an invalid {question_id} decision.")

        probabilities = {}
        for option in allowed:
            raw_value = raw_probabilities.get(option)
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                raise KevUnavailableError(f"Kev returned an invalid probability for {question_id}.{option}.")
            value = float(raw_value)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise KevUnavailableError(f"Kev returned an out-of-range probability for {question_id}.{option}.")
            probabilities[option] = round(value, 6)

        total = sum(probabilities.values())
        if total <= 0 or abs(total - 1.0) > 0.03:
            raise KevUnavailableError(f"Kev returned an invalid probability distribution for {question_id}.")

        suggestions[question_id] = {
            "label": label,
            "probability": probabilities[label],
            "probabilities": probabilities,
        }

    return suggestions


def suggest_labels(example: dict[str, Any]) -> dict[str, Any]:
    """Score one context-rich comment with an optional local Kev checkpoint."""
    return suggest_state(build_model_state(example))


def suggest_state(state: str) -> dict[str, Any]:
    """Score a prebuilt training/export state with the configured local Kev checkpoint."""
    if not isinstance(state, str) or not state.strip():
        raise KevUnavailableError("The selected example has no usable text context.")

    try:
        # Match the 1,024-token max_state used by this repository's Kev training runner.
        kev_model = importlib.import_module("kev.model")
        api = importlib.import_module("kev.api")
        request = api.SystemOneRequest(
            state=state,
            model="kev-latest",
            questions=QUESTIONS,
        )
        record, answer_meta = api.to_record(request)
        max_state = int(os.getenv("VISUAL_RECOGNIZER_KEV_MAX_STATE", "1024"))
        context = kev_model.training_context(max_state=max_state)

        with _LOCK:
            tokenizer, model = _load_model()
            revision = _prediction_revision()
            encoded = model.encode(
                tokenizer,
                record,
                max_state=context["max_state"],
                max_branch=context["max_branch"],
                strict=True,
            )
            if len(encoded["ids"]) > context["max_packed"]:
                raise KevUnavailableError(
                    f"The example exceeds Kev's {context['max_packed']}-token packed context limit."
                )
            torch = importlib.import_module("torch")
            with torch.no_grad():
                logits = model.forward(encoded)
                probabilities = [
                    torch.softmax(question_logits, dim=-1).detach().cpu().tolist()
                    for question_logits in logits
                ]

        answers = api.to_answers(probabilities, answer_meta)
        return {
            "model": "local Kev checkpoint",
            "model_revision": revision,
            "suggestions": _format_answers(answers),
            "requires_human_review": True,
        }
    except KevUnavailableError:
        raise
    except Exception as exc:
        raise KevUnavailableError(f"Kev prediction failed: {exc}") from exc
