from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


POLICY_ENV = {
    "laya": "VISUAL_RECOGNIZER_LAYA_SELECTIVE_POLICY",
    "kev": "VISUAL_RECOGNIZER_KEV_SELECTIVE_POLICY",
    "baseline": "VISUAL_RECOGNIZER_BASELINE_SELECTIVE_POLICY",
}
POLICY_SCHEMA = "visual-recognizer.selective-policy.v1"
TASKS = ("sentiment", "intent", "sarcasm")


def _annotate(
    result: dict[str, Any],
    status: str,
    reason: str,
    threshold: float | None,
    abstained: bool,
    policy_revision: str | None,
) -> dict[str, Any]:
    output = dict(result)
    suggestions = {}
    source = result.get("suggestions")
    source = source if isinstance(source, dict) else {}
    for task in TASKS:
        prediction = source.get(task)
        if not isinstance(prediction, dict):
            continue
        updated = dict(prediction)
        updated["abstained"] = abstained
        updated["decision_status"] = status
        updated["abstention_reason"] = reason
        updated["acceptance_threshold"] = threshold
        updated["selective_policy_revision"] = policy_revision
        suggestions[task] = updated
    output["suggestions"] = suggestions
    output["requires_human_review"] = True
    return output


def apply_selective_policy(provider: str, prediction_result: dict[str, Any]) -> dict[str, Any]:
    """Annotate predictions with an exact-revision, validation-derived accept/abstain decision."""
    if provider not in POLICY_ENV:
        raise ValueError(f"Unknown selective-policy provider: {provider}")
    env_name = POLICY_ENV[provider]
    configured_path = os.getenv(env_name, "").strip()
    if not configured_path:
        return _annotate(
            prediction_result,
            "unconfigured",
            f"No validation-derived threshold policy is configured ({env_name}). This score is unthresholded and requires human review.",
            None,
            False,
            None,
        )

    path = Path(configured_path).expanduser()
    try:
        content = path.read_bytes()
        policy = json.loads(content.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _annotate(
            prediction_result,
            "policy_error",
            f"Selective policy could not be loaded: {exc}",
            None,
            True,
            None,
        )
    policy_revision = hashlib.sha256(content).hexdigest()
    if not isinstance(policy, dict) or policy.get("schema") != POLICY_SCHEMA or policy.get("provider") != provider:
        return _annotate(
            prediction_result,
            "policy_invalid",
            "Selective policy schema or provider does not match this model.",
            None,
            True,
            policy_revision,
        )

    model_revision = prediction_result.get("model_revision")
    if not isinstance(model_revision, str) or not model_revision or policy.get("model_revision") != model_revision:
        return _annotate(
            prediction_result,
            "revision_mismatch",
            "Selective policy was fitted for a different model revision; all tasks abstain until a matching policy is installed.",
            None,
            True,
            policy_revision,
        )

    task_policies = policy.get("tasks")
    if not isinstance(task_policies, dict):
        return _annotate(
            prediction_result,
            "policy_invalid",
            "Selective policy is missing its task thresholds.",
            None,
            True,
            policy_revision,
        )

    output = dict(prediction_result)
    source = prediction_result.get("suggestions")
    source = source if isinstance(source, dict) else {}
    suggestions = {}
    for task in TASKS:
        prediction = source.get(task)
        if not isinstance(prediction, dict):
            continue
        updated = dict(prediction)
        task_policy = task_policies.get(task)
        if not isinstance(task_policy, dict):
            updated.update({
                "abstained": True,
                "decision_status": "policy_invalid",
                "abstention_reason": f"Selective policy has no {task} threshold; abstaining.",
                "acceptance_threshold": None,
                "selective_policy_revision": policy_revision,
            })
            suggestions[task] = updated
            continue

        raw_threshold = task_policy.get("threshold")
        enabled = task_policy.get("enabled") is True and task_policy.get("abstain_all") is not True
        valid_threshold = (
            not isinstance(raw_threshold, bool)
            and isinstance(raw_threshold, (int, float))
            and math.isfinite(float(raw_threshold))
            and 0 <= float(raw_threshold) <= 1
        )
        if not enabled or not valid_threshold:
            updated.update({
                "abstained": True,
                "decision_status": "abstained",
                "abstention_reason": task_policy.get("reason") or "Validation evidence was insufficient to establish an acceptance threshold.",
                "acceptance_threshold": None,
                "selective_policy_revision": policy_revision,
            })
            suggestions[task] = updated
            continue

        raw_probability = updated.get("probability")
        valid_probability = (
            not isinstance(raw_probability, bool)
            and isinstance(raw_probability, (int, float))
            and math.isfinite(float(raw_probability))
            and 0 <= float(raw_probability) <= 1
        )
        accepted = valid_probability and float(raw_probability) >= float(raw_threshold)
        updated.update({
            "abstained": not accepted,
            "decision_status": "accepted" if accepted else "abstained",
            "abstention_reason": (
                None if accepted
                else f"Top-label probability is below the validation threshold ({float(raw_threshold):.3f})."
            ),
            "acceptance_threshold": round(float(raw_threshold), 6),
            "selective_policy_revision": policy_revision,
        })
        suggestions[task] = updated

    output["suggestions"] = suggestions
    output["selective_policy"] = {
        "configured": True,
        "status": "active",
        "revision": policy_revision,
        "validation_ids_sha256": policy.get("validation_ids_sha256"),
        "validation_partition": policy.get("validation_partition"),
    }
    output["requires_human_review"] = True
    return output
