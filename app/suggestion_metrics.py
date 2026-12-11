from __future__ import annotations

from typing import Any

from app.labeling import ALLOWED_LABELS


CONFIDENCE_BANDS = (
    ("low", 0.0, 0.60),
    ("medium", 0.60, 0.80),
    ("high", 0.80, 1.000001),
)
PROVIDERS = {
    "laya": "local Laya checkpoint",
    "kev": "local Kev checkpoint",
    "baseline": "local hashed Naive Bayes baseline",
}


def _empty_metrics() -> dict[str, Any]:
    return {
        "assisted_examples": 0,
        "eligible_decisions": 0,
        "abstained_decisions": 0,
        "decision_coverage": None,
        "compared_decisions": 0,
        "agreed_decisions": 0,
        "disagreed_decisions": 0,
        "agreement_rate": None,
        "per_field": {
            field: {
                "compared": 0,
                "agreed": 0,
                "disagreed": 0,
                "abstained": 0,
                "confidence_sum": 0.0,
                "confidence_bands": {
                    band: {"compared": 0, "agreed": 0}
                    for band, _, _ in CONFIDENCE_BANDS
                },
            }
            for field in ALLOWED_LABELS
        },
    }


def _finish_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    total_compared = sum(field["compared"] for field in metrics["per_field"].values())
    total_abstained = sum(field["abstained"] for field in metrics["per_field"].values())
    total_eligible = total_compared + total_abstained
    metrics["eligible_decisions"] = total_eligible
    metrics["abstained_decisions"] = total_abstained
    metrics["decision_coverage"] = (
        round(total_compared / total_eligible, 4) if total_eligible else None
    )
    total_agreed = sum(field["agreed"] for field in metrics["per_field"].values())
    metrics["compared_decisions"] = total_compared
    metrics["agreed_decisions"] = total_agreed
    metrics["disagreed_decisions"] = total_compared - total_agreed
    metrics["agreement_rate"] = (
        round(total_agreed / total_compared, 4) if total_compared else None
    )

    for field_metrics in metrics["per_field"].values():
        compared = field_metrics["compared"]
        field_metrics["agreement_rate"] = (
            round(field_metrics["agreed"] / compared, 4) if compared else None
        )
        eligible = compared + field_metrics["abstained"]
        field_metrics["decision_coverage"] = (
            round(compared / eligible, 4) if eligible else None
        )
        field_metrics["mean_suggestion_confidence"] = (
            round(field_metrics["confidence_sum"] / compared, 4) if compared else None
        )
        del field_metrics["confidence_sum"]
        for band in field_metrics["confidence_bands"].values():
            band["agreement_rate"] = (
                round(band["agreed"] / band["compared"], 4)
                if band["compared"] else None
            )
    return metrics


def summarize_suggestion_agreement(
    annotations: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare stored local-model suggestions with human labels, separately by provider.

    These are reviewer-agreement measurements, not independent gold accuracy or
    a calibration guarantee. New multi-provider rows take precedence over legacy
    single-provider model_suggestion rows to avoid counting the same prediction twice.
    """
    totals = {provider: _empty_metrics() for provider in PROVIDERS}

    for annotation in annotations.values():
        labels = annotation.get("labels") or {}
        model_suggestions = annotation.get("model_suggestions")
        if not isinstance(model_suggestions, dict):
            legacy = annotation.get("model_suggestion")
            if isinstance(legacy, dict):
                model_name = legacy.get("model")
                provider = next(
                    (key for key, name in PROVIDERS.items() if name == model_name),
                    None,
                )
                model_suggestions = {provider: legacy} if provider else {}
            else:
                model_suggestions = {}

        for provider, model_suggestion in model_suggestions.items():
            if provider not in totals or not isinstance(model_suggestion, dict):
                continue
            suggestions = model_suggestion.get("suggestions") or {}
            metrics = totals[provider]
            used_any = False

            for field, allowed in ALLOWED_LABELS.items():
                human_label = labels.get(field)
                suggestion = suggestions.get(field)
                if (
                    human_label not in allowed
                    or not isinstance(suggestion, dict)
                    or suggestion.get("label") not in allowed
                ):
                    continue

                if suggestion.get("abstained") is True:
                    metrics["per_field"][field]["abstained"] += 1
                    metrics["abstained_decisions"] += 1
                    used_any = True
                    continue

                try:
                    confidence = float(suggestion.get("probability"))
                except (TypeError, ValueError):
                    continue
                if not 0 <= confidence <= 1:
                    continue

                used_any = True
                metrics["eligible_decisions"] += 1
                field_metrics = metrics["per_field"][field]
                field_metrics["compared"] += 1
                field_metrics["confidence_sum"] += confidence
                agrees = suggestion["label"] == human_label
                field_metrics["agreed"] += int(agrees)
                field_metrics["disagreed"] += int(not agrees)

                for band, lower, upper in CONFIDENCE_BANDS:
                    if lower <= confidence < upper:
                        field_metrics["confidence_bands"][band]["compared"] += 1
                        field_metrics["confidence_bands"][band]["agreed"] += int(agrees)
                        break

            metrics["assisted_examples"] += int(used_any)

    overall = _empty_metrics()
    for metrics in totals.values():
        overall["assisted_examples"] += metrics["assisted_examples"]
        overall["abstained_decisions"] += metrics["abstained_decisions"]
        overall["eligible_decisions"] += metrics["eligible_decisions"]
        for field in ALLOWED_LABELS:
            source = metrics["per_field"][field]
            target = overall["per_field"][field]
            for key in ("compared", "agreed", "disagreed", "abstained", "confidence_sum"):
                target[key] += source[key]
            for band in CONFIDENCE_BANDS:
                name = band[0]
                for key in ("compared", "agreed"):
                    target["confidence_bands"][name][key] += source["confidence_bands"][name][key]

    per_model = {
        provider: _finish_metrics(metrics)
        for provider, metrics in totals.items()
    }
    _finish_metrics(overall)
    return {
        **overall,
        "per_model": per_model,
        "note": (
            "Agreement compares saved model suggestions with later human-reviewed labels. "
            "It is not independent ground-truth accuracy or a calibration guarantee. "
            "Only suggestions saved alongside human labels are counted."
        ),
    }
