from __future__ import annotations

from collections import Counter
from typing import Any

from app.labeling import ALLOWED_LABELS


CONFIDENCE_BANDS = (
    ("low", 0.0, 0.60),
    ("medium", 0.60, 0.80),
    ("high", 0.80, 1.000001),
)


def summarize_suggestion_agreement(
    annotations: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare saved local-model suggestions with the human labels saved alongside them.

    These are reviewer-agreement measurements, not a substitute for an independent
    gold test set or a calibration guarantee.
    """
    per_field: dict[str, dict[str, Any]] = {
        field: {
            "compared": 0,
            "agreed": 0,
            "disagreed": 0,
            "confidence_sum": 0.0,
            "confidence_bands": {
                band: {"compared": 0, "agreed": 0}
                for band, _, _ in CONFIDENCE_BANDS
            },
        }
        for field in ALLOWED_LABELS
    }
    assisted_examples = 0

    for annotation in annotations.values():
        labels = annotation.get("labels") or {}
        model_suggestion = annotation.get("model_suggestion") or {}
        suggestions = model_suggestion.get("suggestions") or {}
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

            try:
                confidence = float(suggestion.get("probability"))
            except (TypeError, ValueError):
                continue
            if not 0 <= confidence <= 1:
                continue

            used_any = True
            metrics = per_field[field]
            metrics["compared"] += 1
            metrics["confidence_sum"] += confidence
            agrees = suggestion["label"] == human_label
            metrics["agreed"] += int(agrees)
            metrics["disagreed"] += int(not agrees)

            for band, lower, upper in CONFIDENCE_BANDS:
                if lower <= confidence < upper:
                    metrics["confidence_bands"][band]["compared"] += 1
                    metrics["confidence_bands"][band]["agreed"] += int(agrees)
                    break

        assisted_examples += int(used_any)

    total_compared = sum(field["compared"] for field in per_field.values())
    total_agreed = sum(field["agreed"] for field in per_field.values())

    for metrics in per_field.values():
        compared = metrics["compared"]
        metrics["agreement_rate"] = (
            round(metrics["agreed"] / compared, 4) if compared else None
        )
        metrics["mean_suggestion_confidence"] = (
            round(metrics["confidence_sum"] / compared, 4) if compared else None
        )
        del metrics["confidence_sum"]
        for band in metrics["confidence_bands"].values():
            band["agreement_rate"] = (
                round(band["agreed"] / band["compared"], 4)
                if band["compared"] else None
            )

    return {
        "provider": "local Laya checkpoint",
        "assisted_examples": assisted_examples,
        "compared_decisions": total_compared,
        "agreed_decisions": total_agreed,
        "agreement_rate": (
            round(total_agreed / total_compared, 4) if total_compared else None
        ),
        "per_field": per_field,
        "note": (
            "Agreement compares the saved model suggestion with the later human-reviewed label. "
            "It is not independent ground-truth accuracy or a calibration guarantee. "
            "Only suggestions saved with the human annotation are counted."
        ),
    }
