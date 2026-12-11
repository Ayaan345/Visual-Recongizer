from __future__ import annotations

import math
from typing import Any


def format_detections(
    boxes: list[list[float]],
    labels: list[int],
    scores: list[float],
    image_width: int,
    image_height: int,
    class_names: list[str] | tuple[str, ...],
    score_threshold: float = 0.35,
    class_score_thresholds: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Normalize detector output to stable JSON-friendly boxes and class names."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    if not 0 < score_threshold <= 1:
        raise ValueError("score_threshold must be between 0 and 1.")
    if not (len(boxes) == len(labels) == len(scores)):
        raise ValueError("boxes, labels and scores must have the same length.")
    thresholds = class_score_thresholds or {}
    if not isinstance(thresholds, dict) or set(thresholds) - set(class_names):
        raise ValueError("class_score_thresholds must use configured class names.")
    for name, threshold in thresholds.items():
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or not 0 < float(threshold) <= 1
        ):
            raise ValueError(f"Invalid calibrated score threshold for {name}.")

    detections = []
    for box, label, score in zip(boxes, labels, scores):
        if len(box) != 4:
            continue
        values = [float(value) for value in box]
        score = float(score)
        if not all(math.isfinite(value) for value in values) or not math.isfinite(score):
            continue
        if not 1 <= int(label) <= len(class_names):
            continue
        class_name = class_names[int(label) - 1]
        effective_threshold = max(score_threshold, float(thresholds.get(class_name, score_threshold)))
        if score < effective_threshold:
            continue

        left = max(0.0, min(values[0], float(image_width)))
        top = max(0.0, min(values[1], float(image_height)))
        right = max(0.0, min(values[2], float(image_width)))
        bottom = max(0.0, min(values[3], float(image_height)))
        if right <= left or bottom <= top:
            continue

        detections.append({
            "class_id": int(label) - 1,
            "class_name": class_name,
            "score": round(score, 6),
            "score_threshold": round(effective_threshold, 6),
            "bbox": {
                "x": round(left, 2),
                "y": round(top, 2),
                "width": round(right - left, 2),
                "height": round(bottom - top, 2),
            },
        })

    return sorted(detections, key=lambda item: item["score"], reverse=True)


def apply_visual_suggestions(
    blocks: list[dict[str, Any]],
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply the strongest containing detection to each unconfirmed OCR text line."""
    results = []
    for block in blocks:
        item = dict(block)
        if item.get("role_confirmed"):
            results.append(item)
            continue

        bbox = item.get("bbox") or {}
        try:
            center_x = float(bbox["x"]) + float(bbox["width"]) / 2
            center_y = float(bbox["y"]) + float(bbox["height"]) / 2
        except (KeyError, TypeError, ValueError):
            results.append(item)
            continue

        matches = []
        for detection in detections:
            region = detection.get("bbox") or {}
            try:
                left = float(region["x"])
                top = float(region["y"])
                right = left + float(region["width"])
                bottom = top + float(region["height"])
            except (KeyError, TypeError, ValueError):
                continue
            if left <= center_x <= right and top <= center_y <= bottom:
                matches.append(detection)

        if matches:
            best = max(matches, key=lambda detection: float(detection.get("score", 0)))
            score = float(best.get("score", 0))
            current_confidence = float(item.get("role_confidence") or 0)
            if score > current_confidence:
                role = best.get("class_name")
                if role in {
                    "post_caption", "hashtag", "comment", "reply",
                    "like_count", "reply_count", "other",
                }:
                    item["suggested_role"] = role
                    item["role_confidence"] = round(score, 4)
                    item["classification_reason"] = (
                        f"Visual detector suggested {role} with score {score:.2f}; review before confirming."
                    )
        results.append(item)

    return results
