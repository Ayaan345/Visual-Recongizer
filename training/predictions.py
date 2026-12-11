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
    minimum_text_coverage: float = 0.50,
) -> list[dict[str, Any]]:
    """Suggest roles only when a detection covers enough of the OCR text box.

    Coverage is intersection area divided by OCR-box area. When regions overlap,
    prefer the one covering most of the OCR text, then use detector confidence.
    Human-confirmed roles are never changed.
    """
    if (
        isinstance(minimum_text_coverage, bool)
        or not isinstance(minimum_text_coverage, (int, float))
        or not math.isfinite(float(minimum_text_coverage))
        or not 0 < float(minimum_text_coverage) <= 1
    ):
        raise ValueError("minimum_text_coverage must be between 0 and 1.")

    results = []
    for block in blocks:
        item = dict(block)
        if item.get("role_confirmed"):
            results.append(item)
            continue

        bbox = item.get("bbox") or {}
        try:
            text_left = float(bbox["x"])
            text_top = float(bbox["y"])
            text_width = float(bbox["width"])
            text_height = float(bbox["height"])
        except (KeyError, TypeError, ValueError):
            results.append(item)
            continue
        if (
            not all(math.isfinite(value) for value in (
                text_left, text_top, text_width, text_height
            ))
            or text_width <= 0
            or text_height <= 0
        ):
            results.append(item)
            continue

        text_right = text_left + text_width
        text_bottom = text_top + text_height
        text_area = text_width * text_height
        matches = []
        for detection in detections:
            region = detection.get("bbox") or {}
            try:
                left = float(region["x"])
                top = float(region["y"])
                width = float(region["width"])
                height = float(region["height"])
                score = float(detection.get("score", 0))
            except (KeyError, TypeError, ValueError):
                continue
            if (
                not all(math.isfinite(value) for value in (left, top, width, height, score))
                or width <= 0
                or height <= 0
                or not 0 <= score <= 1
            ):
                continue
            right = left + width
            bottom = top + height
            intersection_width = max(0.0, min(text_right, right) - max(text_left, left))
            intersection_height = max(0.0, min(text_bottom, bottom) - max(text_top, top))
            coverage = (intersection_width * intersection_height) / text_area
            if coverage >= minimum_text_coverage:
                matches.append((coverage, score, detection))

        if matches:
            coverage, score, best = max(matches, key=lambda item: (item[0], item[1]))
            current_confidence = float(item.get("role_confidence") or 0)
            if score > current_confidence:
                role = best.get("class_name")
                if role in {
                    "post_caption", "hashtag", "comment", "reply",
                    "like_count", "reply_count", "other",
                }:
                    item["suggested_role"] = role
                    item["role_confidence"] = round(score, 4)
                    item["role_match_coverage"] = round(coverage, 4)
                    item["classification_reason"] = (
                        f"Visual detector suggested {role} with score {score:.2f} and "
                        f"{coverage:.0%} OCR-box coverage; review before confirming."
                    )
        results.append(item)

    return results
