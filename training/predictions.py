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
) -> list[dict[str, Any]]:
    """Normalize detector output to stable JSON-friendly boxes and class names."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    if not 0 < score_threshold <= 1:
        raise ValueError("score_threshold must be between 0 and 1.")
    if not (len(boxes) == len(labels) == len(scores)):
        raise ValueError("boxes, labels and scores must have the same length.")

    detections = []
    for box, label, score in zip(boxes, labels, scores):
        if len(box) != 4:
            continue
        values = [float(value) for value in box]
        score = float(score)
        if not all(math.isfinite(value) for value in values) or not math.isfinite(score):
            continue
        if score < score_threshold or not 1 <= int(label) <= len(class_names):
            continue

        left = max(0.0, min(values[0], float(image_width)))
        top = max(0.0, min(values[1], float(image_height)))
        right = max(0.0, min(values[2], float(image_width)))
        bottom = max(0.0, min(values[3], float(image_height)))
        if right <= left or bottom <= top:
            continue

        detections.append({
            "class_id": int(label) - 1,
            "class_name": class_names[int(label) - 1],
            "score": round(score, 6),
            "bbox": {
                "x": round(left, 2),
                "y": round(top, 2),
                "width": round(right - left, 2),
                "height": round(bottom - top, 2),
            },
        })

    return sorted(detections, key=lambda item: item["score"], reverse=True)
