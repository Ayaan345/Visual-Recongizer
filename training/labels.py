from __future__ import annotations

import math


def parse_yolo_label_line(
    line: str,
    image_width: int,
    image_height: int,
    class_count: int,
) -> tuple[int, list[float]]:
    """Convert one YOLO normalized row to (zero-based class id, pixel xyxy box)."""
    if image_width <= 0 or image_height <= 0 or class_count <= 0:
        raise ValueError("Image dimensions and class_count must be positive.")

    parts = line.split()
    if len(parts) != 5:
        raise ValueError("Each YOLO label row must contain class, center_x, center_y, width, height.")

    try:
        class_id = int(parts[0])
        center_x, center_y, width, height = map(float, parts[1:])
    except ValueError as exc:
        raise ValueError("YOLO label row contains a non-numeric value.") from exc

    if not 0 <= class_id < class_count:
        raise ValueError(f"Class ID {class_id} is outside the valid range.")
    if not all(math.isfinite(value) for value in (center_x, center_y, width, height)):
        raise ValueError("YOLO box values must be finite.")
    if not (0 <= center_x <= 1 and 0 <= center_y <= 1 and 0 < width <= 1 and 0 < height <= 1):
        raise ValueError("YOLO normalized coordinates are outside the valid range.")

    left = max(0.0, (center_x - width / 2) * image_width)
    top = max(0.0, (center_y - height / 2) * image_height)
    right = min(float(image_width), (center_x + width / 2) * image_width)
    bottom = min(float(image_height), (center_y + height / 2) * image_height)
    if right <= left or bottom <= top:
        raise ValueError("YOLO box has no visible area inside the image.")

    return class_id, [left, top, right, bottom]


def box_iou(first: list[float], second: list[float]) -> float:
    """Intersection over union for two pixel-space [x1, y1, x2, y2] boxes."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)

    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0
