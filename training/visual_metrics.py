from __future__ import annotations

import math
from typing import Any

from training.labels import box_iou

DEFAULT_IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * index, 2) for index in range(10))
INTERPOLATION_POINTS = 101


def _validate_box(box: Any, context: str) -> list[float]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"{context} must be [x1, y1, x2, y2].")
    values = []
    for value in box:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{context} coordinates must be finite numbers.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{context} coordinates must be finite numbers.")
        values.append(number)
    if values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError(f"{context} must have positive width and height.")
    return values


def _validate_class_id(value: Any, class_count: int, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} class_id must be an integer.")
    if not 1 <= value <= class_count:
        raise ValueError(f"{context} class_id is outside the configured foreground classes.")
    return value


def _validate_thresholds(thresholds: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    if not thresholds:
        raise ValueError("At least one IoU threshold is required.")
    result = []
    for threshold in thresholds:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or not 0 < float(threshold) <= 1
        ):
            raise ValueError("IoU thresholds must be finite numbers in (0, 1].")
        result.append(round(float(threshold), 4))
    if len(set(result)) != len(result):
        raise ValueError("IoU thresholds must be unique.")
    return tuple(result)


def _ap_101(recall: list[float], precision: list[float]) -> float:
    """101-point interpolated average precision for one ranked class."""
    return sum(
        max(
            (score for found_recall, score in zip(recall, precision) if found_recall >= point / 100),
            default=0.0,
        )
        for point in range(INTERPOLATION_POINTS)
    ) / INTERPOLATION_POINTS


def _class_average_precision(
    class_id: int,
    ground_truth_by_image: dict[str, list[dict[str, Any]]],
    detections_by_image: dict[str, list[dict[str, Any]]],
    iou_threshold: float,
) -> dict[str, Any]:
    ground_truths = {
        image_id: [row["box"] for row in rows if row["class_id"] == class_id]
        for image_id, rows in ground_truth_by_image.items()
    }
    ground_truths = {image_id: boxes for image_id, boxes in ground_truths.items() if boxes}
    ground_truth_count = sum(len(boxes) for boxes in ground_truths.values())
    prediction_rows = [
        (row["score"], image_id, order, row["box"])
        for image_id, rows in detections_by_image.items()
        for order, row in enumerate(rows)
        if row["class_id"] == class_id
    ]
    prediction_count = len(prediction_rows)
    if ground_truth_count == 0:
        return {
            "average_precision": None,
            "ground_truth_count": 0,
            "prediction_count": prediction_count,
        }

    prediction_rows.sort(key=lambda item: (-item[0], item[1], item[2]))
    matched = {image_id: set() for image_id in ground_truths}
    true_positive = []
    false_positive = []
    for _score, image_id, _order, predicted_box in prediction_rows:
        candidates = ground_truths.get(image_id, [])
        used = matched.get(image_id, set())
        best_index = -1
        best_overlap = 0.0
        for index, true_box in enumerate(candidates):
            if index in used:
                continue
            overlap = box_iou(predicted_box, true_box)
            if overlap > best_overlap:
                best_overlap = overlap
                best_index = index
        if best_index >= 0 and best_overlap >= iou_threshold:
            matched[image_id].add(best_index)
            true_positive.append(1)
            false_positive.append(0)
        else:
            true_positive.append(0)
            false_positive.append(1)

    cumulative_tp = 0
    cumulative_fp = 0
    recall = []
    precision = []
    for tp, fp in zip(true_positive, false_positive):
        cumulative_tp += tp
        cumulative_fp += fp
        recall.append(cumulative_tp / ground_truth_count)
        precision.append(cumulative_tp / (cumulative_tp + cumulative_fp))

    return {
        "average_precision": round(_ap_101(recall, precision), 4),
        "ground_truth_count": ground_truth_count,
        "prediction_count": prediction_count,
    }


def evaluate_average_precision(
    ground_truth_by_image: dict[str, list[dict[str, Any]]],
    detections_by_image: dict[str, list[dict[str, Any]]],
    class_names: list[str] | tuple[str, ...],
    iou_thresholds: tuple[float, ...] | list[float] = DEFAULT_IOU_THRESHOLDS,
) -> dict[str, Any]:
    """Calculate per-class 101-point AP at IoU thresholds, plus mAP50 and mAP50:95.

    Foreground class IDs start at one, matching this repository's RetinaNet targets.
    Ground-truth matching is one-to-one and always restricted to the same image.
    """
    if not isinstance(class_names, (list, tuple)) or not class_names:
        raise ValueError("class_names must contain at least one foreground class name.")
    names = list(class_names)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("class_names must contain non-empty strings.")
    if len(set(names)) != len(names):
        raise ValueError("class_names must be unique.")
    if not isinstance(ground_truth_by_image, dict) or not isinstance(detections_by_image, dict):
        raise ValueError("Ground-truth and detection inputs must be image-ID mappings.")
    thresholds = _validate_thresholds(iou_thresholds)

    gt = {}
    predictions = {}
    all_image_ids = set(ground_truth_by_image) | set(detections_by_image)
    for image_id in all_image_ids:
        if not isinstance(image_id, str) or not image_id:
            raise ValueError("Image IDs must be non-empty strings.")
        gt_rows = ground_truth_by_image.get(image_id, [])
        prediction_rows = detections_by_image.get(image_id, [])
        if not isinstance(gt_rows, list) or not isinstance(prediction_rows, list):
            raise ValueError(f"Image {image_id} rows must be lists.")
        gt[image_id] = []
        predictions[image_id] = []
        for row in gt_rows:
            if not isinstance(row, dict):
                raise ValueError(f"Image {image_id} ground-truth row must be an object.")
            gt[image_id].append({
                "class_id": _validate_class_id(row.get("class_id"), len(names), "Ground truth"),
                "box": _validate_box(row.get("box"), "Ground-truth box"),
            })
        for row in prediction_rows:
            if not isinstance(row, dict):
                raise ValueError(f"Image {image_id} detection row must be an object.")
            score = row.get("score")
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or not 0 <= float(score) <= 1
            ):
                raise ValueError("Detection score must be finite and in [0, 1].")
            predictions[image_id].append({
                "class_id": _validate_class_id(row.get("class_id"), len(names), "Detection"),
                "box": _validate_box(row.get("box"), "Detection box"),
                "score": float(score),
            })

    per_class = {}
    for class_id, name in enumerate(names, start=1):
        per_iou = {
            f"{threshold:.2f}": _class_average_precision(
                class_id, gt, predictions, threshold
            )
            for threshold in thresholds
        }
        supported = [
            item["average_precision"]
            for item in per_iou.values()
            if item["average_precision"] is not None
        ]
        first = next(iter(per_iou.values()))
        ap_50 = per_iou.get("0.50", {}).get("average_precision")
        ap_mean = sum(supported) / len(supported) if supported else None
        per_class[name] = {
            "ground_truth_count": first["ground_truth_count"],
            "prediction_count": max(item["prediction_count"] for item in per_iou.values()),
            "ap_50": ap_50,
            "ap_50_95": round(ap_mean, 4) if ap_mean is not None else None,
            "ap_by_iou": {
                key: item["average_precision"]
                for key, item in per_iou.items()
            },
        }

    supported_classes = [
        item for item in per_class.values()
        if item["ground_truth_count"] > 0
    ]
    ap_50_values = [
        item["ap_50"] for item in supported_classes
        if item["ap_50"] is not None
    ]
    ap_mean_values = [
        item["ap_50_95"] for item in supported_classes
        if item["ap_50_95"] is not None
    ]
    return {
        "map_50": round(sum(ap_50_values) / len(ap_50_values), 4) if ap_50_values else None,
        "map_50_95": round(sum(ap_mean_values) / len(ap_mean_values), 4) if ap_mean_values else None,
        "classes_in_mean": len(supported_classes),
        "class_count": len(names),
        "iou_thresholds": list(thresholds),
        "interpolation_points": INTERPOLATION_POINTS,
        "per_class": per_class,
        "protocol": (
            "101-point interpolated AP; predictions ranked by confidence per class; "
            "one-to-one greedy matching independently within each image. mAP50:95 is "
            "the arithmetic mean over IoU 0.50 through 0.95 in 0.05 increments. "
            "This is not the complete COCO evaluation protocol."
        ),
    }



def _wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    rate = successes / total
    z_squared = z * z
    denominator = 1.0 + z_squared / total
    center = rate + z_squared / (2.0 * total)
    margin = z * math.sqrt(
        rate * (1.0 - rate) / total + z_squared / (4.0 * total * total)
    )
    return max(0.0, (center - margin) / denominator)


def _threshold_candidates(
    class_id: int,
    ground_truth_by_image: dict[str, list[dict[str, Any]]],
    detections_by_image: dict[str, list[dict[str, Any]]],
    iou_threshold: float,
    wilson_z: float,
    minimum_accepted_detections: int,
) -> list[dict[str, Any]]:
    """Evaluate all distinct score cutoffs in one confidence-ordered pass."""
    truths = {
        image_id: [row["box"] for row in rows if row["class_id"] == class_id]
        for image_id, rows in ground_truth_by_image.items()
    }
    matched = {image_id: set() for image_id in truths}
    ranked = [
        (float(row["score"]), image_id, order, row["box"])
        for image_id, rows in detections_by_image.items()
        for order, row in enumerate(rows)
        if row["class_id"] == class_id
    ]
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))

    candidates = []
    true_positive = 0
    false_positive = 0
    cursor = 0
    while cursor < len(ranked):
        threshold = ranked[cursor][0]
        end = cursor
        while end < len(ranked) and ranked[end][0] == threshold:
            _score, image_id, _order, predicted_box = ranked[end]
            image_truths = truths.get(image_id, [])
            image_matched = matched.get(image_id, set())
            best_index = -1
            best_overlap = 0.0
            for index, truth in enumerate(image_truths):
                if index in image_matched:
                    continue
                overlap = box_iou(predicted_box, truth)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_index = index
            if best_index >= 0 and best_overlap >= iou_threshold:
                image_matched.add(best_index)
                true_positive += 1
            else:
                false_positive += 1
            end += 1

        accepted = true_positive + false_positive
        if accepted >= minimum_accepted_detections:
            candidates.append({
                "threshold": threshold,
                "accepted": accepted,
                "true_positive": true_positive,
                "false_positive": false_positive,
                "wilson_lower": _wilson_lower_bound(
                    true_positive,
                    accepted,
                    wilson_z,
                ),
            })
        cursor = end
    return candidates



def calibrate_class_score_thresholds(
    ground_truth_by_image: dict[str, list[dict[str, Any]]],
    detections_by_image: dict[str, list[dict[str, Any]]],
    class_names: list[str] | tuple[str, ...],
    fallback_score_threshold: float = 0.35,
    target_precision: float = 0.90,
    minimum_accepted_detections: int = 20,
    minimum_ground_truth: int = 10,
    iou_threshold: float = 0.50,
    wilson_z: float = 1.96,
) -> dict[str, Any]:
    """Fit conservative per-class score cutoffs on validation detections only.

    The highest-coverage threshold is selected subject to a Wilson lower bound on
    precision. Insufficiently supported classes retain the global fallback.
    """
    if (
        isinstance(fallback_score_threshold, bool)
        or not isinstance(fallback_score_threshold, (int, float))
        or not math.isfinite(float(fallback_score_threshold))
        or not 0 < float(fallback_score_threshold) <= 1
    ):
        raise ValueError("fallback_score_threshold must be finite and in (0, 1].")
    if not 0.5 < target_precision < 1.0:
        raise ValueError("target_precision must be greater than 0.5 and less than 1.")
    if (
        isinstance(minimum_accepted_detections, bool)
        or not isinstance(minimum_accepted_detections, int)
        or minimum_accepted_detections < 1
    ):
        raise ValueError("minimum_accepted_detections must be a positive integer.")
    if (
        isinstance(minimum_ground_truth, bool)
        or not isinstance(minimum_ground_truth, int)
        or minimum_ground_truth < 1
    ):
        raise ValueError("minimum_ground_truth must be a positive integer.")
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1].")
    if not math.isfinite(float(wilson_z)) or wilson_z <= 0:
        raise ValueError("wilson_z must be finite and positive.")

    names = list(class_names)
    thresholds = {}
    per_class = {}
    for class_id, name in enumerate(names, start=1):
        ground_truth_count = sum(
            row["class_id"] == class_id
            for rows in ground_truth_by_image.values()
            for row in rows
        )
        confidence_values = sorted({
            float(row["score"])
            for rows in detections_by_image.values()
            for row in rows
            if row["class_id"] == class_id
        }, reverse=True)
        selected = None
        best_lower = None

        if ground_truth_count >= minimum_ground_truth:
            candidates = _threshold_candidates(
                class_id,
                ground_truth_by_image,
                detections_by_image,
                iou_threshold,
                float(wilson_z),
                minimum_accepted_detections,
            )
            for item in candidates:
                lower = item["wilson_lower"]
                if best_lower is None or lower > best_lower:
                    best_lower = lower
                if lower < target_precision:
                    continue
                candidate = {
                    "enabled": True,
                    "score_threshold": round(item["threshold"], 6),
                    "accepted_validation_detections": item["accepted"],
                    "validation_true_positives": item["true_positive"],
                    "validation_false_positives": item["false_positive"],
                    "validation_precision": round(
                        item["true_positive"] / item["accepted"], 4
                    ),
                    "wilson_lower_95": round(lower, 4),
                    "validation_recall": round(
                        item["true_positive"] / ground_truth_count, 4
                    ) if ground_truth_count else 0.0,
                    "reason": None,
                }
                if (
                    selected is None
                    or item["accepted"] > selected["accepted_validation_detections"]
                    or (
                        item["accepted"] == selected["accepted_validation_detections"]
                        and item["threshold"] < selected["score_threshold"]
                    )
                ):
                    selected = candidate

        if selected is None:
            if ground_truth_count < minimum_ground_truth:
                reason = (
                    f"Only {ground_truth_count} validation ground-truth boxes; "
                    f"requires at least {minimum_ground_truth}."
                )
            else:
                reason = (
                    f"No threshold met the {target_precision:.1%} Wilson lower precision "
                    f"bound with at least {minimum_accepted_detections} accepted detections."
                )
            selected = {
                "enabled": False,
                "score_threshold": float(fallback_score_threshold),
                "accepted_validation_detections": 0,
                "validation_true_positives": None,
                "validation_false_positives": None,
                "validation_precision": None,
                "wilson_lower_95": round(best_lower, 4) if best_lower is not None else None,
                "validation_recall": None,
                "reason": reason,
            }
        thresholds[name] = selected["score_threshold"]
        selected["ground_truth_count"] = ground_truth_count
        selected["available_validation_score_count"] = len(confidence_values)
        per_class[name] = selected

    return {
        "schema": "visual-recognizer.visual-score-calibration.v1",
        "calibration_partition": "validation",
        "thresholds_use_validation_only": True,
        "held_out_partition_used": False,
        "fallback_score_threshold": float(fallback_score_threshold),
        "target_precision": target_precision,
        "minimum_accepted_detections": minimum_accepted_detections,
        "minimum_ground_truth": minimum_ground_truth,
        "iou_threshold": iou_threshold,
        "wilson_z": float(wilson_z),
        "thresholds": thresholds,
        "per_class": per_class,
        "note": (
            "Wilson bounds treat matched detections as binomial observations; detections from the "
            "same screenshot may be correlated. Thresholds are conservative validation diagnostics, "
            "not a guarantee of precision under dataset shift."
        ),
    }
