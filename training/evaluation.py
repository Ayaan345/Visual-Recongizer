from __future__ import annotations

import math
from collections import Counter
from typing import Any


def _gold_labels(example: dict[str, Any], model: str) -> dict[str, str]:
    if model == "laya":
        labels = example.get("expected")
    elif model == "kev":
        labels = {
            question_id: question.get("label")
            for question_id, question in (example.get("questions") or {}).items()
        }
    else:
        raise ValueError("model must be 'laya' or 'kev'")
    if not isinstance(labels, dict):
        raise ValueError("Example has no readable gold labels.")
    return labels


def _safe_probabilities(
    raw: Any,
    classes: list[str],
) -> dict[str, float] | None:
    if not isinstance(raw, dict):
        return None
    values = {}
    for label in classes:
        value = raw.get(label)
        if value is None:
            return None
        try:
            probability = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(probability) or probability < 0 or probability > 1:
            return None
        values[label] = probability
    total = sum(values.values())
    if not 0.95 <= total <= 1.05:
        return None
    return {label: value / total for label, value in values.items()}


def _classification_metrics(
    gold: list[str],
    predicted: list[str],
    classes: list[str],
) -> dict[str, Any]:
    confusion = {actual: {pred: 0 for pred in classes} for actual in classes}
    per_class = {}
    total = len(gold)
    correct = 0
    weighted_f1 = 0.0
    supported_f1 = []

    for actual, pred in zip(gold, predicted):
        if actual not in classes:
            raise ValueError(f"Unknown gold label: {actual!r}")
        if pred not in classes:
            raise ValueError(f"Unknown predicted label: {pred!r}")
        confusion[actual][pred] += 1
        correct += actual == pred

    for label in classes:
        tp = confusion[label][label]
        fp = sum(confusion[actual][label] for actual in classes if actual != label)
        fn = sum(confusion[label][pred] for pred in classes if pred != label)
        support = sum(confusion[label].values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support:
            supported_f1.append(f1)
        weighted_f1 += f1 * support

    return {
        "examples": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(supported_f1) / len(supported_f1), 4) if supported_f1 else 0.0,
        "weighted_f1": round(weighted_f1 / total, 4) if total else 0.0,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def _calibration_metrics(
    gold: list[str],
    probability_rows: list[dict[str, float] | None],
    classes: list[str],
    bins: int = 10,
) -> dict[str, Any] | None:
    valid = [
        (actual, probabilities)
        for actual, probabilities in zip(gold, probability_rows)
        if probabilities is not None
    ]
    if not valid:
        return None

    brier = 0.0
    confidence_buckets = [
        {"count": 0, "confidence": 0.0, "accuracy": 0.0}
        for _ in range(bins)
    ]
    for actual, probabilities in valid:
        brier += sum(
            (probabilities[label] - (1.0 if label == actual else 0.0)) ** 2
            for label in classes
        ) / len(classes)
        predicted = max(classes, key=lambda label: probabilities[label])
        confidence = probabilities[predicted]
        bucket_index = min(bins - 1, int(confidence * bins))
        bucket = confidence_buckets[bucket_index]
        bucket["count"] += 1
        bucket["confidence"] += confidence
        bucket["accuracy"] += float(predicted == actual)

    ece = 0.0
    for bucket in confidence_buckets:
        if bucket["count"]:
            average_confidence = bucket["confidence"] / bucket["count"]
            average_accuracy = bucket["accuracy"] / bucket["count"]
            ece += (bucket["count"] / len(valid)) * abs(average_confidence - average_accuracy)
            bucket["confidence"] = round(average_confidence, 4)
            bucket["accuracy"] = round(average_accuracy, 4)

    return {
        "examples_with_probabilities": len(valid),
        "multiclass_brier": round(brier / len(valid), 4),
        "expected_calibration_error": round(ece, 4),
        "bins": confidence_buckets,
    }


def evaluate_predictions(
    examples: list[dict[str, Any]],
    predictions_by_id: dict[str, dict[str, Any]],
    model: str,
) -> dict[str, Any]:
    """Evaluate sentiment, intent and sarcasm predictions against a held-out partition."""
    if model not in {"laya", "kev"}:
        raise ValueError("model must be 'laya' or 'kev'")

    expected_questions = {"sentiment", "intent", "sarcasm"}
    gold_by_task = {task: [] for task in expected_questions}
    predicted_by_task = {task: [] for task in expected_questions}
    probabilities_by_task = {task: [] for task in expected_questions}
    missing = []
    seen_ids = set()

    for example in examples:
        example_id = str(example.get("example_id") or "")
        if not example_id:
            raise ValueError("Evaluation example is missing example_id from its index file.")
        if example_id in seen_ids:
            raise ValueError(f"Duplicate evaluation example_id: {example_id}")
        seen_ids.add(example_id)

        prediction = predictions_by_id.get(example_id)
        if prediction is None:
            missing.append(example_id)
            continue

        gold = _gold_labels(example, model)
        predicted_tasks = prediction.get("predictions") or {}
        for task in expected_questions:
            if task not in gold:
                raise ValueError(f"Gold example {example_id} is missing {task}.")
            raw_task = predicted_tasks.get(task) or {}
            predicted_label = raw_task.get("label")
            if predicted_label is None:
                missing.append(example_id)
                break
            predicted_by_task[task].append(str(predicted_label))
            gold_by_task[task].append(str(gold[task]))

            criteria = list((example.get("questions") or {}).get(task, {}).get("criteria", {}))
            probabilities_by_task[task].append(
                _safe_probabilities(raw_task.get("probabilities"), criteria)
            )

    task_metrics = {}
    for task in expected_questions:
        classes = list((examples[0].get("questions") or {}).get(task, {}).get("criteria", {})) if examples else []
        metrics = _classification_metrics(gold_by_task[task], predicted_by_task[task], classes)
        metrics["calibration"] = _calibration_metrics(
            gold_by_task[task], probabilities_by_task[task], classes
        )
        task_metrics[task] = metrics

    total = len(examples)
    return {
        "schema": "visual-recognizer.evaluation.v1",
        "model": model,
        "held_out_examples": total,
        "evaluated_examples": {
            task: len(gold_by_task[task]) for task in expected_questions
        },
        "missing_or_incomplete_predictions": len(set(missing)),
        "prediction_coverage": round(
            (total - len(set(missing))) / total, 4
        ) if total else 0.0,
        "tasks": task_metrics,
    }
