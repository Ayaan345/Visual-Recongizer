from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import retinanet_resnet50_fpn_v2
from torchvision.transforms.functional import to_tensor

from app.visual_dataset import CLASS_NAMES
from training.labels import box_iou, parse_yolo_label_line
from training.visual_metrics import (
    calibrate_class_score_thresholds,
    evaluate_average_precision,
)


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


class VisualRegionDataset(Dataset):
    def __init__(self, root: Path, split: str) -> None:
        self.image_dir = root / "images" / split
        self.label_dir = root / "labels" / split
        self.images = sorted(
            path for path in self.image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ) if self.image_dir.is_dir() else []
        for image_path in self.images:
            if not (self.label_dir / f"{image_path.stem}.txt").is_file():
                raise FileNotFoundError(
                    f"Missing YOLO label file for {image_path.name}: "
                    f"{self.label_dir / (image_path.stem + '.txt')}"
                )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image_path = self.images[index]
        label_path = self.label_dir / f"{image_path.stem}.txt"

        with Image.open(image_path) as source:
            image = source.convert("RGB")
            width, height = image.size
            image_tensor = to_tensor(image)

        boxes: list[list[float]] = []
        labels: list[int] = []
        if label_path.is_file():
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    class_id, box = parse_yolo_label_line(
                        line, width, height, len(CLASS_NAMES)
                    )
                except ValueError as exc:
                    raise ValueError(f"{label_path.name}:{line_number}: {exc}") from exc
                boxes.append(box)
                # Torchvision reserves label 0 for background.
                labels.append(class_id + 1)

        box_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        label_tensor = torch.tensor(labels, dtype=torch.int64)
        area = (
            (box_tensor[:, 2] - box_tensor[:, 0])
            * (box_tensor[:, 3] - box_tensor[:, 1])
            if len(box_tensor)
            else torch.empty((0,), dtype=torch.float32)
        )
        target = {
            "boxes": box_tensor,
            "labels": label_tensor,
            "image_id": torch.tensor(index, dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((len(box_tensor),), dtype=torch.int64),
        }
        return image_tensor, target


def collate_batch(batch):
    return tuple(zip(*batch))


def detection_metrics(
    model,
    loader: DataLoader,
    device: torch.device,
    score_threshold: float,
    iou_threshold: float,
    class_score_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Calculate deterministic greedy precision/recall/F1 at a fixed IoU."""
    counts = {
        class_id: {"tp": 0, "fp": 0, "fn": 0}
        for class_id in range(1, len(CLASS_NAMES) + 1)
    }
    model.eval()
    ground_truth_by_image: dict[str, list[dict[str, Any]]] = {}
    detections_by_image: dict[str, list[dict[str, Any]]] = {}
    image_index = 0

    with torch.inference_mode():
        for images, targets in loader:
            predictions = model([image.to(device) for image in images])
            for prediction, target in zip(predictions, targets):
                image_id = str(image_index)
                image_index += 1
                predicted_boxes = prediction["boxes"].detach().cpu().tolist()
                predicted_labels = prediction["labels"].detach().cpu().tolist()
                predicted_scores = prediction["scores"].detach().cpu().tolist()
                true_boxes = target["boxes"].cpu().tolist()
                true_labels = target["labels"].cpu().tolist()

                # AP uses every detection returned by RetinaNet, independently
                # of the fixed score cutoff used by the legacy F1 calculation.
                ground_truth_by_image[image_id] = [
                    {"class_id": int(label), "box": box}
                    for box, label in zip(true_boxes, true_labels)
                ]
                detections_by_image[image_id] = [
                    {"class_id": int(label), "box": box, "score": float(score)}
                    for box, label, score in zip(
                        predicted_boxes, predicted_labels, predicted_scores
                    )
                ]

                for class_id in counts:
                    class_name = CLASS_NAMES[class_id - 1]
                    effective_score_threshold = max(
                        score_threshold,
                        (class_score_thresholds or {}).get(class_name, score_threshold),
                    )
                    ground_truth = [
                        box for box, label in zip(true_boxes, true_labels)
                        if label == class_id
                    ]
                    candidates = [
                        (box, score)
                        for box, label, score in zip(
                            predicted_boxes, predicted_labels, predicted_scores
                        )
                        if label == class_id and score >= effective_score_threshold
                    ]
                    candidates.sort(key=lambda item: item[1], reverse=True)
                    matched: set[int] = set()

                    for predicted_box, _score in candidates:
                        best_index = -1
                        best_iou = 0.0
                        for index, true_box in enumerate(ground_truth):
                            if index in matched:
                                continue
                            overlap = box_iou(predicted_box, true_box)
                            if overlap > best_iou:
                                best_iou = overlap
                                best_index = index

                        if best_index >= 0 and best_iou >= iou_threshold:
                            counts[class_id]["tp"] += 1
                            matched.add(best_index)
                        else:
                            counts[class_id]["fp"] += 1

                    counts[class_id]["fn"] += len(ground_truth) - len(matched)

    average_precision = evaluate_average_precision(
        ground_truth_by_image,
        detections_by_image,
        CLASS_NAMES,
    )

    total_tp = sum(item["tp"] for item in counts.values())
    total_fp = sum(item["fp"] for item in counts.values())
    total_fn = sum(item["fn"] for item in counts.values())
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    micro_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    per_class = {}
    supported_f1 = []
    for class_id, name in enumerate(CLASS_NAMES, start=1):
        item = counts[class_id]
        class_precision = item["tp"] / (item["tp"] + item["fp"]) if item["tp"] + item["fp"] else 0.0
        class_recall = item["tp"] / (item["tp"] + item["fn"]) if item["tp"] + item["fn"] else 0.0
        class_f1 = (
            2 * class_precision * class_recall / (class_precision + class_recall)
            if class_precision + class_recall else 0.0
        )
        ap_metrics = average_precision["per_class"][name]
        per_class[name] = {
            **item,
            "precision": round(class_precision, 4),
            "recall": round(class_recall, 4),
            "f1": round(class_f1, 4),
            "score_threshold": max(
                score_threshold,
                (class_score_thresholds or {}).get(name, score_threshold),
            ),
            "ground_truth_count": ap_metrics["ground_truth_count"],
            "prediction_count": ap_metrics["prediction_count"],
            "ap_50": ap_metrics["ap_50"],
            "ap_50_95": ap_metrics["ap_50_95"],
            "ap_by_iou": ap_metrics["ap_by_iou"],
        }
        if item["tp"] + item["fn"] > 0:
            supported_f1.append(class_f1)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(sum(supported_f1) / len(supported_f1), 4) if supported_f1 else 0.0,
        "iou_threshold": iou_threshold,
        "score_threshold": score_threshold,
        "map_50": average_precision["map_50"],
        "map_50_95": average_precision["map_50_95"],
        "average_precision": average_precision,
        "per_class": per_class,
    }


def collect_detection_examples(
    model,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Collect validation ground truth and all scored detections without score filtering."""
    ground_truth_by_image: dict[str, list[dict[str, Any]]] = {}
    detections_by_image: dict[str, list[dict[str, Any]]] = {}
    image_index = 0
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            predictions = model([image.to(device) for image in images])
            for prediction, target in zip(predictions, targets):
                image_id = str(image_index)
                image_index += 1
                boxes = prediction["boxes"].detach().cpu().tolist()
                labels = prediction["labels"].detach().cpu().tolist()
                scores = prediction["scores"].detach().cpu().tolist()
                true_boxes = target["boxes"].cpu().tolist()
                true_labels = target["labels"].cpu().tolist()
                ground_truth_by_image[image_id] = [
                    {"class_id": int(label), "box": box}
                    for box, label in zip(true_boxes, true_labels)
                ]
                detections_by_image[image_id] = [
                    {"class_id": int(label), "box": box, "score": float(score)}
                    for box, label, score in zip(boxes, labels, scores)
                ]
    return ground_truth_by_image, detections_by_image


def save_checkpoint(path: Path, model, epoch: int, metrics: dict[str, Any], args) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": list(CLASS_NAMES),
            "num_classes_including_background": len(CLASS_NAMES) + 1,
            "epoch": epoch,
            "validation_metrics": metrics,
            "image_min_size": args.min_size,
            "image_max_size": args.max_size,
        },
        path,
    )


def train(args) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    root = args.data.expanduser().resolve()
    if not (root / "dataset.yaml").is_file():
        raise SystemExit(f"dataset.yaml not found in {root}. Unzip the Visual Recognizer export first.")
    classes_file = root / "classes.txt"
    if not classes_file.is_file() or classes_file.read_text(encoding="utf-8").splitlines() != list(CLASS_NAMES):
        raise SystemExit("classes.txt is missing or does not match this training script's class order.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but no CUDA GPU is available.")

    train_data = VisualRegionDataset(root, "train")
    validation_data = VisualRegionDataset(root, "validation")
    test_data = VisualRegionDataset(root, "test")
    if not len(train_data):
        raise SystemExit("The train split is empty. Confirm more regions or collect more posts.")
    if not len(validation_data):
        raise SystemExit(
            "The validation split is empty. Collect more distinct posts; do not move screenshots "
            "from the same post across splits just to fill it."
        )

    device = torch.device(
        args.device if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cpu" and args.batch_size > 1:
        print("Note: CPU selected; a batch size of 1 may be faster with limited RAM.")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin_memory,
        collate_fn=collate_batch,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin_memory,
        collate_fn=collate_batch,
    )
    test_loader = (
        DataLoader(
            test_data,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=pin_memory,
            collate_fn=collate_batch,
        )
        if len(test_data) else None
    )

    backbone_weights = None if args.no_pretrained_backbone else ResNet50_Weights.DEFAULT
    model = retinanet_resnet50_fpn_v2(
        weights=None,
        weights_backbone=backbone_weights,
        num_classes=len(CLASS_NAMES) + 1,
        min_size=args.min_size,
        max_size=args.max_size,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    args.output.mkdir(parents=True, exist_ok=True)
    best_macro_f1 = -1.0
    history = []

    print(
        f"Device: {device} · train images: {len(train_data)} · "
        f"validation images: {len(validation_data)} · test images: {len(test_data)}"
    )
    print("Classes:", ", ".join(CLASS_NAMES))

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 0

        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [
                {key: value.to(device) for key, value in target.items()}
                for target in targets
            ]

            optimizer.zero_grad(set_to_none=True)
            loss_components = model(images, targets)
            loss = sum(loss_components.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += float(loss.detach().cpu())
            batches += 1

        average_loss = total_loss / max(1, batches)
        validation_metrics = detection_metrics(
            model,
            validation_loader,
            device,
            args.score_threshold,
            args.iou_threshold,
        )
        scheduler.step(validation_metrics["macro_f1"])
        learning_rate = optimizer.param_groups[0]["lr"]

        epoch_summary = {
            "epoch": epoch,
            "training_loss": round(average_loss, 6),
            "learning_rate": learning_rate,
            "validation": validation_metrics,
        }
        history.append(epoch_summary)
        print(
            f"Epoch {epoch}/{args.epochs} · loss={average_loss:.4f} · "
            f"val F1={validation_metrics['micro_f1']:.3f} · "
            f"val macro-F1={validation_metrics['macro_f1']:.3f}"
        )

        save_checkpoint(args.output / "last_model.pth", model, epoch, validation_metrics, args)
        if validation_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = validation_metrics["macro_f1"]
            save_checkpoint(args.output / "best_model.pth", model, epoch, validation_metrics, args)

        (args.output / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )

    best_checkpoint = torch.load(args.output / "best_model.pth", map_location=device)
    model.load_state_dict(best_checkpoint["state_dict"])
    validation_ground_truth, validation_detections = collect_detection_examples(
        model,
        validation_loader,
        device,
    )
    score_threshold_calibration = calibrate_class_score_thresholds(
        validation_ground_truth,
        validation_detections,
        CLASS_NAMES,
        fallback_score_threshold=args.score_threshold,
        target_precision=0.90,
        minimum_accepted_detections=20,
        minimum_ground_truth=10,
        iou_threshold=args.iou_threshold,
    )
    class_score_thresholds = score_threshold_calibration["thresholds"]
    best_checkpoint["class_score_thresholds"] = class_score_thresholds
    best_checkpoint["class_score_threshold_calibration"] = score_threshold_calibration
    torch.save(best_checkpoint, args.output / "best_model.pth")

    final_metrics = {
        "best_epoch": best_checkpoint["epoch"],
        "class_score_threshold_calibration": score_threshold_calibration,
        "validation": best_checkpoint["validation_metrics"],
        "test": (
            detection_metrics(
                model,
                test_loader,
                device,
                args.score_threshold,
                args.iou_threshold,
                class_score_thresholds=class_score_thresholds,
            )
            if test_loader else None
        ),
        "class_names": list(CLASS_NAMES),
        "best_checkpoint_selection": "validation_macro_f1",
        "evaluation_protocol": (
            "Fixed-threshold precision/recall/F1 plus 101-point interpolated AP at IoU "
            "0.50 and mean AP across IoU 0.50:0.95. AP uses all detections returned by RetinaNet, "
            "independently of the fixed score cutoff. This is not the complete COCO evaluation protocol."
        ),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(final_metrics, indent=2), encoding="utf-8"
    )
    print("Best checkpoint:", args.output / "best_model.pth")
    print(json.dumps(final_metrics, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a six-class screenshot region detector from Visual Recognizer YOLO exports."
    )
    parser.add_argument("--data", type=Path, required=True, help="Unzipped visual_detector_dataset folder.")
    parser.add_argument("--output", type=Path, default=Path("runs/visual-detector"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-size", type=int, default=640)
    parser.add_argument("--max-size", type=int, default=1024)
    parser.add_argument("--score-threshold", type=float, default=0.35)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--no-pretrained-backbone", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch-size must be positive; workers cannot be negative.")
    if args.min_size < 64 or args.max_size < args.min_size:
        parser.error("image sizes must be valid and max-size must be >= min-size.")
    if not 0 < args.score_threshold <= 1 or not 0 < args.iou_threshold <= 1:
        parser.error("score-threshold and iou-threshold must be between 0 and 1.")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning-rate must be positive and weight-decay cannot be negative.")
    return args


if __name__ == "__main__":
    train(parse_args())
