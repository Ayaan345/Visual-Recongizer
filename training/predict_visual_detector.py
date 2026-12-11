from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection import retinanet_resnet50_fpn_v2
from torchvision.transforms.functional import to_tensor

from app.visual_dataset import CLASS_NAMES
from training.predictions import format_detections


def load_detector(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Checkpoint class order does not match this project.")

    model = retinanet_resnet50_fpn_v2(
        weights=None,
        weights_backbone=None,
        num_classes=len(CLASS_NAMES) + 1,
        min_size=int(checkpoint.get("image_min_size", 640)),
        max_size=int(checkpoint.get("image_max_size", 1024)),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, checkpoint


def draw_detections(image: Image.Image, detections: list[dict]) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()

    for item in detections:
        box = item["bbox"]
        left = box["x"]
        top = box["y"]
        right = left + box["width"]
        bottom = top + box["height"]
        color = "#36d6a0" if item["class_name"] in {"comment", "post_caption"} else "#f4b95f"
        draw.rectangle((left, top, right, bottom), outline=color, width=3)
        label = f'{item["class_name"]} {item["score"]:.2f}'
        text_box = draw.textbbox((left, max(0, top - 20)), label, font=font)
        draw.rectangle(text_box, fill=color)
        draw.text((left, max(0, top - 20)), label, fill="#101827", font=font)

    return annotated


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a trained Visual Recognizer region detector on one screenshot."
    )
    parser.add_argument("--weights", type=Path, required=True, help="Path to best_model.pth.")
    parser.add_argument("--image", type=Path, required=True, help="Screenshot to analyze.")
    parser.add_argument("--output", type=Path, default=Path("prediction"))
    parser.add_argument("--score-threshold", type=float, default=0.35)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    if not 0 < args.score_threshold <= 1:
        parser.error("score-threshold must be between 0 and 1.")
    if not args.weights.is_file():
        parser.error(f"weights file not found: {args.weights}")
    if not args.image.is_file():
        parser.error(f"image file not found: {args.image}")
    return args


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but no CUDA GPU is available.")

    with Image.open(args.image) as source:
        image = source.convert("RGB")

    model, checkpoint = load_detector(args.weights, device)
    with torch.inference_mode():
        prediction = model([to_tensor(image).to(device)])[0]

    detections = format_detections(
        boxes=prediction["boxes"].detach().cpu().tolist(),
        labels=prediction["labels"].detach().cpu().tolist(),
        scores=prediction["scores"].detach().cpu().tolist(),
        image_width=image.width,
        image_height=image.height,
        class_names=CLASS_NAMES,
        score_threshold=args.score_threshold,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    annotated = draw_detections(image, detections)
    image_output = args.output.with_suffix(".png")
    json_output = args.output.with_suffix(".json")
    annotated.save(image_output, format="PNG")
    json_output.write_text(
        json.dumps({
            "image": str(args.image),
            "checkpoint": str(args.weights),
            "trained_epoch": checkpoint.get("epoch"),
            "score_threshold": args.score_threshold,
            "detections": detections,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Detected {len(detections)} regions.")
    print(f"Annotated image: {image_output}")
    print(f"JSON: {json_output}")


if __name__ == "__main__":
    main()
