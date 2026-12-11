from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any


class DetectorUnavailableError(RuntimeError):
    """Raised when optional PyTorch detection dependencies are missing."""


@lru_cache(maxsize=1)
def _load_model(checkpoint_path: str, modified_ns: int, device_name: str):
    try:
        import torch
        from torchvision.models.detection import retinanet_resnet50_fpn_v2
    except ImportError as exc:
        raise DetectorUnavailableError(
            "Visual detector inference requires compatible torch and torchvision packages."
        ) from exc

    from app.visual_dataset import CLASS_NAMES

    device = torch.device(device_name)
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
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
    raw_thresholds = checkpoint.get("class_score_thresholds", {})
    if not isinstance(raw_thresholds, dict) or set(raw_thresholds) - set(CLASS_NAMES):
        raise ValueError("Checkpoint contains invalid per-class score thresholds.")
    class_score_thresholds = {}
    for name, value in raw_thresholds.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 < float(value) <= 1
        ):
            raise ValueError(f"Checkpoint contains an invalid score threshold for {name}.")
        class_score_thresholds[name] = float(value)

    model.eval()
    return model, device, class_score_thresholds


def predict_screenshot(
    image_path: Path,
    checkpoint_path: Path,
    score_threshold: float = 0.35,
    device: str = "auto",
) -> list[dict[str, Any]]:
    """Run an optional local detector checkpoint on one saved screenshot."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Screenshot not found: {image_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Detector checkpoint not found: {checkpoint_path}")
    if not 0 < score_threshold <= 1:
        raise ValueError("score_threshold must be between 0 and 1.")

    try:
        import torch
        from PIL import Image
        from torchvision.transforms.functional import to_tensor
    except ImportError as exc:
        raise DetectorUnavailableError(
            "Visual detector inference requires compatible torch, torchvision and Pillow packages."
        ) from exc

    from app.visual_dataset import CLASS_NAMES
    from training.predictions import format_detections

    actual_device = (
        "cuda" if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto"
        else device
    )
    if actual_device == "cuda" and not torch.cuda.is_available():
        raise DetectorUnavailableError("CUDA was requested but no CUDA GPU is available.")

    checkpoint_path = checkpoint_path.resolve()
    modified_ns = checkpoint_path.stat().st_mtime_ns
    model, torch_device, class_score_thresholds = _load_model(
        str(checkpoint_path),
        modified_ns,
        actual_device,
    )

    with Image.open(image_path) as source:
        image = source.convert("RGB")
        width, height = image.size
        tensor = to_tensor(image)

    with torch.inference_mode():
        result = model([tensor.to(torch_device)])[0]

    return format_detections(
        boxes=result["boxes"].detach().cpu().tolist(),
        labels=result["labels"].detach().cpu().tolist(),
        scores=result["scores"].detach().cpu().tolist(),
        image_width=width,
        image_height=height,
        class_names=CLASS_NAMES,
        score_threshold=score_threshold,
        class_score_thresholds=class_score_thresholds,
    )
