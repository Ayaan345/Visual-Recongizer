from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Any


class OCRUnavailableError(RuntimeError):
    """Raised when the Python wrapper or Tesseract executable is unavailable."""


def group_ocr_tokens(data: dict[str, Any], coordinate_scale: float = 1.0) -> list[dict[str, Any]]:
    """Group Tesseract word boxes and map coordinates back to the source image."""
    if not isfinite(coordinate_scale) or coordinate_scale <= 0:
        raise ValueError("coordinate_scale must be a positive finite number")
    groups: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    count = len(data.get("text", []))

    for index in range(count):
        text = str(data["text"][index]).strip()
        if not text:
            continue

        try:
            confidence = float(data["conf"][index])
            left = int(data["left"][index])
            top = int(data["top"][index])
            width = int(data["width"][index])
            height = int(data["height"][index])
            key = (
                int(data["block_num"][index]),
                int(data["par_num"][index]),
                int(data["line_num"][index]),
            )
        except (KeyError, IndexError, TypeError, ValueError):
            continue

        if width <= 0 or height <= 0:
            continue

        groups[key].append(
            {
                "text": text,
                "confidence": max(0.0, min(confidence, 100.0)),
                "left": round(left / coordinate_scale),
                "top": round(top / coordinate_scale),
                "right": round((left + width) / coordinate_scale),
                "bottom": round((top + height) / coordinate_scale),
            }
        )

    lines = []
    for words in groups.values():
        words.sort(key=lambda word: word["left"])
        confidence_values = [word["confidence"] for word in words]
        left = min(word["left"] for word in words)
        top = min(word["top"] for word in words)
        right = max(word["right"] for word in words)
        bottom = max(word["bottom"] for word in words)

        lines.append(
            {
                "text": " ".join(word["text"] for word in words),
                "bbox": {
                    "x": left,
                    "y": top,
                    "width": right - left,
                    "height": bottom - top,
                },
                "confidence": round(sum(confidence_values) / len(confidence_values) / 100, 4),
            }
        )

    lines.sort(key=lambda line: (line["bbox"]["y"], line["bbox"]["x"]))
    for index, line in enumerate(lines, start=1):
        line["id"] = f"b{index}"

    return lines


def prepare_ocr_image(image: Any, max_pixels: int = 12_000_000, max_scale: float = 2.0) -> tuple[Any, float]:
    """Enhance small UI text while bounding memory use; return processed image and scale."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    width, height = image.size
    scale = min(max_scale, (max_pixels / (width * height)) ** 0.5)
    scale = max(0.5, scale)

    processed = ImageOps.grayscale(image)
    processed = ImageOps.autocontrast(processed, cutoff=1)
    processed = ImageEnhance.Contrast(processed).enhance(1.25)
    processed = processed.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3))

    if abs(scale - 1.0) > 0.01:
        target_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        processed = processed.resize(target_size, Image.Resampling.LANCZOS)
        scale = target_size[0] / width

    return processed, scale


def extract_text_blocks(image: Any) -> list[dict[str, Any]]:
    """Run bounded, locally enhanced Tesseract OCR on a Pillow image."""
    try:
        import pytesseract
    except ImportError as exc:
        raise OCRUnavailableError(
            "The pytesseract package is missing. Install requirements.txt."
        ) from exc

    processed, scale = prepare_ocr_image(image)
    try:
        data = pytesseract.image_to_data(
            processed,
            output_type=pytesseract.Output.DICT,
            config="--psm 11",
        )
    except pytesseract.pytesseract.TesseractNotFoundError as exc:
        raise OCRUnavailableError(
            "Tesseract OCR was not found. Install Tesseract and add it to PATH."
        ) from exc

    return group_ocr_tokens(data, coordinate_scale=scale)
