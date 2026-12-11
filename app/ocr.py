from __future__ import annotations

from collections import defaultdict
from typing import Any


class OCRUnavailableError(RuntimeError):
    """Raised when the Python wrapper or Tesseract executable is unavailable."""


def group_ocr_tokens(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Group Tesseract word boxes into readable lines with normalized confidence."""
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
                "left": left,
                "top": top,
                "right": left + width,
                "bottom": top + height,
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


def extract_text_blocks(image: Any) -> list[dict[str, Any]]:
    """Run local Tesseract OCR on a Pillow image."""
    try:
        import pytesseract
    except ImportError as exc:
        raise OCRUnavailableError(
            "The pytesseract package is missing. Install requirements.txt."
        ) from exc

    try:
        data = pytesseract.image_to_data(
            image,
            output_type=pytesseract.Output.DICT,
            config="--psm 11",
        )
    except pytesseract.pytesseract.TesseractNotFoundError as exc:
        raise OCRUnavailableError(
            "Tesseract OCR was not found. Install Tesseract and add it to PATH."
        ) from exc

    return group_ocr_tokens(data)
