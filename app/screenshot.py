from __future__ import annotations

import io
import uuid

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

from app.classify import suggest_roles
from app.ocr import OCRUnavailableError, extract_text_blocks


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}


def process_screenshot(contents: bytes, screenshot_dir) -> dict:
    """Validate, OCR, classify and persist one uploaded screenshot."""
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB upload limit.")

    try:
        with Image.open(io.BytesIO(contents)) as uploaded:
            if uploaded.format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=415, detail="Use a PNG, JPEG, or WebP image.")
            if uploaded.width * uploaded.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions are too large.")
            uploaded.load()
            image = uploaded.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid supported image.",
        ) from exc

    try:
        blocks = extract_text_blocks(image)
    except OCRUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    screenshot_id = str(uuid.uuid4())
    image.save(screenshot_dir / f"{screenshot_id}.png", format="PNG", optimize=True)

    return {
        "screenshot_id": screenshot_id,
        "width": image.width,
        "height": image.height,
        "blocks": suggest_roles(blocks, image.width),
    }
