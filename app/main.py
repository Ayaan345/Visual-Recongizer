from __future__ import annotations

import io
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from app.classify import suggest_roles
from app.ocr import OCRUnavailableError, extract_text_blocks


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("VISUAL_RECOGNIZER_DATA_DIR", ROOT_DIR / "data")).expanduser()
SCREENSHOT_DIR = DATA_DIR / "screenshots"
RECORDS_FILE = DATA_DIR / "records.jsonl"
STATIC_DIR = ROOT_DIR / "app" / "static"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
WRITE_LOCK = threading.Lock()

DATA_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Visual Recognizer", version="0.2.0")


class TextBlock(BaseModel):
    id: str = Field(min_length=1, max_length=40)
    role: Literal[
        "post_caption",
        "hashtag",
        "comment",
        "reply",
        "like_count",
        "reply_count",
        "other",
    ] = "other"
    text: str = Field(min_length=1, max_length=5000)
    bbox: dict[str, int] | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    parent_id: str | None = Field(default=None, max_length=40)
    suggested_role: Literal[
        "post_caption", "hashtag", "comment", "reply",
        "like_count", "reply_count", "other",
    ] | None = None
    role_confidence: float | None = Field(default=None, ge=0, le=1)
    classification_reason: str | None = Field(default=None, max_length=300)


class RecordPayload(BaseModel):
    platform: Literal["instagram", "tiktok", "reddit", "x", "other"]
    source_url: str | None = Field(default=None, max_length=2048)
    screenshot_id: str | None = Field(default=None, max_length=36)
    post_caption: str = Field(default="", max_length=10000)
    hashtags: list[str] = Field(default_factory=list, max_length=100)
    blocks: list[TextBlock] = Field(default_factory=list, max_length=300)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "visual-recognizer"}


@app.get("/api/stats")
def stats() -> dict[str, int]:
    record_count = 0
    if RECORDS_FILE.exists():
        with RECORDS_FILE.open("r", encoding="utf-8") as records:
            record_count = sum(1 for line in records if line.strip())
    screenshot_count = sum(1 for path in SCREENSHOT_DIR.glob("*.png") if path.is_file())
    return {"records": record_count, "screenshots": screenshot_count}


@app.post("/api/extract")
async def extract(file: UploadFile = File(...)) -> dict:
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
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
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid supported image.") from exc

    try:
        blocks = extract_text_blocks(image)
    except OCRUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    screenshot_id = str(uuid.uuid4())
    screenshot_path = SCREENSHOT_DIR / f"{screenshot_id}.png"
    image.save(screenshot_path, format="PNG", optimize=True)

    return {
        "screenshot_id": screenshot_id,
        "width": image.width,
        "height": image.height,
        "blocks": suggest_roles(blocks, image.width, image.height),
    }


@app.post("/api/records")
def save_record(payload: RecordPayload) -> dict[str, str | bool]:
    block_map = {block.id: block for block in payload.blocks}
    if len(block_map) != len(payload.blocks):
        raise HTTPException(status_code=422, detail="Text block IDs must be unique.")

    if payload.screenshot_id:
        try:
            screenshot_id = str(uuid.UUID(payload.screenshot_id))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid screenshot ID.") from exc
        if not (SCREENSHOT_DIR / f"{screenshot_id}.png").is_file():
            raise HTTPException(status_code=404, detail="The referenced screenshot was not found.")

    for block in payload.blocks:
        if block.parent_id is None:
            if block.role == "reply":
                raise HTTPException(status_code=422, detail=f"Reply {block.id} needs a parent comment.")
            continue

        parent = block_map.get(block.parent_id)
        if parent is None or parent.id == block.id:
            raise HTTPException(status_code=422, detail=f"Invalid parent for block {block.id}.")
        if block.role == "reply" and parent.role not in {"comment", "reply"}:
            raise HTTPException(status_code=422, detail=f"Reply {block.id} must point to a comment or reply.")

    record = payload.model_dump()
    record["record_id"] = str(uuid.uuid4())
    record["created_at"] = datetime.now(timezone.utc).isoformat()

    with WRITE_LOCK:
        with RECORDS_FILE.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"saved": True, "record_id": record["record_id"]}
