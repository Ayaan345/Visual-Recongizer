"""OCR-based screen-state and comment-card recognition; no DOM inspection."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from PIL import Image, ImageChops, ImageStat

COMMENTS_HEADER = re.compile(r"^comments(?:\\s*(?:\\(?\\s*[\\d,.kmb]+\\s*\\)?|[·•]\\s*[\\d,.kmb]+))?$", re.I)
HANDLE = re.compile(r"^@?[A-Za-z0-9._]{2,30}$")
AGE_ONLY = re.compile(r"^\\d+\\s*(?:s|m|h|d|w)$", re.I)
AGE_TOKEN = re.compile(r"\\b(\\d+\\s*(?:s|m|h|d|w))\\b", re.I)
EXPAND = re.compile(r"^(?:view|see)\\s+(?:(\\d+)\\s+repl(?:y|ies)|more\\s+repl(?:y|ies))$", re.I)
HIDE = re.compile(r"^hide\\s+repl(?:y|ies)$", re.I)
LIKES = re.compile(r"([\\d,.]+\\s*[KMB]?)\\s*likes?", re.I)
NOISE = re.compile(r"^(?:like|liked|share|send|follow|following|more|see translation|view translation|add a comment.*|post|done|most relevant|for you|top comments|load more comments|view hidden comments|reels|end of comments|no more comments|reply)$", re.I)
LOGIN_MARKERS = ("log in to continue", "phone number, username", "log in with facebook", "sign up to see photos")
BLOCK_MARKERS = ("action blocked", "try again later", "challenge required", "captcha", "unusual activity", "confirm it's you", "we restrict certain activity")
POPUP_MARKERS = ("save your login info", "turn on notifications", "allow all cookies", "add to home screen")
DISMISS_TEXTS = {"not now", "decline optional cookies", "cancel", "close"}
END_MARKERS = ("end of comments", "no more comments", "you are all caught up")
OFF_MARKER = "comments are turned off"


def difference_hash(image: Image.Image) -> str:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return f"{bits:016x}"


def hash_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def frame_difference(left: Image.Image, right: Image.Image, box: dict | None = None) -> float:
    if box:
        crop = (box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"])
        left, right = left.crop(crop), right.crop(crop)
    size = (64, 64)
    a = left.convert("L").resize(size, Image.Resampling.BILINEAR)
    b = right.convert("L").resize(size, Image.Resampling.BILINEAR)
    return ImageStat.Stat(ImageChops.difference(a, b)).mean[0] / 255.0


def fraction_box(fraction: dict, width: int, height: int) -> dict[str, int]:
    return {
        "x": round(fraction["x0"] * width),
        "y": round(fraction["y0"] * height),
        "width": round((fraction["x1"] - fraction["x0"]) * width),
        "height": round((fraction["y1"] - fraction["y0"]) * height),
    }


def default_ocr(image: Image.Image) -> list[dict]:
    from app.ocr import extract_text_blocks
    return extract_text_blocks(image)


class Eyes:
    def __init__(self, config: dict, ocr_fn: Callable | None = None) -> None:
        self.config = config
        self.ocr_fn = ocr_fn or default_ocr

    def look(self, image: Image.Image) -> dict:
        return analyze(image, self.ocr_fn(image), self.config)


def analyze(image: Image.Image, lines: list[dict], config: dict) -> dict:
    width, height = image.size
    layout = config["layout"]
    panel = fraction_box(layout["panel"], width, height)
    video = fraction_box(layout["video"], width, height)
    caption_region = fraction_box(layout["caption"], width, height)
    texts = [(line.get("text") or "").strip() for line in lines]
    lowered = [text.lower() for text in texts]

    def find_text(predicate):
        return next((line for line, value in zip(lines, lowered) if predicate(value)), None)

    header = next((line for line, value in zip(lines, texts) if COMMENTS_HEADER.fullmatch(value)), None)
    header_y = header["bbox"]["y"] if header else None
    count_match = re.search(r"[\\d,.]+", header["text"]) if header else None
    shown_count = int(count_match.group(0).replace(",", "").split(".")[0]) if count_match else None
    inside_panel = lambda line: panel["x"] <= line["bbox"]["x"] <= panel["x"] + panel["width"]

    expand_buttons = []
    for line, value in zip(lines, texts):
        match = EXPAND.fullmatch(value)
        if match and header_y is not None and line["bbox"]["y"] > header_y and inside_panel(line):
            expand_buttons.append({"bbox": line["bbox"], "text": value, "expected": int(match.group(1)) if match.group(1) else None})

    dismiss = find_text(lambda value: value in DISMISS_TEXTS)
    popup = find_text(lambda value: any(marker in value for marker in POPUP_MARKERS))
    login = find_text(lambda value: any(marker in value for marker in LOGIN_MARKERS))
    blocked = find_text(lambda value: any(marker in value for marker in BLOCK_MARKERS))
    ad = find_text(lambda value: "sponsored" in value)
    comments_off = find_text(lambda value: OFF_MARKER in value)
    end = find_text(lambda value: any(marker in value for marker in END_MARKERS))

    caption = " ".join(
        text for line, text in zip(lines, texts)
        if caption_region["x"] <= line["bbox"]["x"] <= caption_region["x"] + caption_region["width"]
        and caption_region["y"] <= line["bbox"]["y"] <= caption_region["y"] + caption_region["height"]
    )

    if login:
        label, confidence = "login_wall", 0.98
    elif blocked:
        label, confidence = "action_blocked", 0.98
    elif popup or (dismiss and header is None):
        label, confidence = "popup", 0.86
    elif header is not None:
        label, confidence = "comments_open", 0.96
    elif ad:
        label, confidence = "ad", 0.90
    elif any(word in lowered for word in ("reels", "for you")):
        label, confidence = "reels_feed", 0.70
    else:
        label, confidence = "unknown", 0.0

    return {
        "label": label,
        "confidence": confidence,
        "lines": lines,
        "size": (width, height),
        "panel_box": panel,
        "video_box": video,
        "header_y": header_y,
        "shown_count": shown_count,
        "expand_buttons": expand_buttons,
        "dismiss_box": dismiss["bbox"] if dismiss else None,
        "comments_off": bool(comments_off),
        "end_marker": bool(end),
        "is_ad": bool(ad),
        "caption_text": caption,
    }


def _is_handle(text: str) -> bool:
    value = text.strip()
    if not HANDLE.fullmatch(value) or AGE_ONLY.fullmatch(value) or value.isdigit():
        return False
    # A leading @ or username-like punctuation/digits is more reliable than treating
    # every single-word comment as a username.
    return value.startswith("@") or any(char in value for char in "._") or any(char.isdigit() for char in value)


def read_cards(lines: list[dict], panel: dict, header_y: int | None, config: dict) -> list[dict]:
    """Group OCR lines into visible comment cards; never infer an unseen reply."""
    top = (header_y if header_y is not None else panel["y"]) + 24 + config["layout"].get("header_gap", 8)
    bottom = panel["y"] + panel["height"] - config["layout"].get("panel_input_bar", 52)
    candidates = [
        line for line in lines
        if panel["x"] <= line["bbox"]["x"] <= panel["x"] + panel["width"]
        and top - 8 <= line["bbox"]["y"] <= bottom + 8
        and (line.get("text") or "").strip()
    ]
    candidates.sort(key=lambda item: (item["bbox"]["y"], item["bbox"]["x"]))
    cards: list[dict] = []
    current: dict | None = None

    def finish() -> None:
        nonlocal current
        if current is None or not current["lines"]:
            current = None
            return
        boxes = [item["bbox"] for item in current["lines"]]
        x0 = min(box["x"] for box in boxes)
        y0 = min(box["y"] for box in boxes)
        x1 = max(box["x"] + box["width"] for box in boxes)
        y1 = max(box["y"] + box["height"] for box in boxes)
        confidences = [float(item.get("confidence", 0.0)) for item in current["lines"]]
        current["bbox"] = {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}
        current["text"] = " ".join(current.pop("text_parts")).strip()
        current["confidence"] = round(sum(confidences) / max(1, len(confidences)), 4)
        current["clipped"] = y0 <= top + 2 or y1 >= bottom - 2
        current["line_ids"] = [item.get("id") for item in current["lines"]]
        cards.append(current)
        current = None

    for line in candidates:
        text = (line.get("text") or "").strip()
        if not text or NOISE.fullmatch(text) or HIDE.fullmatch(text):
            if text.lower() == "reply":
                finish()
            continue
        expand = EXPAND.fullmatch(text)
        if expand:
            if current is not None:
                current["expansions"].append({"expected": int(expand.group(1)) if expand.group(1) else None, "bbox": line["bbox"]})
            elif cards:
                cards[-1]["expansions"].append({"expected": int(expand.group(1)) if expand.group(1) else None, "bbox": line["bbox"]})
            continue
        if _is_handle(text):
            finish()
            current = {"handle": text.lstrip("@"), "left": line["bbox"]["x"], "lines": [line], "text_parts": [], "age": None, "likes_text": None, "expansions": []}
            continue
        if current is None:
            current = {"handle": None, "left": line["bbox"]["x"], "lines": [], "text_parts": [], "age": None, "likes_text": None, "expansions": []}
        age = AGE_TOKEN.search(text)
        like = LIKES.search(text)
        if age and ("reply" in text.lower() or "like" in text.lower()):
            current["age"] = age.group(1).replace(" ", "")
            if like:
                current["likes_text"] = like.group(1).replace(" ", "")
            current["lines"].append(line)
            finish()
            continue
        if AGE_ONLY.fullmatch(text):
            current["age"] = text.replace(" ", "")
            current["lines"].append(line)
            continue
        if like and len(text) < 30:
            current["likes_text"] = like.group(1).replace(" ", "")
            current["lines"].append(line)
            continue
        current["text_parts"].append(text)
        current["lines"].append(line)
    finish()
    return cards
