from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit


def normalize_source_url(value: str) -> str:
    """Remove fragments and query tracking while retaining the post path."""
    value = value.strip()
    if not value:
        return ""
    try:
        parsed = urlsplit(value)
    except ValueError:
        return value.rstrip("/").casefold()

    if not parsed.scheme or not parsed.netloc:
        return value.rstrip("/").casefold()

    return urlunsplit((
        parsed.scheme.casefold(),
        parsed.netloc.casefold(),
        parsed.path.rstrip("/"),
        "",
        "",
    ))


def post_group_key(example: dict[str, Any]) -> str:
    """Use the canonical post URL first; fall back to stable local post identity."""
    source = example.get("source", {})
    platform = str(source.get("platform", "unknown")).casefold()
    source_url = normalize_source_url(str(source.get("source_url") or ""))
    if source_url:
        return f"{platform}|url|{source_url}"

    post = example.get("post", {})
    caption = re.sub(r"\s+", " ", str(post.get("caption", "")).casefold()).strip()
    hashtags = sorted(
        str(tag).casefold().strip()
        for tag in post.get("hashtags", [])
        if str(tag).strip()
    )
    if caption or hashtags:
        return f"{platform}|content|{caption}|{' '.join(hashtags)}"

    screenshot_id = source.get("screenshot_id")
    if screenshot_id:
        return f"{platform}|screenshot|{screenshot_id}"
    return f"{platform}|record|{source.get('record_id', 'unknown')}"


def assign_split(example: dict[str, Any]) -> str:
    """Deterministically assign all examples from one post to the same fold."""
    group_key = post_group_key(example)
    bucket = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def add_splits(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for example in examples:
        item = dict(example)
        item["post_group_id"] = hashlib.sha256(
            post_group_key(example).encode("utf-8")
        ).hexdigest()[:16]
        item["split"] = assign_split(example)
        result.append(item)
    return result
