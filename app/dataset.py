from __future__ import annotations

import hashlib
import json
import re
from typing import Any


NUMBER = re.compile(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kmb])?(?!\w)", re.IGNORECASE)
MULTIPLIERS = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}


def parse_count(text: str) -> int | None:
    """Parse a visible numeric engagement count; return None when ambiguous."""
    if text.strip().lower().startswith("liked by"):
        return None
    match = NUMBER.search(text.replace(",", ""))
    if not match:
        return None
    value = float(match.group(1))
    value *= MULTIPLIERS.get((match.group(2) or "").lower(), 1)
    return int(round(value))


def label_context_signature(example: dict[str, Any]) -> str:
    """Stable signature of fields that can change a comment's meaning."""
    context = {
        "platform": example.get("source", {}).get("platform"),
        "post": example.get("post", {}),
        "conversation": example.get("conversation", {}),
        "comment_text": example.get("comment", {}).get("text", ""),
    }
    serialized = json.dumps(context, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def build_training_examples(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert one reviewed screenshot record into comment-level training examples."""
    blocks = record.get("blocks") or []
    block_map = {block.get("id"): block for block in blocks if block.get("id")}
    post_caption = record.get("post_caption") or next(
        (block.get("text", "") for block in blocks if block.get("role") == "post_caption"),
        "",
    )
    hashtags = record.get("hashtags") or [
        block.get("text", "").strip()
        for block in blocks
        if block.get("role") == "hashtag" and block.get("text", "").strip()
    ]
    engagement: dict[str, dict[str, int | None]] = {}

    for block in blocks:
        parent_id = block.get("parent_id")
        role = block.get("role")
        if not parent_id or role not in {"like_count", "reply_count"}:
            continue
        parsed = parse_count(str(block.get("text", "")))
        engagement.setdefault(parent_id, {})[
            "likes" if role == "like_count" else "reply_count"
        ] = parsed

    examples = []
    for block in blocks:
        role = block.get("role")
        if role not in {"comment", "reply"} or not block.get("role_confirmed", False):
            continue

        comment_id = block["id"]
        parent_id = block.get("parent_id")
        parent = block_map.get(parent_id) if parent_id else None
        ancestors = []
        seen = {comment_id}
        cursor = parent

        # A visited set keeps malformed imported parent links from looping forever.
        while cursor and cursor.get("id") not in seen:
            seen.add(cursor.get("id"))
            if cursor.get("role") not in {"comment", "reply"}:
                break
            ancestors.append({"id": cursor["id"], "text": cursor.get("text", "")})
            cursor = block_map.get(cursor.get("parent_id")) if cursor.get("parent_id") else None
        ancestors.reverse()

        example_id = f'{record.get("record_id", "unsaved")}:{comment_id}'
        examples.append(
            {
                "schema_version": "visual-recognizer.comment.v1",
                "example_id": example_id,
                "source": {
                    "platform": record.get("platform", "unknown"),
                    "record_id": record.get("record_id"),
                    "screenshot_id": record.get("screenshot_id"),
                    "source_url": record.get("source_url"),
                    "created_at": record.get("created_at"),
                },
                "post": {
                    "caption": post_caption,
                    "hashtags": hashtags,
                },
                "conversation": {
                    "kind": role,
                    "parent_id": parent_id,
                    "parent_comment": (
                        {"id": parent["id"], "text": parent.get("text", "")}
                        if parent and parent.get("role") in {"comment", "reply"}
                        else None
                    ),
                    "ancestors": ancestors,
                },
                "comment": {
                    "id": comment_id,
                    "text": block.get("text", ""),
                    "likes": engagement.get(comment_id, {}).get("likes"),
                    "reply_count": engagement.get(comment_id, {}).get("reply_count"),
                    "ocr_confidence": block.get("confidence"),
                    "role_confidence": block.get("role_confidence"),
                },
                "labels": {
                    "sentiment": None,
                    "intent": None,
                    "sarcasm": None,
                },
            }
        )

    return examples
