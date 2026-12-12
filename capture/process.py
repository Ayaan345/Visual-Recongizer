"""Offline merge and export of screenshot OCR into Visual Recognizer records."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from PIL import Image

from capture.eyes import read_cards
from capture.memory import hash_handle, normalize_text, parse_count


def _comment_key(card: dict, salt: str) -> str | None:
    author = hash_handle(card.get("handle"), salt)
    if author is None:
        # Do not collapse identical wording from unknown authors: it may be a real repeat.
        return None
    material = author + "|" + normalize_text(card.get("text"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]


def process_session(session_dir: str | Path, eyes, config: dict, salt: str) -> dict:
    directory = Path(session_dir)
    meta = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    manifest_path = directory / "manifest.jsonl"
    manifest = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    frames = [item for item in manifest if item.get("kind") == "comments_step"]
    if not frames:
        return {"reel_id": meta["reel_id"], "session_id": meta["session_id"], "source_url": meta.get("source_url"),
                "caption": meta.get("caption_first") or "", "comments": [], "frames": 0, "duplicates_removed": 0,
                "orphan_replies": 0, "threads": []}

    comments: list[dict] = []
    by_key: dict[str, dict] = {}
    root_comment: dict | None = None
    root_left: int | None = None
    frame_count = 0
    duplicates_removed = 0
    for frame_index, frame in enumerate(frames):
        path = Path(frame["path"])
        if not path.exists():
            continue
        with Image.open(path) as image:
            screen = eyes.look(image.convert("RGB"))
        cards = read_cards(screen["lines"], screen["panel_box"], screen.get("header_y"), config)
        if config["merge"].get("clipped_cards", "skip") == "skip":
            cards = [card for card in cards if not card.get("clipped")]
        frame_count += 1
        for card_index, card in enumerate(cards):
            text = (card.get("text") or "").strip()
            if not text:
                continue
            author_hash = hash_handle(card.get("handle"), salt)
            stable_key = _comment_key(card, salt)
            if stable_key and stable_key in by_key:
                duplicates_removed += 1
                previous = by_key[stable_key]
                if float(card.get("confidence", 0)) > previous["confidence"]:
                    previous["text"] = text
                    previous["confidence"] = float(card.get("confidence", 0))
                    previous["bbox"] = card["bbox"]
                if frame["frame_id"] not in previous["frame_ids"]:
                    previous["frame_ids"].append(frame["frame_id"])
                if card.get("likes_text"):
                    previous["likes_text"] = card["likes_text"]
                continue

            # Unknown-author detections get frame-local IDs to avoid deleting genuine repeats.
            if stable_key is None:
                identity = f"{meta['reel_id']}|{frame['frame_id']}|{card_index}|{normalize_text(text)}"
            else:
                identity = f"{meta['reel_id']}|{stable_key}"
            comment_id = "c_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
            left = int(card.get("left", card["bbox"]["x"]))
            reply_depth = 1 if root_left is not None and left > root_left + config["threads"]["indent_fraction"] * screen["panel_box"]["width"] else 0
            if reply_depth == 0:
                root_comment = {"comment_id": comment_id}
                root_left = left
                parent_id = None
            else:
                parent_id = root_comment["comment_id"] if root_comment else None
            item = {
                "comment_id": comment_id,
                "text": text,
                "handle_hash": author_hash,
                "bbox": card["bbox"],
                "left": left,
                "root_left": root_left if root_left is not None else left,
                "depth": reply_depth,
                "parent_id": parent_id,
                "thread_id": root_comment["comment_id"] if root_comment else comment_id,
                "likes_text": card.get("likes_text"),
                "likes_parsed": parse_count(card.get("likes_text")),
                "age_text": card.get("age"),
                "confidence": float(card.get("confidence", 0)),
                "frame_ids": [frame["frame_id"]],
            }
            comments.append(item)
            if stable_key:
                by_key[stable_key] = item

    # Reply linking is conservative; never promote a reply unless a visible parent was found.
    orphan_replies = sum(1 for item in comments if item["depth"] and item["parent_id"] is None)
    threads = []
    for parent in (item for item in comments if item["depth"] == 0):
        replies = [item for item in comments if item["parent_id"] == parent["comment_id"]]
        if replies:
            threads.append({"parent_id": parent["comment_id"], "captured_replies": len(replies), "status": "observed"})

    return {
        "reel_id": meta["reel_id"], "session_id": meta["session_id"], "source_url": meta.get("source_url"),
        "caption": meta.get("caption_first") or "", "comments": comments, "frames": frame_count,
        "duplicates_removed": duplicates_removed, "orphan_replies": orphan_replies, "threads": threads,
    }


def write_output(results: list[dict], run_dir: str | Path, salt: str) -> list[dict]:
    root = Path(run_dir)
    output: list[dict] = []
    for result in results:
        for item in result["comments"]:
            output.append({
                "reel_id": result["reel_id"],
                "reel_session_id": result["session_id"],
                "reel": {"source_url": result.get("source_url"), "caption": result.get("caption", ""),
                         "hashtags": re.findall(r"#([\w]+)", result.get("caption", ""))},
                "comment": {
                    "comment_id": item["comment_id"], "thread_id": item["thread_id"],
                    "parent_id": item["parent_id"], "depth": item["depth"],
                    "author_hash": item["handle_hash"], "text": item["text"],
                    "likes_text": item["likes_text"], "likes_parsed": item["likes_parsed"],
                    "age_text": item["age_text"], "is_reply": item["depth"] > 0,
                    "bbox": item["bbox"], "frame_ids": item["frame_ids"],
                    "text_source": "ocr", "text_confidence": item["confidence"],
                },
            })
    (root / "comments.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in output), encoding="utf-8")
    return output


def to_visual_records(results: list[dict], config: dict) -> list[dict]:
    records: list[dict] = []
    for result in results:
        caption = result.get("caption", "")
        hashtags = ["#" + tag for tag in re.findall(r"#([\\w]+)", caption)[:100]]
        base = [{"id": "post_caption", "role": "post_caption", "text": caption or "(caption unavailable)",
                 "role_confirmed": False, "confidence": 0.9}]
        base.extend({"id": f"hashtag_{index}", "role": "hashtag", "text": tag, "role_confirmed": False}
                    for index, tag in enumerate(hashtags))
        groups: list[list[dict]] = []
        group: list[dict] = []
        current_root: str | None = None
        for item in result["comments"]:
            if item["depth"] == 0:
                if group and len(base) + len(group) >= 280:
                    groups.append(group)
                    group = []
                current_root = item["comment_id"]
            parent_id = item["parent_id"] if item["depth"] else None
            # Never import a reply whose parent was not captured in this output record.
            if parent_id and parent_id != current_root:
                parent_id = None
            group.append({
                "id": item["comment_id"], "role": "reply" if item["depth"] else "comment",
                "text": item["text"] or "(empty OCR result)", "ocr_text": item["text"],
                "bbox": item["bbox"], "confidence": max(0.0, min(1.0, item["confidence"])),
                "parent_id": parent_id, "role_confirmed": False,
                "suggested_role": "reply" if item["depth"] else "comment", "role_confidence": 0.7,
            })
        if group:
            groups.append(group)
        for index, comment_blocks in enumerate(groups):
            records.append({
                "platform": "instagram", "source_url": result.get("source_url"), "screenshot_id": None,
                "post_caption": caption, "hashtags": hashtags,
                "blocks": base + comment_blocks,
            })
    return records


def write_visual_records(results: list[dict], run_dir: str | Path, config: dict) -> list[dict]:
    records = to_visual_records(results, config)
    path = Path(run_dir) / "visual_records.jsonl"
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\\n" for record in records), encoding="utf-8")
    return records
