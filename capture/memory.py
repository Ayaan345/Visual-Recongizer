"""Local capture memory: append-only frame manifests and resumable per-target state."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from capture.eyes import difference_hash


def normalize_text(value: str | None) -> str:
    return " ".join((value or "").casefold().split())


def hash_handle(handle: str | None, salt: str) -> str | None:
    if not handle:
        return None
    return hashlib.sha256((salt + handle.casefold()).encode("utf-8")).hexdigest()[:16]


def parse_count(value: str | None) -> int | None:
    if not value:
        return None
    match = re.fullmatch(r"\s*([\d,.]+)\s*([KMB]?)\s*", value, re.I)
    if not match:
        return None
    try:
        number = float(match.group(1).replace(",", ""))
    except ValueError:
        return None
    return int(number * {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}[match.group(2).upper()])


class Recorder:
    def __init__(self, run_dir: str | Path, run_id: str) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.counter = 0
        self.session: dict[str, Any] | None = None

    def open_session(self, reel_id: str, source_url: str) -> str:
        if self.session is not None:
            raise RuntimeError("A Reel session is already open.")
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", reel_id)[:64]
        existing = sorted(self.run_dir.glob(f"{safe_id}__s*"))
        session_id = f"{safe_id}__s{len(existing) + 1:03d}"
        directory = self.run_dir / session_id
        directory.mkdir(parents=True, exist_ok=False)
        self.session = {
            "reel_id": reel_id,
            "session_id": session_id,
            "source_url": source_url,
            "directory": directory,
            "manifest_path": directory / "manifest.jsonl",
            "caption_first": None,
            "caption_last": None,
            "steps": 0,
            "frames": 0,
            "last_hash": None,
        }
        return session_id

    def shot(self, kind: str, screen: dict, hands, step_index: int | None = None,
             action_before: str = "", note: dict | None = None, keep_only_changed: bool = False) -> dict | None:
        if self.session is None:
            raise RuntimeError("No Reel session is open.")
        current = self.session
        image = hands.grab_frame()
        image_hash = difference_hash(image)
        if keep_only_changed and image_hash == current["last_hash"]:
            return None
        frame_id = f"f{self.counter:06d}"
        self.counter += 1
        frame_path = current["directory"] / f"{frame_id}.png"
        image.save(frame_path, format="PNG", compress_level=1)
        record = {
            "frame_id": frame_id,
            "run_id": self.run_id,
            "reel_session_id": current["session_id"],
            "captured_at": time.time(),
            "kind": kind,
            "step_index": step_index,
            "action_before": action_before,
            "screen_label": screen.get("label"),
            "confidence": screen.get("confidence"),
            "panel_box": screen.get("panel_box"),
            "image_hash": image_hash,
            "path": str(frame_path),
        }
        if note:
            record["note"] = note
        # Persist each frame immediately so a process crash does not lose the manifest.
        with current["manifest_path"].open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        current["last_hash"] = image_hash
        current["frames"] += 1
        if kind == "comments_step":
            current["steps"] = max(current["steps"], (step_index or 0) + 1)
        if kind in {"feed_settled", "comments_step"}:
            caption = screen.get("caption_text") or ""
            if current["caption_first"] is None:
                current["caption_first"] = caption
            current["caption_last"] = caption
        return record

    def close_session(self, status: str = "completed") -> dict | None:
        if self.session is None:
            return None
        current = self.session
        meta = {
            "reel_id": current["reel_id"],
            "session_id": current["session_id"],
            "source_url": current["source_url"],
            "caption_first": current["caption_first"],
            "caption_last": current["caption_last"],
            "steps": current["steps"],
            "frames": current["frames"],
            "status": status,
        }
        (current["directory"] / "session.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.session = None
        return meta


class Store:
    def __init__(self, path: str | Path) -> None:
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS reels (
                reel_id TEXT PRIMARY KEY, source_url TEXT NOT NULL,
                status TEXT NOT NULL, meta TEXT NOT NULL, updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS checkpoint (
                id INTEGER PRIMARY KEY CHECK(id=1), state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL NOT NULL,
                kind TEXT NOT NULL, detail TEXT NOT NULL
            );
        """)
        self.db.commit()

    def has_completed(self, reel_id: str) -> bool:
        row = self.db.execute("SELECT status FROM reels WHERE reel_id=?", (reel_id,)).fetchone()
        return bool(row and row[0] == "completed")

    def save_reel(self, reel_id: str, source_url: str, status: str, meta: dict) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO reels VALUES(?,?,?,?,?)",
            (reel_id, source_url, status, json.dumps(meta, ensure_ascii=False), time.time()),
        )
        self.db.commit()

    def save_checkpoint(self, state: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?)", (json.dumps(state),))
        self.db.commit()

    def load_checkpoint(self) -> dict | None:
        row = self.db.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
        return json.loads(row[0]) if row else None

    def log(self, kind: str, detail: str = "") -> None:
        self.db.execute("INSERT INTO events(created_at,kind,detail) VALUES(?,?,?)", (time.time(), kind, detail[:500]))
        self.db.commit()

    def close(self) -> None:
        self.db.close()


def new_run(run_root: str | Path, config: dict) -> tuple[str, Path, str]:
    run_id = "run_" + uuid.uuid4().hex[:10]
    directory = Path(run_root) / run_id
    directory.mkdir(parents=True, exist_ok=False)
    salt = os.environ.get("CAPTURE_SALT") or uuid.uuid4().hex
    (directory / "run.json").write_text(json.dumps({
        "run_id": run_id, "config": config, "salt": salt, "started_at": time.time()
    }, indent=2), encoding="utf-8")
    return run_id, directory, salt


def purge_old_frames(run_root: str | Path, retention_days: int, now: float | None = None) -> int:
    cutoff = (now if now is not None else time.time()) - retention_days * 86400
    removed = 0
    for frame in Path(run_root).glob("run_*/*/f*.png"):
        if frame.is_file() and frame.stat().st_mtime < cutoff:
            frame.unlink()
            removed += 1
    return removed
