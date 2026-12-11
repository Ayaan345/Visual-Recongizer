from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_run_manifest(
    output_dir: Path,
    model: str,
    data_dir: Path,
    partitions: tuple[str, ...],
    config: dict[str, Any],
    command: list[str],
    evaluations: dict[str, Any] | None = None,
) -> Path:
    """Write reproducibility metadata without copying any training text."""
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for partition in partitions:
        path = data_dir / f"{partition}.jsonl"
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as source:
            record_count = sum(1 for line in source if line.strip())
        inputs[partition] = {
            "filename": path.name,
            "records": record_count,
            "sha256": file_sha256(path),
        }

    manifest = {
        "schema": "visual-recognizer.experiment.v1",
        "model": model,
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "inputs": inputs,
        "command": command,
        "evaluations": evaluations or {},
    }
    destination = output_dir / "visual-recognizer-run.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return destination
