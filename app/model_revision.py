from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping


def checkpoint_revision(
    checkpoint_path: str | Path,
    config: Mapping[str, str] | None = None,
) -> str | None:
    """Fingerprint local checkpoint inventory and inference configuration.

    This intentionally avoids reading large tensor files. It uses each regular
    file's relative path, byte size and nanosecond modification time. Configure
    the provider's VISUAL_RECOGNIZER_*_REVISION override when replacing weights
    while preserving both size and timestamps.
    """
    try:
        root = Path(checkpoint_path).expanduser().resolve(strict=True)
        if not root.is_dir():
            return None
        files = []
        for candidate in root.rglob("*"):
            if candidate.is_symlink() or not candidate.is_file():
                continue
            stat = candidate.stat()
            files.append((
                candidate.relative_to(root).as_posix(),
                stat.st_size,
                stat.st_mtime_ns,
            ))
    except (OSError, RuntimeError, ValueError):
        return None

    if not files:
        return None

    digest = hashlib.sha256()
    digest.update(b"visual-recognizer-checkpoint-revision-v1\\0")
    for key, value in sorted((config or {}).items()):
        digest.update(key.encode("utf-8"))
        digest.update(b"=")
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\\0")
    for relative, size, modified_ns in sorted(files):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b":")
        digest.update(str(modified_ns).encode("ascii"))
        digest.update(b"\\n")
    return digest.hexdigest()
