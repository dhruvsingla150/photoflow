"""Filesystem move/undo primitives with collision safety."""
from __future__ import annotations

import logging
import re
import shutil
import uuid
from pathlib import Path

from .. import db

log = logging.getLogger("photoflow.fileops")


def sanitize_component(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "-", str(name)).strip().strip(".")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:120] or "Untitled"


def unique_destination(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    for i in range(2, 10000):
        candidate = dest.with_name(f"{stem} ({i}){suffix}")
        if not candidate.exists():
            return candidate
    return dest.with_name(f"{stem} ({uuid.uuid4().hex[:8]}){suffix}")


def safe_move(src: Path, dest: Path) -> Path:
    dest = unique_destination(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(src), str(dest))
    except Exception as exc:
        log.debug("Direct move failed for %s -> %s (%s); falling back to copy+unlink", src, dest, exc)
        if dest.exists():
            dest = unique_destination(dest)
        shutil.copy2(str(src), str(dest))
        src.unlink()
    return dest


def create_batch(library_id: int, kind: str, total: int, meta: dict | None = None) -> str:
    batch_id = uuid.uuid4().hex[:16]
    db.ex(
        """INSERT INTO move_batches (id, library_id, kind, status, total, meta_json)
           VALUES (?,?,?,?,?,?)""",
        (batch_id, library_id, kind, "running", total, db.dumps(meta or {})),
    )
    return batch_id


def record_move(batch_id: str, photo_id: int | None, src: Path, dest: Path, extra: dict | None = None) -> None:
    db.ex(
        "INSERT INTO moves (batch_id, photo_id, from_path, to_path, status, extra_json) VALUES (?,?,?,?, 'done', ?)",
        (batch_id, photo_id, str(src), str(dest), db.dumps(extra or {})),
    )


def update_photo_path(photo_id: int, new_path: Path, library_root: Path) -> None:
    try:
        rel = str(Path(new_path).resolve().relative_to(library_root.resolve()))
    except Exception:
        rel = str(new_path)
    db.ex(
        "UPDATE photos SET path=?, rel_path=?, is_missing=0, updated_at=datetime('now') WHERE id=?",
        (str(new_path), rel, photo_id),
    )
