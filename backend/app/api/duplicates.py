"""Duplicate cleanup endpoints."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from .. import db
from ..config import DEFAULT_SETTINGS
from ..schemas import DuplicateFolderScanRequest, DuplicateGroupPatch, DuplicateMoveRequest
from ..services import jobs, taxonomy
from ..services.semantics import seed_categories
from .helpers import get_library, photo_items
from .libraries import _library_summary

router = APIRouter(prefix="/api", tags=["duplicates"])
log = logging.getLogger("photoflow.api.duplicates")


@router.get("/libraries/{library_id}/duplicates")
def duplicate_groups(library_id: int, kind: str = "all", status: str = "open", limit: int = 30, offset: int = 0):
    get_library(library_id)
    clauses = ["library_id=?"]
    params: list = [library_id]
    if kind in ("exact", "near", "burst"):
        clauses.append("kind=?")
        params.append(kind)
    if status in ("open", "cleaned", "ignored"):
        clauses.append("status=?")
        params.append(status)
    total = db.scalar(
        f"SELECT COUNT(*) FROM duplicate_groups WHERE {' AND '.join(clauses)}", params, default=0
    )
    saved = db.scalar(
        f"SELECT COALESCE(SUM(bytes_saved),0) FROM duplicate_groups WHERE {' AND '.join(clauses)}",
        params, default=0,
    )
    groups = db.q(
        f"""SELECT * FROM duplicate_groups WHERE {' AND '.join(clauses)}
            ORDER BY member_count DESC, id LIMIT ? OFFSET ?""",
        params + [max(1, min(100, limit)), max(0, offset)],
    )
    out = []
    for group in groups:
        members = db.q(
            "SELECT * FROM photos WHERE duplicate_group_id=? ORDER BY id", (group["id"],)
        )
        out.append(
            {
                "id": group["id"], "kind": group["kind"], "status": group["status"],
                "member_count": group["member_count"], "bytes_saved": group["bytes_saved"],
                "recommended_photo_id": group["recommended_photo_id"],
                "members": photo_items(library_id, members),
                "allowed_actions": group["status"] == "open",
            }
        )
    return {"groups": out, "total": total, "potential_saved_bytes": int(saved or 0),
            "page_size": limit, "offset": offset}


@router.patch("/duplicates/groups/{group_id}")
def patch_group(group_id: int, payload: DuplicateGroupPatch):
    group = db.q1("SELECT * FROM duplicate_groups WHERE id=?", (group_id,))
    if not group:
        raise HTTPException(404, "Duplicate group not found")
    keep = db.q1(
        "SELECT * FROM photos WHERE id=? AND duplicate_group_id=?", (payload.keep_photo_id, group_id)
    )
    if not keep:
        raise HTTPException(400, "That photo is not part of this group")
    members = db.q("SELECT * FROM photos WHERE duplicate_group_id=? ORDER BY id", (group_id,))
    saved = 0
    for member in members:
        status = "keep" if member["id"] == keep["id"] else "candidate"
        if status == "candidate":
            saved += member["size"] or 0
        db.ex("UPDATE photos SET dupe_status=? WHERE id=?", (status, member["id"]))
    db.ex(
        "UPDATE duplicate_groups SET recommended_photo_id=?, bytes_saved=? WHERE id=?",
        (keep["id"], saved, group_id),
    )
    log.info("Duplicate group #%d keeper updated -> photo #%d (recoverable=%.2f MB)", group_id, keep["id"], saved / (1024 * 1024))
    return {"ok": True, "recommended_photo_id": keep["id"], "bytes_saved": saved}


@router.post("/duplicates/groups/{group_id}/ignore")
def ignore_group(group_id: int):
    group = db.q1("SELECT * FROM duplicate_groups WHERE id=?", (group_id,))
    if not group:
        raise HTTPException(404, "Duplicate group not found")
    db.ex(
        "UPDATE photos SET duplicate_group_id=NULL, dupe_status=NULL WHERE duplicate_group_id=?",
        (group_id,),
    )
    db.ex("UPDATE duplicate_groups SET status='ignored' WHERE id=?", (group_id,))
    log.info("Ignored duplicate group #%d (library=#%d)", group_id, group["library_id"])
    return {"ok": True}


@router.post("/libraries/{library_id}/duplicates/move")
def move_duplicates(library_id: int, payload: DuplicateMoveRequest):
    get_library(library_id)
    active = jobs.active_job(library_id)
    if active:
        raise HTTPException(409, f"A job is already running: {active['kind']}")
    job = jobs.create_job(
        library_id, "duplicates_move", {"group_ids": payload.group_ids}
    )
    return {"job": job}


def _queue_duplicates_job(library_id: int, mode: str = "duplicates") -> tuple[dict, bool]:
    if mode not in ("duplicates", "exact_duplicates"):
        raise HTTPException(400, f"Unsupported duplicate scan mode: {mode}")
    active = jobs.active_job(library_id)
    if active:
        active_meta = db.loads(active.get("meta_json"), {}) or {}
        if active["kind"] == "analyze" and active_meta.get("mode") in ("duplicates", "exact_duplicates"):
            return active, True
        raise HTTPException(409, f"A job is already running: {active['kind']}")
    job = jobs.create_job(library_id, "analyze", {"mode": mode})
    return job, False


@router.post("/libraries/{library_id}/duplicates/scan")
def scan_library_duplicates(library_id: int, mode: str = "duplicates"):
    get_library(library_id)
    job, already_running = _queue_duplicates_job(library_id, mode=mode)
    return {"job": job, "already_running": already_running}


@router.post("/duplicates/scan-folder")
def scan_folder_duplicates(payload: DuplicateFolderScanRequest):
    folder = Path(payload.folder_path).expanduser().resolve()
    if not folder.is_dir():
        raise HTTPException(400, f"Folder does not exist: {folder}")

    lib = db.q1("SELECT * FROM libraries WHERE root_path=?", (str(folder),))
    created = False
    if not lib:
        output = folder / "PhotoFlow Sorted"
        settings = {**DEFAULT_SETTINGS, "output_dir": str(output)}
        name = (payload.name or folder.name or "Duplicates").strip()
        lib_id = db.ex(
            """INSERT INTO libraries (name, root_path, output_dir, status, settings_json)
               VALUES (?,?,?,?,?)""",
            (name, str(folder), str(output), "new", db.dumps(settings)),
        )
        seed_categories(lib_id)
        taxonomy.seed_taxonomy(lib_id)
        lib = get_library(lib_id)
        created = True

    job, already_running = _queue_duplicates_job(lib["id"])
    log.info(
        "Duplicate folder scan for %s -> library #%d (created=%s, job=#%d, already_running=%s)",
        folder, lib["id"], created, job["id"], already_running,
    )
    return {
        "library": _library_summary(lib),
        "job": job,
        "created": created,
        "already_running": already_running,
    }
