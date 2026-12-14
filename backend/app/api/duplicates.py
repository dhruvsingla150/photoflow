"""Duplicate cleanup endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from .. import db
from ..schemas import DuplicateGroupPatch, DuplicateMoveRequest
from ..services import jobs
from .helpers import get_library, photo_items

router = APIRouter(prefix="/api", tags=["duplicates"])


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
