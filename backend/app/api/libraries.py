"""Library, filesystem picker and dashboard endpoints."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException

from .. import db
from ..config import DEFAULT_SETTINGS
from ..schemas import AnalyzeRequest, LibraryCreate, LibraryPatch, ResetLibraryRequest
from ..services import jobs, pipeline, scanner, taxonomy
from ..services.albums import get_albums, get_constellation_bundle, get_stats
from ..services.semantics import seed_categories
from .helpers import get_library

router = APIRouter(prefix="/api", tags=["libraries"])
log = logging.getLogger("photoflow.api.libraries")

ALLOWED_SETTING_KEYS = set(DEFAULT_SETTINGS.keys())


def _library_summary(lib: dict) -> dict:
    photos = db.scalar(
        "SELECT COUNT(*) FROM photos WHERE library_id=? AND is_missing=0", (lib["id"],), default=0
    )
    analyzed = db.scalar(
        "SELECT COUNT(*) FROM photos WHERE library_id=? AND is_missing=0 AND faces_analyzed=1", (lib["id"],), default=0
    )
    people = db.scalar("SELECT COUNT(*) FROM people", default=0)
    active = jobs.active_job(lib["id"])
    return {
        "id": lib["id"],
        "name": lib["name"],
        "root_path": lib["root_path"],
        "output_dir": lib["output_dir"],
        "status": lib["status"],
        "created_at": lib["created_at"],
        "last_analyzed_at": lib["last_analyzed_at"],
        "photos": photos,
        "analyzed": analyzed,
        "people": people,
        "active_job": active,
    }


@router.get("/libraries")
def list_libraries():
    libs = db.q("SELECT * FROM libraries ORDER BY updated_at DESC")
    return {"libraries": [_library_summary(lib) for lib in libs]}


@router.post("/libraries")
def create_library(payload: LibraryCreate):
    root = Path(payload.root_path).expanduser().resolve()
    if not root.is_dir():
        raise HTTPException(400, f"Folder does not exist: {root}")
    existing = db.q1("SELECT id, name FROM libraries WHERE root_path=?", (str(root),))
    if existing:
        raise HTTPException(409, f"This folder is already added as '{existing['name']}'")
    default_output = root / "PhotoFlow Sorted"
    output = Path(payload.output_dir).expanduser().resolve() if payload.output_dir else default_output
    settings = {**DEFAULT_SETTINGS}
    for key, value in (payload.settings or {}).items():
        if key in ALLOWED_SETTING_KEYS:
            settings[key] = value
    if settings.get("analysis_mode") not in ("past", "thorough", "fast"):
        settings["analysis_mode"] = "past"
    settings["output_dir"] = str(output)
    name = (payload.name or root.name or "My photos").strip()
    lib_id = db.ex(
        """INSERT INTO libraries (name, root_path, output_dir, status, settings_json)
           VALUES (?,?,?,?,?)""",
        (name, str(root), str(output), "new", db.dumps(settings)),
    )
    seed_categories(lib_id)
    taxonomy.seed_taxonomy(lib_id)
    log.info(
        "Created library #%d '%s' (root=%s, output=%s, mode=%s, analyze=%s)",
        lib_id,
        name,
        root,
        output,
        settings.get("analysis_mode"),
        payload.analyze,
    )
    job = None
    if payload.analyze:
        initial_mode = "past" if settings.get("analysis_mode") == "past" else "full"
        job = jobs.create_job(lib_id, "analyze", {"mode": initial_mode})
    lib = get_library(lib_id)
    return {"library": _library_summary(lib), "job": job}


@router.get("/libraries/{library_id}")
def library_detail(library_id: int):
    lib = get_library(library_id)
    settings = db.loads(lib["settings_json"], {})
    settings = {**DEFAULT_SETTINGS, **settings}
    jobs_rows = db.q(
        "SELECT * FROM jobs WHERE library_id=? ORDER BY id DESC LIMIT 8", (library_id,)
    )
    return {
        "library": {
            "id": lib["id"], "name": lib["name"], "root_path": lib["root_path"],
            "output_dir": lib["output_dir"], "status": lib["status"],
            "created_at": lib["created_at"], "last_analyzed_at": lib["last_analyzed_at"],
            "settings": settings, "excluded": db.loads(lib["excluded_json"], {}) or {},
        },
        "active_job": jobs.active_job(library_id),
        "jobs": jobs_rows,
    }


@router.patch("/libraries/{library_id}")
def update_library(library_id: int, payload: LibraryPatch):
    lib = get_library(library_id)
    fields = {}
    root_changed = False
    if payload.root_path is not None:
        new_root = Path(payload.root_path).expanduser().resolve()
        if not new_root.is_dir():
            raise HTTPException(400, f"Folder does not exist: {new_root}")
        if str(new_root) != lib["root_path"]:
            dup = db.q1("SELECT id, name FROM libraries WHERE root_path=? AND id!=?", (str(new_root), library_id))
            if dup:
                raise HTTPException(409, f"This folder is already added as '{dup['name']}'")
            pipeline.reset_library(library_id, scope="photos", clear_people=False)
            fields["root_path"] = str(new_root)
            root_changed = True
            old_default_out = str(Path(lib["root_path"]) / "PhotoFlow Sorted")
            if payload.output_dir is None and (not lib["output_dir"] or lib["output_dir"] == old_default_out):
                fields["output_dir"] = str(new_root / "PhotoFlow Sorted")
    if payload.name is not None:
        name = payload.name.strip()
        if not name:
            raise HTTPException(400, "Name cannot be empty")
        fields["name"] = name
    if payload.output_dir is not None:
        fields["output_dir"] = str(Path(payload.output_dir).expanduser().resolve())
    if payload.settings is not None or root_changed:
        stored = db.loads(lib["settings_json"], {})
        merged = {**DEFAULT_SETTINGS, **stored}
        if payload.settings is not None:
            for key, value in payload.settings.items():
                if key in ALLOWED_SETTING_KEYS:
                    merged[key] = value
        if merged.get("analysis_mode") not in ("past", "thorough", "fast"):
            merged["analysis_mode"] = "past"
        if root_changed and "include_subdirs" not in (payload.settings or {}):
            merged["include_subdirs"] = []
        if "output_dir" in fields:
            merged["output_dir"] = fields["output_dir"]
        fields["settings_json"] = db.dumps(merged)
    if fields:
        assignments = ", ".join(f"{k}=?" for k in fields)
        db.ex(
            f"UPDATE libraries SET {assignments}, updated_at=datetime('now') WHERE id=?",
            list(fields.values()) + [library_id],
        )
        log.info("Updated library #%d (fields=%s, root_changed=%s)", library_id, list(fields.keys()), root_changed)
    return library_detail(library_id)


@router.post("/libraries/{library_id}/reset")
def reset_library_endpoint(library_id: int, payload: ResetLibraryRequest):
    get_library(library_id)
    pipeline.reset_library(library_id, scope=payload.scope, clear_people=payload.clear_people)
    detail = library_detail(library_id)
    return {**detail, "stats": get_stats(library_id), "files_untouched": True}


@router.get("/libraries/{library_id}/subfolders")
def library_subfolders(library_id: int):
    lib = get_library(library_id)
    return {
        "root_path": lib["root_path"],
        "subfolders": scanner.list_subfolders(Path(lib["root_path"])),
    }


@router.delete("/libraries/{library_id}")
def delete_library(library_id: int):
    lib = get_library(library_id)
    jobs.cancel_library_jobs(library_id)
    db.ex("DELETE FROM libraries WHERE id=?", (library_id,))
    db.ex(
        "UPDATE people SET avatar_face_id=NULL WHERE avatar_face_id IS NOT NULL AND avatar_face_id NOT IN (SELECT id FROM faces)"
    )
    log.info("Deleted library #%d '%s' (root=%s)", library_id, lib["name"], lib["root_path"])
    return {"ok": True, "removed": lib["name"], "files_untouched": True}


@router.post("/libraries/{library_id}/analyze")
def analyze_library(library_id: int, payload: AnalyzeRequest):
    get_library(library_id)
    mode = payload.mode
    if mode not in ("full", "past", "scan", "faces", "semantics", "duplicates", "exact_duplicates", "clusters", "match", "tags"):
        raise HTTPException(400, "Unknown analyze mode")
    active = jobs.active_job(library_id)
    if active and active["kind"] != "match":
        log.info("Analyze request ignored for library #%d (mode=%s): job #%d (%s) already active", library_id, mode, active["id"], active["kind"])
        return {"job": active, "already_running": True}
    job = jobs.create_job(library_id, "analyze", {"mode": mode})
    return {"job": job, "already_running": False}


@router.get("/libraries/{library_id}/stats")
def library_stats(library_id: int):
    get_library(library_id)
    return get_stats(library_id)


@router.get("/libraries/{library_id}/albums")
def library_albums(library_id: int):
    get_library(library_id)
    return get_albums(library_id)


@router.get("/libraries/{library_id}/constellation")
def library_constellation(library_id: int, max_items: int = 900):
    get_library(library_id)
    max_items = max(50, min(2000, max_items))
    return get_constellation_bundle(library_id, max_items)


@router.get("/fs/dirs")
def list_dirs(path: str | None = None, include_hidden: bool = False):
    target = Path(path).expanduser() if path else Path.home()
    try:
        target = target.resolve()
    except Exception as exc:
        raise HTTPException(400, f"Invalid path: {exc}")
    if target.is_file():
        target = target.parent
    if not target.is_dir():
        raise HTTPException(404, f"Folder not found: {target}")
    entries = []
    try:
        with os.scandir(target) as it:
            for entry in it:
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    if not include_hidden and entry.name.startswith("."):
                        continue
                    entries.append({"name": entry.name, "path": entry.path})
                except OSError:
                    continue
    except PermissionError:
        raise HTTPException(403, f"Permission denied: {target}")
    entries.sort(key=lambda e: e["name"].lower())
    quick = []
    for label, candidate in (
        ("Home", Path.home()), ("Downloads", Path.home() / "Downloads"),
        ("Pictures", Path.home() / "Pictures"), ("Desktop", Path.home() / "Desktop"),
        ("Documents", Path.home() / "Documents"),
    ):
        if candidate.is_dir():
            quick.append({"name": label, "path": str(candidate)})
    return {
        "current": str(target),
        "parent": str(target.parent) if target != target.parent else None,
        "entries": entries[:1000],
        "quick": quick,
        "home": str(Path.home()),
    }
