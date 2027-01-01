"""Photo gallery, details and media endpoints."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from .. import db
from ..config import CACHE_DIR, FACE_DIR
from ..schemas import FaceConfirm, FaceReject, FacesConfirm, PhotoPatch
from ..services.images import (
    ensure_preview,
    generate_cache_images,
    generate_thumb_fast,
    sha256_file,
    thumb_by_id_path,
)
from ..services.matching import rebuild_photo_people
from ..services.people_service import (
    assign_faces_to_person,
    create_person,
    reject_faces,
    rescore_library_feedback,
)
from ..services import semantics
from .helpers import cache_file, face_item, get_library, get_photo, photo_detail, photo_items

router = APIRouter(prefix="/api", tags=["photos"])
log = logging.getLogger("photoflow.api.photos")
_thumb_locks_guard = threading.Lock()
_thumb_locks: dict[tuple[int, int | str], threading.Lock] = {}


def _media_lock(photo_id: int, kind: int | str) -> threading.Lock:
    key = (photo_id, kind)
    with _thumb_locks_guard:
        lock = _thumb_locks.get(key)
        if lock is None:
            if len(_thumb_locks) > 4096:
                _thumb_locks.clear()
            lock = threading.Lock()
            _thumb_locks[key] = lock
        return lock

SORTS = {
    "taken_desc": "p.taken_at DESC, p.id DESC",
    "taken_asc": "p.taken_at ASC, p.id ASC",
    "name": "p.filename COLLATE NOCASE ASC",
    "size": "p.size DESC",
    "quality": "p.top_face_quality DESC NULLS LAST",
    "recent": "p.id DESC",
}


def _build_filters(library_id: int, params: dict) -> tuple[str, list]:
    clauses = ["p.library_id=?", "p.is_missing=0"]
    values: list = [library_id]
    album = params.get("album")
    if album:
        if album == "favorites":
            clauses.append("p.is_favorite=1")
        elif album == "duplicates":
            clauses.append("p.duplicate_group_id IS NOT NULL AND p.dupe_status IN ('keep','candidate')")
        elif album == "other_people":
            clauses.append("p.recognized_count=0 AND (p.face_count>0 OR p.body_count>0)")
        elif album == "no_people":
            clauses.append(
                "p.faces_analyzed=1 AND "
                "(p.bodies_analyzed=1 OR COALESCE(json_extract((SELECT settings_json FROM libraries WHERE id=p.library_id), '$.analysis_mode'), 'past')='past') "
                "AND p.recognized_count=0 AND p.face_count=0 AND p.body_count=0"
            )
        elif album == "review":
            clauses.append(
                "EXISTS (SELECT 1 FROM faces f WHERE f.photo_id=p.id AND f.match_status='review')"
            )
        elif album == "with_faces":
            clauses.append("p.face_count>0")
    person_id = params.get("person_id")
    person_ids = params.get("person_ids")
    mode = params.get("person_mode", "any")
    ids: list[int] = []
    if person_id:
        ids = [int(person_id)]
    elif person_ids:
        ids = [int(x) for x in str(person_ids).split(",") if str(x).strip().isdigit()]
    if ids:
        if mode == "all":
            for pid in ids:
                clauses.append(
                    "EXISTS (SELECT 1 FROM photo_people pp WHERE pp.photo_id=p.id AND pp.person_id=?)"
                )
                values.append(pid)
        elif mode == "exact":
            marks = ",".join("?" for _ in ids)
            clauses.append(
                f"(SELECT COUNT(*) FROM photo_people pp WHERE pp.photo_id=p.id AND pp.person_id IN ({marks}))=?"
            )
            values.extend(ids + [len(ids)])
            clauses.append(
                f"(SELECT COUNT(*) FROM photo_people pp WHERE pp.photo_id=p.id)=?"
            )
            values.append(len(ids))
            clauses.append("COALESCE(p.unknown_face_count, 0)=0 AND COALESCE(p.face_count, 0)<=?")
            values.append(len(ids))
        else:
            marks = ",".join("?" for _ in ids)
            clauses.append(
                f"EXISTS (SELECT 1 FROM photo_people pp WHERE pp.photo_id=p.id AND pp.person_id IN ({marks}))"
            )
            values.extend(ids)
    category_id = params.get("category_id")
    if category_id:
        clauses.append(
            "EXISTS (SELECT 1 FROM photo_tags pt WHERE pt.photo_id=p.id AND pt.category_id=?)"
        )
        values.append(int(category_id))
    q = params.get("q")
    if q:
        clauses.append("p.filename LIKE ?")
        values.append(f"%{q}%")
    dupe_status = params.get("dupe_status")
    if dupe_status:
        clauses.append("p.dupe_status=?")
        values.append(dupe_status)
    start = params.get("start")
    if start:
        clauses.append("p.taken_at >= ?")
        values.append(str(start).strip())
    end = params.get("end")
    if end:
        end_str = str(end).strip()
        # Date-only upper bounds (YYYY-MM-DD) should include the full day against ISO timestamps.
        if len(end_str) == 10 and end_str[4] == "-" and end_str[7] == "-":
            clauses.append("p.taken_at <= ?")
            values.append(f"{end_str}T23:59:59.999999")
        else:
            clauses.append("p.taken_at < ?")
            values.append(end_str)
    raw_ids = params.get("ids")
    if raw_ids:
        ids_list = [int(x) for x in str(raw_ids).split(",") if str(x).strip().isdigit()]
        if ids_list:
            clauses.append(f"p.id IN ({','.join('?' for _ in ids_list)})")
            values.extend(ids_list)
    return " AND ".join(clauses), values


@router.get("/libraries/{library_id}/photos")
def list_photos(
    library_id: int,
    page: int = 1,
    page_size: int = 60,
    sort: str = "taken_desc",
    album: str | None = None,
    person_id: int | None = None,
    person_ids: str | None = None,
    person_mode: str = "any",
    category_id: int | None = None,
    q: str | None = None,
    semantic_query: str | None = None,
    semantic_min_score: float = 0.05,
    dupe_status: str | None = None,
    start: str | None = None,
    end: str | None = None,
    ids: str | None = None,
):
    get_library(library_id)
    page = max(1, page)
    page_size = max(1, min(200, page_size))
    semantic_query = " ".join((semantic_query or "").split())[:240]
    where, values = _build_filters(
        library_id,
        {
            "album": album, "person_id": person_id, "person_ids": person_ids,
            "person_mode": person_mode, "category_id": category_id, "q": q,
            "dupe_status": dupe_status, "start": start, "end": end, "ids": ids,
        },
    )
    if semantic_query:
        return _semantic_photo_page(
            library_id, where, values, semantic_query, semantic_min_score, page, page_size
        )
    total = db.scalar(f"SELECT COUNT(*) FROM photos p WHERE {where}", values, default=0)
    total_bytes = db.scalar(
        f"SELECT COALESCE(SUM(p.size),0) FROM photos p WHERE {where}", values, default=0
    )
    order = SORTS.get(sort, SORTS["taken_desc"])
    rows = db.q(
        f"SELECT p.* FROM photos p WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
        values + [page_size, (page - 1) * page_size],
    )
    return {
        "items": photo_items(library_id, rows),
        "total": total,
        "total_bytes": int(total_bytes or 0),
        "page": page,
        "page_size": page_size,
        "pages": (total + page_size - 1) // page_size if total else 0,
    }


def _semantic_photo_page(
    library_id: int,
    where: str,
    values: list,
    query: str,
    min_score: float,
    page: int,
    page_size: int,
) -> dict:
    candidates = db.q(
        f"""SELECT p.id, p.size, p.clip_embedding FROM photos p
            WHERE {where} AND p.clip_analyzed=1 AND p.clip_embedding IS NOT NULL
            ORDER BY p.id""",
        values,
    )
    ranked, analyzed = semantics.rank_photo_embeddings(candidates, query, min_score)
    sizes = {row["id"]: int(row["size"] or 0) for row in candidates}
    total = len(ranked)
    total_bytes = sum(sizes.get(entry["id"], 0) for entry in ranked)
    offset = (page - 1) * page_size
    page_entries = ranked[offset:offset + page_size]
    page_ids = [entry["id"] for entry in page_entries]
    if page_ids:
        marks = ",".join("?" for _ in page_ids)
        rows = db.q(f"SELECT p.* FROM photos p WHERE p.id IN ({marks})", page_ids)
        rows_by_id = {row["id"]: row for row in rows}
        items = photo_items(library_id, [rows_by_id[photo_id] for photo_id in page_ids if photo_id in rows_by_id])
        scores = {entry["id"]: round(entry["score"], 4) for entry in page_entries}
        for item in items:
            item["semantic_score"] = scores.get(item["id"])
    else:
        items = []
    return {
        "items": items,
        "total": total,
        "total_bytes": total_bytes,
        "page": page,
        "page_size": page_size,
        "pages": (total + page_size - 1) // page_size if total else 0,
        "semantic_search": {
            "query": query,
            "min_score": float(min_score),
            "analyzed": analyzed,
            "matched": total,
        },
    }


@router.get("/photos/{photo_id}")
def photo(photo_id: int):
    return photo_detail(photo_id)


@router.patch("/photos/{photo_id}")
def patch_photo(photo_id: int, payload: PhotoPatch):
    photo = get_photo(photo_id)
    if payload.is_favorite is not None:
        fav = 1 if payload.is_favorite else 0
        db.ex("UPDATE photos SET is_favorite=? WHERE id=?", (fav, photo_id))
        log.info("Photo #%d favorite=%s", photo_id, bool(fav))
    if payload.reject_person_id:
        faces_to_reject = db.q(
            "SELECT id FROM faces WHERE photo_id=? AND person_id=? AND match_status!='rejected'",
            (photo_id, payload.reject_person_id),
        )
        if faces_to_reject:
            reject_faces(photo["library_id"], [r["id"] for r in faces_to_reject], rematch=True)
    return photo_detail(photo_id)


@router.post("/photos/{photo_id}/faces/{face_id}/confirm")
def confirm_face(photo_id: int, face_id: int, payload: FaceConfirm):
    photo = get_photo(photo_id)
    face = db.q1("SELECT * FROM faces WHERE id=? AND photo_id=?", (face_id, photo_id))
    if not face:
        raise HTTPException(404, "Face not found on this photo")
    person_id = payload.person_id
    if not person_id and payload.new_name:
        person = create_person(photo["library_id"], payload.new_name)
        person_id = person["id"]
    if not person_id:
        raise HTTPException(400, "Choose a person or provide a new name")
    assign_faces_to_person(
        [face_id],
        person_id,
        add_refs=True,
        library_id=photo["library_id"],
        all_libraries=False,
    )
    return {"ok": True, "person_id": person_id}


@router.post("/faces/{face_id}/confirm")
def confirm_face_short(face_id: int, payload: FaceConfirm):
    face = db.q1(
        "SELECT f.*, p.library_id FROM faces f JOIN photos p ON p.id=f.photo_id WHERE f.id=?",
        (face_id,),
    )
    if not face:
        raise HTTPException(404, "Face not found")
    person_id = payload.person_id
    if not person_id and payload.new_name:
        person = create_person(face["library_id"], payload.new_name)
        person_id = person["id"]
    if not person_id:
        raise HTTPException(400, "Choose a person or provide a new name")
    assign_faces_to_person(
        [face_id],
        person_id,
        add_refs=True,
        library_id=face["library_id"],
        all_libraries=False,
    )
    return {"ok": True, "person_id": person_id}


@router.post("/faces/confirm")
def confirm_faces_bulk(payload: FacesConfirm):
    if not payload.face_ids:
        raise HTTPException(400, "No faces selected")
    face = db.q1(
        "SELECT f.*, p.library_id FROM faces f JOIN photos p ON p.id=f.photo_id WHERE f.id=?",
        (payload.face_ids[0],),
    )
    if not face:
        raise HTTPException(404, "Face not found")
    person_id = payload.person_id
    if not person_id and payload.new_name:
        person = create_person(face["library_id"], payload.new_name)
        person_id = person["id"]
    if not person_id:
        raise HTTPException(400, "Choose a person or provide a new name")
    assign_faces_to_person(
        payload.face_ids,
        person_id,
        add_refs=True,
        library_id=face["library_id"],
        all_libraries=False,
    )
    return {"ok": True, "person_id": person_id, "faces": len(payload.face_ids)}


@router.post("/faces/reject")
def reject_faces_bulk(payload: FaceReject):
    if not payload.face_ids:
        raise HTTPException(400, "No faces selected")
    face = db.q1(
        "SELECT f.*, p.library_id FROM faces f JOIN photos p ON p.id=f.photo_id WHERE f.id=?",
        (payload.face_ids[0],),
    )
    if not face:
        raise HTTPException(404, "Face not found")
    reject_faces(face["library_id"], payload.face_ids, rematch=True)
    return {"ok": True, "faces": len(payload.face_ids)}


@router.post("/libraries/{library_id}/faces/rescore")
def rescore_library_faces(library_id: int):
    get_library(library_id)
    try:
        return rescore_library_feedback(library_id)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/libraries/{library_id}/faces/review")
def review_faces(
    library_id: int,
    person_id: int | None = None,
    limit: int = 60,
    offset: int = 0,
):
    get_library(library_id)
    limit = max(1, min(200, limit))
    where = "p.library_id=? AND p.is_missing=0 AND f.match_status='review'"
    params: list = [library_id]
    if person_id is not None:
        where += " AND f.person_id=?"
        params.append(person_id)
    order_sql = (
        "COALESCE(f.match_score, 0) DESC, f.quality DESC"
        if person_id is not None
        else "COALESCE(pe.priority, 0) DESC, COALESCE(f.match_score, 0) DESC, f.quality DESC"
    )
    rows = db.q(
        f"""SELECT f.*, p.filename, p.taken_at, pe.name AS candidate_name, pe.color AS candidate_color
            FROM faces f JOIN photos p ON p.id=f.photo_id
            LEFT JOIN people pe ON pe.id=f.person_id
            WHERE {where}
            ORDER BY {order_sql} LIMIT ? OFFSET ?""",
        (*params, limit, offset),
    )
    total = db.scalar(
        f"""SELECT COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id
            WHERE {where}""",
        tuple(params),
        default=0,
    )
    return {"items": [face_item(r) for r in rows], "total": total}


@router.get("/media/photo/{photo_id}/thumb/{size}")
def photo_thumb(photo_id: int, size: int):
    photo = get_photo(photo_id)
    size = 128 if size <= 128 else 512
    key = "thumb_128" if size == 128 else "thumb_512"
    path = cache_file(photo.get(key))
    if path is None and size == 128 and not photo.get("sha256"):
        fast_path = thumb_by_id_path(photo_id, 128)
        if fast_path.is_file():
            path = fast_path
    if path is None:
        source = Path(photo["path"])
        if not source.exists():
            log.warning("Thumb requested for missing source photo #%d (%s)", photo_id, source)
            raise HTTPException(404, "Thumbnail unavailable")
        with _media_lock(photo_id, size):
            fresh = get_photo(photo_id)
            path = cache_file(fresh.get(key))
            if path is None and size == 128 and not fresh.get("sha256"):
                fast_path = thumb_by_id_path(photo_id, 128)
                if fast_path.is_file():
                    path = fast_path
            if path is None:
                if size == 128 and not fresh.get("sha256"):
                    try:
                        dest = thumb_by_id_path(photo_id, 128)
                        generate_thumb_fast(source, dest, size=128, quality=72)
                        rel = str(dest.relative_to(CACHE_DIR))
                        try:
                            db.ex("UPDATE photos SET thumb_128=? WHERE id=?", (rel, photo_id))
                        except Exception as db_exc:
                            log.debug("Deferred thumb_128 DB update for photo #%d: %s", photo_id, db_exc)
                        path = dest
                    except Exception as exc:
                        log.warning("Failed generating fast 128px thumb for photo #%d (%s): %s", photo_id, source, exc)
                        raise HTTPException(404, "Thumbnail unavailable")
                else:
                    try:
                        sha = fresh["sha256"] or sha256_file(source)
                        cache = generate_cache_images(source, sha)
                        path = cache_file(cache["thumb_512" if size == 512 else "thumb_128"])
                        try:
                            db.ex(
                                "UPDATE photos SET sha256=?, thumb_512=?, thumb_128=?, sharpness=?, brightness=?, phash=? WHERE id=?",
                                (sha, cache["thumb_512"], cache["thumb_128"], cache["sharpness"], cache["brightness"], cache["phash"], photo_id),
                            )
                        except Exception as db_exc:
                            log.debug("Deferred thumb cache DB update for photo #%d: %s", photo_id, db_exc)
                        log.debug("Generated lazy %dpx thumb for photo #%d", size, photo_id)
                    except Exception as exc:
                        log.warning("Failed generating lazy %dpx thumb for photo #%d (%s): %s", size, photo_id, source, exc)
                        raise HTTPException(404, "Thumbnail unavailable")
    if path is None:
        raise HTTPException(404, "Thumbnail unavailable")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=31536000, immutable"})


@router.get("/media/photo/{photo_id}/preview")
def photo_preview(photo_id: int):
    photo = get_photo(photo_id)
    preview = cache_file(photo.get("preview"))
    if preview is None:
        source = Path(photo["path"])
        if not source.exists():
            log.warning("Preview requested for missing source photo #%d (%s)", photo_id, source)
            raise HTTPException(404, "File missing")
        with _media_lock(photo_id, "preview"):
            fresh = get_photo(photo_id)
            preview = cache_file(fresh.get("preview"))
            if preview is None:
                sha = fresh["sha256"] or sha256_file(source)
                try:
                    preview = ensure_preview(source, sha)
                    log.debug("Generated lazy preview for photo #%d", photo_id)
                except Exception as exc:
                    log.warning("Could not generate preview for photo #%d (%s): %s", photo_id, source, exc)
                    raise HTTPException(500, f"Could not generate preview: {exc}")
                try:
                    db.ex(
                        "UPDATE photos SET sha256=?, preview=? WHERE id=?",
                        (sha, str(preview.relative_to(CACHE_DIR)), photo_id),
                    )
                except Exception as exc:
                    log.debug("Failed saving preview cache path for photo #%d: %s", photo_id, exc)
    return FileResponse(preview, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=31536000, immutable"})


@router.get("/media/face/{face_id}")
def face_crop(face_id: int):
    face = db.q1("SELECT crop_path FROM faces WHERE id=?", (face_id,))
    if not face or not face["crop_path"]:
        raise HTTPException(404, "Face crop unavailable")
    path = Path(face["crop_path"])
    try:
        path.resolve().relative_to(FACE_DIR.resolve())
    except ValueError:
        raise HTTPException(403, "Invalid face crop")
    if not path.exists():
        raise HTTPException(404, "Face crop unavailable")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=31536000, immutable"})


@router.get("/media/ref/{ref_id}")
def ref_crop(ref_id: int):
    ref = db.q1("SELECT ref_path FROM person_refs WHERE id=?", (ref_id,))
    if not ref:
        raise HTTPException(404, "Reference unavailable")
    path = Path(ref["ref_path"])
    if not path.exists():
        raise HTTPException(404, "Reference unavailable")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=31536000, immutable"})
