"""Shared API helpers and serializers."""
from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException

from .. import db
from ..config import CACHE_DIR
from ..services.scanner import library_settings


def get_library(library_id: int) -> dict:
    lib = db.q1("SELECT * FROM libraries WHERE id=?", (library_id,))
    if not lib:
        raise HTTPException(404, "Library not found")
    return lib


def get_photo(photo_id: int) -> dict:
    photo = db.q1("SELECT * FROM photos WHERE id=?", (photo_id,))
    if not photo:
        raise HTTPException(404, "Photo not found")
    return photo


def face_item(face: dict) -> dict:
    return {
        "id": face["id"],
        "face_url": f"/api/media/face/{face['id']}",
        "quality": face.get("quality"),
        "det_score": face.get("det_score"),
        "photo_id": face.get("photo_id"),
        "photo_thumb_url": f"/api/media/photo/{face['photo_id']}/thumb/512" if face.get("photo_id") else None,
        "match_status": face.get("match_status"),
        "match_score": face.get("match_score"),
        "person_id": face.get("person_id"),
        "candidate_name": face.get("candidate_name"),
        "candidate_color": face.get("candidate_color"),
        "x1": face.get("x1"), "y1": face.get("y1"), "x2": face.get("x2"), "y2": face.get("y2"),
    }


def photo_items(library_id: int, rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    ids = [r["id"] for r in rows]
    marks = ",".join("?" for _ in ids)
    people_rows = db.q(
        f"""SELECT pp.photo_id, pe.id, pe.name, pe.color, pp.score
            FROM photo_people pp JOIN people pe ON pe.id=pp.person_id
            WHERE pp.photo_id IN ({marks}) ORDER BY pp.score DESC""",
        ids,
    )
    tags_rows = db.q(
        f"""SELECT pt.photo_id, c.id, c.name, c.color, c.icon, pt.score
            FROM photo_tags pt JOIN categories c ON c.id=pt.category_id
            WHERE pt.photo_id IN ({marks}) ORDER BY pt.score DESC""",
        ids,
    )
    people_map: dict[int, list[dict]] = {}
    for r in people_rows:
        people_map.setdefault(r["photo_id"], []).append(
            {"id": r["id"], "name": r["name"], "color": r["color"], "score": r["score"]}
        )
    tags_map: dict[int, list[dict]] = {}
    for r in tags_rows:
        tags_map.setdefault(r["photo_id"], []).append(
            {"id": r["id"], "name": r["name"], "color": r["color"], "icon": r["icon"], "score": r["score"]}
        )
    items = []
    for row in rows:
        items.append(
            {
                "id": row["id"],
                "filename": row["filename"],
                "taken_at": row["taken_at"],
                "width": row["width"],
                "height": row["height"],
                "size": row["size"],
                "ext": row["ext"],
                "is_favorite": bool(row["is_favorite"]),
                "dupe_status": row["dupe_status"],
                "duplicate_group_id": row["duplicate_group_id"],
                "is_missing": bool(row["is_missing"]),
                "analysis_status": row["analysis_status"],
                "people": people_map.get(row["id"], []),
                "categories": tags_map.get(row["id"], []),
                "thumb_url": f"/api/media/photo/{row['id']}/thumb/512",
                "thumb_small_url": f"/api/media/photo/{row['id']}/thumb/128",
                "preview_url": f"/api/media/photo/{row['id']}/preview",
            }
        )
    return items


def photo_detail(photo_id: int) -> dict:
    photo = get_photo(photo_id)
    faces = db.q(
        """SELECT f.*, pe.name AS candidate_name, pe.color AS candidate_color
           FROM faces f LEFT JOIN people pe ON pe.id=f.person_id
           WHERE f.photo_id=? ORDER BY f.quality DESC""",
        (photo_id,),
    )
    people = db.q(
        """SELECT pe.id, pe.name, pe.color, pp.score FROM photo_people pp
           JOIN people pe ON pe.id=pp.person_id WHERE pp.photo_id=? ORDER BY pp.score DESC""",
        (photo_id,),
    )
    tags = db.q(
        """SELECT c.id, c.name, c.color, c.icon, pt.score, pt.margin FROM photo_tags pt
           JOIN categories c ON c.id=pt.category_id WHERE pt.photo_id=? ORDER BY pt.score DESC""",
        (photo_id,),
    )
    group = None
    if photo["duplicate_group_id"]:
        group = db.q1("SELECT * FROM duplicate_groups WHERE id=?", (photo["duplicate_group_id"],))
        if group:
            group["members"] = photo_items(
                photo["library_id"],
                db.q(
                    "SELECT * FROM photos WHERE duplicate_group_id=? ORDER BY id",
                    (photo["duplicate_group_id"],),
                ),
            )
    return {
        "photo": photo_items(photo["library_id"], [photo])[0],
        "path": photo["path"],
        "rel_path": photo["rel_path"],
        "camera": photo["camera"],
        "sharpness": photo["sharpness"],
        "brightness": photo["brightness"],
        "sha256": photo["sha256"],
        "face_count": photo["face_count"],
        "body_count": photo["body_count"],
        "recognized_count": photo["recognized_count"],
        "unknown_face_count": photo["unknown_face_count"],
        "faces": [
            {
                **face_item(face),
                "bbox": [face["x1"], face["y1"], face["x2"], face["y2"]],
                "candidate_name": face.get("candidate_name"),
                "candidate_color": face.get("candidate_color"),
            }
            for face in faces
        ],
        "people": people,
        "categories": tags,
        "duplicate_group": group,
    }


def cache_file(rel_path: str | None) -> Path | None:
    if not rel_path:
        return None
    path = (CACHE_DIR / rel_path).resolve()
    try:
        path.relative_to(CACHE_DIR.resolve())
    except ValueError:
        return None
    return path if path.exists() else None


def current_settings(library_id: int) -> dict:
    return library_settings(library_id)
