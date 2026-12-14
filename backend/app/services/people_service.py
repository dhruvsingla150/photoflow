"""Person management, reference photos, and the cluster review workflow."""
from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from .. import db
from ..config import PERSON_COLORS, REF_DIR
from ..ml.face import get_face_engine
from .matching import rebuild_photo_people
from .taxonomy import ensure_person_node, person_folder_mappings, remove_person_node

log = logging.getLogger("photoflow.people")


def schedule_rematch(library_id: int) -> None:
    from . import jobs

    try:
        jobs.create_job(library_id, "match", {})
    except Exception as exc:
        log.warning("could not schedule rematch: %s", exc)


def _next_color(library_id: int) -> str:
    count = db.scalar("SELECT COUNT(*) FROM people WHERE library_id=?", (library_id,), default=0)
    return PERSON_COLORS[count % len(PERSON_COLORS)]


def create_person(library_id: int, name: str, color: str | None = None, threshold: float | None = None) -> dict:
    name = name.strip()
    if not name:
        raise ValueError("Name is required")
    existing = db.q1("SELECT * FROM people WHERE library_id=? AND name=?", (library_id, name))
    if existing:
        raise ValueError(f"A person named '{name}' already exists")
    person_id = db.ex(
        "INSERT INTO people (library_id, name, color, threshold) VALUES (?,?,?,?)",
        (library_id, name, color or _next_color(library_id), threshold),
    )
    ensure_person_node(library_id, person_id, name)
    log.info("Created person #%d '%s' in library #%d", person_id, name, library_id)
    return get_person(person_id)


def person_cover_data(person: dict) -> dict:
    """Resolve face/reference covers and the preferred profile DP for a person."""
    person_id = person["id"]
    covers = [
        r["id"] for r in db.q(
            """SELECT f.id FROM faces f JOIN photos p ON p.id=f.photo_id
               WHERE f.person_id=? AND f.match_status IN ('auto','confirmed')
               AND p.is_missing=0 AND f.crop_path IS NOT NULL
               ORDER BY f.quality DESC LIMIT 4""",
            (person_id,),
        )
    ]
    cover_refs = [
        r["id"] for r in db.q(
            "SELECT id FROM person_refs WHERE person_id=? ORDER BY id LIMIT 4",
            (person_id,),
        )
    ]

    chosen_face_id: int | None = None
    chosen_ref_id: int | None = None
    avatar_url: str | None = None

    raw_face = person.get("avatar_face_id")
    raw_ref = person.get("avatar_ref_id")
    if raw_face:
        valid_face = db.q1(
            """SELECT f.id FROM faces f JOIN photos p ON p.id=f.photo_id
               WHERE f.id=? AND f.person_id=? AND p.is_missing=0 AND f.crop_path IS NOT NULL""",
            (int(raw_face), person_id),
        )
        if valid_face:
            chosen_face_id = int(valid_face["id"])
            covers = [chosen_face_id] + [c for c in covers if c != chosen_face_id][:3]
            avatar_url = f"/api/media/face/{chosen_face_id}"

    if avatar_url is None and raw_ref:
        valid_ref = db.q1(
            "SELECT id FROM person_refs WHERE id=? AND person_id=?",
            (int(raw_ref), person_id),
        )
        if valid_ref:
            chosen_ref_id = int(valid_ref["id"])
            cover_refs = [chosen_ref_id] + [r for r in cover_refs if r != chosen_ref_id][:3]
            avatar_url = f"/api/media/ref/{chosen_ref_id}"

    if avatar_url is None:
        if covers:
            avatar_url = f"/api/media/face/{covers[0]}"
        elif cover_refs:
            avatar_url = f"/api/media/ref/{cover_refs[0]}"

    return {
        "cover_face_ids": covers,
        "cover_ref_ids": cover_refs,
        "avatar_face_id": chosen_face_id,
        "avatar_ref_id": chosen_ref_id,
        "avatar_url": avatar_url,
    }


def get_person(person_id: int) -> dict:
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise ValueError("Person not found")
    person["photo_count"] = db.scalar(
        "SELECT COUNT(*) FROM photo_people WHERE person_id=?", (person_id,), default=0
    )
    person["ref_count"] = db.scalar(
        "SELECT COUNT(*) FROM person_refs WHERE person_id=?", (person_id,), default=0
    )
    person.update(person_cover_data(person))
    person["mapped_folders"] = person_folder_mappings(person["library_id"]).get(person_id, [])
    return person


def list_people(library_id: int) -> list[dict]:
    people = db.q("SELECT * FROM people WHERE library_id=? ORDER BY id", (library_id,))
    folder_map = person_folder_mappings(library_id)
    for person in people:
        person["photo_count"] = db.scalar(
            "SELECT COUNT(*) FROM photo_people WHERE person_id=?", (person["id"],), default=0
        )
        person["ref_count"] = db.scalar(
            "SELECT COUNT(*) FROM person_refs WHERE person_id=?", (person["id"],), default=0
        )
        person.update(person_cover_data(person))
        person["review_face_count"] = db.scalar(
            "SELECT COUNT(*) FROM faces WHERE person_id=? AND match_status='review'",
            (person["id"],), default=0,
        )
        person["mapped_folders"] = folder_map.get(person["id"], [])
    people.sort(key=lambda p: (-p["photo_count"], p["name"].lower()))
    return people


def set_person_avatar(person_id: int, face_id: int | None = None, ref_id: int | None = None) -> dict:
    """Pin a face or reference image as a person's display photo (or clear back to auto)."""
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise ValueError("Person not found")
    if face_id is not None and ref_id is not None:
        raise ValueError("Specify either face_id or ref_id, not both")

    new_face_id: int | None = None
    new_ref_id: int | None = None
    if face_id is not None:
        face = db.q1(
            """SELECT f.id FROM faces f JOIN photos p ON p.id=f.photo_id
               WHERE f.id=? AND f.person_id=? AND p.is_missing=0 AND f.crop_path IS NOT NULL""",
            (face_id, person_id),
        )
        if not face:
            raise ValueError("Face does not belong to this person or has no preview crop")
        new_face_id = int(face["id"])
    elif ref_id is not None:
        ref = db.q1("SELECT id FROM person_refs WHERE id=? AND person_id=?", (ref_id, person_id))
        if not ref:
            raise ValueError("Reference photo does not belong to this person")
        new_ref_id = int(ref["id"])

    db.ex(
        "UPDATE people SET avatar_face_id=?, avatar_ref_id=?, updated_at=datetime('now') WHERE id=?",
        (new_face_id, new_ref_id, person_id),
    )
    return get_person(person_id)


def update_person(person_id: int, fields: dict) -> dict:
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise ValueError("Person not found")
    allowed = {"name", "color", "threshold", "notes", "is_ignored"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return get_person(person_id)
    if "name" in updates:
        name = str(updates["name"]).strip()
        if not name:
            raise ValueError("Name cannot be empty")
        duplicate = db.q1(
            "SELECT id FROM people WHERE library_id=? AND name=? AND id!=?",
            (person["library_id"], name, person_id),
        )
        if duplicate:
            raise ValueError(f"A person named '{name}' already exists")
        updates["name"] = name
    assignments = ", ".join(f"{k}=?" for k in updates)
    db.ex(
        f"UPDATE people SET {assignments}, updated_at=datetime('now') WHERE id=?",
        list(updates.values()) + [person_id],
    )
    if "name" in updates:
        ensure_person_node(person["library_id"], person_id, updates["name"])
    return get_person(person_id)


def delete_person(person_id: int, library_id: int | None = None) -> None:
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        return
    ref_rows = db.q("SELECT ref_path FROM person_refs WHERE person_id=?", (person_id,))
    db.ex("UPDATE faces SET person_id=NULL, match_status='unassigned', is_confirmed=0 WHERE person_id=?", (person_id,))
    remove_person_node(person["library_id"], person_id)
    db.ex("DELETE FROM people WHERE id=?", (person_id,))
    for row in ref_rows:
        _unlink_owned_ref(row["ref_path"])
    rebuild_photo_people(person["library_id"])
    schedule_rematch(person["library_id"])


def merge_people(source_id: int, target_id: int) -> dict:
    if source_id == target_id:
        raise ValueError("Cannot merge a person into themselves")
    source = db.q1("SELECT * FROM people WHERE id=?", (source_id,))
    target = db.q1("SELECT * FROM people WHERE id=?", (target_id,))
    if not source or not target or source["library_id"] != target["library_id"]:
        raise ValueError("Both people must exist in the same library")
    db.ex("UPDATE person_refs SET person_id=? WHERE person_id=?", (target_id, source_id))
    db.ex(
        "UPDATE faces SET person_id=?, is_confirmed=1, match_status='confirmed' WHERE person_id=? AND match_status != 'rejected'",
        (target_id, source_id),
    )
    db.ex(
        "UPDATE faces SET person_id=NULL, is_confirmed=0 WHERE person_id=? AND match_status='rejected'",
        (source_id,),
    )
    if not target.get("avatar_face_id") and not target.get("avatar_ref_id"):
        if source.get("avatar_face_id") or source.get("avatar_ref_id"):
            db.ex(
                "UPDATE people SET avatar_face_id=?, avatar_ref_id=? WHERE id=?",
                (source.get("avatar_face_id"), source.get("avatar_ref_id"), target_id),
            )
    db.ex("DELETE FROM face_rejections WHERE person_id=?", (source_id,))
    db.ex("DELETE FROM people WHERE id=?", (source_id,))
    remove_person_node(source["library_id"], source_id)
    ensure_person_node(target["library_id"], target_id, target["name"])
    rebuild_photo_people(target["library_id"])
    schedule_rematch(target["library_id"])
    log.info("Merged person #%d ('%s') into #%d ('%s')", source_id, source["name"], target_id, target["name"])
    return get_person(target_id)


def _unlink_owned_ref(ref_path: str | None) -> None:
    if not ref_path:
        return
    try:
        path = Path(ref_path).resolve()
        if REF_DIR.resolve() not in path.parents:
            return
        remaining = db.scalar("SELECT COUNT(*) FROM person_refs WHERE ref_path=?", (str(ref_path),), default=0)
        if not remaining:
            path.unlink(missing_ok=True)
    except Exception:
        pass


def _copy_crop_to_ref(crop_path: str, person_id: int) -> Path:
    src = Path(crop_path)
    dest = REF_DIR / str(person_id) / f"ref_{uuid.uuid4().hex[:12]}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest


def _save_ref_crop(crop_bgr: np.ndarray, person_id: int) -> Path:
    import cv2

    dest = REF_DIR / str(person_id) / f"ref_{uuid.uuid4().hex[:12]}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(dest, "JPEG", quality=90)
    return dest


def add_reference_upload(person_id: int, image: Image.Image) -> dict:
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise ValueError("Person not found")
    engine = get_face_engine()
    rgb = np.asarray(image.convert("RGB"))
    dets = engine.detect_reference(rgb)
    if not dets:
        raise ValueError("No face found in this reference photo")
    best = dets[0]
    dest = _save_ref_crop(best.crop, person_id)
    ref_id = db.ex(
        """INSERT INTO person_refs (person_id, photo_id, face_id, ref_path, embedding, is_auto, quality)
           VALUES (?,?,?,?,?,0,?)""",
        (person_id, None, None, str(dest), best.embedding.astype(np.float32).tobytes(), float(best.quality)),
    )
    log.info(
        "Added uploaded reference #%d for person #%d '%s' (det_score=%.2f, quality=%.2f, size=%.0fpx)",
        ref_id,
        person_id,
        person["name"],
        best.det_score,
        best.quality,
        best.size_px,
    )
    return {"id": ref_id, "quality": float(best.quality), "det_score": float(best.det_score)}


def add_reference_face(person_id: int, face_id: int, is_auto: bool = True) -> dict | None:
    face = db.q1("SELECT * FROM faces WHERE id=?", (face_id,))
    if not face:
        raise ValueError("Face not found")
    if not face["crop_path"] or not Path(face["crop_path"]).exists():
        return None
    dest = _copy_crop_to_ref(face["crop_path"], person_id)
    ref_id = db.ex(
        """INSERT INTO person_refs (person_id, photo_id, face_id, ref_path, embedding, is_auto, quality)
           VALUES (?,?,?,?,?,?,?)""",
        (
            person_id, face["photo_id"], face_id, str(dest), face["embedding"],
            1 if is_auto else 0, float(face["quality"] or 0.5),
        ),
    )
    return {"id": ref_id}


def _add_refs_from_cluster(person_id: int, face_ids: list[int], limit: int = 6) -> int:
    if not face_ids:
        return 0
    placeholders = ",".join("?" for _ in face_ids)
    faces = db.q(
        f"SELECT * FROM faces WHERE id IN ({placeholders}) AND crop_path IS NOT NULL ORDER BY quality DESC",
        face_ids,
    )
    existing = db.q("SELECT embedding FROM person_refs WHERE person_id=?", (person_id,))
    existing_vecs = []
    for row in existing:
        try:
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                existing_vecs.append(vec / norm)
        except Exception:
            continue
    added = 0
    for face in faces:
        if added >= limit:
            break
        if not Path(face["crop_path"]).exists():
            continue
        vec = np.frombuffer(face["embedding"], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            continue
        vec = vec / norm
        if existing_vecs:
            if float(np.max(np.stack(existing_vecs) @ vec)) > 0.975:
                continue
        dest = _copy_crop_to_ref(face["crop_path"], person_id)
        db.ex(
            """INSERT INTO person_refs (person_id, photo_id, face_id, ref_path, embedding, is_auto, quality)
               VALUES (?,?,?,?,?,1,?)""",
            (person_id, face["photo_id"], face["id"], str(dest), face["embedding"], face["quality"]),
        )
        existing_vecs.append(vec)
        added += 1
    return added


def remove_reference(person_id: int, ref_id: int) -> dict:
    ref = db.q1("SELECT * FROM person_refs WHERE id=? AND person_id=?", (ref_id, person_id))
    if not ref:
        raise ValueError("Reference not found")
    db.ex("UPDATE people SET avatar_ref_id=NULL WHERE id=? AND avatar_ref_id=?", (person_id, ref_id))
    db.ex("DELETE FROM person_refs WHERE id=?", (ref_id,))
    _unlink_owned_ref(ref["ref_path"])
    schedule_rematch(db.scalar("SELECT library_id FROM people WHERE id=?", (person_id,)))
    return {"ok": True}


def list_references(person_id: int) -> list[dict]:
    return db.q("SELECT * FROM person_refs WHERE person_id=? ORDER BY id", (person_id,))


def assign_faces_to_person(face_ids: list[int], person_id: int, add_refs: bool = True) -> int:
    if not face_ids:
        return 0
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise ValueError("Person not found")
    placeholders = ",".join("?" for _ in face_ids)
    db.ex(
        f"DELETE FROM face_rejections WHERE person_id=? AND face_id IN ({placeholders})",
        [person_id] + face_ids,
    )
    db.ex(
        f"""UPDATE faces SET person_id=?, match_status='confirmed', is_confirmed=1,
            match_score=1.0 WHERE id IN ({placeholders})""",
        [person_id] + face_ids,
    )
    if add_refs:
        _add_refs_from_cluster(person_id, face_ids, limit=5)
    rebuild_photo_people(person["library_id"])
    schedule_rematch(person["library_id"])
    return len(face_ids)


def assign_clusters(library_id: int, cluster_ids: list[int], person_id: int | None = None,
                    new_name: str | None = None, add_refs: bool = True) -> dict:
    if not cluster_ids:
        raise ValueError("Select at least one cluster")
    person = None
    if person_id:
        person = db.q1("SELECT * FROM people WHERE id=? AND library_id=?", (person_id, library_id))
        if not person:
            raise ValueError("Person not found")
    elif new_name:
        person = create_person(library_id, new_name)
    else:
        raise ValueError("Choose an existing person or enter a new name")
    placeholders = ",".join("?" for _ in cluster_ids)
    face_rows = db.q(
        f"""SELECT cf.face_id, f.quality FROM cluster_faces cf JOIN faces f ON f.id=cf.face_id
            WHERE cf.cluster_id IN ({placeholders})""",
        cluster_ids,
    )
    face_ids = [row["face_id"] for row in face_rows]
    if not face_ids:
        raise ValueError("Those clusters have no faces")
    person_id = person["id"] if isinstance(person, dict) else person["id"]
    placeholders_faces = ",".join("?" for _ in face_ids)
    db.ex(
        f"DELETE FROM face_rejections WHERE person_id=? AND face_id IN ({placeholders_faces})",
        [person_id] + face_ids,
    )
    db.ex(
        f"UPDATE faces SET person_id=?, match_status='confirmed', is_confirmed=1, match_score=1.0 WHERE id IN ({placeholders_faces})",
        [person_id] + face_ids,
    )
    if add_refs:
        quality_sorted = sorted(face_rows, key=lambda r: r["quality"] or 0, reverse=True)
        _add_refs_from_cluster(person_id, [r["face_id"] for r in quality_sorted], limit=6)
    db.ex(
        f"UPDATE clusters SET status='named', suggested_person_id=? WHERE id IN ({placeholders})",
        [person_id] + cluster_ids,
    )
    rebuild_photo_people(library_id)
    schedule_rematch(library_id)
    log.info("Assigned %d cluster(s) (%d face(s)) to person #%d in library #%d", len(cluster_ids), len(face_ids), person_id, library_id)
    return {"person_id": person_id, "faces": len(face_ids)}


def ignore_clusters(library_id: int, cluster_ids: list[int]) -> None:
    if not cluster_ids:
        return
    placeholders = ",".join("?" for _ in cluster_ids)
    db.ex(f"UPDATE clusters SET status='ignored' WHERE id IN ({placeholders})", cluster_ids)
    schedule_rematch(library_id)


def confirm_faces(library_id: int, face_ids: list[int], person_id: int) -> int:
    return assign_faces_to_person(face_ids, person_id, add_refs=True)


def reject_faces(library_id: int, face_ids: list[int]) -> None:
    if not face_ids:
        return
    placeholders = ",".join("?" for _ in face_ids)
    rows = db.q(f"SELECT id, person_id FROM faces WHERE id IN ({placeholders})", face_ids)
    with_person = [(r["id"], r["person_id"]) for r in rows if r["person_id"] is not None]
    without_person = [r["id"] for r in rows if r["person_id"] is None]
    if with_person:
        db.ex_many(
            "INSERT OR IGNORE INTO face_rejections (face_id, person_id) VALUES (?,?)",
            with_person,
        )
        marks = ",".join("?" for _ in with_person)
        db.ex(
            f"""UPDATE faces SET person_id=NULL, match_status='unassigned', is_confirmed=0,
                match_score=NULL, match_margin=NULL WHERE id IN ({marks})""",
            [fid for fid, _ in with_person],
        )
        db.ex(
            f"UPDATE people SET avatar_face_id=NULL WHERE avatar_face_id IN ({marks})",
            [fid for fid, _ in with_person],
        )
    if without_person:
        marks = ",".join("?" for _ in without_person)
        db.ex(
            f"UPDATE faces SET match_status='rejected', is_confirmed=0 WHERE id IN ({marks})",
            without_person,
        )
    rebuild_photo_people(library_id)


def face_review(library_id: int, limit: int = 200) -> list[dict]:
    return db.q(
        """SELECT f.*, p.id AS photo_id, pe.name AS candidate_name, pe.color AS candidate_color
           FROM faces f JOIN photos p ON p.id=f.photo_id
           LEFT JOIN people pe ON pe.id=f.person_id
           WHERE p.library_id=? AND f.match_status='review'
           ORDER BY f.quality DESC LIMIT ?""",
        (library_id, limit),
    )
