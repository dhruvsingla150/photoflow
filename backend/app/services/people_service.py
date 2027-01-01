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
from .taxonomy import (
    ensure_person_node,
    person_folder_mappings,
    remove_person_node,
    replace_person_in_rules,
    sync_shared_person_nodes,
)

log = logging.getLogger("photoflow.people")


def _analyzed_library_ids() -> list[int]:
    rows = db.q(
        """SELECT DISTINCT library_id FROM photos
           WHERE is_missing=0 AND (faces_analyzed=1 OR id IN (SELECT photo_id FROM faces))
           ORDER BY library_id"""
    )
    return [int(r["library_id"]) for r in rows]


def schedule_rematch(library_id: int | None = None, all_libraries: bool = False) -> None:
    from . import jobs

    targets: list[int] = []
    if library_id is not None:
        targets.append(int(library_id))
    if all_libraries or library_id is None:
        for lid in _analyzed_library_ids():
            if lid not in targets:
                targets.append(lid)
    for lid in targets:
        try:
            jobs.create_job(lid, "match", {})
        except Exception as exc:
            log.warning("could not schedule rematch for library #%d: %s", lid, exc)


def _next_color() -> str:
    count = db.scalar("SELECT COUNT(*) FROM people", default=0)
    return PERSON_COLORS[count % len(PERSON_COLORS)]


def create_person(
    library_id: int | None,
    name: str,
    color: str | None = None,
    threshold: float | None = None,
    priority: int = 0,
) -> dict:
    name = name.strip()
    if not name:
        raise ValueError("Name is required")
    existing = db.q1("SELECT * FROM people WHERE LOWER(name)=LOWER(?)", (name,))
    if existing:
        raise ValueError(f"A person named '{name}' already exists")
    prio = max(0, int(priority or 0))
    person_id = db.ex(
        "INSERT INTO people (library_id, name, color, threshold, priority) VALUES (?,?,?,?,?)",
        (library_id, name, color or _next_color(), threshold, prio),
    )
    if library_id is not None:
        ensure_person_node(library_id, person_id, name)
    sync_shared_person_nodes(person_id=person_id)
    log.info("Created person #%d '%s' (origin library=%s)", person_id, name, library_id)
    return get_person(person_id, library_id=library_id)


def person_cover_data(person: dict, library_id: int | None = None) -> dict:
    """Resolve face/reference covers and the preferred profile DP for a person."""
    person_id = person["id"]
    if library_id is not None:
        covers = [
            r["id"] for r in db.q(
                """SELECT f.id FROM faces f JOIN photos p ON p.id=f.photo_id
                   WHERE f.person_id=? AND f.match_status IN ('auto','confirmed')
                   AND p.is_missing=0 AND f.crop_path IS NOT NULL
                   ORDER BY (CASE WHEN p.library_id=? THEN 0 ELSE 1 END), f.quality DESC LIMIT 4""",
                (person_id, library_id),
            )
        ]
    else:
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


def get_person(person_id: int, library_id: int | None = None) -> dict:
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise ValueError("Person not found")
    total_photo_count = db.scalar(
        """SELECT COUNT(*) FROM photo_people pp JOIN photos p ON p.id=pp.photo_id
           WHERE pp.person_id=? AND p.is_missing=0""",
        (person_id,),
        default=0,
    )
    if library_id is not None:
        person["photo_count"] = db.scalar(
            """SELECT COUNT(*) FROM photo_people pp JOIN photos p ON p.id=pp.photo_id
               WHERE pp.person_id=? AND p.library_id=? AND p.is_missing=0""",
            (person_id, library_id),
            default=0,
        )
        person["review_face_count"] = db.scalar(
            """SELECT COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id
               WHERE f.person_id=? AND p.library_id=? AND p.is_missing=0 AND f.match_status='review'""",
            (person_id, library_id),
            default=0,
        )
        folder_lib_id = library_id
    else:
        person["photo_count"] = total_photo_count
        person["review_face_count"] = db.scalar(
            """SELECT COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id
               WHERE f.person_id=? AND p.is_missing=0 AND f.match_status='review'""",
            (person_id,),
            default=0,
        )
        folder_lib_id = person.get("library_id")
    person["total_photo_count"] = total_photo_count
    person["ref_count"] = db.scalar(
        "SELECT COUNT(*) FROM person_refs WHERE person_id=?", (person_id,), default=0
    )
    person.update(person_cover_data(person, library_id=library_id))
    person["mapped_folders"] = person_folder_mappings(folder_lib_id).get(person_id, []) if folder_lib_id else []
    return person


def list_people(library_id: int) -> list[dict]:
    people = db.q("SELECT * FROM people ORDER BY id")
    folder_map = person_folder_mappings(library_id)
    lib_counts = {
        int(r["person_id"]): int(r["n"])
        for r in db.q(
            """SELECT pp.person_id, COUNT(*) AS n FROM photo_people pp
               JOIN photos p ON p.id=pp.photo_id
               WHERE p.library_id=? AND p.is_missing=0
               GROUP BY pp.person_id""",
            (library_id,),
        )
    }
    total_counts = {
        int(r["person_id"]): int(r["n"])
        for r in db.q(
            """SELECT pp.person_id, COUNT(*) AS n FROM photo_people pp
               JOIN photos p ON p.id=pp.photo_id
               WHERE p.is_missing=0
               GROUP BY pp.person_id"""
        )
    }
    ref_counts = {
        int(r["person_id"]): int(r["n"])
        for r in db.q("SELECT person_id, COUNT(*) AS n FROM person_refs GROUP BY person_id")
    }
    review_counts = {
        int(r["person_id"]): int(r["n"])
        for r in db.q(
            """SELECT f.person_id, COUNT(*) AS n FROM faces f
               JOIN photos p ON p.id=f.photo_id
               WHERE p.library_id=? AND p.is_missing=0 AND f.match_status='review' AND f.person_id IS NOT NULL
               GROUP BY f.person_id""",
            (library_id,),
        )
    }
    for person in people:
        pid = int(person["id"])
        person["photo_count"] = lib_counts.get(pid, 0)
        person["total_photo_count"] = total_counts.get(pid, 0)
        person["ref_count"] = ref_counts.get(pid, 0)
        person.update(person_cover_data(person, library_id=library_id))
        person["review_face_count"] = review_counts.get(pid, 0)
        person["mapped_folders"] = folder_map.get(pid, [])
    people.sort(
        key=lambda p: (
            -int(p.get("priority") or 0),
            -p["photo_count"],
            -p["total_photo_count"],
            p["name"].lower(),
        )
    )
    return people


def set_people_priorities(items: list[dict], library_id: int | None = None) -> list[dict] | None:
    """Batch-update priority weights across people."""
    if items:
        with db.tx() as conn:
            for entry in items:
                pid = int(entry["person_id"])
                prio = max(0, int(entry.get("priority") or 0))
                conn.execute(
                    "UPDATE people SET priority=?, updated_at=datetime('now') WHERE id=?",
                    (prio, pid),
                )
        log.info("Updated priority weights for %d person(s) (library=%s)", len(items), library_id)
    if library_id is not None:
        return list_people(library_id)
    return None


def set_person_avatar(
    person_id: int,
    face_id: int | None = None,
    ref_id: int | None = None,
    library_id: int | None = None,
) -> dict:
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
    return get_person(person_id, library_id=library_id)


def update_person(person_id: int, fields: dict, library_id: int | None = None) -> dict:
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise ValueError("Person not found")
    allowed = {"name", "color", "threshold", "notes", "priority", "is_ignored"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return get_person(person_id, library_id=library_id)
    if "priority" in updates:
        updates["priority"] = max(0, int(updates["priority"] or 0))
    if "name" in updates:
        name = str(updates["name"]).strip()
        if not name:
            raise ValueError("Name cannot be empty")
        duplicate = db.q1(
            "SELECT id FROM people WHERE LOWER(name)=LOWER(?) AND id!=?",
            (name, person_id),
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
        db.ex(
            "UPDATE taxonomy_nodes SET name=? WHERE auto_person_id=?",
            (f"Solo – {updates['name']}", person_id),
        )
        if library_id is not None:
            ensure_person_node(library_id, person_id, updates["name"])
    if "threshold" in updates or "is_ignored" in updates:
        schedule_rematch(library_id, all_libraries=True)
    log.info("Updated person #%d (fields=%s, library=%s)", person_id, list(updates.keys()), library_id)
    return get_person(person_id, library_id=library_id)


def delete_person(person_id: int, library_id: int | None = None) -> None:
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        return
    affected_libs = [
        int(r["library_id"])
        for r in db.q(
            """SELECT DISTINCT p.library_id FROM photos p
               WHERE p.id IN (
                   SELECT photo_id FROM photo_people WHERE person_id=?
                   UNION
                   SELECT photo_id FROM faces WHERE person_id=?
               )""",
            (person_id, person_id),
        )
    ]
    ref_rows = db.q("SELECT ref_path FROM person_refs WHERE person_id=?", (person_id,))
    db.ex("UPDATE faces SET person_id=NULL, match_status='unassigned', is_confirmed=0 WHERE person_id=?", (person_id,))
    db.ex("UPDATE clusters SET suggested_person_id=NULL WHERE suggested_person_id=?", (person_id,))
    remove_person_node(None, person_id)
    db.ex("DELETE FROM people WHERE id=?", (person_id,))
    for row in ref_rows:
        _unlink_owned_ref(row["ref_path"])
    for lid in affected_libs:
        rebuild_photo_people(lid)
    schedule_rematch(library_id, all_libraries=True)
    log.info("Deleted person #%d '%s' (affected_libs=%s)", person_id, person["name"], affected_libs)


def merge_people(source_id: int, target_id: int, library_id: int | None = None) -> dict:
    if source_id == target_id:
        raise ValueError("Cannot merge a person into themselves")
    source = db.q1("SELECT * FROM people WHERE id=?", (source_id,))
    target = db.q1("SELECT * FROM people WHERE id=?", (target_id,))
    if not source or not target:
        raise ValueError("Both people must exist")
    affected_libs = [
        int(r["library_id"])
        for r in db.q(
            """SELECT DISTINCT p.library_id FROM photos p
               WHERE p.id IN (
                   SELECT photo_id FROM photo_people WHERE person_id IN (?,?)
                   UNION
                   SELECT photo_id FROM faces WHERE person_id IN (?,?)
               )""",
            (source_id, target_id, source_id, target_id),
        )
    ]
    db.ex("UPDATE person_refs SET person_id=? WHERE person_id=?", (target_id, source_id))
    db.ex(
        "UPDATE faces SET person_id=?, is_confirmed=1, match_status='confirmed' WHERE person_id=? AND match_status != 'rejected'",
        (target_id, source_id),
    )
    db.ex(
        "UPDATE faces SET person_id=NULL, is_confirmed=0 WHERE person_id=? AND match_status='rejected'",
        (source_id,),
    )
    db.ex("UPDATE clusters SET suggested_person_id=? WHERE suggested_person_id=?", (target_id, source_id))
    if not target.get("avatar_face_id") and not target.get("avatar_ref_id"):
        if source.get("avatar_face_id") or source.get("avatar_ref_id"):
            db.ex(
                "UPDATE people SET avatar_face_id=?, avatar_ref_id=? WHERE id=?",
                (source.get("avatar_face_id"), source.get("avatar_ref_id"), target_id),
            )
    best_priority = max(int(target.get("priority") or 0), int(source.get("priority") or 0))
    if best_priority != int(target.get("priority") or 0):
        db.ex("UPDATE people SET priority=? WHERE id=?", (best_priority, target_id))
    db.ex("DELETE FROM face_rejections WHERE person_id=?", (source_id,))
    remove_person_node(None, source_id)
    replace_person_in_rules(source_id, target_id)
    db.ex("DELETE FROM people WHERE id=?", (source_id,))
    db.ex(
        "UPDATE taxonomy_nodes SET name=? WHERE auto_person_id=?",
        (f"Solo – {target['name']}", target_id),
    )
    for lid in affected_libs:
        rebuild_photo_people(lid)
    schedule_rematch(library_id, all_libraries=True)
    log.info("Merged person #%d ('%s') into #%d ('%s')", source_id, source["name"], target_id, target["name"])
    return get_person(target_id, library_id=library_id)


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


def remove_reference(person_id: int, ref_id: int, library_id: int | None = None) -> dict:
    ref = db.q1("SELECT * FROM person_refs WHERE id=? AND person_id=?", (ref_id, person_id))
    if not ref:
        raise ValueError("Reference not found")
    db.ex("UPDATE people SET avatar_ref_id=NULL WHERE id=? AND avatar_ref_id=?", (person_id, ref_id))
    db.ex("DELETE FROM person_refs WHERE id=?", (ref_id,))
    _unlink_owned_ref(ref["ref_path"])
    schedule_rematch(library_id, all_libraries=True)
    log.info("Removed reference #%d from person #%d", ref_id, person_id)
    return {"ok": True}


def list_references(person_id: int) -> list[dict]:
    return db.q("SELECT * FROM person_refs WHERE person_id=? ORDER BY id", (person_id,))


def assign_faces_to_person(
    face_ids: list[int],
    person_id: int,
    add_refs: bool = True,
    library_id: int | None = None,
    all_libraries: bool | None = None,
    rematch: bool = True,
) -> int:
    if not face_ids:
        return 0
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise ValueError("Person not found")
    placeholders = ",".join("?" for _ in face_ids)
    affected_libs = [
        int(r["library_id"])
        for r in db.q(
            f"""SELECT DISTINCT p.library_id FROM faces f JOIN photos p ON p.id=f.photo_id
                WHERE f.id IN ({placeholders})""",
            face_ids,
        )
    ]
    db.ex(
        f"DELETE FROM face_rejections WHERE person_id=? AND face_id IN ({placeholders})",
        [person_id] + face_ids,
    )
    db.ex(
        f"""UPDATE faces SET person_id=?, match_status='confirmed', is_confirmed=1,
            match_score=1.0 WHERE id IN ({placeholders})""",
        [person_id] + face_ids,
    )
    added_refs = 0
    if add_refs:
        added_refs = _add_refs_from_cluster(person_id, face_ids, limit=5)
    for lid in affected_libs:
        rebuild_photo_people(lid)
    primary_lib = library_id if library_id is not None else (affected_libs[0] if affected_libs else None)
    if rematch:
        schedule_rematch(primary_lib, all_libraries=(add_refs if all_libraries is None else all_libraries))
    log.info(
        "Confirmed %d face(s) -> person #%d '%s' (added_refs=%d, library=%s, rematch=%s)",
        len(face_ids), person_id, person["name"], added_refs, primary_lib, rematch,
    )
    return len(face_ids)


def assign_clusters(library_id: int, cluster_ids: list[int], person_id: int | None = None,
                    new_name: str | None = None, add_refs: bool = True) -> dict:
    if not cluster_ids:
        raise ValueError("Select at least one cluster")
    person = None
    if person_id:
        person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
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
    # Never overwrite faces already manually confirmed as a different person
    db.ex(
        f"""UPDATE faces SET person_id=?, match_status='confirmed', is_confirmed=1, match_score=1.0
            WHERE id IN ({placeholders_faces}) AND (match_status != 'confirmed' OR person_id IS NULL OR person_id=?)""",
        [person_id] + face_ids + [person_id],
    )
    if add_refs:
        quality_sorted = sorted(face_rows, key=lambda r: r["quality"] or 0, reverse=True)
        _add_refs_from_cluster(person_id, [r["face_id"] for r in quality_sorted], limit=6)
    db.ex(
        f"UPDATE clusters SET status='named', suggested_person_id=? WHERE id IN ({placeholders})",
        [person_id] + cluster_ids,
    )
    rebuild_photo_people(library_id)
    schedule_rematch(library_id, all_libraries=add_refs)
    log.info("Assigned %d cluster(s) (%d face(s)) to person #%d in library #%d", len(cluster_ids), len(face_ids), person_id, library_id)
    return {"person_id": person_id, "faces": len(face_ids)}


def ignore_clusters(library_id: int, cluster_ids: list[int]) -> None:
    if not cluster_ids:
        return
    placeholders = ",".join("?" for _ in cluster_ids)
    db.ex(f"UPDATE clusters SET status='ignored' WHERE id IN ({placeholders})", cluster_ids)
    schedule_rematch(library_id)
    log.info("Ignored %d cluster(s) in library #%d", len(cluster_ids), library_id)


def confirm_faces(library_id: int, face_ids: list[int], person_id: int) -> int:
    return assign_faces_to_person(face_ids, person_id, add_refs=True)


def reject_faces(library_id: int, face_ids: list[int], rematch: bool = False) -> None:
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
    if rematch and with_person:
        schedule_rematch(library_id, all_libraries=False)
    log.info(
        "Rejected %d face(s) in library #%d (negative_feedback=%d, marked_rejected=%d, rematch=%s)",
        len(face_ids), library_id, len(with_person), len(without_person), bool(rematch and with_person),
    )


def _status_counts(library_id: int) -> dict[str, int]:
    counts = {"auto": 0, "review": 0, "confirmed": 0, "rejected": 0, "unassigned": 0}
    for row in db.q(
        """SELECT f.match_status, COUNT(*) AS n FROM faces f
           JOIN photos p ON p.id=f.photo_id
           WHERE p.library_id=? AND p.is_missing=0
           GROUP BY f.match_status""",
        (library_id,),
    ):
        status = row["match_status"]
        if status in counts:
            counts[status] = int(row["n"])
    return counts


def rescore_library_feedback(library_id: int) -> dict:
    """Re-run active-library matching synchronously with confirmed/rejected feedback."""
    from . import jobs

    before = _status_counts(library_id)
    match_stats = jobs.run_sync_match(library_id)
    after = _status_counts(library_id)
    promoted = max(0, after["auto"] - before["auto"])
    review_cleared = max(0, before["review"] - after["review"])
    updated_faces = int(match_stats.get("updated_faces", 0))
    log.info(
        "Rescore with feedback for library #%d: auto %d->%d (+%d), review %d->%d (cleared=%d), updated=%d",
        library_id,
        before["auto"],
        after["auto"],
        promoted,
        before["review"],
        after["review"],
        review_cleared,
        updated_faces,
    )
    return {
        "ok": True,
        "before": before,
        "after": after,
        "promoted": promoted,
        "review_cleared": review_cleared,
        "review_remaining": after["review"],
        "updated_faces": updated_faces,
    }


def face_review(library_id: int, limit: int = 200) -> list[dict]:
    return db.q(
        """SELECT f.*, p.id AS photo_id, pe.name AS candidate_name, pe.color AS candidate_color
           FROM faces f JOIN photos p ON p.id=f.photo_id
           LEFT JOIN people pe ON pe.id=f.person_id
           WHERE p.library_id=? AND f.match_status='review'
           ORDER BY f.quality DESC LIMIT ?""",
        (library_id, limit),
    )
