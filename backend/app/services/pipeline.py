"""Job orchestration for scanning, analysis, organizing and undo."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from .. import db
from . import duplicates, taxonomy
from .albums import get_stats
from .clustering import run_clustering
from .faces import run_bodies, run_faces
from .matching import run_matching
from .scanner import scan_library
from .semantics import apply_categories, run_semantics, seed_categories

log = logging.getLogger("photoflow.pipeline")


def _prepare_library(library_id: int) -> dict:
    lib = db.q1("SELECT * FROM libraries WHERE id=?", (library_id,))
    if not lib:
        raise ValueError("Library not found")
    seed_categories(library_id)
    taxonomy.seed_taxonomy(library_id)
    return lib


def _touch_analyzed(library_id: int) -> None:
    db.ex(
        "UPDATE libraries SET last_analyzed_at=?, updated_at=datetime('now') WHERE id=?",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), library_id),
    )


def _release_torch_cache() -> None:
    try:
        from ..ml.face import unload_face_engine
        from ..ml.yolo import unload_person_detector

        unload_face_engine()
        unload_person_detector()
    except Exception as exc:
        log.debug("Failed unloading face/YOLO models: %s", exc)
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            log.debug("Cleared CUDA cache between pipeline stages")
    except Exception as exc:
        log.debug("Failed clearing CUDA cache: %s", exc)


def run_past(ctx, library_id: int) -> dict:
    """Fast face-only pipeline matching the original Thailand/WhatsApp scripts (no YOLO/SigLIP)."""
    t0 = time.monotonic()
    log.info("Starting Past mode analysis pipeline for library #%d", library_id)
    _prepare_library(library_id)
    ctx.set_band(0.0, 0.04)
    scan_library(ctx, library_id, lightweight=True)
    run_faces(ctx, library_id, 0.04, 0.86, mode_override="past")
    run_clustering(ctx, library_id, 0.86, 0.93)
    run_matching(ctx, library_id, 0.93, 1.00)
    _release_torch_cache()
    _touch_analyzed(library_id)
    stats = get_stats(library_id)
    log.info("Past mode pipeline complete for library #%d in %.2fs", library_id, time.monotonic() - t0)
    return stats


def run_full(ctx, library_id: int) -> dict:
    t0 = time.monotonic()
    log.info("Starting full analysis pipeline for library #%d", library_id)
    _prepare_library(library_id)
    ctx.set_band(0.0, 0.12)
    scan_library(ctx, library_id)
    run_faces(ctx, library_id, 0.12, 0.50)
    run_clustering(ctx, library_id, 0.50, 0.56)
    run_matching(ctx, library_id, 0.56, 0.62)
    run_bodies(ctx, library_id, 0.62, 0.70)
    _release_torch_cache()
    run_semantics(ctx, library_id, 0.70, 0.90)
    _release_torch_cache()
    duplicates.compute_duplicates(ctx, library_id, 0.90, 0.97)
    ctx.set_band(0.97, 1.0)
    ctx.stage("tags", "Applying semantic tags", 0.97)
    apply_categories(library_id)
    _touch_analyzed(library_id)
    stats = get_stats(library_id)
    log.info("Full pipeline complete for library #%d in %.2fs", library_id, time.monotonic() - t0)
    return stats


def run_kind(ctx, kind: str, library_id: int | None, meta: dict | None = None) -> dict:
    meta = meta or {}
    if kind == "analyze":
        if not library_id:
            raise ValueError("library_id required")
        mode = meta.get("mode", "full")
        _prepare_library(library_id)
        if mode == "past":
            return run_past(ctx, library_id)
        if mode == "full":
            return run_full(ctx, library_id)
        if mode == "scan":
            ctx.set_band(0.0, 1.0)
            return scan_library(ctx, library_id)
        if mode == "faces":
            settings = db.loads(
                (db.q1("SELECT settings_json FROM libraries WHERE id=?", (library_id,)) or {}).get("settings_json"),
                {},
            ) or {}
            is_past = settings.get("analysis_mode") == "past"
            if is_past:
                ctx.set_band(0.0, 0.06)
                scan_library(ctx, library_id, lightweight=True)
                run_faces(ctx, library_id, 0.06, 0.78, mode_override="past")
                run_clustering(ctx, library_id, 0.78, 0.89)
                run_matching(ctx, library_id, 0.89, 1.0)
            else:
                ctx.set_band(0.0, 0.08)
                scan_library(ctx, library_id)
                run_faces(ctx, library_id, 0.08, 0.65)
                run_bodies(ctx, library_id, 0.65, 0.75)
                run_clustering(ctx, library_id, 0.75, 0.88)
                run_matching(ctx, library_id, 0.88, 1.0)
            _touch_analyzed(library_id)
            return {"ok": True}
        if mode == "exact_duplicates":
            ctx.set_band(0.0, 0.40)
            scan_library(ctx, library_id, lightweight=True)
            return duplicates.compute_exact_duplicates(ctx, library_id, 0.40, 1.0)
        if mode == "semantics":
            run_semantics(ctx, library_id, 0.0, 0.9)
            ctx.set_band(0.9, 1.0)
            apply_categories(library_id)
            _touch_analyzed(library_id)
            return {"ok": True}
        if mode == "duplicates":
            ctx.set_band(0.0, 0.65)
            scan_library(ctx, library_id)
            return duplicates.compute_duplicates(ctx, library_id, 0.65, 1.0)
        if mode == "clusters":
            run_clustering(ctx, library_id, 0.0, 0.8)
            run_matching(ctx, library_id, 0.8, 1.0)
            return {"ok": True}
        if mode == "match":
            return run_matching(ctx, library_id, 0.0, 1.0)
        if mode == "tags":
            ctx.set_band(0.0, 1.0)
            ctx.stage("tags", "Applying semantic tags", 0.0)
            counts = apply_categories(library_id)
            ctx.overall(1.0, "Tags applied")
            return {"counts": counts}
        raise ValueError(f"Unknown analyze mode: {mode}")
    if kind == "organize":
        if not library_id:
            raise ValueError("library_id required")
        return taxonomy.move_files(ctx, library_id, meta)
    if kind == "duplicates_move":
        if not library_id:
            raise ValueError("library_id required")
        return duplicates.move_rejected_duplicates(ctx, library_id, meta)
    if kind == "undo":
        if not library_id:
            raise ValueError("library_id required")
        return taxonomy.undo_batch(ctx, library_id, meta)
    if kind == "match":
        if not library_id:
            raise ValueError("library_id required")
        return run_matching(ctx, library_id, 0.0, 1.0)
    raise ValueError(f"Unknown job kind: {kind}")


def reset_library(library_id: int, scope: str = "analysis", clear_people: bool = False) -> dict:
    """Safely clear analysis state and/or scanned photo index without touching disk files."""
    if scope not in ("analysis", "photos", "all"):
        raise ValueError(f"Unknown reset scope: {scope}")
    lib = db.q1("SELECT * FROM libraries WHERE id=?", (library_id,))
    if not lib:
        raise ValueError("Library not found")

    from . import jobs

    if not jobs.wait_for_library_idle(library_id, timeout=4.0):
        raise ValueError("A background job is still stopping. Wait a moment and try reset again.")

    ref_paths_to_unlink: list[str] = []
    with db.tx() as conn:
        if scope == "analysis":
            conn.execute("DELETE FROM faces WHERE photo_id IN (SELECT id FROM photos WHERE library_id=?)", (library_id,))
            conn.execute("DELETE FROM clusters WHERE library_id=?", (library_id,))
            conn.execute("DELETE FROM photo_tags WHERE photo_id IN (SELECT id FROM photos WHERE library_id=?)", (library_id,))
            conn.execute("DELETE FROM photo_people WHERE photo_id IN (SELECT id FROM photos WHERE library_id=?)", (library_id,))
            conn.execute("DELETE FROM duplicate_groups WHERE library_id=?", (library_id,))
            conn.execute(
                """UPDATE photos SET
                   faces_analyzed=0, bodies_analyzed=0, clip_analyzed=0,
                   clip_embedding=NULL, clip_model=NULL,
                   face_count=0, body_count=0, unknown_face_count=0, recognized_count=0,
                   top_face_quality=NULL, duplicate_group_id=NULL, dupe_status=NULL,
                   error=NULL, analysis_status=CASE WHEN analysis_status='error' THEN 'indexed' ELSE analysis_status END,
                   updated_at=datetime('now')
                   WHERE library_id=?""",
                (library_id,),
            )
            conn.execute(
                "UPDATE libraries SET status='new', last_analyzed_at=NULL, updated_at=datetime('now') WHERE id=?",
                (library_id,),
            )
        else:
            conn.execute("DELETE FROM photos WHERE library_id=?", (library_id,))
            conn.execute("DELETE FROM clusters WHERE library_id=?", (library_id,))
            conn.execute("DELETE FROM duplicate_groups WHERE library_id=?", (library_id,))
            conn.execute("DELETE FROM ignored_files WHERE library_id=?", (library_id,))
            conn.execute("DELETE FROM move_batches WHERE library_id=?", (library_id,))
            conn.execute(
                "UPDATE libraries SET status='new', excluded_json='{}', last_analyzed_at=NULL, updated_at=datetime('now') WHERE id=?",
                (library_id,),
            )

        if clear_people or scope == "all":
            conn.execute("DELETE FROM taxonomy_nodes WHERE library_id=? AND auto_person_id IS NOT NULL", (library_id,))
            candidates = conn.execute(
                """SELECT id FROM people WHERE library_id=?
                   AND id NOT IN (
                       SELECT DISTINCT pp.person_id FROM photo_people pp
                       JOIN photos p ON p.id=pp.photo_id WHERE p.library_id != ?
                   )
                   AND id NOT IN (
                       SELECT DISTINCT f.person_id FROM faces f
                       JOIN photos p ON p.id=f.photo_id WHERE f.person_id IS NOT NULL AND p.library_id != ?
                   )
                   AND id NOT IN (
                       SELECT DISTINCT auto_person_id FROM taxonomy_nodes
                       WHERE auto_person_id IS NOT NULL AND library_id != ?
                   )""",
                (library_id, library_id, library_id, library_id),
            ).fetchall()
            for cand in candidates:
                pid = int(cand["id"])
                for r in conn.execute("SELECT ref_path FROM person_refs WHERE person_id=?", (pid,)).fetchall():
                    if r["ref_path"]:
                        ref_paths_to_unlink.append(r["ref_path"])
                conn.execute("DELETE FROM people WHERE id=?", (pid,))

        conn.execute(
            "UPDATE people SET avatar_face_id=NULL WHERE avatar_face_id IS NOT NULL AND avatar_face_id NOT IN (SELECT id FROM faces)"
        )

        if scope == "all":
            conn.execute("DELETE FROM categories WHERE library_id=?", (library_id,))
            conn.execute("DELETE FROM taxonomy_nodes WHERE library_id=?", (library_id,))
            settings = db.loads(lib["settings_json"], {})
            if isinstance(settings, dict) and "taxonomy_customized" in settings:
                settings.pop("taxonomy_customized", None)
                conn.execute("UPDATE libraries SET settings_json=? WHERE id=?", (db.dumps(settings), library_id))

    if ref_paths_to_unlink:
        from .people_service import _unlink_owned_ref

        for ref_path in ref_paths_to_unlink:
            _unlink_owned_ref(ref_path)

    if scope == "all":
        seed_categories(library_id)
        taxonomy.seed_taxonomy(library_id, force=True)

    log.info("Reset library #%d cleanly (scope=%s, clear_people=%s)", library_id, scope, clear_people or scope == "all")
    return {"ok": True, "scope": scope, "files_untouched": True}
