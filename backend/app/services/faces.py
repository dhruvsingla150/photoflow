"""Face extraction and body detection stages."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import db
from ..config import FACE_DIR
from ..ml.face import get_face_engine
from ..ml.yolo import get_person_detector
from .images import load_image_rgb, save_jpeg
from .scanner import library_settings

log = logging.getLogger("photoflow.faces")


def _embedding_bytes(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _copy_faces(src_photo_id: int, dst_photo_id: int) -> int:
    faces = db.q("SELECT * FROM faces WHERE photo_id=? ORDER BY id", (src_photo_id,))
    for face in faces:
        crop_src = face["crop_path"]
        crop_dst = None
        if crop_src:
            src = Path(crop_src)
            if src.exists():
                dest = FACE_DIR / str(dst_photo_id) / f"face_{face['id']}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with Image.open(src) as crop_img:
                        crop_img.convert("RGB").save(dest, "JPEG", quality=88)
                    crop_dst = str(dest)
                except Exception:
                    crop_dst = None
        db.ex(
            """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, blur, size_px, kps_json,
               embedding, person_id, match_score, match_margin, match_status, is_confirmed, crop_path)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                dst_photo_id, face["x1"], face["y1"], face["x2"], face["y2"], face["det_score"],
                face["quality"], face["blur"], face["size_px"], face["kps_json"], face["embedding"],
                face["person_id"], face["match_score"], face["match_margin"], face["match_status"],
                face["is_confirmed"], crop_dst,
            ),
        )
    return len(faces)


def run_faces(ctx, library_id: int, start: float = 0.0, end: float = 1.0) -> dict:
    t0 = time.monotonic()
    settings = library_settings(library_id)
    mode = settings.get("analysis_mode", "thorough")
    det_thresh = float(settings.get("det_thresh", 0.5))
    ctx.set_band(start, end)
    ctx.stage("faces", "Loading face model", start)
    engine = get_face_engine()
    ctx.message(f"Face engine ready on {engine.provider} · mode: {mode}")

    rows = db.q(
        """SELECT id, path, sha256, filename FROM photos
           WHERE library_id=? AND faces_analyzed=0 AND is_missing=0 AND analysis_status != 'error'
           ORDER BY id""",
        (library_id,),
    )
    total = len(rows)
    log.info("Face detection starting for library #%d: %d photo(s) pending (mode=%s, det_thresh=%.2f)", library_id, total, mode, det_thresh)
    ctx.set_total(total)
    ctx.progress(0, total, f"Detecting faces · 0/{total:,}")

    analyzed_sha: dict[str, int] = {}
    for r in db.q(
        """SELECT id, sha256 FROM photos WHERE library_id=? AND faces_analyzed=1
           AND sha256 IS NOT NULL AND face_count > 0 ORDER BY id""",
        (library_id,),
    ):
        analyzed_sha.setdefault(r["sha256"], r["id"])

    processed = detected = copied = failures = 0
    for row in rows:
        ctx.check_cancel()
        processed += 1
        photo_id = row["id"]
        sha = row["sha256"]
        if sha and sha in analyzed_sha:
            src_id = analyzed_sha[sha]
            n = _copy_faces(src_id, photo_id)
            src = db.q1("SELECT face_count, top_face_quality FROM photos WHERE id=?", (src_id,))
            db.ex(
                "UPDATE photos SET face_count=?, top_face_quality=?, faces_analyzed=1, updated_at=datetime('now') WHERE id=?",
                (src["face_count"], src["top_face_quality"], photo_id),
            )
            copied += n
        else:
            img = None
            try:
                img_rgb = load_image_rgb(Path(row["path"]))
                img = cv2.cvtColor(np.asarray(img_rgb), cv2.COLOR_RGB2BGR)
                img_rgb.close()
                dets = [d for d in engine.detect(img, mode=mode, det_thresh=det_thresh) if d.embedding is not None and d.crop is not None]
                db.ex("DELETE FROM faces WHERE photo_id=?", (photo_id,))
                face_dir = FACE_DIR / str(photo_id)
                face_dir.mkdir(parents=True, exist_ok=True)
                top_quality = 0.0
                for idx, det in enumerate(dets):
                    crop_dest = face_dir / f"f{idx:03d}.jpg"
                    save_jpeg(_bgr_to_rgb(det.crop), crop_dest, quality=88)
                    x1, y1, x2, y2 = [float(v) for v in det.bbox]
                    kps = det.kps.tolist() if det.kps is not None else None
                    db.ex(
                        """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, blur, size_px,
                           kps_json, embedding, crop_path) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            photo_id, x1, y1, x2, y2, float(det.det_score), float(det.quality),
                            float(det.blur), float(det.size_px), db.dumps(kps) if kps else None,
                            _embedding_bytes(det.embedding), str(crop_dest),
                        ),
                    )
                    top_quality = max(top_quality, float(det.quality))
                db.ex(
                    """UPDATE photos SET face_count=?, top_face_quality=?, faces_analyzed=1,
                       updated_at=datetime('now') WHERE id=?""",
                    (len(dets), top_quality, photo_id),
                )
                detected += len(dets)
                if sha:
                    analyzed_sha[sha] = photo_id
            except Exception as exc:
                failures += 1
                log.warning("face analysis failed for %s: %s", row["path"], exc)
                db.ex(
                    """UPDATE photos SET faces_analyzed=1, analysis_status='error', error=?,
                       updated_at=datetime('now') WHERE id=?""",
                    (str(exc)[:500], photo_id),
                )
        if processed % 10 == 0 or processed == total:
            ctx.progress(processed, total, f"Detecting faces · {processed:,}/{total:,} · {detected:,} faces")

    remaining = db.scalar(
        "SELECT COUNT(*) FROM photos WHERE library_id=? AND is_missing=0 AND analysis_status!='error' AND faces_analyzed=0",
        (library_id,),
        default=0,
    )
    ctx.progress(total, total, f"Faces done · {detected:,} new faces")
    log.info(
        "Face pass complete for library #%d in %.2fs: photos=%d, detected=%d, copied=%d, failures=%d, remaining=%d",
        library_id,
        time.monotonic() - t0,
        total,
        detected,
        copied,
        failures,
        remaining,
    )
    return {"photos": total, "faces": detected, "copied": copied, "failures": failures, "remaining": remaining}


def _bgr_to_rgb(img: np.ndarray):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def run_bodies(ctx, library_id: int, start: float = 0.0, end: float = 1.0) -> dict:
    t0 = time.monotonic()
    settings = library_settings(library_id)
    if not settings.get("body_detection", True):
        log.info("Body pass skipped for library #%d (disabled in settings)", library_id)
        return {"skipped": True}
    ctx.set_band(start, end)
    ctx.stage("bodies", "Loading person detector", start)
    detector = get_person_detector()

    rows = db.q(
        """SELECT id, path, sha256 FROM photos
           WHERE library_id=? AND faces_analyzed=1 AND bodies_analyzed=0 AND face_count=0
           AND is_missing=0 AND analysis_status != 'error' ORDER BY id""",
        (library_id,),
    )
    total = len(rows)
    log.info("Body detection starting for library #%d: %d faceless photo(s)", library_id, total)
    ctx.set_total(total)
    ctx.progress(0, total, f"Looking for people without visible faces · 0/{total:,}")
    known: dict[str, tuple[int, float]] = {}
    for r in db.q(
        """SELECT id, sha256, body_count FROM photos
           WHERE library_id=? AND bodies_analyzed=1 AND sha256 IS NOT NULL ORDER BY id""",
        (library_id,),
    ):
        known.setdefault(r["sha256"], (r["body_count"], r["id"]))
    processed = bodies = 0
    for row in rows:
        ctx.check_cancel()
        processed += 1
        photo_id = row["id"]
        sha = row["sha256"]
        body_count = 0
        if sha and sha in known:
            body_count = known[sha][0]
        else:
            try:
                img_rgb = load_image_rgb(Path(row["path"]), max_side=1024)
                img = cv2.cvtColor(np.asarray(img_rgb), cv2.COLOR_RGB2BGR)
                img_rgb.close()
                people = detector.detect(img)
                body_count = len(people)
            except Exception as exc:
                log.warning("body detection failed for %s: %s", row["path"], exc)
                body_count = 0
            if sha:
                known[sha] = (body_count, photo_id)
        db.ex(
            "UPDATE photos SET body_count=?, bodies_analyzed=1, updated_at=datetime('now') WHERE id=?",
            (body_count, photo_id),
        )
        bodies += body_count
        if processed % 10 == 0 or processed == total:
            ctx.progress(processed, total, f"Detecting bodies · {processed:,}/{total:,}")
    ctx.progress(total, total, f"Body pass done · {bodies:,} bodies")
    log.info("Body pass complete for library #%d in %.2fs: photos=%d, bodies=%d", library_id, time.monotonic() - t0, total, bodies)
    return {"photos": total, "bodies": bodies}
