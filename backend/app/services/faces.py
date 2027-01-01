"""Face extraction and body detection stages."""
from __future__ import annotations

import hashlib
import logging
import queue
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import db
from ..config import FACE_DIR, FAST_FACE_MAX_SIDE, PAST_FACE_DET_SIZE, PAST_FACE_MAX_SIDE
from ..ml.face import get_face_engine, prepare_scrfd_input
from ..ml.yolo import get_person_detector
from .images import load_face_bgr, load_image_rgb
from .scanner import library_settings

log = logging.getLogger("photoflow.faces")


def _embedding_bytes(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _file_sha256(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _copy_faces(conn, src_photo_id: int, dst_photo_id: int) -> int:
    faces = conn.execute("SELECT * FROM faces WHERE photo_id=? ORDER BY id", (src_photo_id,)).fetchall()
    for face in faces:
        crop_src = face["crop_path"]
        crop_dst = None
        if crop_src:
            src = Path(crop_src)
            if src.exists():
                dest = FACE_DIR / str(dst_photo_id) / f"face_{face['id']}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(src, dest)
                    crop_dst = str(dest)
                except Exception:
                    crop_dst = None
        conn.execute(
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


def _iter_prefetched_faces(
    rows: list[dict],
    max_side: int | None,
    stop_event: threading.Event,
    workers: int = 4,
    buf_size: int = 24,
    prep_fn=None,
):
    """Yield (row, img_bgr, scale, prep, decode_err) with bounded-RAM background decoding."""
    if not rows:
        return
    in_q: queue.Queue = queue.Queue()
    out_q: queue.Queue = queue.Queue(maxsize=buf_size)
    for row in rows:
        in_q.put(row)

    def _put(item) -> bool:
        while not stop_event.is_set():
            try:
                out_q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _worker() -> None:
        while not stop_event.is_set():
            try:
                row = in_q.get_nowait()
            except queue.Empty:
                return
            try:
                known_wh = (row.get("width"), row.get("height"))
                img, scale = load_face_bgr(Path(row["path"]), max_side=max_side, known_size=known_wh)
                prep = prep_fn(img) if prep_fn is not None else None
                if not _put((row, img, scale, prep, None)):
                    return
            except Exception as exc:
                if not _put((row, None, 1.0, None, exc)):
                    return

    n_workers = min(workers, len(rows))
    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()

    try:
        for _ in range(len(rows)):
            while True:
                if stop_event.is_set():
                    return
                try:
                    item = out_q.get(timeout=0.1)
                    break
                except queue.Empty:
                    continue
            yield item
    finally:
        stop_event.set()
        while not out_q.empty():
            try:
                out_q.get_nowait()
            except queue.Empty:
                break
        for t in threads:
            t.join(timeout=1.0)


def _save_face_crop_bgr(crop_bgr: np.ndarray, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if ok:
        dest.write_bytes(buf.tobytes())
    else:
        Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).save(dest, "JPEG", quality=88)


def run_faces(
    ctx,
    library_id: int,
    start: float = 0.0,
    end: float = 1.0,
    mode_override: str | None = None,
) -> dict:
    t0 = time.monotonic()
    settings = library_settings(library_id)
    mode = mode_override or settings.get("analysis_mode", "past")
    det_thresh = float(settings.get("det_thresh", 0.5))
    max_side = (
        PAST_FACE_MAX_SIDE if mode == "past"
        else (FAST_FACE_MAX_SIDE if mode == "fast" else None)
    )
    ctx.set_band(start, end)
    ctx.stage("faces", "Loading face model", start)
    engine = get_face_engine()
    ctx.message(f"Face engine ready on {engine.provider} · mode: {mode}")

    rows = db.q(
        """SELECT id, path, sha256, filename, width, height, size FROM photos
           WHERE library_id=? AND faces_analyzed=0 AND is_missing=0 AND analysis_status != 'error'
           ORDER BY id""",
        (library_id,),
    )
    total = len(rows)
    log.info(
        "Face detection starting for library #%d: %d photo(s) pending (mode=%s, max_side=%s, det_thresh=%.2f)",
        library_id, total, mode, max_side or "full", det_thresh,
    )
    ctx.set_total(total)
    ctx.progress(0, total, f"Detecting faces · 0/{total:,}")

    dup_sizes = {
        int(r["size"])
        for r in db.q(
            "SELECT size FROM photos WHERE library_id=? AND is_missing=0 AND size > 0 GROUP BY size HAVING COUNT(*) > 1",
            (library_id,),
        )
    }

    analyzed_sha: dict[str, int] = {}
    for r in db.q(
        """SELECT id, path, sha256, size FROM photos
           WHERE library_id=? AND faces_analyzed=1 AND is_missing=0 AND analysis_status!='error'
           ORDER BY id""",
        (library_id,),
    ):
        sha = r["sha256"]
        if not sha and int(r["size"] or 0) in dup_sizes:
            sha = _file_sha256(Path(r["path"]))
        if sha:
            analyzed_sha.setdefault(sha, int(r["id"]))

    # Partition pending rows cleanly so exact byte-identical files never run redundant inference.
    seen_shas = set(analyzed_sha.keys())
    infer_rows: list[dict] = []
    dup_rows: list[dict] = []
    if dup_sizes:
        colliding = [r for r in rows if not r.get("sha256") and int(r.get("size") or 0) in dup_sizes]
        if colliding:
            with ThreadPoolExecutor(max_workers=min(4, len(colliding)), thread_name_prefix="photoflow-sha") as sha_pool:
                for row, sha in zip(colliding, sha_pool.map(lambda r: _file_sha256(Path(r["path"])), colliding)):
                    if sha:
                        row["_fast_sha"] = sha
    for row in rows:
        sha = row.get("sha256") or row.get("_fast_sha")
        if sha:
            if sha in seen_shas:
                dup_rows.append(row)
                continue
            seen_shas.add(sha)
        infer_rows.append(row)

    processed = detected = copied = failures = 0
    prefetch_stop = threading.Event()
    commit_stop = threading.Event()
    last_log = time.monotonic()
    can_batch = mode == "past" and hasattr(engine, "detect_batch")
    cuda_active = bool(getattr(engine, "cuda_active", False))
    has_async_gpu = bool(
        can_batch
        and cuda_active
        and getattr(engine, "batched_det_session", None) is not None
        and hasattr(engine, "finish_deferred_crop_metrics")
    )
    batch_size = (24 if cuda_active else 16) if can_batch else 1
    prefetch_workers = 8 if cuda_active else 4
    prefetch_buf = 48 if cuda_active else 24
    prep_fn = (
        (lambda im: prepare_scrfd_input(im, (PAST_FACE_DET_SIZE, PAST_FACE_DET_SIZE)))
        if has_async_gpu
        else None
    )
    crop_pool = ThreadPoolExecutor(
        max_workers=4 if cuda_active else 2,
        thread_name_prefix="photoflow-crop",
    )
    crop_futures = []

    def _finish_and_save_crop(det, crop_dest: Path) -> None:
        if det.crop is None and hasattr(engine, "finish_deferred_crop_metrics"):
            engine.finish_deferred_crop_metrics(det)
        if det.crop is not None:
            _save_face_crop_bgr(det.crop, crop_dest)

    def _commit_photo_results(items: list[tuple[dict, list, float, Exception | None]]) -> None:
        nonlocal detected, failures
        if not items:
            return
        if has_async_gpu:
            # Compute deferred Laplacian blur, quality, and 256px crops in parallel off the GPU thread.
            deferred = [det for _row, dets, _scale, err in items if err is None for det in dets if det.crop is None]
            if deferred:
                if len(deferred) == 1:
                    engine.finish_deferred_crop_metrics(deferred[0])
                else:
                    list(crop_pool.map(engine.finish_deferred_crop_metrics, deferred))
        with db.tx() as conn:
            for row, dets, scale, err in items:
                photo_id = row["id"]
                sha = row["sha256"] or row.get("_fast_sha")
                if err is not None:
                    failures += 1
                    log.warning("face analysis failed for %s: %s", row["path"], err)
                    conn.execute(
                        """UPDATE photos SET faces_analyzed=1, analysis_status='error', error=?,
                           updated_at=datetime('now') WHERE id=?""",
                        (str(err)[:500], photo_id),
                    )
                    continue
                valid_dets = [d for d in dets if d.embedding is not None and d.crop is not None]
                conn.execute("DELETE FROM faces WHERE photo_id=?", (photo_id,))
                face_dir = FACE_DIR / str(photo_id)
                if valid_dets:
                    face_dir.mkdir(parents=True, exist_ok=True)
                top_quality = 0.0
                inv_scale = (1.0 / scale) if scale and scale < 1.0 else 1.0
                for idx, det in enumerate(valid_dets):
                    crop_dest = face_dir / f"f{idx:03d}.jpg"
                    crop_futures.append(crop_pool.submit(_save_face_crop_bgr, det.crop, crop_dest))
                    x1, y1, x2, y2 = [float(v) * inv_scale for v in det.bbox]
                    kps = (det.kps * inv_scale).tolist() if det.kps is not None else None
                    size_px = float(det.size_px) * inv_scale
                    conn.execute(
                        """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, blur, size_px,
                           kps_json, embedding, crop_path) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            photo_id, x1, y1, x2, y2, float(det.det_score), float(det.quality),
                            float(det.blur), size_px, db.dumps(kps) if kps else None,
                            _embedding_bytes(det.embedding), str(crop_dest),
                        ),
                    )
                    top_quality = max(top_quality, float(det.quality))
                conn.execute(
                    """UPDATE photos SET face_count=?, top_face_quality=?, faces_analyzed=1,
                       updated_at=datetime('now') WHERE id=?""",
                    (len(valid_dets), top_quality, photo_id),
                )
                detected += len(valid_dets)
                if sha:
                    analyzed_sha[sha] = photo_id

    def _drain_crop_futures(wait_all: bool = False) -> None:
        if not crop_futures:
            return
        if wait_all or len(crop_futures) >= 64:
            for fut in crop_futures:
                fut.result()
            crop_futures.clear()

    commit_q: queue.Queue | None = queue.Queue(maxsize=4) if has_async_gpu else None
    commit_sentinel = object()
    commit_errors: list[BaseException] = []

    def _commit_worker() -> None:
        assert commit_q is not None
        try:
            while True:
                item = commit_q.get()
                if item is commit_sentinel:
                    break
                _commit_photo_results(item)
                _drain_crop_futures(wait_all=False)
        except BaseException as exc:
            commit_errors.append(exc)
            prefetch_stop.set()
            commit_stop.set()
        finally:
            try:
                _drain_crop_futures(wait_all=True)
            except BaseException as exc:
                commit_errors.append(exc)

    commit_thread = (
        threading.Thread(target=_commit_worker, daemon=True, name="photoflow-face-commit")
        if commit_q is not None
        else None
    )
    if commit_thread is not None:
        commit_thread.start()

    def _submit_commits(items: list[tuple[dict, list, float, Exception | None]]) -> None:
        if not items:
            return
        if commit_q is not None:
            if commit_errors:
                raise commit_errors[0]
            while not commit_stop.is_set():
                try:
                    commit_q.put(items, timeout=0.1)
                    return
                except queue.Full:
                    if commit_errors:
                        raise commit_errors[0]
            if commit_errors:
                raise commit_errors[0]
        else:
            _commit_photo_results(items)
            _drain_crop_futures(wait_all=False)

    pending_infer: list[tuple[dict, np.ndarray, float, object]] = []

    def _flush_infer_batch() -> None:
        nonlocal processed, last_log
        if not pending_infer:
            return
        batch = list(pending_infer)
        pending_infer.clear()
        ready_commits: list[tuple[dict, list, float, Exception | None]] = []
        if can_batch and len(batch) > 1:
            try:
                if has_async_gpu:
                    batch_dets = engine.detect_batch(
                        [b[1] for b in batch],
                        mode=mode,
                        det_thresh=det_thresh,
                        prepped=[b[3] for b in batch],
                        defer_crop_metrics=True,
                    )
                    for (row, _img, scale, _prep), dets in zip(batch, batch_dets):
                        valid = [d for d in dets if d.embedding is not None]
                        ready_commits.append((row, valid, scale, None))
                else:
                    batch_dets = engine.detect_batch([b[1] for b in batch], mode=mode, det_thresh=det_thresh)
                    for (row, _img, scale, _prep), dets in zip(batch, batch_dets):
                        valid = [d for d in dets if d.embedding is not None and d.crop is not None]
                        ready_commits.append((row, valid, scale, None))
            except Exception as exc:
                log.debug("detect_batch fallback to per-image (%s)", exc)
                for row, img, scale, _prep in batch:
                    try:
                        dets = [
                            d for d in engine.detect(img, mode=mode, det_thresh=det_thresh)
                            if d.embedding is not None and d.crop is not None
                        ]
                        ready_commits.append((row, dets, scale, None))
                    except Exception as inner_exc:
                        ready_commits.append((row, [], scale, inner_exc))
        else:
            for row, img, scale, _prep in batch:
                try:
                    raw = (
                        engine.detect_batch([img], mode=mode, det_thresh=det_thresh)[0]
                        if can_batch
                        else engine.detect(img, mode=mode, det_thresh=det_thresh)
                    )
                    dets = [d for d in raw if d.embedding is not None and d.crop is not None]
                    ready_commits.append((row, dets, scale, None))
                except Exception as exc:
                    ready_commits.append((row, [], scale, exc))

        _submit_commits(ready_commits)
        processed += len(batch)
        if processed % 8 == 0 or processed == total:
            ctx.progress(processed, total, f"Detecting faces · {processed:,}/{total:,} · {detected:,} faces")
        now = time.monotonic()
        if (processed % 250 == 0 or now - last_log >= 20.0) and processed < total:
            last_log = now
            rate = processed / max(0.01, now - t0)
            log.info(
                "Face pass progress for library #%d: %d/%d (%.1f img/s, detected=%d, copied=%d, errors=%d)",
                library_id, processed, total, rate, detected, copied, failures,
            )

    try:
        for row, img, scale, prep, decode_err in _iter_prefetched_faces(
            infer_rows, max_side, prefetch_stop, workers=prefetch_workers, buf_size=prefetch_buf, prep_fn=prep_fn,
        ):
            ctx.check_cancel()
            if decode_err is not None:
                _flush_infer_batch()
                _submit_commits([(row, [], 1.0, decode_err)])
                processed += 1
                if processed % 10 == 0 or processed == total:
                    ctx.progress(processed, total, f"Detecting faces · {processed:,}/{total:,} · {detected:,} faces")
                continue

            if img is None:
                try:
                    known_wh = (row.get("width"), row.get("height"))
                    img, scale = load_face_bgr(Path(row["path"]), max_side=max_side, known_size=known_wh)
                    prep = prep_fn(img) if prep_fn is not None else None
                except Exception as exc:
                    _flush_infer_batch()
                    _submit_commits([(row, [], 1.0, exc)])
                    processed += 1
                    continue

            pending_infer.append((row, img, scale, prep))
            if len(pending_infer) >= batch_size:
                _flush_infer_batch()

        _flush_infer_batch()
        if commit_thread is not None and commit_q is not None:
            commit_q.put(commit_sentinel)
            commit_thread.join()
            commit_thread = None
            if commit_errors:
                raise commit_errors[0]
        else:
            _drain_crop_futures(wait_all=True)

        if dup_rows:
            with db.tx() as conn:
                for row in dup_rows:
                    ctx.check_cancel()
                    sha = row.get("sha256") or row.get("_fast_sha")
                    src_id = analyzed_sha.get(sha) if sha else None
                    if src_id is None:
                        continue
                    photo_id = row["id"]
                    n = _copy_faces(conn, src_id, photo_id)
                    src = conn.execute("SELECT face_count, top_face_quality FROM photos WHERE id=?", (src_id,)).fetchone()
                    if src is not None:
                        conn.execute(
                            "UPDATE photos SET face_count=?, top_face_quality=?, faces_analyzed=1, updated_at=datetime('now') WHERE id=?",
                            (src["face_count"], src["top_face_quality"], photo_id),
                        )
                    copied += n
                    processed += 1
                    if processed % 25 == 0 or processed == total:
                        ctx.progress(processed, total, f"Detecting faces · {processed:,}/{total:,} · {detected:,} faces")
    except BaseException:
        prefetch_stop.set()
        commit_stop.set()
        raise
    finally:
        prefetch_stop.set()
        if commit_thread is not None and commit_q is not None:
            while not commit_q.empty():
                try:
                    commit_q.get_nowait()
                except queue.Empty:
                    break
            try:
                commit_q.put(commit_sentinel, timeout=0.5)
            except queue.Full:
                pass
            commit_thread.join(timeout=2.0)
        commit_stop.set()
        crop_pool.shutdown(wait=True)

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
    last_log = time.monotonic()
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
        now = time.monotonic()
        if (processed % 250 == 0 or now - last_log >= 20.0) and processed < total:
            last_log = now
            log.info("Body pass progress for library #%d: %d/%d (bodies=%d)", library_id, processed, total, bodies)
    ctx.progress(total, total, f"Body pass done · {bodies:,} bodies")
    log.info("Body pass complete for library #%d in %.2fs: photos=%d, bodies=%d", library_id, time.monotonic() - t0, total, bodies)
    return {"photos": total, "bodies": bodies}
