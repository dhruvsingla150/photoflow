"""Single-worker background job runner with persisted progress."""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from .. import db
from ..logging_setup import summarize_for_log

log = logging.getLogger("photoflow.jobs")

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="photoflow-job")
_lock = threading.Lock()
_running_job_ids: set[int] = set()

TERMINAL = {"done", "failed", "cancelled"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobCancelled(Exception):
    pass


class JobContext:
    def __init__(self, job_id: int, library_id: int | None):
        self.job_id = job_id
        self.library_id = library_id
        self._last_update = 0.0
        self._last_cancel_check = 0.0
        self._last_signature = None
        self._stage = None
        self._band_start = 0.0
        self._band_span = 1.0

    def _update(self, force: bool = False, **fields) -> None:
        signature = tuple(sorted(fields.items(), key=lambda kv: kv[0])) if fields else self._last_signature
        now = time.monotonic()
        if not force and now - self._last_update < 0.45 and signature == self._last_signature:
            return
        self._last_update = now
        self._last_signature = signature
        if not fields:
            return
        assignments = ", ".join(f"{key}=?" for key in fields)
        db.ex(f"UPDATE jobs SET {assignments} WHERE id=?", list(fields.values()) + [self.job_id])

    def stage(self, name: str, message: str = "", progress: float | None = None, total: int = 0) -> None:
        self._stage = name
        overall = self._band_start if progress is None else max(0.0, min(1.0, progress))
        log.info("[job #%d] Stage '%s': %s", self.job_id, name, message or name)
        self._update(force=True, stage=name, message=message, progress=overall, total=total, done=0)

    def set_total(self, total: int) -> None:
        self._update(force=True, total=total)

    def set_band(self, start: float, end: float) -> None:
        self._band_start = max(0.0, min(1.0, start))
        self._band_span = max(0.0, min(1.0, end) - self._band_start)

    def progress(self, done: int, total: int, message: str | None = None, fraction: float | None = None) -> None:
        ratio = fraction if fraction is not None else (done / total if total else 0.0)
        overall = self._band_start + max(0.0, min(1.0, ratio)) * self._band_span
        fields = {"done": done, "total": total, "progress": max(0.0, min(1.0, overall))}
        if message is not None:
            fields["message"] = message
        self._update(**fields)

    def overall(self, fraction: float, message: str | None = None) -> None:
        fields = {"progress": max(0.0, min(1.0, fraction))}
        if message is not None:
            fields["message"] = message
        self._update(**fields)

    def message(self, message: str) -> None:
        self._update(force=True, message=message)

    def check_cancel(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_cancel_check < 0.25:
            return
        self._last_cancel_check = now
        row = db.q1("SELECT cancel_requested FROM jobs WHERE id=?", (self.job_id,))
        if not row or row["cancel_requested"]:
            raise JobCancelled()


def create_job(library_id: int | None, kind: str, meta: dict | None = None) -> dict:
    meta = meta or {}
    with _lock:
        actives = db.q(
            "SELECT * FROM jobs WHERE library_id IS ? AND status IN ('queued','running') ORDER BY id ASC",
            (library_id,),
        )
        for active in actives:
            active_meta = db.loads(active["meta_json"], {}) or {}
            if active["kind"] == kind:
                if kind == "match" and active["status"] == "running":
                    # Don't drop a fresh rematch behind an already-running match job that read stale feedback
                    continue
                if kind != "analyze" or active_meta.get("mode") == meta.get("mode"):
                    log.debug(
                        "Coalesced job request (kind=%s, library_id=%s) onto active job #%d",
                        kind,
                        library_id,
                        active["id"],
                    )
                    return active
        job_id = db.ex(
            "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
            (library_id, kind, "queued", db.dumps(meta), now_iso()),
        )
        job = db.q1("SELECT * FROM jobs WHERE id=?", (job_id,))
    log.info(
        "Job #%d queued (kind=%s, library_id=%s, meta=%s)",
        job_id,
        kind,
        library_id,
        summarize_for_log(meta),
    )
    _executor.submit(_run_job, job_id)
    return job


def _library_exists(library_id: int | None) -> bool:
    if not library_id:
        return True
    return db.q1("SELECT id FROM libraries WHERE id=?", (library_id,)) is not None


def _run_job(job_id: int) -> None:
    job = db.q1("SELECT * FROM jobs WHERE id=?", (job_id,))
    if not job or not _library_exists(job["library_id"]):
        return
    if job["cancel_requested"]:
        db.ex("UPDATE jobs SET status='cancelled', finished_at=? WHERE id=?", (now_iso(), job_id))
        log.info("Job #%d cancelled before start (kind=%s, library_id=%s)", job_id, job["kind"], job["library_id"])
        return
    db.ex("UPDATE jobs SET status='running', started_at=? WHERE id=?", (now_iso(), job_id))
    with _lock:
        _running_job_ids.add(job_id)
    ctx = JobContext(job_id, job["library_id"])
    meta = db.loads(job["meta_json"], {}) or {}
    t0 = time.monotonic()
    log.info(
        "Job #%d started (kind=%s, library_id=%s, meta=%s)",
        job_id,
        job["kind"],
        job["library_id"],
        summarize_for_log(meta),
    )
    try:
        from . import pipeline

        if job["library_id"]:
            db.ex("UPDATE libraries SET status='analyzing', updated_at=datetime('now') WHERE id=?", (job["library_id"],))
        result = pipeline.run_kind(ctx, job["kind"], job["library_id"], meta)
        db.ex(
            "UPDATE jobs SET status='done', progress=1, finished_at=?, message='Finished' WHERE id=?",
            (now_iso(), job_id),
        )
        log.info(
            "Job #%d completed in %.2fs (kind=%s, library_id=%s, result=%s)",
            job_id,
            time.monotonic() - t0,
            job["kind"],
            job["library_id"],
            summarize_for_log(result),
        )
    except JobCancelled:
        db.ex("UPDATE jobs SET status='cancelled', finished_at=? WHERE id=?", (now_iso(), job_id))
        log.info(
            "Job #%d cancelled after %.2fs (kind=%s, library_id=%s, stage=%s)",
            job_id,
            time.monotonic() - t0,
            job["kind"],
            job["library_id"],
            ctx._stage,
        )
    except Exception as exc:
        if not _library_exists(job["library_id"]):
            log.info("Job #%d stopped because library %s was removed", job_id, job["library_id"])
            return
        log.exception(
            "Job #%d failed after %.2fs (kind=%s, library_id=%s, stage=%s): %s",
            job_id,
            time.monotonic() - t0,
            job["kind"],
            job["library_id"],
            ctx._stage,
            exc,
        )
        db.ex(
            "UPDATE jobs SET status='failed', error=?, finished_at=? WHERE id=?",
            (str(exc)[:2000], now_iso(), job_id),
        )
    finally:
        with _lock:
            _running_job_ids.discard(job_id)
        if job["library_id"] and _library_exists(job["library_id"]):
            running = db.q1(
                "SELECT id FROM jobs WHERE library_id=? AND status IN ('queued','running') AND id != ? LIMIT 1",
                (job["library_id"], job_id),
            )
            if not running:
                db.ex("UPDATE libraries SET status='ready', updated_at=datetime('now') WHERE id=?", (job["library_id"],))


def request_cancel(job_id: int) -> bool:
    job = db.q1("SELECT status, kind, library_id FROM jobs WHERE id=?", (job_id,))
    if not job or job["status"] in TERMINAL:
        return False
    db.ex("UPDATE jobs SET cancel_requested=1 WHERE id=?", (job_id,))
    log.info("Cancel requested for job #%d (kind=%s, library_id=%s)", job_id, job["kind"], job["library_id"])
    return True


def cancel_library_jobs(library_id: int) -> None:
    cur = db.connect().execute(
        "UPDATE jobs SET cancel_requested=1 WHERE library_id=? AND status IN ('queued','running')",
        (library_id,),
    )
    db.connect().commit()
    if cur.rowcount:
        log.info("Cancel requested for %d active job(s) in library #%d", cur.rowcount, library_id)


def wait_for_library_idle(library_id: int, timeout: float = 4.0) -> bool:
    """Cancel any active jobs for a library and wait briefly for worker shutdown."""
    cancel_library_jobs(library_id)
    deadline = time.monotonic() + max(0.2, timeout)
    while time.monotonic() < deadline:
        active = active_job(library_id)
        if not active:
            return True
        with _lock:
            is_live = active["id"] in _running_job_ids
        if active["status"] == "queued" or not is_live:
            db.ex(
                "UPDATE jobs SET status='cancelled', finished_at=? WHERE id=?",
                (now_iso(), active["id"]),
            )
            continue
        time.sleep(0.08)
    return active_job(library_id) is None


def active_job(library_id: int) -> dict | None:
    return db.q1(
        """SELECT * FROM jobs WHERE library_id=? AND status IN ('queued','running')
           ORDER BY CASE WHEN status='running' THEN 0 ELSE 1 END, id ASC LIMIT 1""",
        (library_id,),
    )


def get_job(job_id: int) -> dict | None:
    return db.q1("SELECT * FROM jobs WHERE id=?", (job_id,))


def mark_interrupted_jobs() -> int:
    rows = db.q("SELECT id FROM jobs WHERE status IN ('queued','running')")
    for row in rows:
        db.ex(
            "UPDATE jobs SET status='failed', error='Interrupted by app restart', finished_at=? WHERE id=?",
            (now_iso(), row["id"]),
        )
    return len(rows)


class _SyncMatchContext:
    """Minimal JobContext-compatible shim for fast synchronous rescore passes."""

    def set_band(self, start: float, end: float) -> None:
        pass

    def stage(self, name: str, message: str = "", progress: float | None = None, total: int = 0) -> None:
        pass

    def set_total(self, total: int) -> None:
        pass

    def progress(self, done: int, total: int, message: str | None = None, fraction: float | None = None) -> None:
        pass

    def overall(self, fraction: float, message: str | None = None) -> None:
        pass

    def message(self, message: str) -> None:
        pass

    def check_cancel(self) -> None:
        pass


def run_sync_match(library_id: int) -> dict:
    """Run run_matching serially on the job executor and return its summary stats."""
    active = active_job(library_id)
    if active and active["kind"] != "match":
        raise RuntimeError(f"Another job ({active['kind']}) is running; wait for it to finish first.")

    def _task() -> dict:
        from .matching import run_matching

        return run_matching(_SyncMatchContext(), library_id, 0.0, 1.0)

    log.info("Synchronous rematch started for library #%d", library_id)
    t0 = time.monotonic()
    future = _executor.submit(_task)
    stats = future.result(timeout=30.0)
    log.info("Synchronous rematch finished for library #%d in %.2fs (%s)", library_id, time.monotonic() - t0, summarize_for_log(stats))
    return stats
