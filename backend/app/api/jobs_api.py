"""Job progress endpoints including Server-Sent Events."""
from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from .. import db
from ..services import jobs

router = APIRouter(prefix="/api", tags=["jobs"])
TERMINAL = {"done", "failed", "cancelled"}


@router.get("/libraries/{library_id}/jobs")
def list_jobs(library_id: int, limit: int = 20):
    rows = db.q(
        "SELECT * FROM jobs WHERE library_id=? ORDER BY id DESC LIMIT ?",
        (library_id, max(1, min(100, limit))),
    )
    return {"jobs": rows, "active": jobs.active_job(library_id)}


@router.get("/jobs/{job_id}")
def get_job(job_id: int):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: int):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] in TERMINAL:
        raise HTTPException(400, "Job already finished")
    jobs.request_cancel(job_id)
    return {"ok": True}


@router.get("/jobs/{job_id}/events")
async def job_events(job_id: int, request: Request):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")

    async def stream():
        last_payload = None
        idle = 0
        while True:
            if await request.is_disconnected():
                break
            row = jobs.get_job(job_id)
            if not row:
                yield "event: error\ndata: {\"error\":\"job not found\"}\n\n"
                break
            payload = {
                "id": row["id"], "status": row["status"], "stage": row["stage"],
                "progress": row["progress"], "total": row["total"], "done": row["done"],
                "message": row["message"], "error": row["error"],
                "kind": row["kind"], "started_at": row["started_at"],
                "finished_at": row["finished_at"],
            }
            serialized = json.dumps(payload, separators=(",", ":"))
            if serialized != last_payload:
                yield f"data: {serialized}\n\n"
                last_payload = serialized
                idle = 0
            else:
                idle += 1
                if idle % 30 == 0:
                    yield ": keep-alive\n\n"
            if row["status"] in TERMINAL:
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
