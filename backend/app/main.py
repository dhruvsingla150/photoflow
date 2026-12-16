"""PhotoFlow FastAPI application."""
from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import db
from .api import categories, duplicates, jobs_api, libraries, organize, people, photos, system
from .config import DATA_DIR, DB_PATH, FRONTEND_DIST
from .logging_setup import configure_logging
from .services import jobs, taxonomy

LOG_PATH = configure_logging()
log = logging.getLogger("photoflow")
http_log = logging.getLogger("photoflow.http")

_QUIET_GET_PREFIXES = ("/api/health", "/api/media/", "/api/jobs/")
_QUIET_GET_SUFFIXES = ("/jobs", "/stats", "/constellation")


class RequestLoggingMiddleware:
    """Zero-buffer ASGI middleware logging mutations, slow reads, and API errors."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        path = scope.get("path", "")
        if not path.startswith("/api/"):
            await self.app(scope, receive, send)
            return

        query_bytes = scope.get("query_string") or b""
        query = query_bytes.decode("utf-8", "replace")
        target = f"{path}?{query[:120]}" if query else path
        t0 = time.monotonic()
        status_code = 500

        async def _send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 500))
            await send(message)

        try:
            await self.app(scope, receive, _send)
        except Exception:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            http_log.exception("%s %s -> EXCEPTION (%.1fms)", method, target, elapsed_ms)
            raise

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        is_quiet_get = method == "GET" and (
            path.startswith(_QUIET_GET_PREFIXES) or path.endswith(_QUIET_GET_SUFFIXES)
        )
        if status_code >= 500:
            http_log.error("%s %s -> %d (%.1fms)", method, target, status_code, elapsed_ms)
        elif status_code >= 400:
            http_log.warning("%s %s -> %d (%.1fms)", method, target, status_code, elapsed_ms)
        elif elapsed_ms >= 350.0 and not path.endswith("/events"):
            http_log.info("SLOW %s %s -> %d (%.1fms)", method, target, status_code, elapsed_ms)
        elif method != "GET":
            http_log.info("%s %s -> %d (%.1fms)", method, target, status_code, elapsed_ms)
        elif not is_quiet_get:
            http_log.debug("%s %s -> %d (%.1fms)", method, target, status_code, elapsed_ms)
        else:
            http_log.debug("%s %s -> %d (%.1fms)", method, target, status_code, elapsed_ms)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    taxonomy.upgrade_system_rules()
    interrupted = jobs.mark_interrupted_jobs()
    if interrupted:
        log.warning("Marked %d interrupted job(s) from previous run as failed", interrupted)
    log.info("PhotoFlow started (data_dir=%s, db=%s, log=%s)", DATA_DIR, DB_PATH, LOG_PATH)
    yield
    log.info("PhotoFlow shutting down")


app = FastAPI(title="PhotoFlow", version="1.0.0", lifespan=lifespan)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

for router_module in (
    libraries, photos, people, categories, duplicates, organize, jobs_api, system,
):
    app.include_router(router_module.router)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    log.warning("Bad request on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


if FRONTEND_DIST.exists():
    assets = FRONTEND_DIST / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        candidate = (FRONTEND_DIST / full_path).resolve()
        try:
            candidate.relative_to(FRONTEND_DIST.resolve())
            if full_path and candidate.is_file():
                return FileResponse(candidate)
        except ValueError:
            pass
        return FileResponse(FRONTEND_DIST / "index.html")
else:
    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "app": "PhotoFlow",
            "api": "/api/health",
            "hint": "Frontend not built. Run `npm run build` in frontend/ for production.",
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
