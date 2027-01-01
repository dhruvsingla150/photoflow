"""System information endpoints."""
from __future__ import annotations

import platform
import shutil
import subprocess

from fastapi import APIRouter

from .. import db
from ..config import CACHE_DIR, DATA_DIR, DB_PATH, MODELS_DIR
from ..logging_setup import get_log_status, read_log_tail
from ..ml.face import get_face_engine_status

router = APIRouter(prefix="/api", tags=["system"])
VERSION = "1.0.0"


@router.get("/health")
def health():
    return {"ok": True, "version": VERSION}


@router.get("/system")
def system_info():
    libraries = db.scalar("SELECT COUNT(*) FROM libraries", default=0)
    photos = db.scalar("SELECT COUNT(*) FROM photos", default=0)
    people = db.scalar("SELECT COUNT(*) FROM people", default=0)
    gpu = None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            name, total, used = [part.strip() for part in out.stdout.strip().splitlines()[0].split(",")]
            gpu = {"name": name, "memory_total_mb": int(float(total)), "memory_used_mb": int(float(used))}
    except Exception:
        gpu = None
    disk = shutil.disk_usage(str(DATA_DIR))
    antelope = (MODELS_DIR / "antelopev2" / "scrfd_10g_bnkps.onnx").exists()
    log_info = get_log_status()
    face_status = get_face_engine_status()
    return {
        "version": VERSION,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu": gpu,
        "face_engine": face_status,
        "models": {
            "face": {"name": "antelopev2", "ready": antelope},
            "clip": {"name": "SigLIP SO400M-384", "ready": True},
            "bodies": {"name": "YOLO11n", "ready": (MODELS_DIR / "yolo11n.pt").exists()},
        },
        "libraries": libraries,
        "photos": photos,
        "people": people,
        "data_dir": str(DATA_DIR),
        "cache_dir": str(CACHE_DIR),
        "db_path": str(DB_PATH),
        "log_path": log_info["log_path"],
        "log_level": log_info["log_level"],
        "log_size_bytes": log_info["size_bytes"],
        "disk": {"total": disk.total, "used": disk.used, "free": disk.free},
        "themes": ["light", "dark"],
    }


@router.get("/system/logs")
def system_logs(lines: int = 200):
    return {**get_log_status(), **read_log_tail(lines=lines)}
