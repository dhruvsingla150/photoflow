"""Central configuration and early runtime setup for PhotoFlow."""
from __future__ import annotations

import os
import site
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("PHOTOFLOW_DATA_DIR", BASE_DIR / "data")).resolve()
CACHE_DIR = DATA_DIR / "cache"
THUMB_DIR = CACHE_DIR / "thumbs"
PREVIEW_DIR = CACHE_DIR / "previews"
FACE_DIR = CACHE_DIR / "faces"
REF_DIR = CACHE_DIR / "refs"
DB_PATH = DATA_DIR / "photoflow.db"
MODELS_DIR = BASE_DIR / "models"

for _d in (DATA_DIR, CACHE_DIR, THUMB_DIR, PREVIEW_DIR, FACE_DIR, REF_DIR):
    _d.mkdir(parents=True, exist_ok=True)

FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

FACE_MODEL_NAME = "antelopev2"
FACE_DET_SIZE = 1024
FACE_DET_THRESH = 0.5
PAST_FACE_DET_SIZE = 800
PAST_FACE_MAX_SIDE = 1600
FAST_FACE_DET_SIZE = 800
FAST_FACE_MAX_SIDE = 1600

CLIP_MODEL_NAME = os.environ.get("PHOTOFLOW_CLIP_MODEL", "google/siglip-so400m-patch14-384")
CLIP_BATCH_SIZE = int(os.environ.get("PHOTOFLOW_CLIP_BATCH", "8"))
CLIP_MAX_LOADED = 4

YOLO_MODEL = os.environ.get("PHOTOFLOW_YOLO_MODEL", str(BASE_DIR / "models" / "yolo11n.pt"))

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".webp", ".gif",
    ".bmp", ".tif", ".tiff", ".heic", ".heif", ".avif",
}
RAW_EXTENSIONS = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2"}
VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp", ".mpg", ".mpeg", ".mts", ".m2ts",
}
DOCUMENT_EXTENSIONS = {
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".txt", ".csv", ".rtf", ".odt",
}
AUDIO_EXTENSIONS = {".mp3", ".m4a", ".aac", ".amr", ".opus", ".ogg", ".wav", ".flac"}
SKIP_DIRS = {".git", "node_modules", "@eaDir", ".thumbnails", ".photoflow", "__pycache__"}

DEFAULT_SETTINGS: dict = {
    "analysis_mode": "past",
    "det_thresh": 0.5,
    "match_threshold": 0.42,
    "match_margin": 0.06,
    "high_conf": 0.55,
    "review_band": 0.09,
    "unknown_face_min_quality": 0.45,
    "cluster_eps": 0.45,
    "cluster_min_samples": 3,
    "cluster_max_faces": 8000,
    "duplicate_hamming": 7,
    "burst_hamming": 14,
    "burst_seconds": 12,
    "semantic_threshold": 0.10,
    "semantic_margin": 0.015,
    "body_detection": True,
    "thumb_quality": 82,
    "output_dir": None,
    "organize_skip_duplicates": True,
    "organize_strict_mapped": False,
    "include_subdirs": [],
    "max_photos": None,
}

PERSON_COLORS = [
    "#E4572E", "#3E7CB1", "#8E6C88", "#4C956C", "#D68C45",
    "#5B5F97", "#C44536", "#2A9D8F", "#B56576", "#6D597A",
]

GENERIC_CLIP_PROMPTS = [
    "a photo",
    "an image",
    "a picture",
    "a random snapshot",
    "a blurry photo with no clear subject",
]


def _setup_cuda_library_path() -> None:
    """onnxruntime-gpu 1.32 with CUDA 13 needs the nvidia wheels discoverable."""
    candidates: list[str] = []
    roots = set()
    try:
        roots.update(site.getsitepackages())
    except Exception:
        pass
    for sp in list(roots):
        roots.add(str(Path(sp) / "nvidia"))
    try:
        import torch  # noqa: F401

        roots.add(str(Path(torch.__file__).resolve().parent.parent / "nvidia"))
    except Exception:
        pass
    for root in roots:
        base = Path(root)
        for sub in ("cu13/lib", "cudnn/lib", "cublas/lib", "cuda_runtime/lib", "cufft/lib", "curand/lib", "nvjitlink/lib"):
            p = base / sub
            if p.is_dir():
                candidates.append(str(p))
    if candidates:
        current = os.environ.get("LD_LIBRARY_PATH", "")
        parts = [p for p in current.split(":") if p]
        for p in candidates:
            if p not in parts:
                parts.insert(0, p)
        os.environ["LD_LIBRARY_PATH"] = ":".join(parts)


_setup_cuda_library_path()
