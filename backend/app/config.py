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
PAST_FACE_DET_SIZE = 640
PAST_FACE_MAX_SIDE = 1280
FAST_FACE_DET_SIZE = 640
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
    """Ensure CUDA 13 / cuDNN 9 wheel shared libraries are discoverable and preloaded for ORT."""
    import ctypes

    candidates: list[str] = []
    roots: list[Path] = []
    seen_roots: set[str] = set()

    def _add_root(p: Path) -> None:
        s = str(p)
        if s not in seen_roots and p.is_dir():
            seen_roots.add(s)
            roots.append(p)

    try:
        for sp in site.getsitepackages():
            _add_root(Path(sp) / "nvidia")
    except Exception:
        pass
    # Virtualenvs with --system-site-packages store nvidia wheels in base_prefix site-packages.
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for prefix in (sys.prefix, sys.base_prefix):
        _add_root(Path(prefix) / "lib" / py_ver / "site-packages" / "nvidia")
        _add_root(Path(prefix) / "lib64" / py_ver / "site-packages" / "nvidia")

    subdirs = ("nvjitlink/lib", "cuda_runtime/lib", "cublas/lib", "cu13/lib", "cufft/lib", "curand/lib", "cudnn/lib")
    for base in roots:
        for sub in subdirs:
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

        # glibc caches LD_LIBRARY_PATH at process start, so preload CUDA/cuDNN libs via RTLD_GLOBAL.
        preload_patterns = (
            "nvjitlink/lib/libnvJitLink.so*",
            "cu13/lib/libnvJitLink.so*",
            "cuda_runtime/lib/libcudart.so*",
            "cu13/lib/libcudart.so*",
            "cublas/lib/libcublasLt.so*",
            "cu13/lib/libcublasLt.so*",
            "cublas/lib/libcublas.so*",
            "cu13/lib/libcublas.so*",
            "cufft/lib/libcufft.so*",
            "cu13/lib/libcufft.so*",
            "curand/lib/libcurand.so*",
            "cu13/lib/libcurand.so*",
            "cudnn/lib/libcudnn.so*",
            "cudnn/lib/libcudnn_ops.so*",
            "cudnn/lib/libcudnn_cnn.so*",
            "cudnn/lib/libcudnn_graph.so*",
            "cudnn/lib/libcudnn_engines_runtime_compiled.so*",
            "cudnn/lib/libcudnn_engines_precompiled.so*",
            "cudnn/lib/libcudnn_heuristic.so*",
            "cudnn/lib/libcudnn_adv.so*",
        )
        loaded: set[str] = set()
        for base in roots:
            for pat in preload_patterns:
                for so_path in sorted(base.glob(pat)):
                    if so_path.name in loaded or not so_path.is_file():
                        continue
                    try:
                        ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                        loaded.add(so_path.name)
                    except OSError:
                        pass


_setup_cuda_library_path()


def _setup_tensorrt_library_path() -> bool:
    """Preload TensorRT runtime libraries when installed so ORT's TensorRT EP can use them.

    Accepts an explicit directory via PHOTOFLOW_TENSORRT_LIBS, or discovers tensorrt_libs
    installed in site-packages (e.g. from the tensorrt-cu13-libs wheel).
    """
    import ctypes

    if os.environ.get("PHOTOFLOW_TRT", "1").strip().lower() in {"0", "false", "no", "off"}:
        return False

    candidate_dirs: list[Path] = []
    override = os.environ.get("PHOTOFLOW_TENSORRT_LIBS", "").strip()
    if override:
        p = Path(override)
        candidate_dirs.extend([p, p / "tensorrt_libs"])
    try:
        for sp in site.getsitepackages():
            candidate_dirs.append(Path(sp) / "tensorrt_libs")
    except Exception:
        pass
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for prefix in (sys.prefix, sys.base_prefix):
        candidate_dirs.append(Path(prefix) / "lib" / py_ver / "site-packages" / "tensorrt_libs")
        candidate_dirs.append(Path(prefix) / "lib64" / py_ver / "site-packages" / "tensorrt_libs")

    lib_dir: Path | None = None
    for d in candidate_dirs:
        if d.is_dir() and any(d.glob("libnvinfer.so.10*")):
            lib_dir = d
            break
    if lib_dir is None:
        return False

    current = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [p for p in current.split(":") if p]
    if str(lib_dir) not in parts:
        os.environ["LD_LIBRARY_PATH"] = f"{lib_dir}:{current}" if current else str(lib_dir)

    loaded_ok = False
    for pattern in ("libnvinfer.so.10*", "libnvinfer_plugin.so.10*", "libnvonnxparser.so.10*"):
        for so_path in sorted(lib_dir.glob(pattern)):
            if not so_path.is_file():
                continue
            try:
                ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                loaded_ok = True
            except OSError:
                pass
    return loaded_ok


TENSORRT_AVAILABLE = _setup_tensorrt_library_path()


def _setup_opencv_threads() -> None:
    try:
        import cv2
    except Exception:
        return
    try:
        threads = int(os.environ.get("PHOTOFLOW_CV_THREADS", "1"))
    except ValueError:
        threads = 1
    if threads > 0:
        cv2.setNumThreads(threads)


_setup_opencv_threads()
