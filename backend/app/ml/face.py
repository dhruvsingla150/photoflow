"""Face detection + recognition engine built on antelopev2 (SCRFD + ResNet100 ArcFace)."""
from __future__ import annotations

import contextlib
import io
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import (
    BASE_DIR,
    CACHE_DIR,
    FACE_DET_SIZE,
    FACE_DET_THRESH,
    FACE_MODEL_NAME,
    FAST_FACE_DET_SIZE,
    PAST_FACE_DET_SIZE,
    TENSORRT_AVAILABLE,
)

log = logging.getLogger("photoflow.face")

_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

try:
    from insightface.app import FaceAnalysis
    from insightface.app.common import Face
    from insightface.model_zoo.scrfd import distance2bbox, distance2kps
except Exception as exc:  # pragma: no cover
    FaceAnalysis = None
    Face = None
    distance2bbox = None
    distance2kps = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def estimate_face_norm(landmarks: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Estimate the 2x3 ArcFace similarity transform matrix from 5 facial landmarks (pure NumPy Umeyama)."""
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        raise ValueError(f"Expected finite (5, 2) facial landmarks, got shape={pts.shape}")
    if image_size <= 0 or (image_size % 112 != 0 and image_size % 128 != 0):
        raise ValueError(f"image_size must be a positive multiple of 112 or 128, got {image_size}")

    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0.0
    else:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio

    dst = _ARCFACE_DST.astype(np.float64) * ratio
    dst[:, 0] += diff_x

    src_mean = pts.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = pts - src_mean
    dst_demean = dst - dst_mean

    cov = (dst_demean.T @ src_demean) / 5.0
    d = np.ones((2,), dtype=np.float64)
    if np.linalg.det(cov) < 0:
        d[1] = -1.0

    U, S, Vt = np.linalg.svd(cov)
    rank = int(np.sum(S > 1e-10))
    if rank == 0:
        raise ValueError("Similarity transform estimation failed: degenerate landmarks")
    if rank == 1:
        if np.linalg.det(U) * np.linalg.det(Vt) > 0:
            R = U @ Vt
        else:
            s = d[1]
            d[1] = -1.0
            R = U @ np.diag(d) @ Vt
            d[1] = s
    else:
        R = U @ np.diag(d) @ Vt

    var_src = float(np.sum(src_demean ** 2)) / 5.0
    if var_src <= 1e-12:
        raise ValueError("Similarity transform estimation failed: zero variance")
    scale = float(np.sum(S * d)) / var_src
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Similarity transform estimation failed: invalid scale")

    t = dst_mean - scale * (R @ src_mean)
    matrix = np.empty((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * R
    matrix[:, 2] = t
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Estimated alignment matrix contains non-finite values")
    return matrix


def align_face(img: np.ndarray, landmarks: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Warp an image to an aligned square ArcFace crop of (image_size, image_size)."""
    matrix = estimate_face_norm(landmarks, image_size=image_size)
    return cv2.warpAffine(img, matrix, (image_size, image_size), borderValue=0.0)


def extract_face_embedding(
    rec_model: Any,
    work_img: np.ndarray,
    aligned_face: np.ndarray,
    work_bbox: np.ndarray | None,
    work_kps: np.ndarray,
    det_score: float,
) -> np.ndarray | None:
    """Extract and L2-normalize an ArcFace embedding from an aligned face crop."""
    if hasattr(rec_model, "get_feat"):
        emb = np.asarray(rec_model.get_feat(aligned_face), dtype=np.float32).reshape(-1)
    elif Face is not None:
        face = Face(bbox=work_bbox, kps=work_kps, det_score=det_score)
        rec_model.get(work_img, face)
        emb = face.normed_embedding
        if emb is None:
            return None
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
    else:
        return None

    if emb.size == 0 or not np.all(np.isfinite(emb)):
        return None
    norm = float(np.linalg.norm(emb))
    if norm <= 1e-9:
        return None
    return emb / norm


def _capture_library_stdout(fn):
    """Run fn while routing noisy third-party stdout prints into debug logging."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            result = fn()
    except Exception:
        for line in buf.getvalue().splitlines():
            stripped = line.strip()
            if stripped:
                log.error("insightface output: %s", stripped)
        raise
    for line in buf.getvalue().splitlines():
        stripped = line.strip()
        if stripped:
            log.debug("insightface: %s", stripped)
    return result


def _ensure_batched_scrfd(src_onnx: Path) -> Path | None:
    """Patch SCRFD ONNX graph heads so batch dimension N > 1 works without cross-frame mixing."""
    if not src_onnx.is_file():
        return None
    dest = CACHE_DIR / "models" / f"{src_onnx.stem}_batched.onnx"
    if dest.is_file() and dest.stat().st_mtime >= src_onnx.stat().st_mtime:
        return dest
    try:
        import onnx
        from onnx import numpy_helper

        dest.parent.mkdir(parents=True, exist_ok=True)
        model = onnx.load(str(src_onnx))
        model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
        for out in model.graph.output:
            dims = out.type.tensor_type.shape.dim
            if len(dims) == 2:
                d0 = onnx.TensorShapeProto.Dimension(dim_param="batch")
                new_dims = [d0, *dims]
                del dims[:]
                dims.extend(new_dims)
        for node in model.graph.node:
            if node.op_type == "Transpose":
                for attr in node.attribute:
                    if attr.name == "perm" and list(attr.ints) == [2, 3, 0, 1]:
                        attr.ints[:] = [0, 2, 3, 1]
        init_map = {init.name: init for init in model.graph.initializer}
        for name in ("446", "450", "453"):
            if name in init_map:
                arr = numpy_helper.to_array(init_map[name])
                if arr.shape == (2,):
                    new_arr = np.array([0, int(arr[0]), int(arr[1])], dtype=np.int64)
                    init_map[name].CopyFrom(numpy_helper.from_array(new_arr, name=name))
        tmp = dest.with_suffix(".onnx.tmp")
        onnx.save(model, str(tmp))
        tmp.replace(dest)
        log.info("Prepared batched SCRFD model at %s", dest)
        return dest
    except Exception as exc:
        log.warning("Could not prepare batched SCRFD model (%s); using standard single-frame SCRFD", exc)
        return None


def _ort_session_options(threads: int | None = None) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = True
    opts.log_severity_level = 3  # suppress benign shape-mismatch warnings
    if threads and threads > 0:
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
    return opts


def _trt_cache_dir() -> Path:
    override = os.environ.get("PHOTOFLOW_TRT_CACHE_DIR", "").strip()
    base = Path(override) if override else (CACHE_DIR / "models" / "trt")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _trt_provider_options(
    prefix: str,
    *,
    profile_input: str | None = None,
    min_shape: str | None = None,
    opt_shape: str | None = None,
    max_shape: str | None = None,
    workspace_mb: int = 1200,
    fp16: bool = True,
) -> dict:
    cache_dir = _trt_cache_dir()
    opts: dict = {
        "trt_fp16_enable": bool(fp16),
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(cache_dir),
        "trt_engine_cache_prefix": prefix,
        "trt_max_workspace_size": int(workspace_mb) * 1024 * 1024,
        "trt_builder_optimization_level": 3,
        "trt_min_subgraph_size": 1,
    }
    if profile_input and min_shape and opt_shape and max_shape:
        opts["trt_profile_min_shapes"] = f"{profile_input}:{min_shape}"
        opts["trt_profile_opt_shapes"] = f"{profile_input}:{opt_shape}"
        opts["trt_profile_max_shapes"] = f"{profile_input}:{max_shape}"
    return opts


def _create_trt_session(model_path: Path, provider_options: dict) -> Any | None:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    try:
        sess = ort.InferenceSession(
            str(model_path),
            opts,
            providers=[("TensorrtExecutionProvider", provider_options), "CPUExecutionProvider"],
        )
    except Exception as exc:
        log.warning("TensorRT session setup failed for %s: %s", model_path.name, exc)
        return None
    if "TensorrtExecutionProvider" not in sess.get_providers():
        log.warning("TensorRT EP not active for %s (providers=%s)", model_path.name, sess.get_providers())
        return None
    return sess


def _ensure_dynamic_rec_onnx(src_onnx: Path) -> Path | None:
    """Cache a copy of the recognition ONNX with dynamic batch dims for TensorRT profiles."""
    if not src_onnx.is_file():
        return None
    dest = CACHE_DIR / "models" / f"{src_onnx.stem}_trt_dyn.onnx"
    if dest.is_file() and dest.stat().st_mtime >= src_onnx.stat().st_mtime:
        return dest
    try:
        import onnx

        dest.parent.mkdir(parents=True, exist_ok=True)
        model = onnx.load(str(src_onnx))
        in_dims = model.graph.input[0].type.tensor_type.shape.dim
        in_dims[0].ClearField("dim_value")
        in_dims[0].ClearField("dim_param")
        in_dims[0].dim_param = "batch"
        for out in model.graph.output:
            dims = out.type.tensor_type.shape.dim
            if len(dims) >= 1:
                dims[0].ClearField("dim_value")
                dims[0].ClearField("dim_param")
                dims[0].dim_param = "batch"
        tmp = dest.with_suffix(".onnx.tmp")
        onnx.save(model, str(tmp))
        tmp.replace(dest)
        log.info("Prepared dynamic-batch recognition model for TensorRT at %s", dest)
        return dest
    except Exception as exc:
        log.warning("Could not prepare TensorRT recognition model (%s); using CUDA recognition", exc)
        return None


def _ensure_fixed_scrfd_onnx(src_onnx: Path, batch: int, size: int) -> Path | None:
    """Cache a fixed batch/size SCRFD ONNX copy so TensorRT can fuse the full graph."""
    if not src_onnx.is_file():
        return None
    dest = CACHE_DIR / "models" / f"{src_onnx.stem}_trt_b{batch}_{size}.onnx"
    if dest.is_file() and dest.stat().st_mtime >= src_onnx.stat().st_mtime:
        return dest
    try:
        import onnx

        dest.parent.mkdir(parents=True, exist_ok=True)
        model = onnx.load(str(src_onnx))
        in_dims = model.graph.input[0].type.tensor_type.shape.dim
        for dim, value in zip(in_dims, (int(batch), 3, int(size), int(size))):
            dim.ClearField("dim_param")
            dim.ClearField("dim_value")
            dim.dim_value = value

        old_anchors = sorted(
            {
                int(out.type.tensor_type.shape.dim[1].dim_value)
                for out in model.graph.output
                if len(out.type.tensor_type.shape.dim) >= 2
                and int(out.type.tensor_type.shape.dim[1].dim_value) > 0
            },
            reverse=True,
        )
        anchor_remap: dict[int, int] = {}
        if len(old_anchors) == 3:
            for old_count, stride in zip(old_anchors, (8, 16, 32)):
                per_640 = (640 // stride) ** 2
                num_anchors = max(1, old_count // per_640)
                anchor_remap[old_count] = (int(size) // stride) ** 2 * num_anchors
        for out in model.graph.output:
            dims = out.type.tensor_type.shape.dim
            dims[0].ClearField("dim_param")
            dims[0].ClearField("dim_value")
            dims[0].dim_value = int(batch)
            if len(dims) >= 2 and anchor_remap:
                old_count = int(dims[1].dim_value)
                if old_count in anchor_remap:
                    dims[1].ClearField("dim_param")
                    dims[1].ClearField("dim_value")
                    dims[1].dim_value = anchor_remap[old_count]
        tmp = dest.with_suffix(".onnx.tmp")
        onnx.save(model, str(tmp))
        tmp.replace(dest)
        log.info("Prepared fixed-shape SCRFD model for TensorRT at %s", dest)
        return dest
    except Exception as exc:
        log.warning("Could not prepare TensorRT SCRFD model (%s); using CUDA detection", exc)
        return None


def prepare_scrfd_input(
    img: np.ndarray,
    input_size: tuple[int, int],
) -> tuple[np.ndarray, int, int, float]:
    """Resize and normalize one BGR image into a CHW SCRFD slice for CPU-parallel prefetch."""
    iw, ih = int(input_size[0]), int(input_size[1])
    model_ratio = float(ih) / float(iw)
    h, w = img.shape[:2]
    im_ratio = float(h) / float(w)
    if im_ratio > model_ratio:
        new_h = ih
        new_w = max(1, int(new_h / im_ratio))
    else:
        new_w = iw
        new_h = max(1, int(new_w * im_ratio))
    det_scale = float(new_h) / float(h)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    blob = cv2.dnn.blobFromImage(resized, 1.0 / 128.0, (new_w, new_h), (127.5, 127.5, 127.5), swapRB=True)
    return blob[0], new_w, new_h, det_scale


@dataclass
class Detection:
    bbox: np.ndarray
    kps: np.ndarray
    det_score: float
    work_img: np.ndarray | None = None
    work_bbox: np.ndarray | None = None
    work_kps: np.ndarray | None = None
    rotated: int = 0
    embedding: np.ndarray | None = field(default=None, repr=False)
    quality: float = 0.0
    blur: float = 0.0
    size_px: float = 0.0
    crop: np.ndarray | None = field(default=None, repr=False)
    _aligned_blur: np.ndarray | None = field(default=None, repr=False)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _center(box: np.ndarray) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def merge_detections(dets: list[Detection]) -> list[Detection]:
    if len(dets) <= 1:
        return dets
    dets = sorted(dets, key=lambda d: d.det_score, reverse=True)
    kept: list[Detection] = []
    for det in dets:
        duplicate = False
        for other in kept:
            if _iou(det.bbox, other.bbox) >= 0.45:
                duplicate = True
                break
            cx1, cy1 = _center(det.bbox)
            cx2, cy2 = _center(other.bbox)
            size1 = max(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1])
            size2 = max(other.bbox[2] - other.bbox[0], other.bbox[3] - other.bbox[1])
            dist = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5
            ratio = min(size1, size2) / max(size1, size2, 1e-6)
            if dist < 0.30 * max(size1, size2) and ratio > 0.55:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


class FaceEngine:
    def __init__(self) -> None:
        if FaceAnalysis is None:
            raise RuntimeError(f"insightface is unavailable: {_IMPORT_ERROR}")
        import onnxruntime as ort

        t0 = time.monotonic()
        log.info("Loading face engine (%s, det_size=%d)...", FACE_MODEL_NAME, FACE_DET_SIZE)

        providers_cfg = [
            (
                "CUDAExecutionProvider",
                {
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "gpu_mem_limit": str(2200 * 1024 * 1024),
                },
            ),
            "CPUExecutionProvider",
        ]

        def _load_app():
            app = FaceAnalysis(
                name=FACE_MODEL_NAME,
                root=str(BASE_DIR),
                allowed_modules=["detection", "recognition"],
                providers=providers_cfg,
            )
            app.prepare(ctx_id=0, det_size=(FACE_DET_SIZE, FACE_DET_SIZE), det_thresh=FACE_DET_THRESH)
            return app

        self.app = _capture_library_stdout(_load_app)
        self.rec_model = self.app.models["recognition"]
        self.det_model = self.app.det_model
        self.det_thresh = FACE_DET_THRESH

        # Re-open ONNX sessions with tuned ORT options and batched SCRFD if on CPU or for batching.
        cpu_count = os.cpu_count() or 4
        phys_threads = max(2, cpu_count // 2) if cpu_count >= 6 else cpu_count
        active_providers = self.rec_model.session.get_providers()
        self.cuda_active = "CUDAExecutionProvider" in active_providers
        self.batched_det_session = None
        self.batched_det_input_name = None
        self.batched_det_output_names = None
        self.scrfd_batch_size = 4
        self.trt_active = False
        self.trt_det_session = None
        self.trt_det_input_name = None
        self.trt_det_output_names = None
        self.trt_det_batch = 0
        self.trt_det_size = 0
        self.trt_closeup_session = None
        self.trt_closeup_input_name = None
        self.trt_closeup_output_names = None
        self.trt_closeup_batch = 0
        self.trt_closeup_size = 0

        if not self.cuda_active:
            # Tune CPU sessions for maximum throughput (more threads on ResNet100, physical cores on SCRFD).
            try:
                det_onnx = getattr(self.det_model, "model_file", None)
                rec_onnx = getattr(self.rec_model, "model_file", None)
                if det_onnx and Path(det_onnx).is_file():
                    self.det_model.session = ort.InferenceSession(
                        str(det_onnx),
                        _ort_session_options(threads=phys_threads),
                        providers=["CPUExecutionProvider"],
                    )
                if rec_onnx and Path(rec_onnx).is_file():
                    self.rec_model.session = ort.InferenceSession(
                        str(rec_onnx),
                        _ort_session_options(threads=min(8, cpu_count)),
                        providers=["CPUExecutionProvider"],
                    )
            except Exception as exc:
                log.debug("CPU session tuning skipped: %s", exc)
        else:
            # On GPU, replace single-frame SCRFD with batched SCRFD to save VRAM and enable N>1 batching.
            det_onnx = getattr(self.det_model, "model_file", None)
            batched_path = None
            if det_onnx:
                batched_path = _ensure_batched_scrfd(Path(det_onnx))
                if batched_path:
                    try:
                        sess = ort.InferenceSession(
                            str(batched_path),
                            _ort_session_options(),
                            providers=providers_cfg,
                        )
                        if "CUDAExecutionProvider" in sess.get_providers():
                            self.batched_det_session = sess
                            self.batched_det_input_name = sess.get_inputs()[0].name
                            self.batched_det_output_names = [o.name for o in sess.get_outputs()]
                            # Free the duplicate unbatched SCRFD CUDA session so BFCArena has headroom.
                            if hasattr(self.det_model, "session"):
                                self.det_model.session = None
                                import gc
                                gc.collect()
                    except Exception as exc:
                        log.warning("Batched SCRFD GPU init failed: %s", exc)
            if TENSORRT_AVAILABLE and self.batched_det_session is not None:
                try:
                    self._init_tensorrt_sessions(
                        getattr(self.rec_model, "model_file", None),
                        batched_path,
                        providers_cfg,
                    )
                except Exception as exc:
                    log.warning("TensorRT acceleration initialization failed (%s); using CUDA", exc)

        rec_session = getattr(self.rec_model, "session", None)
        providers = rec_session.get_providers() if rec_session is not None else []
        self.cuda_active = any(
            p in ("CUDAExecutionProvider", "TensorrtExecutionProvider") for p in providers
        )
        log.info(
            "Face engine ready in %.2fs (provider=%s, batched_det=%s, tensorrt=%s, providers=%s, thresh=%.2f)",
            time.monotonic() - t0,
            self.provider,
            bool(self.batched_det_session),
            bool(self.trt_det_session and self.trt_active),
            providers,
            self.det_thresh,
        )

    def _init_tensorrt_sessions(self, rec_onnx: str | None, batched_det_path: Path | None, providers_cfg: list) -> None:
        """Replace CUDA sessions with FP16 TensorRT engines (dynamic-batch ArcFace, fixed-batch SCRFD)."""
        import gc
        import onnxruntime as ort

        rec_path = Path(rec_onnx) if rec_onnx else None
        if rec_path is not None and rec_path.is_file():
            dyn_path = _ensure_dynamic_rec_onnx(rec_path)
            if dyn_path is not None:
                input_name = getattr(self.rec_model, "input_name", None) or "input.1"
                provider_opts = _trt_provider_options(
                    "g100_fp16_dyn",
                    profile_input=input_name,
                    min_shape="1x3x112x112",
                    opt_shape="32x3x112x112",
                    max_shape="32x3x112x112",
                    workspace_mb=1200,
                )
                old_session = getattr(self.rec_model, "session", None)
                self.rec_model.session = None
                old_session = None
                gc.collect()
                trt_rec = _create_trt_session(dyn_path, provider_opts)
                if trt_rec is not None:
                    try:
                        self.rec_model.session = trt_rec
                        self.rec_model.input_name = trt_rec.get_inputs()[0].name
                        self.rec_model.output_names = [o.name for o in trt_rec.get_outputs()]
                        warm = self.rec_model.get_feat([np.zeros((112, 112, 3), dtype=np.uint8)])
                        if warm is None or np.asarray(warm).size == 0:
                            raise RuntimeError("empty warmup embedding")
                        self.trt_active = True
                        log.info("TensorRT recognition active (FP16, dynamic batch 1-32)")
                    except Exception as exc:
                        log.warning("TensorRT recognition warmup failed (%s); reverting to CUDA", exc)
                        trt_rec = None
                        self.rec_model.session = None
                        self.trt_active = False
                if not self.trt_active:
                    try:
                        restored = ort.InferenceSession(
                            str(rec_path),
                            _ort_session_options(),
                            providers=providers_cfg,
                        )
                        self.rec_model.session = restored
                        self.rec_model.input_name = restored.get_inputs()[0].name
                        self.rec_model.output_names = [o.name for o in restored.get_outputs()]
                    except Exception as exc:
                        log.error("Failed to restore CUDA recognition session: %s", exc)

        if batched_det_path is not None and self.batched_det_session is not None:
            batch = int(getattr(self, "scrfd_batch_size", 4))
            size = int(PAST_FACE_DET_SIZE)
            fixed_path = _ensure_fixed_scrfd_onnx(Path(batched_det_path), batch, size)
            if fixed_path is not None:
                provider_opts = _trt_provider_options(
                    f"scrfd_b{batch}_{size}_fp16",
                    workspace_mb=1200,
                )
                trt_det = _create_trt_session(fixed_path, provider_opts)
                if trt_det is not None:
                    try:
                        in_name = trt_det.get_inputs()[0].name
                        out_names = [o.name for o in trt_det.get_outputs()]
                        trt_det.run(out_names, {in_name: np.zeros((batch, 3, size, size), dtype=np.float32)})
                        self.trt_det_session = trt_det
                        self.trt_det_input_name = in_name
                        self.trt_det_output_names = out_names
                        self.trt_det_batch = batch
                        self.trt_det_size = size
                        self.trt_active = True
                        log.info("TensorRT SCRFD active (FP16, batch=%d, size=%d)", batch, size)
                    except Exception as exc:
                        log.warning("TensorRT SCRFD warmup failed (%s); using CUDA detection", exc)

            closeup_batch = 8
            closeup_size = 320
            closeup_path = _ensure_fixed_scrfd_onnx(Path(batched_det_path), closeup_batch, closeup_size)
            if closeup_path is not None:
                provider_opts = _trt_provider_options(
                    f"scrfd_b{closeup_batch}_{closeup_size}_fp16",
                    workspace_mb=800,
                )
                trt_closeup = _create_trt_session(closeup_path, provider_opts)
                if trt_closeup is not None:
                    try:
                        in_name = trt_closeup.get_inputs()[0].name
                        out_names = [o.name for o in trt_closeup.get_outputs()]
                        trt_closeup.run(
                            out_names,
                            {in_name: np.zeros((closeup_batch, 3, closeup_size, closeup_size), dtype=np.float32)},
                        )
                        self.trt_closeup_session = trt_closeup
                        self.trt_closeup_input_name = in_name
                        self.trt_closeup_output_names = out_names
                        self.trt_closeup_batch = closeup_batch
                        self.trt_closeup_size = closeup_size
                        self.trt_active = True
                        log.info(
                            "TensorRT close-up SCRFD active (FP16, batch=%d, size=%d)",
                            closeup_batch,
                            closeup_size,
                        )
                    except Exception as exc:
                        log.warning("TensorRT close-up SCRFD warmup failed (%s); using CUDA detection", exc)

    @property
    def provider(self) -> str:
        sess = getattr(self.rec_model, "session", None)
        providers = sess.get_providers() if sess is not None else []
        return providers[0] if providers else "unknown"

    def _detect(
        self,
        img: np.ndarray,
        input_size: tuple[int, int] = (FACE_DET_SIZE, FACE_DET_SIZE),
        thresh: float = FACE_DET_THRESH,
        offset: tuple[int, int] = (0, 0),
        rotated: int = 0,
    ) -> list[Detection]:
        if getattr(self, "batched_det_session", None) is not None and distance2bbox is not None:
            dets = self._detect_scrfd_batch([img], input_size, thresh)[0]
            if offset != (0, 0) or rotated:
                ox, oy = offset
                off_arr = np.array([ox, oy, ox, oy], dtype=np.float32)
                kps_off = np.array([ox, oy], dtype=np.float32)
                for d in dets:
                    if ox or oy:
                        d.bbox = d.bbox + off_arr
                        if d.kps is not None:
                            d.kps = d.kps + kps_off
                    d.rotated = rotated
            return dets
        self.det_model.det_thresh = thresh
        det, kpss = self.det_model.detect(img, input_size=input_size, max_num=0)
        return self._build_detections(img, det, kpss, thresh, offset=offset, rotated=rotated)

    def _build_detections(
        self,
        img: np.ndarray,
        det: np.ndarray | None,
        kpss: np.ndarray | None,
        thresh: float,
        offset: tuple[int, int] = (0, 0),
        rotated: int = 0,
    ) -> list[Detection]:
        out: list[Detection] = []
        if det is None or len(det) == 0:
            return out
        ox, oy = offset
        for i in range(det.shape[0]):
            bbox = det[i, :4].astype(np.float32).copy()
            score = float(det[i, 4])
            if score < thresh:
                continue
            kps = kpss[i].astype(np.float32).copy() if kpss is not None else None
            local_bbox = bbox.copy()
            local_kps = kps.copy() if kps is not None else None
            global_bbox = bbox + np.array([ox, oy, ox, oy], dtype=np.float32)
            global_kps = kps + np.array([ox, oy], dtype=np.float32) if kps is not None else None
            out.append(
                Detection(
                    bbox=global_bbox,
                    kps=global_kps,
                    det_score=score,
                    work_img=img,
                    work_bbox=local_bbox,
                    work_kps=local_kps,
                    rotated=rotated,
                )
            )
        return out

    def _detect_scrfd_chunk(
        self,
        imgs: list[np.ndarray],
        input_size: tuple[int, int],
        thresh: float,
        prepped: list[tuple[np.ndarray, int, int, float]] | None = None,
    ) -> list[list[Detection]]:
        """Run one VRAM-bounded SCRFD GPU chunk, bisecting automatically if VRAM is tight."""
        iw, ih = int(input_size[0]), int(input_size[1])
        det_scales: list[float] = []
        n = len(imgs)
        # Pre-fill with normalized zero-padding constant (0 - 127.5) / 128.0 so borders need no per-image memset.
        batch_tensor = np.full((n, 3, ih, iw), -127.5 / 128.0, dtype=np.float32)

        for b_idx, img in enumerate(imgs):
            if prepped is not None and prepped[b_idx] is not None:
                blob, new_w, new_h, det_scale = prepped[b_idx]
            else:
                blob, new_w, new_h, det_scale = prepare_scrfd_input(img, input_size)
            det_scales.append(det_scale)
            batch_tensor[b_idx, :, :new_h, :new_w] = blob

        try:
            net_outs = self.batched_det_session.run(
                self.batched_det_output_names,
                {self.batched_det_input_name: batch_tensor},
            )
        except Exception as exc:
            if len(imgs) > 1:
                mid = len(imgs) // 2
                log.debug("SCRFD chunk size=%d hit GPU error (%s); bisecting", len(imgs), exc)
                p1 = prepped[:mid] if prepped is not None else None
                p2 = prepped[mid:] if prepped is not None else None
                return (
                    self._detect_scrfd_chunk(imgs[:mid], input_size, thresh, prepped=p1)
                    + self._detect_scrfd_chunk(imgs[mid:], input_size, thresh, prepped=p2)
                )
            raise

        return self._decode_scrfd_outputs(net_outs, imgs, ih, iw, det_scales, thresh)

    def _decode_scrfd_outputs(
        self,
        net_outs: list[np.ndarray],
        imgs: list[np.ndarray],
        ih: int,
        iw: int,
        det_scales: list[float],
        thresh: float,
    ) -> list[list[Detection]]:
        fmc = self.det_model.fmc
        strides = self.det_model._feat_stride_fpn
        num_anchors = self.det_model._num_anchors
        use_kps = self.det_model.use_kps
        center_cache = self.det_model.center_cache

        results: list[list[Detection]] = []
        for b_idx, img in enumerate(imgs):
            scores_list, bboxes_list, kpss_list = [], [], []
            det_scale = det_scales[b_idx]
            for s_idx, stride in enumerate(strides):
                scores = net_outs[s_idx][b_idx]
                pos_inds = np.where(scores[:, 0] >= thresh)[0]
                if len(pos_inds) == 0:
                    continue
                height = ih // stride
                width = iw // stride
                key = (height, width, stride)
                anchor_centers = center_cache.get(key)
                if anchor_centers is None:
                    ac = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                    ac = (ac * stride).reshape((-1, 2))
                    if num_anchors > 1:
                        ac = np.stack([ac] * num_anchors, axis=1).reshape((-1, 2))
                    if len(center_cache) < 100:
                        center_cache[key] = ac
                    anchor_centers = ac

                ac_pos = anchor_centers[pos_inds]
                bbox_preds = net_outs[s_idx + fmc][b_idx][pos_inds] * stride
                pos_bboxes = distance2bbox(ac_pos, bbox_preds)
                scores_list.append(scores[pos_inds])
                bboxes_list.append(pos_bboxes)
                if use_kps:
                    kps_preds = net_outs[s_idx + fmc * 2][b_idx][pos_inds] * stride
                    pos_kpss = distance2kps(ac_pos, kps_preds).reshape((-1, 5, 2))
                    kpss_list.append(pos_kpss)

            if not scores_list:
                results.append([])
                continue
            scores_arr = np.vstack(scores_list)
            order = scores_arr.ravel().argsort()[::-1]
            bboxes_arr = np.vstack(bboxes_list) / det_scale
            pre_det = np.hstack((bboxes_arr, scores_arr)).astype(np.float32, copy=False)
            pre_det = pre_det[order, :]
            keep = self.det_model.nms(pre_det)
            det_arr = pre_det[keep, :]
            kpss_arr = (np.vstack(kpss_list) / det_scale)[order, :, :][keep, :, :] if use_kps else None
            results.append(self._build_detections(img, det_arr, kpss_arr, thresh))
        return results

    def _detect_scrfd_batch_trt(
        self,
        imgs: list[np.ndarray],
        input_size: tuple[int, int],
        thresh: float,
        prepped: list[tuple[np.ndarray, int, int, float]] | None = None,
        *,
        session=None,
        input_name: str | None = None,
        output_names: list[str] | None = None,
        batch: int = 0,
    ) -> list[list[Detection]]:
        iw, ih = int(input_size[0]), int(input_size[1])
        sess = session if session is not None else self.trt_det_session
        in_name = input_name if input_name is not None else self.trt_det_input_name
        out_names = output_names if output_names is not None else self.trt_det_output_names
        need = int(batch if batch > 0 else self.trt_det_batch)
        out: list[list[Detection]] = []
        for offset in range(0, len(imgs), need):
            sub_imgs = imgs[offset:offset + need]
            sub_prepped = prepped[offset:offset + need] if prepped is not None else None
            det_scales: list[float] = []
            batch_tensor = np.full((need, 3, ih, iw), -127.5 / 128.0, dtype=np.float32)
            for b_idx, img in enumerate(sub_imgs):
                if sub_prepped is not None and sub_prepped[b_idx] is not None:
                    blob, new_w, new_h, det_scale = sub_prepped[b_idx]
                else:
                    blob, new_w, new_h, det_scale = prepare_scrfd_input(img, input_size)
                det_scales.append(det_scale)
                batch_tensor[b_idx, :, :new_h, :new_w] = blob
            net_outs = sess.run(out_names, {in_name: batch_tensor})
            out.extend(self._decode_scrfd_outputs(net_outs, sub_imgs, ih, iw, det_scales, thresh))
        return out

    def _detect_scrfd_batch(
        self,
        imgs: list[np.ndarray],
        input_size: tuple[int, int],
        thresh: float,
        prepped: list[tuple[np.ndarray, int, int, float]] | None = None,
    ) -> list[list[Detection]]:
        """Run SCRFD over imgs (TensorRT when available, else CUDA chunks)."""
        if not imgs:
            return []
        trt_size = int(getattr(self, "trt_det_size", 0))
        if (
            getattr(self, "trt_det_session", None) is not None
            and trt_size > 0
            and int(input_size[0]) == trt_size
            and int(input_size[1]) == trt_size
        ):
            try:
                return self._detect_scrfd_batch_trt(imgs, input_size, thresh, prepped=prepped)
            except Exception as exc:
                log.warning("TensorRT SCRFD batch failed (%s); falling back to CUDA detection", exc)
                self.trt_det_session = None
        closeup_size = int(getattr(self, "trt_closeup_size", 0))
        if (
            getattr(self, "trt_closeup_session", None) is not None
            and closeup_size > 0
            and int(input_size[0]) == closeup_size
            and int(input_size[1]) == closeup_size
        ):
            try:
                return self._detect_scrfd_batch_trt(
                    imgs,
                    input_size,
                    thresh,
                    prepped=prepped,
                    session=self.trt_closeup_session,
                    input_name=self.trt_closeup_input_name,
                    output_names=self.trt_closeup_output_names,
                    batch=self.trt_closeup_batch,
                )
            except Exception as exc:
                log.warning("TensorRT close-up SCRFD failed (%s); falling back to CUDA detection", exc)
                self.trt_closeup_session = None
        if getattr(self, "batched_det_session", None) is None or distance2bbox is None:
            return [self._detect(img, input_size=input_size, thresh=thresh) for img in imgs]

        max_dim = max(int(input_size[0]), int(input_size[1]))
        base_chunk = max(1, int(getattr(self, "scrfd_batch_size", 4)))
        if max_dim <= 384:
            chunk_size = max(base_chunk * 2, 8)
        elif max_dim <= 704:
            chunk_size = base_chunk
        else:
            chunk_size = 1

        if len(imgs) <= chunk_size:
            return (
                self._detect_scrfd_chunk(imgs, input_size, thresh, prepped=prepped)
                if prepped is not None
                else self._detect_scrfd_chunk(imgs, input_size, thresh)
            )

        out: list[list[Detection]] = []
        for offset in range(0, len(imgs), chunk_size):
            sub_imgs = imgs[offset:offset + chunk_size]
            if prepped is not None:
                out.extend(self._detect_scrfd_chunk(sub_imgs, input_size, thresh, prepped=prepped[offset:offset + chunk_size]))
            else:
                out.extend(self._detect_scrfd_chunk(sub_imgs, input_size, thresh))
        return out

    @staticmethod
    def _tile_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
        boxes = []
        overlap = 0.14
        for ry in range(2):
            for rx in range(2):
                x0 = int(width * 0.5 * (1 - overlap)) if rx else 0
                y0 = int(height * 0.5 * (1 - overlap)) if ry else 0
                x1 = int(width if rx else width * 0.5 * (1 + overlap))
                y1 = int(height if ry else height * 0.5 * (1 + overlap))
                x0, x1 = max(0, x0), min(width, x1)
                y0, y1 = max(0, y0), min(height, y1)
                if x1 - x0 >= 64 and y1 - y0 >= 64:
                    boxes.append((x0, y0, x1, y1))
        return boxes

    @staticmethod
    def _filter_min_size(dets: list[Detection]) -> list[Detection]:
        return [
            d for d in dets
            if (d.bbox[2] - d.bbox[0]) >= 16.0 and (d.bbox[3] - d.bbox[1]) >= 16.0
        ]

    @staticmethod
    def _make_padded_closeup(img: np.ndarray) -> tuple[np.ndarray, int, int]:
        h, w = img.shape[:2]
        pad_x, pad_y = int(w * 0.25), int(h * 0.25)
        padded = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        return padded, pad_x, pad_y

    @staticmethod
    def _unpad_closeup_dets(dets: list[Detection], padded: np.ndarray, pad_x: int, pad_y: int) -> list[Detection]:
        for d in dets:
            d.bbox = np.array(
                [d.bbox[0] - pad_x, d.bbox[1] - pad_y, d.bbox[2] - pad_x, d.bbox[3] - pad_y],
                dtype=np.float32,
            )
            if d.kps is not None:
                d.kps = np.array([[p[0] - pad_x, p[1] - pad_y] for p in d.kps], dtype=np.float32)
            d.work_bbox = (d.bbox + np.array([pad_x, pad_y, pad_x, pad_y])).astype(np.float32)
            d.work_kps = d.kps + np.array([pad_x, pad_y], dtype=np.float32) if d.kps is not None else None
            d.work_img = padded
        return dets

    @staticmethod
    def _unrotate_180_dets(dets: list[Detection], w: int, h: int) -> list[Detection]:
        for d in dets:
            x1, y1, x2, y2 = d.bbox
            d.bbox = np.array([w - x2, h - y2, w - x1, h - y1], dtype=np.float32)
            if d.kps is not None:
                d.kps = np.array([[w - p[0], h - p[1]] for p in d.kps], dtype=np.float32)
            d.rotated = 180
        return dets

    def detect_batch(
        self,
        imgs: list[np.ndarray],
        mode: str = "past",
        det_thresh: float | None = None,
        rescue_closeups: bool = True,
        rescue_rotated: bool = False,
        prepped: list[tuple[np.ndarray, int, int, float]] | None = None,
        defer_crop_metrics: bool = False,
    ) -> list[list[Detection]]:
        """Detect faces across a batch of images and extract all embeddings in large batches."""
        if not imgs:
            return []
        if mode != "past":
            return [self.detect(img, mode=mode, det_thresh=det_thresh) for img in imgs]

        thresh = self.det_thresh if det_thresh is None else float(det_thresh)
        # Slightly softer primary threshold in Past mode improves side-profile recall while quality gates stay strict.
        primary_thresh = min(thresh, 0.42) if det_thresh is None else thresh
        batch_dets = (
            self._detect_scrfd_batch(imgs, (PAST_FACE_DET_SIZE, PAST_FACE_DET_SIZE), primary_thresh, prepped=prepped)
            if prepped is not None
            else self._detect_scrfd_batch(imgs, (PAST_FACE_DET_SIZE, PAST_FACE_DET_SIZE), primary_thresh)
        )

        cleaned: list[list[Detection]] = [self._filter_min_size(dets) for dets in batch_dets]

        # Batch extreme close-up selfie rescues across 0-face non-blank frames (180-deg pass opt-in via rescue_rotated).
        if rescue_closeups:
            rescue_indices = [
                idx for idx, (img, dets) in enumerate(zip(imgs, cleaned))
                if not dets and img.size > 0 and int(np.ptp(img[::16, ::16])) > 4
            ]
            if rescue_indices:
                rescue_thresh = max(0.35, primary_thresh - 0.08)
                use_batched_det = getattr(self, "batched_det_session", None) is not None
                if use_batched_det:
                    padded_items = [self._make_padded_closeup(imgs[idx]) for idx in rescue_indices]
                    closeup_batch = self._detect_scrfd_batch(
                        [p[0] for p in padded_items],
                        (320, 320),
                        rescue_thresh,
                    )
                    still_empty: list[tuple[int, np.ndarray]] = []
                    for idx, (padded, pad_x, pad_y), raw_dets in zip(rescue_indices, padded_items, closeup_batch):
                        filtered = self._filter_min_size(self._unpad_closeup_dets(raw_dets, padded, pad_x, pad_y))
                        if filtered:
                            cleaned[idx] = filtered
                        elif rescue_rotated:
                            still_empty.append((idx, cv2.rotate(imgs[idx], cv2.ROTATE_180)))
                    if still_empty:
                        rot_batch = self._detect_scrfd_batch([item[1] for item in still_empty], (320, 320), 0.42)
                        for (idx, _rot_img), raw_dets in zip(still_empty, rot_batch):
                            h, w = imgs[idx].shape[:2]
                            filtered = self._filter_min_size(self._unrotate_180_dets(raw_dets, w, h))
                            if filtered:
                                cleaned[idx] = filtered
                else:
                    for idx in rescue_indices:
                        filtered = self._filter_min_size(
                            self._padded_closeup(imgs[idx], base_thresh=primary_thresh, input_size=(320, 320))
                        )
                        if not filtered and rescue_rotated:
                            filtered = self._filter_min_size(
                                self._rotated_pass(imgs[idx], 180, input_size=(320, 320))
                            )
                        if filtered:
                            cleaned[idx] = filtered

        all_dets: list[Detection] = []
        for idx, dets in enumerate(cleaned):
            merged = merge_detections(dets)
            cleaned[idx] = merged
            all_dets.extend(merged)

        batch_size = 32 if getattr(self, "cuda_active", False) else 16
        if defer_crop_metrics:
            self._finalize_batch(all_dets, batch_size=batch_size, defer_crop_metrics=True)
        else:
            self._finalize_batch(all_dets, batch_size=batch_size)
        return cleaned

    def detect(self, img: np.ndarray, mode: str = "thorough", det_thresh: float | None = None) -> list[Detection]:
        h, w = img.shape[:2]
        thresh = self.det_thresh if det_thresh is None else float(det_thresh)
        long_side = max(h, w)

        if mode == "past":
            dets = self._detect(img, (PAST_FACE_DET_SIZE, PAST_FACE_DET_SIZE), thresh)
            dets = [
                d for d in dets
                if (d.bbox[2] - d.bbox[0]) >= 16.0 and (d.bbox[3] - d.bbox[1]) >= 16.0
            ]
        elif mode == "fast":
            dets = self._detect(img, (FAST_FACE_DET_SIZE, FAST_FACE_DET_SIZE), thresh)
            if not dets and long_side > 1600:
                dets.extend(self._detect(img, (1280, 1280), max(0.35, thresh - 0.05)))
        else:
            dets = self._detect(img, (FACE_DET_SIZE, FACE_DET_SIZE), thresh)
            if long_side > 2400:
                for (x0, y0, x1, y1) in self._tile_boxes(w, h):
                    tile = img[y0:y1, x0:x1]
                    if max(tile.shape[:2]) > 1100:
                        scale = 1100.0 / max(tile.shape[:2])
                        tile_small = cv2.resize(tile, (int(tile.shape[1] * scale), int(tile.shape[0] * scale)))
                    else:
                        scale = 1.0
                        tile_small = tile
                    tile_dets = self._detect(tile_small, (FACE_DET_SIZE, FACE_DET_SIZE), thresh)
                    for d in tile_dets:
                        d.bbox = np.array(
                            [
                                d.bbox[0] / scale + x0,
                                d.bbox[1] / scale + y0,
                                d.bbox[2] / scale + x0,
                                d.bbox[3] / scale + y0,
                            ],
                            dtype=np.float32,
                        )
                        if d.kps is not None:
                            d.kps = np.array(
                                [[p[0] / scale + x0, p[1] / scale + y0] for p in d.kps],
                                dtype=np.float32,
                            )
                        d.work_bbox = d.bbox
                        d.work_kps = d.kps
                        d.work_img = img
                    dets.extend(tile_dets)
            if not dets:
                dets.extend(self._detect(img, (1600, 1600), max(0.35, thresh - 0.05)))
            if not dets:
                dets.extend(self._padded_closeup(img, thresh))
            if not dets:
                dets.extend(self._rotated_pass(img, 180))

        dets = merge_detections(dets)
        self._finalize_batch(dets)
        return dets

    def _padded_closeup(
        self,
        img: np.ndarray,
        base_thresh: float | None = None,
        input_size: tuple[int, int] | None = None,
    ) -> list[Detection]:
        padded, pad_x, pad_y = self._make_padded_closeup(img)
        thresh = max(0.35, (self.det_thresh if base_thresh is None else base_thresh) - 0.08)
        sz = input_size or (FACE_DET_SIZE, FACE_DET_SIZE)
        dets = self._detect(padded, sz, thresh, offset=(0, 0))
        return self._unpad_closeup_dets(dets, padded, pad_x, pad_y)

    def _rotated_pass(
        self,
        img: np.ndarray,
        angle: int,
        input_size: tuple[int, int] | None = None,
    ) -> list[Detection]:
        if angle == 180:
            work = cv2.rotate(img, cv2.ROTATE_180)
            sz = input_size or (FACE_DET_SIZE, FACE_DET_SIZE)
            dets = self._detect(work, sz, 0.42)
            h, w = img.shape[:2]
            return self._unrotate_180_dets(dets, w, h)
        return []

    def _populate_metrics_and_crop(self, det: Detection, aligned_blur: np.ndarray) -> None:
        work_img = det.work_img
        work_kps = det.work_kps
        gray = cv2.cvtColor(aligned_blur, cv2.COLOR_BGR2GRAY)
        det.blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        bbox = det.bbox
        size_px = float(min(max(0, bbox[2] - bbox[0]), max(0, bbox[3] - bbox[1])))
        det.size_px = size_px

        size_score = min(1.0, size_px / 110.0)
        blur_score = min(1.0, det.blur / 450.0)
        det.quality = float(0.48 * det.det_score + 0.30 * size_score + 0.22 * blur_score)

        try:
            det.crop = align_face(work_img, work_kps, image_size=256)
        except Exception as exc:
            log.debug("Face 256px crop alignment failed: %s", exc)
            det.crop = None

    def finish_deferred_crop_metrics(self, det: Detection) -> None:
        """Compute deferred Laplacian blur, quality, and 256px crop outside the GPU thread."""
        aligned_blur = getattr(det, "_aligned_blur", None)
        if aligned_blur is None and det.work_img is not None and det.work_kps is not None:
            aligned_blur = align_face(det.work_img, det.work_kps, image_size=112)
        if aligned_blur is not None:
            self._populate_metrics_and_crop(det, aligned_blur)
            det._aligned_blur = None

    def _run_rec_chunk(self, chunk: list[tuple[Detection, np.ndarray]]) -> list[tuple[Detection, np.ndarray, np.ndarray]] | None:
        """Run batched ArcFace recognition on a chunk, bisecting automatically if VRAM is tight."""
        crops = [aligned for _, aligned in chunk]
        try:
            feats = np.asarray(self.rec_model.get_feat(crops), dtype=np.float32)
            if feats.ndim == 1:
                feats = feats.reshape(1, -1)
            if feats.shape[0] != len(chunk):
                raise ValueError(f"Expected {len(chunk)} embeddings, got {feats.shape[0]}")
            return [(det, aligned, feats[i]) for i, (det, aligned) in enumerate(chunk)]
        except Exception as exc:
            if len(chunk) > 1:
                mid = len(chunk) // 2
                log.debug("ArcFace chunk size=%d hit error (%s); bisecting", len(chunk), exc)
                left = self._run_rec_chunk(chunk[:mid])
                right = self._run_rec_chunk(chunk[mid:])
                if left is not None and right is not None:
                    return left + right
            return None

    def _finalize_batch(
        self,
        dets: list[Detection],
        batch_size: int = 16,
        defer_crop_metrics: bool = False,
    ) -> None:
        """Compute embeddings and crops for detections, batching ArcFace inference when possible."""
        if not dets:
            return
        if len(dets) == 1 or not hasattr(self.rec_model, "get_feat"):
            for det in dets:
                self._finalize(det)
            return

        rec_input = getattr(self.rec_model, "input_size", (112, 112))
        rec_size = int(rec_input[0]) if rec_input else 112

        aligned_pairs: list[tuple[Detection, np.ndarray]] = []
        for det in dets:
            if det.work_img is None or det.work_kps is None:
                det.embedding = None
                continue
            try:
                aligned = align_face(det.work_img, det.work_kps, image_size=rec_size)
                aligned_pairs.append((det, aligned))
            except Exception as exc:
                log.warning("Face alignment failed (det_score=%.2f): %s", det.det_score, exc)
                det.embedding = None

        for offset in range(0, len(aligned_pairs), batch_size):
            chunk = aligned_pairs[offset:offset + batch_size]
            res = self._run_rec_chunk(chunk)
            if res is None:
                for det, _ in chunk:
                    self._finalize(det)
                continue

            for det, aligned_rec, raw_vec in res:
                emb = raw_vec.reshape(-1)
                if emb.size == 0 or not np.all(np.isfinite(emb)):
                    det.embedding = None
                    continue
                norm = float(np.linalg.norm(emb))
                if norm <= 1e-9:
                    det.embedding = None
                    continue
                det.embedding = emb / norm
                aligned_blur = (
                    aligned_rec
                    if rec_size == 112
                    else align_face(det.work_img, det.work_kps, image_size=112)
                )
                if defer_crop_metrics:
                    det._aligned_blur = aligned_blur
                else:
                    self._populate_metrics_and_crop(det, aligned_blur)

    def _finalize(self, det: Detection) -> None:
        work_img = det.work_img
        work_kps = det.work_kps
        if work_img is None or work_kps is None:
            det.embedding = None
            return

        rec_input = getattr(self.rec_model, "input_size", (112, 112))
        rec_size = int(rec_input[0]) if rec_input else 112

        try:
            aligned_rec = align_face(work_img, work_kps, image_size=rec_size)
            emb = extract_face_embedding(
                self.rec_model,
                work_img,
                aligned_rec,
                det.work_bbox,
                work_kps,
                det.det_score,
            )
        except Exception as exc:
            log.warning("Face embedding failed (det_score=%.2f): %s", det.det_score, exc)
            det.embedding = None
            return
        if emb is None:
            det.embedding = None
            return
        det.embedding = emb

        aligned_blur = aligned_rec if rec_size == 112 else align_face(work_img, work_kps, image_size=112)
        self._populate_metrics_and_crop(det, aligned_blur)

    def detect_reference(self, img_rgb: np.ndarray) -> list[Detection]:
        img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        dets = self.detect(img, mode="thorough")
        dets = [d for d in dets if d.embedding is not None and d.crop is not None]
        dets.sort(key=lambda d: (d.quality, d.size_px), reverse=True)
        return dets


_engine: FaceEngine | None = None
_last_engine_status: dict = {"provider": None, "cuda_active": None, "batched_det": False}


def get_face_engine() -> FaceEngine:
    global _engine, _last_engine_status
    if _engine is None:
        _engine = FaceEngine()
        _last_engine_status = {
            "provider": _engine.provider,
            "cuda_active": bool(getattr(_engine, "cuda_active", False)),
            "batched_det": bool(getattr(_engine, "batched_det_session", None)),
        }
    return _engine


def get_face_engine_status() -> dict:
    """Return actual runtime acceleration status without blocking to load weights if not loaded."""
    if _engine is not None:
        return {
            "loaded": True,
            "provider": _engine.provider,
            "cuda_active": bool(getattr(_engine, "cuda_active", False)),
            "batched_det": bool(getattr(_engine, "batched_det_session", None)),
        }
    return {"loaded": False, **_last_engine_status}


def unload_face_engine() -> None:
    global _engine
    if _engine is not None:
        _engine = None
        import gc

        gc.collect()
        log.debug("Unloaded face engine")
