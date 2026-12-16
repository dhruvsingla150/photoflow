"""Face detection + recognition engine built on antelopev2 (SCRFD + ResNet100 ArcFace)."""
from __future__ import annotations

import contextlib
import io
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from skimage.transform import SimilarityTransform

from ..config import (
    BASE_DIR,
    FACE_DET_SIZE,
    FACE_DET_THRESH,
    FACE_MODEL_NAME,
    FAST_FACE_DET_SIZE,
    PAST_FACE_DET_SIZE,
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
except Exception as exc:  # pragma: no cover
    FaceAnalysis = None
    Face = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def estimate_face_norm(landmarks: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Estimate the 2x3 ArcFace similarity transform matrix from 5 facial landmarks."""
    pts = np.asarray(landmarks, dtype=np.float32)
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

    dst = _ARCFACE_DST * ratio
    dst[:, 0] += diff_x

    if hasattr(SimilarityTransform, "from_estimate"):
        tform = SimilarityTransform.from_estimate(pts, dst)
        if not tform:
            raise ValueError(f"Similarity transform estimation failed: {tform}")
    else:  # pragma: no cover - compatibility fallback for scikit-image < 0.26
        tform = SimilarityTransform()
        if not tform.estimate(pts, dst):
            raise ValueError("Similarity transform estimation failed")

    matrix = np.asarray(tform.params[0:2, :], dtype=np.float64)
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
    dets = sorted(dets, key=lambda d: d.det_score, reverse=True)
    kept: list[Detection] = []
    for det in dets:
        duplicate = False
        for other in kept:
            iou = _iou(det.bbox, other.bbox)
            if iou >= 0.45:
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
        t0 = time.monotonic()
        log.info("Loading face engine (%s, det_size=%d)...", FACE_MODEL_NAME, FACE_DET_SIZE)

        def _load_app():
            app = FaceAnalysis(
                name=FACE_MODEL_NAME,
                root=str(BASE_DIR),
                allowed_modules=["detection", "recognition"],
                providers=[
                    (
                        "CUDAExecutionProvider",
                        {
                            "arena_extend_strategy": "kSameAsRequested",
                            "gpu_mem_limit": str(1800 * 1024 * 1024),
                        },
                    ),
                    "CPUExecutionProvider",
                ],
            )
            app.prepare(ctx_id=0, det_size=(FACE_DET_SIZE, FACE_DET_SIZE), det_thresh=FACE_DET_THRESH)
            return app

        self.app = _capture_library_stdout(_load_app)
        self.rec_model = self.app.models["recognition"]
        self.det_model = self.app.det_model
        self.det_thresh = FACE_DET_THRESH
        providers = self.rec_model.session.get_providers()
        log.info(
            "Face engine ready in %.2fs (provider=%s, providers=%s, thresh=%.2f)",
            time.monotonic() - t0,
            self.provider,
            providers,
            self.det_thresh,
        )

    @property
    def provider(self) -> str:
        providers = self.rec_model.session.get_providers()
        return providers[0] if providers else "unknown"

    def _detect(
        self,
        img: np.ndarray,
        input_size: tuple[int, int] = (FACE_DET_SIZE, FACE_DET_SIZE),
        thresh: float = FACE_DET_THRESH,
        offset: tuple[int, int] = (0, 0),
        rotated: int = 0,
    ) -> list[Detection]:
        self.det_model.det_thresh = thresh
        det, kpss = self.det_model.detect(img, input_size=input_size, max_num=0)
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

    @staticmethod
    def _tile_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
        boxes = []
        overlap = 0.14
        for ry in range(2):
            for rx in range(2):
                x0 = int(rx * width * 0.5 * (1 + overlap)) if rx else 0
                y0 = int(ry * height * 0.5 * (1 + overlap)) if ry else 0
                if rx:
                    x0 = int(width * 0.5 * (1 - overlap))
                if ry:
                    y0 = int(height * 0.5 * (1 - overlap))
                x1 = int(width if rx else width * 0.5 * (1 + overlap))
                y1 = int(height if ry else height * 0.5 * (1 + overlap))
                x0, x1 = max(0, x0), min(width, x1)
                y0, y1 = max(0, y0), min(height, y1)
                if x1 - x0 >= 64 and y1 - y0 >= 64:
                    boxes.append((x0, y0, x1, y1))
        return boxes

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
                                [
                                    [p[0] / scale + x0, p[1] / scale + y0] for p in d.kps
                                ],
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

    def _padded_closeup(self, img: np.ndarray, base_thresh: float | None = None) -> list[Detection]:
        h, w = img.shape[:2]
        pad = 0.25
        pad_x, pad_y = int(w * pad), int(h * pad)
        padded = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        thresh = max(0.35, (self.det_thresh if base_thresh is None else base_thresh) - 0.1)
        dets = self._detect(padded, (FACE_DET_SIZE, FACE_DET_SIZE), thresh, offset=(0, 0))
        out = []
        for d in dets:
            d.bbox = np.array(
                [d.bbox[0] - pad_x, d.bbox[1] - pad_y, d.bbox[2] - pad_x, d.bbox[3] - pad_y],
                dtype=np.float32,
            )
            if d.kps is not None:
                d.kps = np.array(
                    [[p[0] - pad_x, p[1] - pad_y] for p in d.kps], dtype=np.float32
                )
            d.work_bbox = (d.bbox + np.array([pad_x, pad_y, pad_x, pad_y])).astype(np.float32)
            d.work_kps = d.kps + np.array([pad_x, pad_y], dtype=np.float32)
            d.work_img = padded
            out.append(d)
        return out

    def _rotated_pass(self, img: np.ndarray, angle: int) -> list[Detection]:
        if angle == 180:
            work = cv2.rotate(img, cv2.ROTATE_180)
            dets = self._detect(work, (FACE_DET_SIZE, FACE_DET_SIZE), 0.42)
            h, w = img.shape[:2]
            for d in dets:
                x1, y1, x2, y2 = d.bbox
                d.bbox = np.array([w - x2, h - y2, w - x1, h - y1], dtype=np.float32)
                if d.kps is not None:
                    d.kps = np.array(
                        [[w - p[0], h - p[1]] for p in d.kps], dtype=np.float32
                    )
                d.rotated = 180
            return dets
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

    def _finalize_batch(self, dets: list[Detection], batch_size: int = 8) -> None:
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
            crops = [aligned for _, aligned in chunk]
            try:
                feats = np.asarray(self.rec_model.get_feat(crops), dtype=np.float32)
                if feats.ndim == 1:
                    feats = feats.reshape(1, -1)
                if feats.shape[0] != len(chunk):
                    raise ValueError(f"Expected {len(chunk)} embeddings, got {feats.shape[0]}")
            except Exception as exc:
                log.debug("Batch face embedding failed, falling back per-face: %s", exc)
                for det, _ in chunk:
                    self._finalize(det)
                continue

            for (det, aligned_rec), raw_vec in zip(chunk, feats):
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


def get_face_engine() -> FaceEngine:
    global _engine
    if _engine is None:
        _engine = FaceEngine()
    return _engine


def unload_face_engine() -> None:
    global _engine
    if _engine is not None:
        _engine = None
        import gc

        gc.collect()
        log.debug("Unloaded face engine")
