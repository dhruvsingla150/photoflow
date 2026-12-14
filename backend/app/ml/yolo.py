"""Lightweight person/body detector used for body-only and no-people classification."""
from __future__ import annotations

import logging
import time

import numpy as np

from ..config import YOLO_MODEL

log = logging.getLogger("photoflow.yolo")


class PersonDetector:
    def __init__(self) -> None:
        import torch
        from ultralytics import YOLO

        t0 = time.monotonic()
        self.device: int | str = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(YOLO_MODEL)
        self.conf = 0.55
        log.info(
            "YOLO person detector ready in %.2fs (device=%s, conf=%.2f)",
            time.monotonic() - t0,
            "cuda:0" if self.device == 0 else "cpu",
            self.conf,
        )

    def detect(self, img_bgr: np.ndarray) -> list[dict]:
        h, w = img_bgr.shape[:2]
        results = self.model.predict(
            img_bgr,
            classes=[0],
            conf=self.conf,
            imgsz=640,
            device=self.device,
            verbose=False,
            max_det=40,
        )
        out = []
        if not results:
            return out
        boxes = results[0].boxes
        if boxes is None:
            return out
        for conf, xyxy in zip(boxes.conf.cpu().numpy(), boxes.xyxy.cpu().numpy()):
            area_frac = float(((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])) / max(1, w * h))
            if area_frac >= 0.012:
                out.append({"score": float(conf), "area_frac": area_frac, "bbox": xyxy.tolist()})
        return out


_engine: PersonDetector | None = None


def get_person_detector() -> PersonDetector:
    global _engine
    if _engine is None:
        _engine = PersonDetector()
    return _engine


def unload_person_detector() -> None:
    global _engine
    if _engine is not None:
        _engine = None
        import gc

        gc.collect()
