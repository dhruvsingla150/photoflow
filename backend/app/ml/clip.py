"""SigLIP semantic embedding engine."""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

from ..config import CLIP_BATCH_SIZE, CLIP_MODEL_NAME

log = logging.getLogger("photoflow.clip")


class ClipEngine:
    def __init__(self) -> None:
        import torch
        from transformers import AutoProcessor, SiglipModel
        from transformers.utils import logging as hf_logging

        t0 = time.monotonic()
        if not logging.getLogger().isEnabledFor(logging.DEBUG):
            hf_logging.set_verbosity_error()
            if hasattr(hf_logging, "disable_progress_bar"):
                hf_logging.disable_progress_bar()

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        log.info("Loading SigLIP model %s on %s...", CLIP_MODEL_NAME, self.device)
        try:
            self.processor = AutoProcessor.from_pretrained(CLIP_MODEL_NAME, local_files_only=True)
            self.model = SiglipModel.from_pretrained(
                CLIP_MODEL_NAME, dtype=dtype, local_files_only=True
            ).to(self.device).eval()
        except Exception:
            log.info("Local SigLIP cache miss for %s; downloading from HuggingFace...", CLIP_MODEL_NAME)
            self.processor = AutoProcessor.from_pretrained(CLIP_MODEL_NAME)
            self.model = SiglipModel.from_pretrained(CLIP_MODEL_NAME, dtype=dtype).to(self.device).eval()
        self.dtype = dtype
        self.lock = threading.Lock()
        log.info(
            "SigLIP ready in %.2fs (model=%s, device=%s, dtype=%s)",
            time.monotonic() - t0,
            CLIP_MODEL_NAME,
            self.device,
            str(dtype).replace("torch.", ""),
        )

    def _normalize(self, tensor):
        return tensor / tensor.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-9)

    def _features(self, output):
        if self.torch.is_tensor(output):
            return output
        pooler = getattr(output, "pooler_output", None)
        if pooler is not None:
            return pooler
        if isinstance(output, (tuple, list)) and output:
            return output[0]
        raise RuntimeError(f"Unexpected feature output type: {type(output)}")

    def embed_images(self, images: list) -> np.ndarray:
        if not images:
            return np.zeros((0, 0), dtype=np.float16)
        with self.lock, self.torch.inference_mode():
            try:
                inputs = self.processor(images=images, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(self.device, dtype=self.dtype)
                feats = self._features(self.model.get_image_features(pixel_values=pixel_values))
            except Exception as exc:
                message = str(exc)
                torch = self.torch
                if "out of memory" in message.lower():
                    torch.cuda.empty_cache()
                    if len(images) > 1:
                        mid = len(images) // 2
                        a = self.embed_images(images[:mid])
                        b = self.embed_images(images[mid:])
                        return np.concatenate([a, b], axis=0)
                    log.warning("CLIP image embedding failed on single image: %s", message[:200])
                    return np.zeros((len(images), 0), dtype=np.float16)
                raise
            feats = self._normalize(feats.float()).cpu().numpy().astype(np.float16)
        return feats

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        with self.lock, self.torch.inference_mode():
            inputs = self.processor(
                text=texts, padding="max_length", truncation=True, max_length=64, return_tensors="pt"
            )
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            feats = self._features(
                self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            )
            feats = self._normalize(feats.float()).cpu().numpy().astype(np.float32)
        return feats


_engine: ClipEngine | None = None


def get_clip_engine() -> ClipEngine:
    global _engine
    if _engine is None:
        _engine = ClipEngine()
    return _engine
