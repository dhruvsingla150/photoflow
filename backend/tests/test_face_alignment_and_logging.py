"""Tests for face alignment (scikit-image >= 0.26 API) and structured logging."""
from __future__ import annotations

import logging
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from app.logging_setup import configure_logging
from app.ml.face import (
    Detection,
    FaceEngine,
    _ARCFACE_DST,
    align_face,
    estimate_face_norm,
    extract_face_embedding,
)


def test_estimate_face_norm_and_align_face_no_future_warnings():
    img = np.zeros((320, 320, 3), dtype=np.uint8)
    img[90:230, 90:230] = (120, 180, 210)
    lmk = _ARCFACE_DST * 2.0 + np.array([35.0, 42.0], dtype=np.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mat_112 = estimate_face_norm(lmk, image_size=112)
        crop_112 = align_face(img, lmk, image_size=112)
        crop_256 = align_face(img, lmk, image_size=256)

    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert future_warnings == []
    assert mat_112.shape == (2, 3)
    assert np.all(np.isfinite(mat_112))
    assert crop_112.shape == (112, 112, 3)
    assert crop_256.shape == (256, 256, 3)
    assert int(crop_112.sum()) > 0
    assert int(crop_256.sum()) > 0


def test_estimate_face_norm_rejects_invalid_and_degenerate_landmarks():
    with pytest.raises(ValueError, match="landmarks"):
        estimate_face_norm(np.zeros((4, 2), dtype=np.float32), image_size=112)

    with pytest.raises(ValueError, match="landmarks"):
        estimate_face_norm(np.full((5, 2), np.nan, dtype=np.float32), image_size=112)

    with pytest.raises(ValueError, match="image_size"):
        estimate_face_norm(_ARCFACE_DST, image_size=100)

    # Identical points make similarity estimation ill-conditioned (FailedEstimation).
    with pytest.raises(ValueError, match="Similarity transform"):
        estimate_face_norm(np.ones((5, 2), dtype=np.float32) * 50.0, image_size=112)


def test_face_engine_finalize_uses_single_112_align_and_no_warnings():
    called_shapes: list[tuple[int, ...]] = []

    class _FakeRecModel:
        input_size = (112, 112)

        def get_feat(self, aligned: np.ndarray) -> np.ndarray:
            called_shapes.append(aligned.shape)
            vec = np.arange(512, dtype=np.float32) + 1.0
            return vec.reshape(1, 512)

        def get(self, img, face):  # pragma: no cover - must NOT be invoked
            raise AssertionError("ArcFaceONNX.get (and deprecated face_align) should not be called")

    engine = FaceEngine.__new__(FaceEngine)
    engine.rec_model = _FakeRecModel()
    engine.det_thresh = 0.5

    img = np.random.default_rng(11).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    kps = _ARCFACE_DST + np.array([80.0, 90.0], dtype=np.float32)
    det = Detection(
        bbox=np.array([80.0, 90.0, 200.0, 210.0], dtype=np.float32),
        kps=kps,
        det_score=0.92,
        work_img=img,
        work_bbox=np.array([80.0, 90.0, 200.0, 210.0], dtype=np.float32),
        work_kps=kps,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        engine._finalize(det)

    assert [w for w in caught if issubclass(w.category, FutureWarning)] == []
    assert called_shapes == [(112, 112, 3)]
    assert det.embedding is not None
    assert det.embedding.shape == (512,)
    assert abs(float(np.linalg.norm(det.embedding)) - 1.0) < 1e-5
    assert det.crop is not None
    assert det.crop.shape == (256, 256, 3)
    assert det.blur > 0.0
    assert det.quality > 0.0


def test_extract_face_embedding_zero_vector_returns_none():
    fake = SimpleNamespace(get_feat=lambda _aligned: np.zeros((1, 512), dtype=np.float32))
    out = extract_face_embedding(
        fake,
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.zeros((112, 112, 3), dtype=np.uint8),
        None,
        _ARCFACE_DST,
        0.9,
    )
    assert out is None


def test_configure_logging_idempotent_and_plain_file(tmp_path):
    log_path = tmp_path / "logs" / "photoflow.log"
    configure_logging(level_name="INFO", log_file=log_path)
    configure_logging(level_name="DEBUG", log_file=log_path)

    root = logging.getLogger()
    managed = [h for h in root.handlers if getattr(h, "_photoflow_managed", False)]
    assert len(managed) == 2

    test_log = logging.getLogger("photoflow.test")
    test_log.debug("debug visibility check %d", 42)
    test_log.info("structured info message")
    for h in managed:
        h.flush()

    text = log_path.read_text(encoding="utf-8")
    assert "debug visibility check 42" in text
    assert "structured info message" in text
    assert "\033[" not in text


def test_summarize_for_log_compacts_large_lists_and_blobs():
    from app.logging_setup import summarize_for_log

    huge = list(range(8696, 15802))
    summary = summarize_for_log(
        {
            "batch_id": "be8b8a6e2cc84c7d",
            "moved": 352,
            "unmatched": huge,
            "blob": b"0" * 512,
            "long_text": "x" * 500,
        }
    )
    assert summary["batch_id"] == "be8b8a6e2cc84c7d"
    assert summary["moved"] == 352
    assert isinstance(summary["unmatched"], str)
    assert "8696" in summary["unmatched"]
    assert "15801" not in summary["unmatched"]
    assert "7,106 total" in summary["unmatched"]
    assert summary["blob"] == "<bytes len=512>"
    assert "500 chars" in summary["long_text"]


def test_organize_move_files_returns_int_unmatched_and_system_logs_endpoint(client, make_library, make_image, tmp_path):
    from app import db
    from app.services import taxonomy
    from app.services.jobs import JobContext

    lib_id, root, _out = make_library("LogSummary")
    # Without matching rules, photos remain unmatched (int count, not raw ID list).
    db.ex("DELETE FROM taxonomy_nodes WHERE library_id=?", (lib_id,))
    f1 = make_image(root / "solo.jpg", color=(255, 0, 0))
    f2 = make_image(root / "unmatched.jpg", color=(0, 255, 0))
    db.ex(
        """INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime, face_count, body_count, recognized_count, faces_analyzed, bodies_analyzed)
           VALUES (?,?,?,?,?,?,?,0,0,0,1,1)""",
        (lib_id, str(f1), "solo.jpg", "solo.jpg", ".jpg", f1.stat().st_size, 1.0),
    )
    db.ex(
        """INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime, face_count, body_count, recognized_count, faces_analyzed, bodies_analyzed)
           VALUES (?,?,?,?,?,?,?,1,0,0,0,0)""",
        (lib_id, str(f2), "unmatched.jpg", "unmatched.jpg", ".jpg", f2.stat().st_size, 1.0),
    )

    jid = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "organize", "running", "{}", "2026-12-16T00:00:00+00:00"),
    )
    res = taxonomy.move_files(JobContext(jid, lib_id), lib_id, {"include_duplicates": False})
    assert isinstance(res["unmatched"], int)
    assert res["unmatched"] == 2
    assert res["moved"] == 0

    log_path = tmp_path / "app.log"
    configure_logging(level_name="INFO", log_file=log_path)
    sys_resp = client.get("/api/system")
    assert sys_resp.status_code == 200
    assert sys_resp.json()["log_path"] == str(log_path.resolve())

    # Trigger an HTTP mutation + 404 to confirm middleware logs cleanly without error
    assert client.post(f"/api/libraries/{lib_id}/people", json={"name": "Aria"}).status_code == 200
    assert client.get("/api/photos/999999").status_code == 404

    logs_resp = client.get("/api/system/logs?lines=50")
    assert logs_resp.status_code == 200
    joined = "\n".join(logs_resp.json()["lines"])
    assert "/api/libraries/" in joined and "/people" in joined
    assert "/api/photos/999999 -> 404" in joined
