"""Tests for Past mode pipeline, single-pass face detection, batched embeddings, and API wiring."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from app import db
from app.ml.face import FaceEngine, _ARCFACE_DST
from app.services import images, pipeline
from app.services.jobs import JobContext


def test_face_engine_past_mode_is_single_pass_and_batches_embeddings():
    detect_calls: list[tuple[tuple[int, int], float]] = []
    batch_sizes: list[int] = []

    class _FakeDetModel:
        det_thresh = 0.5

        def detect(self, img, input_size, max_num=0):
            detect_calls.append((tuple(input_size), float(self.det_thresh)))
            # Return two faces on first pass
            det = np.array(
                [
                    [40.0, 40.0, 140.0, 140.0, 0.92],
                    [180.0, 40.0, 280.0, 140.0, 0.88],
                ],
                dtype=np.float32,
            )
            kpss = np.stack([
                _ARCFACE_DST + np.array([40.0, 40.0], dtype=np.float32),
                _ARCFACE_DST + np.array([180.0, 40.0], dtype=np.float32),
            ])
            return det, kpss

    class _FakeRecModel:
        input_size = (112, 112)

        def get_feat(self, crops):
            batch_sizes.append(len(crops))
            rng = np.random.default_rng(7)
            return rng.normal(size=(len(crops), 512)).astype(np.float32)

    engine = FaceEngine.__new__(FaceEngine)
    engine.det_model = _FakeDetModel()
    engine.rec_model = _FakeRecModel()
    engine.det_thresh = 0.5

    # Even on a large image with 0 faces, Past mode runs exactly ONE 800x800 pass
    class _EmptyDetModel(_FakeDetModel):
        def detect(self, img, input_size, max_num=0):
            detect_calls.append((tuple(input_size), float(self.det_thresh)))
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

    engine.det_model = _EmptyDetModel()
    large_blank = np.zeros((3000, 3000, 3), dtype=np.uint8)
    assert engine.detect(large_blank, mode="past") == []
    assert detect_calls == [((800, 800), 0.5)]

    # With multiple faces, _finalize_batch extracts embeddings in a single get_feat batch
    detect_calls.clear()
    engine.det_model = _FakeDetModel()
    img = np.random.default_rng(3).integers(0, 255, (320, 360, 3), dtype=np.uint8)
    dets = engine.detect(img, mode="past")
    assert detect_calls == [((800, 800), 0.5)]
    assert batch_sizes == [2]
    assert len(dets) == 2
    assert all(d.embedding is not None and d.crop is not None for d in dets)


def test_past_mode_pipeline_skips_yolo_and_siglip(client, make_library, make_image, monkeypatch):
    lib_id, root, _ = make_library("PastLib")
    make_image(root / "a.jpg", color=(180, 120, 90))
    make_image(root / "b.jpg", color=(90, 140, 200))

    calls: list[str] = []

    class _FakeEngine:
        provider = "FakeCUDA"

        def detect(self, img, mode="past", det_thresh=None):
            calls.append(f"detect:{mode}")
            return []

    monkeypatch.setattr("app.services.faces.get_face_engine", lambda: _FakeEngine())
    monkeypatch.setattr(
        pipeline,
        "run_bodies",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("run_bodies must not run in Past mode")),
    )
    monkeypatch.setattr(
        pipeline,
        "run_semantics",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("run_semantics must not run in Past mode")),
    )

    job_id = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "analyze", "running", '{"mode":"past"}', "2026-12-15T00:00:00+00:00"),
    )
    ctx = JobContext(job_id, lib_id)
    stats = pipeline.run_kind(ctx, "analyze", lib_id, {"mode": "past"})

    assert stats["photos"] == 2
    assert stats["analyzed"] == 2
    assert calls == ["detect:past", "detect:past"]
    rows = db.q("SELECT faces_analyzed, bodies_analyzed, clip_analyzed FROM photos WHERE library_id=?", (lib_id,))
    assert all(r["faces_analyzed"] == 1 and r["bodies_analyzed"] == 0 and r["clip_analyzed"] == 0 for r in rows)


def test_create_library_defaults_to_past_mode_and_analyze_accepts_past(client, tmp_path, monkeypatch):
    photos_dir = tmp_path / "wa_photos"
    photos_dir.mkdir()
    queued: list[tuple[int, str, dict]] = []

    def _fake_create_job(lib_id, kind, meta=None):
        queued.append((lib_id, kind, dict(meta or {})))
        return {"id": 99, "library_id": lib_id, "kind": kind, "status": "queued"}

    monkeypatch.setattr("app.api.libraries.jobs.create_job", _fake_create_job)

    resp = client.post(
        "/api/libraries",
        json={"name": "WhatsApp", "root_path": str(photos_dir), "analyze": True},
    )
    assert resp.status_code == 200
    lib_id = resp.json()["library"]["id"]
    assert queued[-1] == (lib_id, "analyze", {"mode": "past"})

    detail = client.get(f"/api/libraries/{lib_id}").json()
    assert detail["library"]["settings"]["analysis_mode"] == "past"

    resp2 = client.post(f"/api/libraries/{lib_id}/analyze", json={"mode": "past"})
    assert resp2.status_code == 200
    assert json.loads(json.dumps(queued[-1][2])) == {"mode": "past"}


def test_load_face_bgr_caps_max_side_and_returns_scale(tmp_path, make_image):
    p = make_image(tmp_path / "big.jpg", size=(3200, 1600))
    arr, scale = images.load_face_bgr(p, max_side=1600)
    assert arr.shape[:2] == (800, 1600)
    assert abs(scale - 0.5) < 1e-6


def test_past_mode_uses_lightweight_scan_lazy_thumbs_and_duplicates_backfill(
    client, make_library, make_image, monkeypatch
):
    from app import config

    lib_id, root, _ = make_library("LightweightPast")
    p1 = make_image(root / "dup_a.jpg", color=(42, 160, 210), size=(320, 240))
    p2 = root / "dup_b.jpg"
    p2.write_bytes(p1.read_bytes())

    class _FakeEngine:
        provider = "FakeCUDA"

        def detect(self, img, mode="past", det_thresh=None):
            return []

    monkeypatch.setattr("app.services.faces.get_face_engine", lambda: _FakeEngine())

    thumbs_before = set(config.THUMB_DIR.rglob("*.jpg")) if config.THUMB_DIR.exists() else set()
    job_id = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "analyze", "running", '{"mode":"past"}', "2026-12-16T00:00:00+00:00"),
    )
    ctx = JobContext(job_id, lib_id)
    pipeline.run_kind(ctx, "analyze", lib_id, {"mode": "past"})

    rows = db.q(
        "SELECT id, filename, width, height, sha256, phash, thumb_512, thumb_128, faces_analyzed FROM photos WHERE library_id=? ORDER BY filename",
        (lib_id,),
    )
    assert len(rows) == 2
    assert all(r["sha256"] is None and r["phash"] is None for r in rows)
    assert all(r["thumb_512"] is None and r["thumb_128"] is None for r in rows)
    assert all(r["width"] == 320 and r["height"] == 240 and r["faces_analyzed"] == 1 for r in rows)
    thumbs_after = set(config.THUMB_DIR.rglob("*.jpg")) if config.THUMB_DIR.exists() else set()
    assert thumbs_after == thumbs_before

    # Constellation still advertises loadable thumbnail endpoints during lightweight Past mode
    const_resp = client.get(f"/api/libraries/{lib_id}/constellation").json()
    assert len(const_resp["items"]) == 2
    assert all(item["thumb"] for item in const_resp["items"])

    # Viewing a thumbnail or preview lazily computes sha256 and caches the image
    first_id = rows[0]["id"]
    preview_resp = client.get(f"/api/media/photo/{first_id}/preview")
    assert preview_resp.status_code == 200
    assert preview_resp.headers["content-type"] == "image/jpeg"
    thumb_resp = client.get(f"/api/media/photo/{first_id}/thumb/128")
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"] == "image/jpeg"

    updated_first = db.q1("SELECT sha256, thumb_128, thumb_512, preview FROM photos WHERE id=?", (first_id,))
    assert updated_first["sha256"]
    assert updated_first["thumb_128"] and updated_first["thumb_512"] and updated_first["preview"]

    # Running standalone duplicate computation afterwards backfills sha256/phash for remaining files
    dup_job_id = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "analyze", "running", '{"mode":"duplicates"}', "2026-12-16T00:01:00+00:00"),
    )
    dup_ctx = JobContext(dup_job_id, lib_id)
    dup_res = pipeline.run_kind(dup_ctx, "analyze", lib_id, {"mode": "duplicates"})
    assert dup_res["groups"] == 1
    assert dup_res["duplicates"] == 2
    after_rows = db.q("SELECT sha256, phash, thumb_512 FROM photos WHERE library_id=?", (lib_id,))
    assert all(r["sha256"] and r["phash"] and r["thumb_512"] for r in after_rows)

