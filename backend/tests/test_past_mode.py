"""Tests for Past mode pipeline, single-pass face detection, batched embeddings, and API wiring."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from app import db
from app.config import PAST_FACE_DET_SIZE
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

    # Even on a large image with 0 faces, Past mode runs exactly ONE PAST_FACE_DET_SIZE pass
    class _EmptyDetModel(_FakeDetModel):
        def detect(self, img, input_size, max_num=0):
            detect_calls.append((tuple(input_size), float(self.det_thresh)))
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

    engine.det_model = _EmptyDetModel()
    large_blank = np.zeros((3000, 3000, 3), dtype=np.uint8)
    assert engine.detect(large_blank, mode="past") == []
    assert detect_calls == [((PAST_FACE_DET_SIZE, PAST_FACE_DET_SIZE), 0.5)]

    # With multiple faces, _finalize_batch extracts embeddings in a single get_feat batch
    detect_calls.clear()
    engine.det_model = _FakeDetModel()
    img = np.random.default_rng(3).integers(0, 255, (320, 360, 3), dtype=np.uint8)
    dets = engine.detect(img, mode="past")
    assert detect_calls == [((PAST_FACE_DET_SIZE, PAST_FACE_DET_SIZE), 0.5)]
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


def test_past_mode_fast_thumb_128_and_exact_duplicates_and_no_people(client, make_library, make_image, monkeypatch):
    lib_id, root, _ = make_library("PastFastAndExact")
    p1 = make_image(root / "a.jpg", color=(40, 120, 200), size=(320, 240))
    p2 = root / "b.jpg"
    p2.write_bytes(p1.read_bytes())
    make_image(root / "unique.jpg", color=(10, 20, 30), size=(640, 480))

    class _FakeEngine:
        provider = "FakeCUDA"

        def detect(self, img, mode="past", det_thresh=None):
            return []

    monkeypatch.setattr("app.services.faces.get_face_engine", lambda: _FakeEngine())

    job_id = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "analyze", "running", '{"mode":"past"}', "2027-01-01T00:00:00+00:00"),
    )
    ctx = JobContext(job_id, lib_id)
    stats = pipeline.run_kind(ctx, "analyze", lib_id, {"mode": "past"})

    # No people count works in Past mode even with bodies_analyzed=0
    assert stats["no_people"] == 3
    no_ppl_resp = client.get(f"/api/libraries/{lib_id}/photos?album=no_people").json()
    assert no_ppl_resp["total"] == 3
    tax_resp = client.get(f"/api/libraries/{lib_id}/taxonomy").json()
    no_ppl_node = next(
        child
        for node in tax_resp["tree"]
        for child in node["children"]
        if child["name"] == "No people"
    )
    assert no_ppl_node["count"] == 3

    # Direct /thumb/128 in Past mode returns JPEG immediately without computing sha256 or thumb_512
    unique_row = db.q1("SELECT id FROM photos WHERE library_id=? AND filename='unique.jpg'", (lib_id,))
    r_thumb = client.get(f"/api/media/photo/{unique_row['id']}/thumb/128")
    assert r_thumb.status_code == 200
    assert r_thumb.headers["content-type"] == "image/jpeg"
    refreshed = db.q1("SELECT sha256, thumb_128, thumb_512, phash FROM photos WHERE id=?", (unique_row["id"],))
    assert refreshed["thumb_128"]
    assert refreshed["sha256"] is None
    assert refreshed["thumb_512"] is None
    assert refreshed["phash"] is None

    # Exact duplicates scan hashes only size-matching candidates (a.jpg and b.jpg, skipping unique.jpg)
    ed_job_id = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "analyze", "running", '{"mode":"exact_duplicates"}', "2027-01-01T00:01:00+00:00"),
    )
    ed_res = pipeline.run_kind(JobContext(ed_job_id, lib_id), "analyze", lib_id, {"mode": "exact_duplicates"})
    assert ed_res["groups"] == 1
    assert ed_res["duplicates"] == 2
    unique_after = db.q1("SELECT sha256 FROM photos WHERE id=?", (unique_row["id"],))
    assert unique_after["sha256"] is None


def test_matching_two_stage_expansion_and_per_photo_uniqueness(make_library, make_image):
    from app.config import FACE_DIR, REF_DIR
    from app.services import matching, people_service

    lib_id, root, _ = make_library("MatchingV2")
    rng = np.random.default_rng(77)

    def _unit(v):
        v = np.asarray(v, dtype=np.float32)
        return (v / np.linalg.norm(v)).astype(np.float32)

    base = _unit(rng.normal(size=512))
    side = _unit(rng.normal(size=512))
    # Bridge vector matches base (~0.62) and side (~0.78)
    bridge = _unit(0.62 * base + 0.78 * side)
    # Far angle matches bridge (~0.75) but is borderline (~0.40) against base alone
    far_angle = _unit(0.25 * base + 0.96 * side)

    person = people_service.create_person(lib_id, "Aria")
    ref_crop = REF_DIR / str(person["id"]) / "ref.jpg"
    make_image(ref_crop, size=(64, 64))
    db.ex(
        "INSERT INTO person_refs (person_id, ref_path, embedding, is_auto, quality) VALUES (?,?,?,0,0.95)",
        (person["id"], str(ref_crop), base.tobytes()),
    )

    def _add_photo_faces(fname: str, embs: list[np.ndarray]) -> list[int]:
        p = make_image(root / fname)
        pid = db.ex(
            "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime) VALUES (?,?,?,?,?,?,?)",
            (lib_id, str(p), fname, fname, ".jpg", 100, 1.0),
        )
        fids = []
        for idx, emb in enumerate(embs):
            crop = FACE_DIR / str(pid) / f"f{idx}.jpg"
            make_image(crop, size=(64, 64))
            fids.append(db.ex(
                """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, size_px, embedding, crop_path)
                   VALUES (?,0,0,100,100,0.92,0.85,90,?,?)""",
                (pid, emb.tobytes(), str(crop)),
            ))
        return fids

    _add_photo_faces("bridge.jpg", [bridge])
    [f_far] = _add_photo_faces("far_angle.jpg", [far_angle])
    # Two lookalike faces in the same photo: f_p1 matches Aria strongly, f_p2 is a lookalike (~0.55)
    other = _unit(rng.normal(size=512))
    f_p1, f_p2 = _add_photo_faces("same_photo.jpg", [_unit(base + 0.05 * side), _unit(0.55 * base + 0.83 * other)])

    ctx = JobContext(
        db.ex(
            "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
            (lib_id, "match", "running", "{}", "2027-01-01T00:00:00+00:00"),
        ),
        lib_id,
    )
    matching.run_matching(ctx, lib_id)

    far_row = db.q1("SELECT person_id, match_status FROM faces WHERE id=?", (f_far,))
    assert far_row["person_id"] == person["id"]
    assert far_row["match_status"] == "auto"

    r1 = db.q1("SELECT match_status FROM faces WHERE id=?", (f_p1,))
    r2 = db.q1("SELECT match_status FROM faces WHERE id=?", (f_p2,))
    assert r1["match_status"] == "auto"
    assert r2["match_status"] != "auto"


def test_run_faces_skips_exact_duplicates_without_eager_sha256_and_detect_batch_blank_frame(
    client, make_library, make_image, monkeypatch
):
    from app.ml.face import Detection, FaceEngine
    from app.services import faces, scanner

    # 1) Verify detect_batch handles 0-face blank & non-blank frames without NumPy 2.0 .ptp() errors
    eng = FaceEngine.__new__(FaceEngine)
    eng.det_thresh = 0.5
    eng.batched_det_session = None
    eng.cuda_active = False
    eng._detect_scrfd_batch = lambda imgs, input_size, thresh: [[] for _ in imgs]
    eng._padded_closeup = lambda img, base_thresh, input_size=(320, 320): []
    eng._rotated_pass = lambda img, angle, input_size=(320, 320): []
    eng._finalize_batch = lambda dets, batch_size=16: dets

    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    non_blank = np.random.default_rng(1).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    res_blank = eng.detect_batch([blank, non_blank], mode="past")
    assert res_blank == [[], []]

    # 2) Verify run_faces hashes ONLY size-colliding files in memory, skips duplicate detection, and keeps sha256=None
    lib_id, root, _ = make_library("DupSkipFaces")
    p1 = make_image(root / "orig.jpg", color=(80, 120, 160), size=(320, 240))
    p2 = root / "copy.jpg"
    p2.write_bytes(p1.read_bytes())

    detect_calls: list[int] = []
    vec = np.ones(512, dtype=np.float32)
    vec /= np.linalg.norm(vec)

    class _CountingEngine:
        provider = "FakeCPU"

        def detect_batch(self, imgs, mode="past", det_thresh=None):
            detect_calls.append(len(imgs))
            out = []
            for img in imgs:
                out.append([
                    Detection(
                        bbox=np.array([20.0, 20.0, 100.0, 100.0], dtype=np.float32),
                        kps=np.zeros((5, 2), dtype=np.float32),
                        det_score=0.92,
                        embedding=vec,
                        crop=np.full((112, 112, 3), 120, dtype=np.uint8),
                        quality=0.88,
                        blur=120.0,
                        size_px=80.0,
                    )
                ])
            return out

    monkeypatch.setattr("app.services.faces.get_face_engine", lambda: _CountingEngine())

    job_id = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "analyze", "running", '{"mode":"past"}', "2027-01-01T00:00:00+00:00"),
    )
    ctx = JobContext(job_id, lib_id)
    scanner.scan_library(ctx, lib_id, lightweight=True)
    f_res = faces.run_faces(ctx, lib_id, mode_override="past")

    # Only orig.jpg should have gone through neural detection; copy.jpg copied cached faces
    assert sum(detect_calls) == 1
    assert f_res["faces"] == 1
    assert f_res["copied"] == 1
    rows = db.q("SELECT sha256, face_count, faces_analyzed FROM photos WHERE library_id=?", (lib_id,))
    assert all(r["faces_analyzed"] == 1 and r["face_count"] == 1 for r in rows)
    assert all(r["sha256"] is None for r in rows)

    # 3) Verify /duplicates/scan accepts ?mode=exact_duplicates
    db.ex("UPDATE jobs SET status='done' WHERE id=?", (job_id,))
    r_scan = client.post(f"/api/libraries/{lib_id}/duplicates/scan?mode=exact_duplicates")
    assert r_scan.status_code == 200
    assert db.loads(r_scan.json()["job"]["meta_json"], {}).get("mode") == "exact_duplicates"


def test_matching_filters_blurry_smudges_from_review_while_keeping_clean_borderline(make_library, make_image):
    from app.config import FACE_DIR, REF_DIR
    from app.services import matching, people_service

    lib_id, root, _ = make_library("ReviewBlurGate")
    rng = np.random.default_rng(11)
    base = rng.normal(size=512).astype(np.float32)
    base /= np.linalg.norm(base)
    ortho = rng.normal(size=512).astype(np.float32)
    ortho -= np.dot(ortho, base) * base
    ortho /= np.linalg.norm(ortho)

    # Cosine ~ 0.37 -> inside review band below default threshold 0.42
    borderline = (0.37 * base + np.sqrt(1.0 - 0.37 ** 2) * ortho).astype(np.float32)

    person = people_service.create_person(lib_id, "Morgan")
    ref_crop = REF_DIR / str(person["id"]) / "ref.jpg"
    make_image(ref_crop, size=(64, 64))
    db.ex(
        "INSERT INTO person_refs (person_id, ref_path, embedding, is_auto, quality) VALUES (?,?,?,0,0.95)",
        (person["id"], str(ref_crop), base.tobytes()),
    )

    def _add(fname: str, quality: float, blur: float) -> int:
        p = make_image(root / fname)
        pid = db.ex(
            "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime) VALUES (?,?,?,?,?,?,?)",
            (lib_id, str(p), fname, fname, ".jpg", 100, 1.0),
        )
        crop = FACE_DIR / str(pid) / "f0.jpg"
        make_image(crop, size=(64, 64))
        return db.ex(
            """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, blur, size_px, embedding, crop_path)
               VALUES (?,0,0,100,100,0.75,?,?,?,?,?)""",
            (pid, quality, blur, 80.0, borderline.tobytes(), str(crop)),
        )

    fid_smudge = _add("smudge.jpg", quality=0.37, blur=4.8)
    fid_clean = _add("clean.jpg", quality=0.72, blur=150.0)

    ctx = JobContext(
        db.ex(
            "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
            (lib_id, "match", "running", "{}", "2027-01-01T00:00:00+00:00"),
        ),
        lib_id,
    )
    matching.run_matching(ctx, lib_id)

    assert db.q1("SELECT match_status, person_id FROM faces WHERE id=?", (fid_smudge,))["match_status"] == "unassigned"
    clean_row = db.q1("SELECT match_status, person_id FROM faces WHERE id=?", (fid_clean,))
    assert clean_row["match_status"] == "review"
    assert clean_row["person_id"] == person["id"]


def test_gpu_scrfd_chunking_bisect_and_batched_rescue(monkeypatch):
    from app.ml.face import Detection, FaceEngine, _ARCFACE_DST

    class _FakeDetModel:
        fmc = 3
        _feat_stride_fpn = [8, 16, 32]
        _num_anchors = 2
        use_kps = True
        center_cache = {}
        det_thresh = 0.5

        @staticmethod
        def nms(dets):
            return list(range(len(dets)))

    # 1) Verify _detect_scrfd_batch chunks by scrfd_batch_size and bisects on chunk failure
    eng = FaceEngine.__new__(FaceEngine)
    eng.det_model = _FakeDetModel()
    eng.det_thresh = 0.5
    eng.cuda_active = True
    eng.scrfd_batch_size = 4
    eng.batched_det_input_name = "input.1"
    eng.batched_det_output_names = [f"o{i}" for i in range(9)]

    run_batch_sizes: list[int] = []

    class _FakeBatchedSession:
        def run(self, out_names, feed):
            arr = next(iter(feed.values()))
            n = int(arr.shape[0])
            run_batch_sizes.append(n)
            if n > 2:
                raise RuntimeError("BFCArena simulated OOM for N>2")
            h, w = int(arr.shape[2]), int(arr.shape[3])
            outs = []
            for stride in (8, 16, 32):
                k = (h // stride) * (w // stride) * 2
                outs.append(np.zeros((n, k, 1), dtype=np.float32))
            for stride in (8, 16, 32):
                k = (h // stride) * (w // stride) * 2
                outs.append(np.zeros((n, k, 4), dtype=np.float32))
            for stride in (8, 16, 32):
                k = (h // stride) * (w // stride) * 2
                outs.append(np.zeros((n, k, 10), dtype=np.float32))
            return outs

    eng.batched_det_session = _FakeBatchedSession()
    imgs = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(6)]
    res = eng._detect_scrfd_batch(imgs, (640, 640), 0.42)
    assert len(res) == 6
    # Chunk=4 splits 6 into (4, 2); 4 fails -> bisects into (2, 2); second chunk runs 2 directly
    assert run_batch_sizes == [4, 2, 2, 2]

    # 2) Verify detect_batch batches 0-face close-up rescues via _detect_scrfd_batch (and rot180 when enabled)
    scrfd_calls: list[tuple[int, tuple[int, int]]] = []
    eng._detect_scrfd_batch = lambda ims, input_size, thresh: (
        scrfd_calls.append((len(ims), tuple(input_size))) or [[] for _ in ims]
    )
    eng._finalize_batch = lambda dets, batch_size=32: dets

    non_blank = [np.full((64, 64, 3), 120, dtype=np.uint8), np.full((64, 64, 3), 180, dtype=np.uint8)]
    non_blank[0][0, 0] = [0, 0, 0]
    non_blank[1][0, 0] = [0, 0, 0]
    eng.detect_batch(non_blank, mode="past")
    assert scrfd_calls == [(2, (640, 640)), (2, (320, 320))]
    scrfd_calls.clear()
    eng.detect_batch(non_blank, mode="past", rescue_rotated=True)
    assert scrfd_calls == [(2, (640, 640)), (2, (320, 320)), (2, (320, 320))]


def test_prepped_async_gpu_pipeline_and_rec_bisect(make_library, make_image, monkeypatch):
    from app.ml.face import Detection, FaceEngine, _ARCFACE_DST, prepare_scrfd_input
    from app.services import faces, scanner

    # 1) Verify _finalize_batch bisects cleanly on simulated VRAM error instead of dropping to bs=1
    eng = FaceEngine.__new__(FaceEngine)
    eng.det_thresh = 0.5
    eng.cuda_active = True
    rec_calls: list[int] = []

    class _BisectRecModel:
        input_size = (112, 112)

        def get_feat(self, crops):
            n = len(crops)
            rec_calls.append(n)
            if n > 2:
                raise RuntimeError("Simulated ArcFace BFCArena OOM for N>2")
            rng = np.random.default_rng(19)
            return rng.normal(size=(n, 512)).astype(np.float32)

    eng.rec_model = _BisectRecModel()
    img = np.full((240, 320, 3), 128, dtype=np.uint8)
    dets = [
        Detection(
            bbox=np.array([20.0, 20.0, 120.0, 120.0], dtype=np.float32),
            kps=(_ARCFACE_DST + np.array([20.0, 20.0], dtype=np.float32)),
            det_score=0.9,
            work_img=img,
            work_kps=(_ARCFACE_DST + np.array([20.0, 20.0], dtype=np.float32)),
        )
        for _ in range(4)
    ]
    eng._finalize_batch(dets, batch_size=4, defer_crop_metrics=True)
    assert rec_calls == [4, 2, 2]
    assert all(d.embedding is not None and d.crop is None for d in dets)
    for d in dets:
        eng.finish_deferred_crop_metrics(d)
    assert all(d.crop is not None and d.quality > 0.0 for d in dets)

    # 2) Verify prepare_scrfd_input shape & run_faces async GPU commit path
    blob, nw, nh, dscale = prepare_scrfd_input(img, (640, 640))
    assert blob.shape == (3, nh, nw) and 0 < dscale <= 2.0

    lib_id, root, _ = make_library("AsyncPipelineLib")
    for idx in range(3):
        make_image(root / f"p{idx}.jpg", color=(60 + idx * 30, 100, 140), size=(320, 240))

    vec = np.ones(512, dtype=np.float32)
    vec /= np.linalg.norm(vec)

    class _AsyncMockEngine:
        provider = "FakeCUDA"
        cuda_active = True
        batched_det_session = object()

        def detect_batch(self, imgs, mode="past", det_thresh=None, prepped=None, defer_crop_metrics=False):
            assert prepped is not None and len(prepped) == len(imgs)
            assert defer_crop_metrics is True
            out = []
            for im in imgs:
                kps = _ARCFACE_DST + np.array([20.0, 20.0], dtype=np.float32)
                out.append([
                    Detection(
                        bbox=np.array([20.0, 20.0, 120.0, 120.0], dtype=np.float32),
                        kps=kps,
                        det_score=0.92,
                        work_img=im,
                        work_kps=kps,
                        embedding=vec,
                    )
                ])
            return out

        def finish_deferred_crop_metrics(self, det):
            eng.finish_deferred_crop_metrics(det)

    monkeypatch.setattr("app.services.faces.get_face_engine", lambda: _AsyncMockEngine())
    job_id = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "analyze", "running", '{"mode":"past"}', "2027-01-01T00:00:00+00:00"),
    )
    ctx = JobContext(job_id, lib_id)
    scanner.scan_library(ctx, lib_id, lightweight=True)
    res = faces.run_faces(ctx, lib_id, mode_override="past")
    assert res["photos"] == 3 and res["faces"] == 3 and res["failures"] == 0
    rows = db.q("SELECT faces_analyzed, face_count FROM photos WHERE library_id=?", (lib_id,))
    assert all(r["faces_analyzed"] == 1 and r["face_count"] == 1 for r in rows)





