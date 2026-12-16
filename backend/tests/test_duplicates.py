"""Tests for duplicate detection (exact, near, burst), keeper swap, ignore, move & undo."""
from __future__ import annotations

import numpy as np

from app import db
from app.services import duplicates, taxonomy
from app.services.jobs import JobContext


def _dummy_ctx(lib_id: int) -> JobContext:
    job_id = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "duplicates", "running", "{}", "2026-12-13T00:00:00+00:00"),
    )
    return JobContext(job_id, lib_id)


def _clip_blob(vec: list[float]) -> bytes:
    arr = np.asarray(vec, dtype=np.float32)
    arr = arr / np.linalg.norm(arr)
    return arr.astype(np.float16).tobytes()


def test_compute_duplicates_exact_near_burst_and_actions(client, make_library, make_image):
    lib_id, root, out = make_library("Dupes")

    p1 = make_image(root / "exact_a.jpg", size=(640, 480))
    p2 = make_image(root / "exact_b.jpg", size=(640, 480))
    p3 = make_image(root / "near_hi.jpg", size=(1200, 900))
    p4 = make_image(root / "near_lo.jpg", size=(800, 600))
    p5 = make_image(root / "burst_1.jpg", size=(800, 600))
    p6 = make_image(root / "burst_2.jpg", size=(800, 600))
    p7 = make_image(root / "unique.jpg", size=(800, 600))

    vec_near = [1.0, 0.2, 0.0, 0.0]
    vec_burst = [0.0, 1.0, 0.2, 0.0]
    vec_unique = [0.0, 0.0, 0.0, 1.0]

    def ins(path, sha, phash, taken, clip_vec, width, height, sharp, size_bytes):
        return db.ex(
            """INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime, sha256,
               width, height, taken_at, sharpness, phash, clip_embedding, clip_analyzed)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)""",
            (
                lib_id, str(path), path.name, path.name, ".jpg", size_bytes, 1.0, sha,
                width, height, taken, sharp, phash, _clip_blob(clip_vec),
            ),
        )

    id1 = ins(p1, "sha_exact", "0000000000000000", "2026-11-01T10:00:00", vec_near, 640, 480, 100.0, 2000)
    id2 = ins(p2, "sha_exact", "0000000000000000", "2026-11-01T10:00:00", vec_near, 640, 480, 100.0, 1500)
    id3 = ins(p3, "sha_n1", "ff00ff00ff00ff00", "2026-11-02T10:00:00", vec_near, 1200, 900, 400.0, 5000)
    id4 = ins(p4, "sha_n2", "ff00ff00ff00ff01", "2026-11-02T10:05:00", vec_near, 800, 600, 200.0, 3000)
    id5 = ins(p5, "sha_b1", "0f0f0f0f0f0f0f0f", "2026-11-03T12:00:00", vec_burst, 800, 600, 500.0, 4000)
    id6 = ins(p6, "sha_b2", "0f0f0f0f0f0f0ff0", "2026-11-03T12:00:05", vec_burst, 800, 600, 150.0, 3500)
    id7 = ins(p7, "sha_u1", "aaaaaaaaaaaaaaaa", "2026-11-04T15:00:00", vec_unique, 800, 600, 300.0, 2500)

    ctx = _dummy_ctx(lib_id)
    summary = duplicates.compute_duplicates(ctx, lib_id)
    assert summary["groups"] == 3

    resp = client.get(f"/api/libraries/{lib_id}/duplicates")
    assert resp.status_code == 200
    groups = resp.json()["groups"]
    by_kind = {g["kind"]: g for g in groups}
    assert set(by_kind.keys()) == {"exact", "near", "burst"}
    assert by_kind["exact"]["recommended_photo_id"] == id1
    assert by_kind["near"]["recommended_photo_id"] == id3
    assert by_kind["burst"]["recommended_photo_id"] == id5
    assert db.q1("SELECT duplicate_group_id FROM photos WHERE id=?", (id7,))["duplicate_group_id"] is None

    # Swap keeper on near group
    near_gid = by_kind["near"]["id"]
    patch_resp = client.patch(f"/api/duplicates/groups/{near_gid}", json={"keep_photo_id": id4})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["recommended_photo_id"] == id4
    assert db.q1("SELECT dupe_status FROM photos WHERE id=?", (id3,))["dupe_status"] == "candidate"
    assert db.q1("SELECT dupe_status FROM photos WHERE id=?", (id4,))["dupe_status"] == "keep"

    # Ignore burst group
    burst_gid = by_kind["burst"]["id"]
    ign_resp = client.post(f"/api/duplicates/groups/{burst_gid}/ignore")
    assert ign_resp.status_code == 200
    assert db.q1("SELECT status FROM duplicate_groups WHERE id=?", (burst_gid,))["status"] == "ignored"
    assert db.q1("SELECT duplicate_group_id FROM photos WHERE id=?", (id5,))["duplicate_group_id"] is None

    # Move rejected duplicates for exact group and undo
    exact_gid = by_kind["exact"]["id"]
    move_res = duplicates.move_rejected_duplicates(ctx, lib_id, {"group_ids": [exact_gid]})
    assert move_res["moved"] == 1
    assert not p2.exists()
    moved_row = db.q1("SELECT path, dupe_status FROM photos WHERE id=?", (id2,))
    assert moved_row["dupe_status"] == "moved"
    assert (out / "Duplicate cleanup" / "exact").exists()
    assert db.q1("SELECT status FROM duplicate_groups WHERE id=?", (exact_gid,))["status"] == "cleaned"

    # Undo restores file & group status
    undo_res = taxonomy.undo_batch(ctx, lib_id, {"batch_id": move_res["batch_id"]})
    assert undo_res["restored"] == 1
    assert p2.exists()
    assert db.q1("SELECT dupe_status FROM photos WHERE id=?", (id2,))["dupe_status"] == "candidate"
    assert db.q1("SELECT status FROM duplicate_groups WHERE id=?", (exact_gid,))["status"] == "open"


def test_standalone_duplicates_step_and_scan_folder_endpoint(client, tmp_path, make_image, monkeypatch):
    from app.services import pipeline

    target_dir = tmp_path / "some_repo_photos"
    target_dir.mkdir()
    src = make_image(target_dir / "orig.jpg", size=(400, 300), color=(90, 130, 210))
    (target_dir / "copy.jpg").write_bytes(src.read_bytes())
    make_image(target_dir / "other.jpg", size=(400, 300), color=(210, 60, 40))

    queued: list[tuple[int, str, dict]] = []

    def _fake_create_job(lib_id, kind, meta=None):
        queued.append((lib_id, kind, dict(meta or {})))
        return {"id": len(queued), "library_id": lib_id, "kind": kind, "status": "queued"}

    monkeypatch.setattr("app.api.duplicates.jobs.create_job", _fake_create_job)
    monkeypatch.setattr(
        pipeline,
        "run_faces",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("run_faces must not run in duplicates mode")),
    )
    monkeypatch.setattr(
        pipeline,
        "run_semantics",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("run_semantics must not run in duplicates mode")),
    )

    # Missing folder rejected cleanly
    bad = client.post("/api/duplicates/scan-folder", json={"folder_path": str(tmp_path / "missing")})
    assert bad.status_code == 400

    # Pointing to an untracked folder creates the library & queues mode="duplicates"
    res1 = client.post("/api/duplicates/scan-folder", json={"folder_path": str(target_dir)})
    assert res1.status_code == 200
    body1 = res1.json()
    assert body1["created"] is True
    lib_id = body1["library"]["id"]
    assert queued[-1] == (lib_id, "analyze", {"mode": "duplicates"})

    # Re-pointing to the same folder reuses the library
    res2 = client.post("/api/duplicates/scan-folder", json={"folder_path": str(target_dir)})
    assert res2.status_code == 200
    assert res2.json()["created"] is False
    assert res2.json()["library"]["id"] == lib_id

    # Standalone library duplicate scan endpoint also queues mode="duplicates"
    res3 = client.post(f"/api/libraries/{lib_id}/duplicates/scan")
    assert res3.status_code == 200
    assert queued[-1] == (lib_id, "analyze", {"mode": "duplicates"})

    # Executing mode="duplicates" scans + computes duplicate groups without faces/SigLIP
    ctx = _dummy_ctx(lib_id)
    summary = pipeline.run_kind(ctx, "analyze", lib_id, {"mode": "duplicates"})
    assert summary["groups"] == 1
    assert summary["duplicates"] == 2
    groups_resp = client.get(f"/api/libraries/{lib_id}/duplicates")
    assert groups_resp.status_code == 200
    assert groups_resp.json()["total"] == 1
    assert groups_resp.json()["groups"][0]["kind"] == "exact"

