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
