"""Tests for organize file moves, collision handling, move journaling, and collision-safe undo."""
from __future__ import annotations

import pytest

from app import db
from app.services import fileops, taxonomy
from app.services.jobs import JobContext


def _ctx(lib_id: int) -> JobContext:
    jid = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "organize", "running", "{}", "2026-12-13T00:00:00+00:00"),
    )
    return JobContext(jid, lib_id)


def test_organize_move_collisions_and_collision_safe_undo(client, make_library, make_image):
    lib_id, root, out = make_library("Moves")
    taxonomy.seed_taxonomy(lib_id)

    # Two different source files with the same basename in different subfolders
    f1 = make_image(root / "day1" / "IMG_001.jpg", color=(255, 0, 0))
    f2 = make_image(root / "day2" / "IMG_001.jpg", color=(0, 255, 0))

    p1 = db.ex(
        """INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime, face_count, body_count, recognized_count, faces_analyzed, bodies_analyzed)
           VALUES (?,?,?,?,?,?,?,0,0,0,1,1)""",
        (lib_id, str(f1), "day1/IMG_001.jpg", "IMG_001.jpg", ".jpg", f1.stat().st_size, 1.0),
    )
    p2 = db.ex(
        """INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime, face_count, body_count, recognized_count, faces_analyzed, bodies_analyzed)
           VALUES (?,?,?,?,?,?,?,0,0,0,1,1)""",
        (lib_id, str(f2), "day2/IMG_001.jpg", "IMG_001.jpg", ".jpg", f2.stat().st_size, 1.0),
    )

    ctx = _ctx(lib_id)
    res = taxonomy.move_files(ctx, lib_id, {"include_duplicates": False})
    assert res["moved"] == 2
    assert not f1.exists() and not f2.exists()

    dest_dir = out / "People" / "No people"
    assert (dest_dir / "IMG_001.jpg").exists()
    assert (dest_dir / "IMG_001 (2).jpg").exists()

    # Check batch listing and detail API
    batches_resp = client.get(f"/api/libraries/{lib_id}/moves")
    assert batches_resp.status_code == 200
    batches = batches_resp.json()["batches"]
    assert len(batches) == 1
    assert batches[0]["can_undo"] is True

    detail_resp = client.get(f"/api/moves/{res['batch_id']}")
    assert detail_resp.status_code == 200
    assert len(detail_resp.json()["moves_list"]) == 2

    # Occupy f1's original path before undo to verify collision-safe restoration
    make_image(f1, color=(0, 0, 255))

    undo_res = taxonomy.undo_batch(ctx, lib_id, {"batch_id": res["batch_id"]})
    assert undo_res["restored"] == 2
    assert f2.exists()
    assert (root / "day1" / "IMG_001 (2).jpg").exists()
    # Original occupant untouched
    assert f1.exists()

    # Cannot undo the same batch twice
    with pytest.raises(ValueError, match="already undone"):
        taxonomy.undo_batch(ctx, lib_id, {"batch_id": res["batch_id"]})


def test_sanitize_component_and_unique_destination(tmp_path):
    assert fileops.sanitize_component("  Me / GF : Trip*  ") == "Me - GF - Trip-"
    assert fileops.sanitize_component("...") == "Untitled"
    p = tmp_path / "shot.jpg"
    p.write_bytes(b"a")
    assert fileops.unique_destination(p).name == "shot (2).jpg"
