"""Tests for library reset, source folder switching, subfolder scope, and scan limits."""
from __future__ import annotations

from app import db
from app.services import scanner, taxonomy
from app.services.jobs import JobContext


def _ctx(lib_id: int) -> JobContext:
    job_id = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "analyze", "running", "{}", "2026-12-13T00:00:00+00:00"),
    )
    return JobContext(job_id, lib_id)


def test_subfolder_listing_scope_max_photos_and_unchanged_skip(client, make_library, make_image, monkeypatch):
    lib_id, root, _ = make_library("ScopeLib")
    make_image(root / "trip_day1" / "a.jpg", color=(220, 120, 90))
    make_image(root / "trip_day1" / "b.jpg", color=(200, 140, 110))
    make_image(root / "screenshots" / "s1.jpg", color=(30, 40, 50))
    make_image(root / "screenshots" / "s2.jpg", color=(40, 50, 60))

    sub_resp = client.get(f"/api/libraries/{lib_id}/subfolders")
    assert sub_resp.status_code == 200
    names = {s["rel_path"]: s["image_count"] for s in sub_resp.json()["subfolders"]}
    assert names == {"screenshots": 2, "trip_day1": 2}

    # Restrict to trip_day1 and cap to 1 photo
    patch = client.patch(
        f"/api/libraries/{lib_id}",
        json={"settings": {"include_subdirs": ["trip_day1"], "max_photos": 1}},
    )
    assert patch.status_code == 200

    res = scanner.scan_library(_ctx(lib_id), lib_id)
    assert res["discovered"] == 2
    assert res["images"] == 1
    assert res["new"] == 1
    assert db.scalar("SELECT COUNT(*) FROM photos WHERE library_id=?", (lib_id,)) == 1

    # Re-scan without edits should skip unchanged photo cleanly without hashing it again
    def _fail_hash(_path):
        raise AssertionError("sha256_file should not be called on unchanged indexed photos")

    monkeypatch.setattr(scanner, "sha256_file", _fail_hash)
    res_repeat = scanner.scan_library(_ctx(lib_id), lib_id)
    assert res_repeat["unchanged"] == 1
    assert res_repeat["new"] == 0

    # Newly scanned un-analyzed photos stay in sphere ONLY (not dumped into 'No people')
    taxonomy.seed_taxonomy(lib_id)
    const_un = client.get(f"/api/libraries/{lib_id}/constellation").json()
    no_people_un = next(f for f in const_un["folders"] if f["name"] == "No people")
    assert len(const_un["items"]) == 1
    assert no_people_un["count"] == 0

    # Once face+body analysis finishes with 0 people found, 'No people' updates accurately
    db.ex("UPDATE photos SET faces_analyzed=1, bodies_analyzed=1 WHERE library_id=?", (lib_id,))
    const_an = client.get(f"/api/libraries/{lib_id}/constellation").json()
    no_people_an = next(f for f in const_an["folders"] if f["name"] == "No people")
    assert no_people_an["count"] == 1


def test_library_reset_scopes_and_switch_root_folder(client, make_library, make_image, tmp_path):
    lib_id, root, _ = make_library("ResetLib")
    p1 = make_image(root / "keep1.jpg", color=(180, 90, 60))
    other_dir = tmp_path / "other_album"
    p2 = make_image(other_dir / "other1.jpg", color=(60, 140, 200))

    scanner.scan_library(_ctx(lib_id), lib_id)
    person_id = db.ex("INSERT INTO people (library_id, name) VALUES (?,?)", (lib_id, "Sam"))
    photo_id = db.scalar("SELECT id FROM photos WHERE library_id=?", (lib_id,))
    db.ex(
        "UPDATE photos SET faces_analyzed=1, clip_analyzed=1, bodies_analyzed=1, face_count=1 WHERE id=?",
        (photo_id,),
    )
    db.ex(
        """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, blur, size_px, embedding, person_id, match_status)
           VALUES (?,0,0,50,50,0.9,0.8,100,50,?,?, 'auto')""",
        (photo_id, b"\x00" * 2048, person_id),
    )

    # 1. Reset AI analysis only -> photo stays indexed, faces cleared, Sam preserved
    r_analysis = client.post(f"/api/libraries/{lib_id}/reset", json={"scope": "analysis", "clear_people": False})
    assert r_analysis.status_code == 200
    assert r_analysis.json()["stats"]["photos"] == 1
    assert r_analysis.json()["stats"]["analyzed"] == 0
    assert db.scalar("SELECT COUNT(*) FROM faces WHERE photo_id=?", (photo_id,)) == 0
    assert db.scalar("SELECT COUNT(*) FROM people WHERE library_id=?", (lib_id,)) == 1

    # 2. Switch root_path -> resets scanned photos & lets it scan other_album cleanly, files untouched
    r_switch = client.patch(f"/api/libraries/{lib_id}", json={"root_path": str(other_dir)})
    assert r_switch.status_code == 200
    assert r_switch.json()["library"]["root_path"] == str(other_dir.resolve())
    assert db.scalar("SELECT COUNT(*) FROM photos WHERE library_id=?", (lib_id,)) == 0
    assert p1.exists() and p2.exists()

    scanner.scan_library(_ctx(lib_id), lib_id)
    rows = db.q("SELECT filename FROM photos WHERE library_id=?", (lib_id,))
    assert [r["filename"] for r in rows] == ["other1.jpg"]

    # 3. Reset photos scope -> clears photo index while leaving files on disk intact
    r_photos = client.post(f"/api/libraries/{lib_id}/reset", json={"scope": "photos", "clear_people": True})
    assert r_photos.status_code == 200
    assert r_photos.json()["stats"]["photos"] == 0
    assert db.scalar("SELECT COUNT(*) FROM people WHERE library_id=?", (lib_id,)) == 0
    assert p2.exists()

    # 4. Constellation endpoint still exposes planned & custom taxonomy folders even at 0 photos
    taxonomy.seed_taxonomy(lib_id)
    custom = client.post(
        f"/api/libraries/{lib_id}/taxonomy/nodes",
        json={"name": "Sunsets", "rule": {"type": "all"}, "priority": 5},
    )
    assert custom.status_code == 200
    r_const = client.get(f"/api/libraries/{lib_id}/constellation")
    assert r_const.status_code == 200
    bundle = r_const.json()
    assert bundle["items"] == []
    names_out = [f["name"] for f in bundle["folders"]]
    assert "Sunsets" in names_out
    assert all(f["count"] == 0 and f["sample_ids"] == [] for f in bundle["folders"])
