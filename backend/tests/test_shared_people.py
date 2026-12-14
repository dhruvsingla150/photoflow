"""Tests for globally shared people profiles across libraries and schema migration."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from app import db
from app.config import FACE_DIR, REF_DIR
from app.services import clustering, matching, people_service, taxonomy
from app.services.jobs import JobContext


def _unit_vec(seed: int, base: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if base is None:
        v = rng.normal(size=512).astype(np.float32)
    else:
        v = base + noise * rng.normal(size=512).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _ctx(lib_id: int, kind: str = "match") -> JobContext:
    jid = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, kind, "running", "{}", "2026-12-14T00:00:00+00:00"),
    )
    return JobContext(jid, lib_id)


def test_shared_people_visible_matched_and_sorted_across_libraries(
    client, make_library, make_image, tmp_path,
):
    lib1_id, root1, _ = make_library("TripOne")
    taxonomy.seed_taxonomy(lib1_id)

    dhruv = people_service.create_person(lib1_id, "Dhruv")
    dhruv_vec = _unit_vec(101)
    ref_crop = REF_DIR / str(dhruv["id"]) / "ref.jpg"
    make_image(ref_crop, size=(128, 128))
    db.ex(
        "INSERT INTO person_refs (person_id, ref_path, embedding, is_auto, quality) VALUES (?,?,?,0,0.95)",
        (dhruv["id"], str(ref_crop), dhruv_vec.tobytes()),
    )

    # Photo & face in Library 1
    p1_file = make_image(root1 / "lib1_a.jpg")
    p1_id = db.ex(
        "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime, faces_analyzed, bodies_analyzed) VALUES (?,?,?,?,?,?,?,1,1)",
        (lib1_id, str(p1_file), "lib1_a.jpg", "lib1_a.jpg", ".jpg", 500, 1.0),
    )
    crop1 = FACE_DIR / str(p1_id) / "f0.jpg"
    make_image(crop1, size=(128, 128))
    db.ex(
        """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, blur, size_px, embedding, crop_path)
           VALUES (?,0,0,100,100,0.95,0.9,200,100,?,?)""",
        (p1_id, _unit_vec(102, base=dhruv_vec, noise=0.03).tobytes(), str(crop1)),
    )
    matching.run_matching(_ctx(lib1_id), lib1_id)

    # Add a second library (folder) via API
    root2 = tmp_path / "TripTwo"
    root2.mkdir(parents=True, exist_ok=True)
    create_resp = client.post(
        "/api/libraries",
        json={"name": "TripTwo", "root_path": str(root2), "analyze": False},
    )
    assert create_resp.status_code == 200
    lib2_id = create_resp.json()["library"]["id"]
    try:
        # Existing profile Dhruv is immediately available in Library 2 with 0 local photos, 1 ref, and avatar
        people2 = client.get(f"/api/libraries/{lib2_id}/people").json()["people"]
        assert [p["name"] for p in people2] == ["Dhruv"]
        assert people2[0]["photo_count"] == 0
        assert people2[0]["total_photo_count"] == 1
        assert people2[0]["ref_count"] == 1
        assert people2[0]["avatar_url"] is not None

        # Library 2's default taxonomy already includes Solo – Dhruv
        tax2 = client.get(f"/api/libraries/{lib2_id}/taxonomy").json()["tree"]
        people_group = next(n for n in tax2 if n["name"] == "People")
        assert any(c["name"] == "Solo – Dhruv" for c in people_group["children"])

        # Add a photo in Library 2 and match -> automatically recognizes Dhruv using shared refs
        p2_file = make_image(root2 / "lib2_b.jpg")
        p2_id = db.ex(
            "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime, faces_analyzed, bodies_analyzed) VALUES (?,?,?,?,?,?,?,1,1)",
            (lib2_id, str(p2_file), "lib2_b.jpg", "lib2_b.jpg", ".jpg", 500, 1.0),
        )
        crop2 = FACE_DIR / str(p2_id) / "f0.jpg"
        make_image(crop2, size=(128, 128))
        db.ex(
            """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, blur, size_px, embedding, crop_path)
               VALUES (?,0,0,100,100,0.95,0.9,200,100,?,?)""",
            (p2_id, _unit_vec(103, base=dhruv_vec, noise=0.04).tobytes(), str(crop2)),
        )
        matching.run_matching(_ctx(lib2_id), lib2_id)

        # Counts and person details are properly scoped per library
        d1 = client.get(f"/api/people/{dhruv['id']}", params={"library_id": lib1_id}).json()
        d2 = client.get(f"/api/people/{dhruv['id']}", params={"library_id": lib2_id}).json()
        assert d1["photo_count"] == 1 and d1["total_photo_count"] == 2
        assert [p["id"] for p in d1["photos"]] == [p1_id]
        assert d2["photo_count"] == 1 and d2["total_photo_count"] == 2
        assert [p["id"] for p in d2["photos"]] == [p2_id]

        albums2 = client.get(f"/api/libraries/{lib2_id}/albums").json()
        assert albums2["people"][0]["count"] == 1

        # Mapping Dhruv to a custom folder in Library 2 does NOT alter Library 1's folder mapping
        custom_node = client.post(
            f"/api/libraries/{lib2_id}/taxonomy/nodes",
            json={"name": "MeCustom", "parent_id": None, "rule": {}, "enabled": False},
        ).json()["node"]["id"]
        map_resp = client.post(
            f"/api/people/{dhruv['id']}/folder",
            json={"node_id": custom_node, "mode": "solo", "library_id": lib2_id},
        )
        assert map_resp.status_code == 200
        assert [m["name"] for m in map_resp.json()["mapped_folders"]] == ["MeCustom"]
        d1_after = client.get(f"/api/people/{dhruv['id']}", params={"library_id": lib1_id}).json()
        assert [m["name"] for m in d1_after["mapped_folders"]] == ["Solo – Dhruv"]

        # Resetting Library 2 even with clear_people=True does NOT wipe Dhruv (used in Library 1)
        client.post(f"/api/libraries/{lib2_id}/reset", json={"scope": "photos", "clear_people": True})
        assert db.q1("SELECT * FROM people WHERE id=?", (dhruv["id"],)) is not None

        # Deleting Library 1 (where Dhruv was originally created) leaves Dhruv and refs intact for Library 2!
        assert client.delete(f"/api/libraries/{lib1_id}").status_code == 200
        surviving = client.get(f"/api/libraries/{lib2_id}/people").json()["people"]
        assert [p["name"] for p in surviving] == ["Dhruv"]
        assert surviving[0]["ref_count"] == 1
        assert surviving[0]["library_id"] is None
    finally:
        db.ex("DELETE FROM libraries WHERE id=?", (lib2_id,))


def test_shared_people_cluster_assign_and_cross_library_merge(client, make_library, make_image):
    lib1_id, _, _ = make_library("OriginLib")
    lib2_id, root2, _ = make_library("TargetLib")

    alice = people_service.create_person(lib1_id, "Alice")
    bob = people_service.create_person(lib2_id, "Bob")

    # Cluster in lib2 assigned to Alice (originally created in lib1)
    base = _unit_vec(201)
    for i in range(3):
        img = make_image(root2 / f"a{i}.jpg")
        pid = db.ex(
            "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime) VALUES (?,?,?,?,?,?,?)",
            (lib2_id, str(img), img.name, img.name, ".jpg", 400, 1.0),
        )
        crop = FACE_DIR / str(pid) / "f0.jpg"
        make_image(crop, size=(128, 128))
        db.ex(
            """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, blur, size_px, embedding, crop_path)
               VALUES (?,0,0,100,100,0.9,0.85,200,90,?,?)""",
            (pid, _unit_vec(210 + i, base=base, noise=0.02).tobytes(), str(crop)),
        )
    clustering.run_clustering(_ctx(lib2_id, "clusters"), lib2_id)
    cluster = db.q1("SELECT id FROM clusters WHERE library_id=?", (lib2_id,))
    assign_resp = client.post(
        "/api/clusters/assign",
        json={"cluster_ids": [cluster["id"]], "person_id": alice["id"], "add_refs": True},
    )
    assert assign_resp.status_code == 200
    assert assign_resp.json()["faces"] == 3

    # Merge Bob (lib2) into Alice (lib1) across libraries
    merge_resp = client.post("/api/people/merge", json={"source_id": bob["id"], "target_id": alice["id"]})
    assert merge_resp.status_code == 200
    assert merge_resp.json()["id"] == alice["id"]
    assert db.q1("SELECT * FROM people WHERE id=?", (bob["id"],)) is None


def test_legacy_per_library_people_migration_merges_duplicates_and_keeps_profiles(tmp_path: Path):
    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(
        """
        CREATE TABLE libraries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            root_path TEXT NOT NULL UNIQUE,
            output_dir TEXT,
            status TEXT NOT NULL DEFAULT 'new',
            settings_json TEXT NOT NULL DEFAULT '{}',
            excluded_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            last_analyzed_at TEXT
        );
        CREATE TABLE photos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
            path TEXT NOT NULL,
            rel_path TEXT NOT NULL DEFAULT '',
            filename TEXT NOT NULL,
            ext TEXT NOT NULL DEFAULT '',
            size INTEGER NOT NULL DEFAULT 0,
            mtime REAL NOT NULL DEFAULT 0
        );
        CREATE TABLE people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            color TEXT NOT NULL DEFAULT '#E4572E',
            threshold REAL,
            notes TEXT,
            is_ignored INTEGER NOT NULL DEFAULT 0,
            avatar_face_id INTEGER,
            avatar_ref_id INTEGER,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE(library_id, name)
        );
        CREATE TABLE person_refs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
            photo_id INTEGER REFERENCES photos(id) ON DELETE SET NULL,
            face_id INTEGER,
            ref_path TEXT NOT NULL,
            embedding BLOB NOT NULL,
            is_auto INTEGER NOT NULL DEFAULT 0,
            quality REAL NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
            x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
            det_score REAL NOT NULL DEFAULT 0,
            quality REAL NOT NULL DEFAULT 0,
            blur REAL NOT NULL DEFAULT 0,
            size_px REAL NOT NULL DEFAULT 0,
            embedding BLOB NOT NULL,
            person_id INTEGER,
            match_status TEXT NOT NULL DEFAULT 'unassigned'
        );
        CREATE TABLE photo_people (
            photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
            person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
            score REAL NOT NULL DEFAULT 0,
            face_count INTEGER NOT NULL DEFAULT 0,
            method TEXT NOT NULL DEFAULT 'face',
            PRIMARY KEY (photo_id, person_id)
        );
        CREATE TABLE face_rejections (
            face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
            person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (face_id, person_id)
        );
        CREATE TABLE clusters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
            suggested_person_id INTEGER
        );
        CREATE TABLE taxonomy_nodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
            parent_id INTEGER,
            name TEXT NOT NULL,
            rule_json TEXT NOT NULL DEFAULT '{}',
            priority INTEGER NOT NULL DEFAULT 0,
            auto_person_id INTEGER
        );
        """
    )
    conn.execute("INSERT INTO libraries (id, name, root_path) VALUES (1, 'L1', '/tmp/l1'), (2, 'L2', '/tmp/l2')")
    conn.execute("INSERT INTO people (id, library_id, name) VALUES (1, 1, 'Dhruv'), (2, 2, 'dhruv'), (3, 1, 'Bhavya')")
    conn.execute("INSERT INTO person_refs (person_id, ref_path, embedding) VALUES (1, '/tmp/r1.jpg', X'00'), (2, '/tmp/r2.jpg', X'00')")
    conn.commit()

    migrated = db._migrate_shared_people(conn)
    assert migrated is True
    assert db._migrate_shared_people(conn) is False

    rows = [dict(r) for r in conn.execute("SELECT * FROM people ORDER BY id").fetchall()]
    assert [r["name"] for r in rows] == ["Dhruv", "Bhavya"]
    dhruv_id = rows[0]["id"]
    assert conn.execute("SELECT COUNT(*) FROM person_refs WHERE person_id=?", (dhruv_id,)).fetchone()[0] == 2

    # Deleting Library 1 does NOT cascade-delete Dhruv or Bhavya
    conn.execute("DELETE FROM libraries WHERE id=1")
    conn.commit()
    after_del = [dict(r) for r in conn.execute("SELECT id, name, library_id FROM people ORDER BY id").fetchall()]
    assert [(r["name"], r["library_id"]) for r in after_del] == [("Dhruv", None), ("Bhavya", None)]
    conn.close()
