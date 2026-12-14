"""Tests for strict mapped folders, existing-folder import, in-place skip, and person-folder assignment."""
from __future__ import annotations

from app import db
from app.services import people_service, taxonomy
from app.services.jobs import JobContext


def _ctx(lib_id: int) -> JobContext:
    jid = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "organize", "running", "{}", "2026-12-13T00:00:00+00:00"),
    )
    return JobContext(jid, lib_id)


def _insert_photo(lib_id: int, path, root, **kwargs) -> int:
    rel = str(path.relative_to(root))
    defaults = {
        "path": str(path),
        "rel_path": rel,
        "filename": path.name,
        "ext": path.suffix.lower() or ".jpg",
        "size": path.stat().st_size,
        "mtime": 1.0,
        "face_count": 0,
        "body_count": 0,
        "recognized_count": 0,
        "unknown_face_count": 0,
        "faces_analyzed": 1,
        "bodies_analyzed": 1,
        "is_missing": 0,
        "analysis_status": "indexed",
    }
    defaults.update(kwargs)
    cols = ["library_id"] + list(defaults.keys())
    vals = [lib_id] + list(defaults.values())
    return db.ex(
        f"INSERT INTO photos ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
        vals,
    )


def test_strict_mapped_mode_blocks_auto_person_and_system_nodes(client, make_library):
    lib_id, _, _ = make_library("StrictLib")
    resp = client.patch(
        f"/api/libraries/{lib_id}",
        json={"settings": {"organize_strict_mapped": True}},
    )
    assert resp.status_code == 200

    taxonomy.seed_taxonomy(lib_id)
    assert db.scalar("SELECT COUNT(*) FROM taxonomy_nodes WHERE library_id=?", (lib_id,)) == 0

    dhruv = people_service.create_person(lib_id, "Dhruv")
    assert dhruv["mapped_folders"] == []
    assert db.scalar("SELECT COUNT(*) FROM taxonomy_nodes WHERE library_id=?", (lib_id,)) == 0


def test_import_existing_folders_skips_in_place_and_leaves_unmapped_untouched(client, make_library, make_image):
    lib_id, root, _ = make_library("Thailand")
    taxonomy.seed_taxonomy(lib_id)

    dhruv = people_service.create_person(lib_id, "Dhruv")
    gf = people_service.create_person(lib_id, "GF")

    # Pre-existing sorted folders + new unsorted inbox folder
    already_me = make_image(root / "me" / "existing_me.jpg", color=(200, 40, 40))
    (root / "gf").mkdir(exist_ok=True)
    (root / "shared").mkdir(exist_ok=True)
    (root / "people").mkdir(exist_ok=True)
    (root / "random").mkdir(exist_ok=True)

    new_me = make_image(root / "unsorted" / "new_me.jpg", color=(200, 80, 40))
    new_gf = make_image(root / "unsorted" / "new_gf.jpg", color=(40, 200, 80))
    new_shared = make_image(root / "unsorted" / "new_shared.jpg", color=(40, 80, 200))
    new_other = make_image(root / "unsorted" / "stranger.jpg", color=(140, 140, 40))
    new_scenery = make_image(root / "unsorted" / "sunset.jpg", color=(250, 180, 90))

    p_existing_me = _insert_photo(lib_id, already_me, root, face_count=1, recognized_count=1)
    p_new_me = _insert_photo(lib_id, new_me, root, face_count=1, recognized_count=1)
    p_new_gf = _insert_photo(lib_id, new_gf, root, face_count=1, recognized_count=1)
    p_new_shared = _insert_photo(lib_id, new_shared, root, face_count=2, recognized_count=2)
    p_new_other = _insert_photo(lib_id, new_other, root, face_count=1, recognized_count=0)
    p_new_scenery = _insert_photo(lib_id, new_scenery, root, face_count=0, body_count=0)

    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_existing_me, dhruv["id"]))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_new_me, dhruv["id"]))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_new_gf, gf["id"]))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_new_shared, dhruv["id"]))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_new_shared, gf["id"]))

    scan_resp = client.get(f"/api/libraries/{lib_id}/taxonomy/existing-folders")
    assert scan_resp.status_code == 200
    names = {f["name"]: f["image_count"] for f in scan_resp.json()["folders"]}
    assert {"me", "gf", "shared", "people", "random", "unsorted"} <= set(names.keys())
    assert names["me"] == 1
    assert names["unsorted"] == 5

    # Configure only the 5 folders, putting shared above me/gf, and leaving random intentionally unmapped
    import_resp = client.post(
        f"/api/libraries/{lib_id}/taxonomy/import-folders",
        json={
            "use_in_place": True,
            "strict_mapped": True,
            "replace_existing": True,
            "folders": [
                {"name": "shared", "preset": "person_all", "person_ids": [dhruv["id"], gf["id"]], "enabled": True},
                {"name": "me", "preset": "person_solo", "person_ids": [dhruv["id"]], "enabled": True},
                {"name": "gf", "preset": "person_solo", "person_ids": [gf["id"]], "enabled": True},
                {"name": "people", "preset": "any_people", "person_ids": [], "enabled": True},
                {"name": "random", "preset": "unmapped", "person_ids": [], "enabled": False},
            ],
        },
    )
    assert import_resp.status_code == 200
    assert import_resp.json()["output_dir"] == str(root.resolve())

    # Built-in Solo/System nodes were replaced cleanly
    remaining_names = [r["name"] for r in db.q("SELECT name FROM taxonomy_nodes WHERE library_id=? ORDER BY priority", (lib_id,))]
    assert remaining_names == ["shared", "me", "gf", "people", "random"]

    # Preview sees 5 matched photos, 1 already in place (existing_me), 4 pending moves, 1 unmatched (sunset)
    prev_resp = client.get(f"/api/libraries/{lib_id}/organize/preview")
    assert prev_resp.status_code == 200
    prev = prev_resp.json()
    assert prev["assigned"] == 5
    assert prev["already_in_place"] == 1
    assert prev["pending_moves"] == 4
    assert prev["unmatched"] == 1

    # Physical organize moves only the 4 new matched photos, never renaming/moving existing_me.jpg
    ctx = _ctx(lib_id)
    res = taxonomy.move_files(ctx, lib_id, {"include_duplicates": False})
    db.ex("UPDATE jobs SET status='done' WHERE id=?", (ctx.job_id,))
    assert res["moved"] == 4
    assert res["already_in_place"] == 1
    assert (root / "me" / "existing_me.jpg").exists()
    assert not (root / "me" / "existing_me (2).jpg").exists()
    assert (root / "me" / "new_me.jpg").exists()
    assert (root / "gf" / "new_gf.jpg").exists()
    assert (root / "shared" / "new_shared.jpg").exists()
    assert (root / "people" / "stranger.jpg").exists()
    # Unmapped random folder + unmatched scenery photo stayed untouched
    assert (root / "unsorted" / "sunset.jpg").exists()
    assert not list((root / "random").iterdir())

    # Subsequent preview/organize recognizes all 5 matched photos are now in place
    prev2 = client.get(f"/api/libraries/{lib_id}/organize/preview").json()
    assert prev2["pending_moves"] == 0
    assert prev2["already_in_place"] == 5
    org_resp = client.post(f"/api/libraries/{lib_id}/organize", json={"include_duplicates": False})
    assert org_resp.status_code == 400
    assert "already inside their target folders" in org_resp.json()["detail"]


def test_person_folder_mapping_and_unmapping_endpoint(client, make_library, make_image):
    lib_id, root, _ = make_library("MapPerson")
    client.patch(f"/api/libraries/{lib_id}", json={"settings": {"organize_strict_mapped": True}})

    alex = people_service.create_person(lib_id, "Alex")
    n_me = client.post(
        f"/api/libraries/{lib_id}/taxonomy/nodes",
        json={"name": "me", "parent_id": None, "rule": {}, "enabled": False},
    ).json()["node"]["id"]
    n_vip = client.post(
        f"/api/libraries/{lib_id}/taxonomy/nodes",
        json={"name": "vip", "parent_id": None, "rule": {}, "enabled": False},
    ).json()["node"]["id"]

    # Map Alex -> me
    resp = client.post(f"/api/people/{alex['id']}/folder", json={"node_id": n_me, "mode": "solo"})
    assert resp.status_code == 200
    assert [m["name"] for m in resp.json()["mapped_folders"]] == ["me"]
    me_row = db.q1("SELECT enabled, rule_json FROM taxonomy_nodes WHERE id=?", (n_me,))
    assert me_row["enabled"] == 1
    assert db.loads(me_row["rule_json"]) == {"type": "person_exact", "person_ids": [alex["id"]]}

    # Re-map Alex -> vip; me automatically turns back into an unmapped paused slot
    resp2 = client.post(f"/api/people/{alex['id']}/folder", json={"node_id": n_vip, "mode": "solo"})
    assert resp2.status_code == 200
    assert [m["name"] for m in resp2.json()["mapped_folders"]] == ["vip"]
    me_after = db.q1("SELECT enabled, rule_json FROM taxonomy_nodes WHERE id=?", (n_me,))
    assert me_after["enabled"] == 0
    assert db.loads(me_after["rule_json"]) == {}

    # Clear mapping -> vip resets to unmapped paused slot and person has no mapped_folders
    resp3 = client.post(f"/api/people/{alex['id']}/folder", json={"node_id": None, "mode": "solo"})
    assert resp3.status_code == 200
    assert resp3.json()["mapped_folders"] == []
    vip_after = db.q1("SELECT enabled, rule_json FROM taxonomy_nodes WHERE id=?", (n_vip,))
    assert vip_after["enabled"] == 0
    assert db.loads(vip_after["rule_json"]) == {}


def test_nested_photos_container_discovery_and_base_dir_import(client, make_library, make_image):
    lib_id, root, _ = make_library("ThailandNested")
    dhruv = people_service.create_person(lib_id, "Dhruv")

    # Simulate root structure like Thailand sorted/{face_sort, heic_originals, photos/{me, friends, scenery}, videos}
    (root / "face_sort" / "venv").mkdir(parents=True)
    make_image(root / "face_sort" / "preview.jpg", color=(100, 100, 100))
    make_image(root / "heic_originals" / "me" / "raw.jpg", color=(120, 90, 90))
    existing_me = make_image(root / "photos" / "me" / "in_me.jpg", color=(200, 50, 50))
    make_image(root / "photos" / "friends" / "in_fr.jpg", color=(50, 200, 50))
    (root / "photos" / "scenery").mkdir(parents=True)
    (root / "videos").mkdir(exist_ok=True)
    new_me = make_image(root / "photos" / "new_shot.jpg", color=(220, 70, 70))

    p_in = _insert_photo(lib_id, existing_me, root, face_count=1, recognized_count=1)
    p_new = _insert_photo(lib_id, new_me, root, face_count=1, recognized_count=1)
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_in, dhruv["id"]))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_new, dhruv["id"]))

    root_scan = client.get(f"/api/libraries/{lib_id}/taxonomy/existing-folders").json()
    by_name = {f["name"]: f for f in root_scan["folders"]}
    assert by_name["face_sort"]["is_internal"] is True
    assert by_name["heic_originals"]["is_internal"] is True
    assert by_name["photos"]["is_internal"] is False
    assert by_name["photos"]["child_dir_count"] == 3
    assert root_scan["suggested_dir"] == str((root / "photos").resolve())

    nested_scan = client.get(
        f"/api/libraries/{lib_id}/taxonomy/existing-folders",
        params={"base_dir": root_scan["suggested_dir"]},
    ).json()
    assert {f["name"] for f in nested_scan["folders"]} == {"me", "friends", "scenery"}

    imp = client.post(
        f"/api/libraries/{lib_id}/taxonomy/import-folders",
        json={
            "base_dir": str(root / "photos"),
            "use_in_place": True,
            "strict_mapped": True,
            "replace_existing": True,
            "folders": [
                {"name": "me", "preset": "person_solo", "person_ids": [dhruv["id"]], "enabled": True},
                {"name": "friends", "preset": "unmapped", "person_ids": [], "enabled": False},
            ],
        },
    )
    assert imp.status_code == 200
    assert imp.json()["output_dir"] == str((root / "photos").resolve())

    prev = client.get(f"/api/libraries/{lib_id}/organize/preview").json()
    assert prev["already_in_place"] == 1
    assert prev["pending_moves"] == 1


def test_separate_source_x_and_destination_y_with_existing_folders(client, make_library, make_image, tmp_path):
    # Folder X = source library; Folder Y = completely separate destination with existing folders
    lib_id, folder_x, _ = make_library("InboxX")
    folder_y = tmp_path / "ExistingArchiveY" / "photos"
    existing_in_y = make_image(folder_y / "me" / "old_trip.jpg", color=(180, 30, 30))
    (folder_y / "shared").mkdir(parents=True, exist_ok=True)  # Empty destination folder in Y
    (folder_y / "gf").mkdir(parents=True, exist_ok=True)

    dhruv = people_service.create_person(lib_id, "Dhruv")
    gf = people_service.create_person(lib_id, "GF")

    pic_me = make_image(folder_x / "x_me.jpg", color=(210, 40, 40))
    pic_shared = make_image(folder_x / "x_shared.jpg", color=(40, 210, 40))
    pic_unmapped = make_image(folder_x / "x_landscape.jpg", color=(40, 40, 210))

    p1 = _insert_photo(lib_id, pic_me, folder_x, face_count=1, recognized_count=1)
    p2 = _insert_photo(lib_id, pic_shared, folder_x, face_count=2, recognized_count=2)
    _insert_photo(lib_id, pic_unmapped, folder_x, face_count=0, body_count=0)
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p1, dhruv["id"]))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p2, dhruv["id"]))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p2, gf["id"]))

    # Browse destination Y from API
    y_scan = client.get(
        f"/api/libraries/{lib_id}/taxonomy/existing-folders",
        params={"base_dir": str(folder_y)},
    )
    assert y_scan.status_code == 200
    assert {f["name"] for f in y_scan.json()["folders"]} == {"me", "shared", "gf"}

    # Import Y's folders & set output_dir = Y
    imp = client.post(
        f"/api/libraries/{lib_id}/taxonomy/import-folders",
        json={
            "base_dir": str(folder_y),
            "use_in_place": True,
            "strict_mapped": True,
            "replace_existing": True,
            "folders": [
                {"name": "shared", "preset": "person_all", "person_ids": [dhruv["id"], gf["id"]], "enabled": True},
                {"name": "me", "preset": "person_solo", "person_ids": [dhruv["id"]], "enabled": True},
                {"name": "gf", "preset": "person_solo", "person_ids": [gf["id"]], "enabled": True},
            ],
        },
    )
    assert imp.status_code == 200
    assert imp.json()["output_dir"] == str(folder_y.resolve())

    # Organize moves matched photos from X -> Y without disturbing existing_in_y or unmapped X files
    ctx = _ctx(lib_id)
    res = taxonomy.move_files(ctx, lib_id, {"include_duplicates": False})
    db.ex("UPDATE jobs SET status='done' WHERE id=?", (ctx.job_id,))
    assert res["moved"] == 2
    assert (folder_y / "me" / "old_trip.jpg").exists() and existing_in_y.exists()
    assert (folder_y / "me" / "x_me.jpg").exists()
    assert (folder_y / "shared" / "x_shared.jpg").exists()
    assert not pic_me.exists() and not pic_shared.exists()
    assert pic_unmapped.exists()

    # Re-preview sees both moved photos are now in place inside Y (0 pending moves)
    prev = client.get(f"/api/libraries/{lib_id}/organize/preview").json()
    assert prev["pending_moves"] == 0
    assert prev["already_in_place"] == 2

    # Undo restores moved photos cleanly back to Folder X while leaving old_trip.jpg untouched in Folder Y
    undo_ctx = _ctx(lib_id)
    undo_res = taxonomy.undo_batch(undo_ctx, lib_id, {"batch_id": res["batch_id"]})
    assert undo_res["restored"] == 2
    assert pic_me.exists() and pic_shared.exists()
    assert (folder_y / "me" / "old_trip.jpg").exists()
    assert not (folder_y / "me" / "x_me.jpg").exists()

