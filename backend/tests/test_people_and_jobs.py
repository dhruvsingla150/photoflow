"""Tests for people CRUD, face rejections, ref deletion safety, merge, clustering, and job edge cases."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app import db
from app.config import FACE_DIR, REF_DIR
from app.services import clustering, jobs, matching, people_service
from app.services.jobs import JobContext


def _unit_vec(seed: int, base: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if base is None:
        v = rng.normal(size=512).astype(np.float32)
    else:
        v = base + noise * rng.normal(size=512).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_face_rejections_preserve_crop_and_allow_other_person(client, make_library, make_image):
    lib_id, root, _ = make_library("PeopleReject")
    p_file = make_image(root / "p1.jpg")
    photo_id = db.ex(
        "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime) VALUES (?,?,?,?,?,?,?)",
        (lib_id, str(p_file), "p1.jpg", "p1.jpg", ".jpg", 500, 1.0),
    )

    alice_vec = _unit_vec(1)
    bob_vec = _unit_vec(2)
    face_vec = _unit_vec(3, base=alice_vec, noise=0.05)

    crop_dir = FACE_DIR / str(photo_id)
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_path = crop_dir / "f000.jpg"
    make_image(crop_path, size=(128, 128))

    face_id = db.ex(
        """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, blur, size_px, embedding, crop_path)
           VALUES (?,0,0,100,100,0.95,0.90,200,100,?,?)""",
        (photo_id, face_vec.tobytes(), str(crop_path)),
    )

    alice = people_service.create_person(lib_id, "Alice")
    ref_crop = REF_DIR / str(alice["id"]) / "manual.jpg"
    make_image(ref_crop, size=(128, 128))
    db.ex(
        "INSERT INTO person_refs (person_id, ref_path, embedding, is_auto, quality) VALUES (?,?,?,0,0.95)",
        (alice["id"], str(ref_crop), alice_vec.tobytes()),
    )

    ctx = JobContext(db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "match", "running", "{}", "2026-12-13T00:00:00+00:00"),
    ), lib_id)
    matching.run_matching(ctx, lib_id)

    face_row = db.q1("SELECT person_id, match_status FROM faces WHERE id=?", (face_id,))
    assert face_row["person_id"] == alice["id"]
    assert face_row["match_status"] == "auto"

    # Add auto ref from face crop, then delete it: must NOT delete FACE_DIR crop!
    added_ref = people_service.add_reference_face(alice["id"], face_id, is_auto=True)
    assert added_ref is not None
    people_service.remove_reference(alice["id"], added_ref["id"])
    assert crop_path.exists()

    # Reject face from Alice -> disappears from Alice's person detail and never re-matches Alice
    people_service.reject_faces(lib_id, [face_id])
    detail = client.get(f"/api/people/{alice['id']}").json()
    assert detail["faces"] == []

    matching.run_matching(ctx, lib_id)
    after_rematch = db.q1("SELECT person_id, match_status FROM faces WHERE id=?", (face_id,))
    assert after_rematch["person_id"] is None
    assert after_rematch["match_status"] == "unassigned"

    # Now create Bob with vector matching face_vec -> face CAN match Bob!
    bob = people_service.create_person(lib_id, "Bob")
    bob_ref = REF_DIR / str(bob["id"]) / "bob.jpg"
    make_image(bob_ref, size=(128, 128))
    db.ex(
        "INSERT INTO person_refs (person_id, ref_path, embedding, is_auto, quality) VALUES (?,?,?,0,0.95)",
        (bob["id"], str(bob_ref), (0.9 * face_vec + 0.1 * bob_vec).astype(np.float32).tobytes()),
    )
    matching.run_matching(ctx, lib_id)
    matched_bob = db.q1("SELECT person_id, match_status FROM faces WHERE id=?", (face_id,))
    assert matched_bob["person_id"] == bob["id"]
    assert matched_bob["match_status"] == "auto"


def test_merge_people_and_clustering(make_library, make_image):
    lib_id, root, _ = make_library("MergeCluster")
    base = _unit_vec(10)
    face_ids = []
    for i in range(4):
        img = make_image(root / f"c{i}.jpg")
        pid = db.ex(
            "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime) VALUES (?,?,?,?,?,?,?)",
            (lib_id, str(img), img.name, img.name, ".jpg", 500, 1.0),
        )
        crop = FACE_DIR / str(pid) / "f000.jpg"
        make_image(crop, size=(128, 128))
        fid = db.ex(
            """INSERT INTO faces (photo_id, x1,y1,x2,y2, det_score, quality, blur, size_px, embedding, crop_path)
               VALUES (?,0,0,100,100,0.9,0.85,200,90,?,?)""",
            (pid, _unit_vec(20 + i, base=base, noise=0.02).tobytes(), str(crop)),
        )
        face_ids.append(fid)

    ctx = JobContext(db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "clusters", "running", "{}", "2026-12-13T00:00:00+00:00"),
    ), lib_id)
    res = clustering.run_clustering(ctx, lib_id)
    assert res["clusters"] == 1

    c = db.q1("SELECT id FROM clusters WHERE library_id=?", (lib_id,))
    assigned = people_service.assign_clusters(lib_id, [c["id"]], new_name="Charlie", add_refs=True)
    charlie_id = assigned["person_id"]
    assert assigned["faces"] == 4

    dave = people_service.create_person(lib_id, "Dave")
    merged = people_service.merge_people(charlie_id, dave["id"])
    assert merged["id"] == dave["id"]
    assert merged["photo_count"] == 4
    assert db.q1("SELECT * FROM people WHERE id=?", (charlie_id,)) is None


def test_job_queueing_and_delete_during_job_cancellation(make_library):
    lib_id, _, _ = make_library("JobsEdge")
    # Insert a simulated running analyze job
    j1 = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "analyze", "running", '{"mode":"full"}', "2026-12-13T00:00:00+00:00"),
    )
    # Identical analyze/full coalesces onto j1
    same = jobs.create_job(lib_id, "analyze", {"mode": "full"})
    assert same["id"] == j1

    # Different kind (match) is NOT swallowed by running analyze; it queues cleanly
    j2 = jobs.create_job(lib_id, "match", {})
    assert j2["id"] != j1
    assert j2["kind"] == "match"

    # active_job prefers the currently running job (j1) over queued (j2)
    assert jobs.active_job(lib_id)["id"] == j1

    # Deleting the library cancels jobs and JobContext.check_cancel raises JobCancelled
    ctx = JobContext(j1, lib_id)
    jobs.cancel_library_jobs(lib_id)
    db.ex("DELETE FROM libraries WHERE id=?", (lib_id,))
    try:
        ctx.check_cancel()
        assert False, "Expected JobCancelled"
    except jobs.JobCancelled:
        pass


def test_person_custom_dp_avatar_selection_and_cleanup(client, make_library, make_image):
    lib_id, root, _ = make_library("PersonAvatar")
    p_file = make_image(root / "p1.jpg")
    photo_id = db.ex(
        "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime) VALUES (?,?,?,?,?,?,?)",
        (lib_id, str(p_file), "p1.jpg", "p1.jpg", ".jpg", 500, 1.0),
    )
    person = people_service.create_person(lib_id, "Maya")
    pid = person["id"]

    c1 = make_image(FACE_DIR / str(photo_id) / "c1.jpg", size=(128, 128))
    c2 = make_image(FACE_DIR / str(photo_id) / "c2.jpg", size=(128, 128))
    vec = _unit_vec(11)
    f_high = db.ex(
        """INSERT INTO faces (photo_id, x1, y1, x2, y2, det_score, quality, size_px, embedding, person_id, match_status, is_confirmed, crop_path)
           VALUES (?,?,?,?,?,?,?,?,?,?, 'confirmed', 1, ?)""",
        (photo_id, 0, 0, 1, 1, 0.95, 0.92, 120, vec.tobytes(), pid, str(c1)),
    )
    f_low = db.ex(
        """INSERT INTO faces (photo_id, x1, y1, x2, y2, det_score, quality, size_px, embedding, person_id, match_status, is_confirmed, crop_path)
           VALUES (?,?,?,?,?,?,?,?,?,?, 'confirmed', 1, ?)""",
        (photo_id, 0, 0, 1, 1, 0.85, 0.65, 90, vec.tobytes(), pid, str(c2)),
    )
    ref_file = make_image(REF_DIR / str(pid) / "manual.jpg", size=(128, 128))
    ref_id = db.ex(
        "INSERT INTO person_refs (person_id, ref_path, embedding, is_auto, quality) VALUES (?,?,?,?,?)",
        (pid, str(ref_file), vec.tobytes(), 0, 0.99),
    )

    # Default auto avatar picks highest-quality face
    initial = client.get(f"/api/people/{pid}").json()
    assert initial["avatar_url"] == f"/api/media/face/{f_high}"
    assert initial["avatar_face_id"] is None

    # Set lower-quality face as explicit DP
    r1 = client.post(f"/api/people/{pid}/avatar", json={"face_id": f_low})
    assert r1.status_code == 200
    assert r1.json()["avatar_face_id"] == f_low
    assert r1.json()["avatar_url"] == f"/api/media/face/{f_low}"
    assert r1.json()["cover_face_ids"][0] == f_low

    # Dashboard albums and list_people reflect chosen DP
    albums = client.get(f"/api/libraries/{lib_id}/albums").json()
    assert albums["people"][0]["avatar_url"] == f"/api/media/face/{f_low}"
    ppl = client.get(f"/api/libraries/{lib_id}/people").json()["people"]
    assert ppl[0]["avatar_url"] == f"/api/media/face/{f_low}"

    # Switch DP to uploaded reference photo
    r2 = client.post(f"/api/people/{pid}/avatar", json={"ref_id": ref_id})
    assert r2.status_code == 200
    assert r2.json()["avatar_ref_id"] == ref_id
    assert r2.json()["avatar_face_id"] is None
    assert r2.json()["avatar_url"] == f"/api/media/ref/{ref_id}"

    # Deleting that reference clears avatar_ref_id cleanly and falls back to best face
    assert client.delete(f"/api/people/{pid}/refs/{ref_id}").status_code == 200
    after_del = client.get(f"/api/people/{pid}").json()
    assert after_del["avatar_ref_id"] is None
    assert after_del["avatar_url"] == f"/api/media/face/{f_high}"

    # Pick face DP again, then reject it -> clears avatar_face_id cleanly
    assert client.post(f"/api/people/{pid}/avatar", json={"face_id": f_low}).status_code == 200
    assert client.post("/api/faces/reject", json={"face_ids": [f_low]}).status_code == 200
    after_reject = client.get(f"/api/people/{pid}").json()
    assert after_reject["avatar_face_id"] is None
    assert after_reject["avatar_url"] == f"/api/media/face/{f_high}"

    # Explicit reset clears back to auto
    assert client.post(f"/api/people/{pid}/avatar", json={}).status_code == 200
    reset = client.get(f"/api/people/{pid}").json()
    assert reset["avatar_face_id"] is None and reset["avatar_ref_id"] is None


def test_review_faces_endpoint_filters_by_person(client, make_library, make_image):
    lib_id, root, _ = make_library("ReviewByPerson")
    p1 = make_image(root / "p1.jpg")
    p2 = make_image(root / "p2.jpg")
    ph1 = db.ex(
        "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime) VALUES (?,?,?,?,?,?,?)",
        (lib_id, str(p1), "p1.jpg", "p1.jpg", ".jpg", 100, 1.0),
    )
    ph2 = db.ex(
        "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime) VALUES (?,?,?,?,?,?,?)",
        (lib_id, str(p2), "p2.jpg", "p2.jpg", ".jpg", 100, 1.0),
    )
    alice = people_service.create_person(lib_id, "Alice")
    bob = people_service.create_person(lib_id, "Bob")
    vec = _unit_vec(42).tobytes()
    f_alice = db.ex(
        """INSERT INTO faces (photo_id, x1, y1, x2, y2, det_score, quality, size_px, embedding, person_id, match_score, match_status)
           VALUES (?,?,?,?,?,?,?,?,?,?,?, 'review')""",
        (ph1, 0, 0, 10, 10, 0.9, 0.8, 100, vec, alice["id"], 0.49),
    )
    db.ex(
        """INSERT INTO faces (photo_id, x1, y1, x2, y2, det_score, quality, size_px, embedding, person_id, match_score, match_status)
           VALUES (?,?,?,?,?,?,?,?,?,?,?, 'review')""",
        (ph2, 0, 0, 10, 10, 0.9, 0.85, 100, vec, bob["id"], 0.47),
    )

    all_review = client.get(f"/api/libraries/{lib_id}/faces/review").json()
    assert all_review["total"] == 2

    alice_only = client.get(f"/api/libraries/{lib_id}/faces/review?person_id={alice['id']}").json()
    assert alice_only["total"] == 1
    assert alice_only["items"][0]["id"] == f_alice
    assert abs(alice_only["items"][0]["match_score"] - 0.49) < 1e-6


def test_person_priority_ordering_across_people_albums_review_and_clusters(client, make_library, make_image):
    lib_id, root, _ = make_library("PriorityOrder")
    img_paths = [make_image(root / f"p{i}.jpg") for i in range(4)]
    photo_ids = [
        db.ex(
            "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime) VALUES (?,?,?,?,?,?,?)",
            (lib_id, str(p), p.name, p.name, ".jpg", 100, 1.0),
        )
        for p in img_paths
    ]

    crowd = people_service.create_person(lib_id, "Guest")
    vip = people_service.create_person(lib_id, "VIP")
    secondary = people_service.create_person(lib_id, "Friend")

    # Give Guest more matched photos (3) than VIP (1), and Friend (2)
    for pid in photo_ids[:3]:
        db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (pid, crowd["id"]))
    for pid in photo_ids[:2]:
        db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (pid, secondary["id"]))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (photo_ids[3], vip["id"]))

    # Default ordering puts Guest (3) > Friend (2) > VIP (1)
    initial_ids = [p["id"] for p in client.get(f"/api/libraries/{lib_id}/people").json()["people"]]
    assert initial_ids.index(crowd["id"]) < initial_ids.index(vip["id"])

    # Set VIP highest via batch priorities and Friend second via PATCH
    resp = client.post(
        f"/api/people/priorities?library_id={lib_id}",
        json={"items": [{"person_id": vip["id"], "priority": 100}]},
    )
    assert resp.status_code == 200
    assert client.patch(f"/api/people/{secondary['id']}", json={"priority": 40}).status_code == 200

    # People tab & Dashboard albums reflect priority ahead of raw photo count
    ordered_people = [p["id"] for p in client.get(f"/api/libraries/{lib_id}/people").json()["people"]]
    assert ordered_people.index(vip["id"]) < ordered_people.index(secondary["id"]) < ordered_people.index(crowd["id"])

    album_people = [p["id"] for p in client.get(f"/api/libraries/{lib_id}/albums").json()["people"]]
    assert album_people.index(vip["id"]) < album_people.index(secondary["id"]) < album_people.index(crowd["id"])

    # Needs review queue orders VIP's lower-score face ahead of Guest's higher-score face
    vec = _unit_vec(99).tobytes()
    db.ex(
        """INSERT INTO faces (photo_id, x1, y1, x2, y2, det_score, quality, size_px, embedding, person_id, match_score, match_status)
           VALUES (?,?,?,?,?,?,?,?,?,?,?, 'review')""",
        (photo_ids[0], 0, 0, 10, 10, 0.9, 0.9, 100, vec, crowd["id"], 0.54),
    )
    f_vip_review = db.ex(
        """INSERT INTO faces (photo_id, x1, y1, x2, y2, det_score, quality, size_px, embedding, person_id, match_score, match_status)
           VALUES (?,?,?,?,?,?,?,?,?,?,?, 'review')""",
        (photo_ids[3], 0, 0, 10, 10, 0.9, 0.7, 100, vec, vip["id"], 0.45),
    )
    review_items = client.get(f"/api/libraries/{lib_id}/faces/review").json()["items"]
    assert review_items[0]["id"] == f_vip_review

    # Suggested clusters bubble VIP cluster before a larger unprioritized cluster
    c_big = db.ex(
        "INSERT INTO clusters (library_id, size, centroid, suggested_person_id, status) VALUES (?,?,?,?, 'unreviewed')",
        (lib_id, 25, vec, crowd["id"]),
    )
    c_vip = db.ex(
        "INSERT INTO clusters (library_id, size, centroid, suggested_person_id, status) VALUES (?,?,?,?, 'unreviewed')",
        (lib_id, 4, vec, vip["id"]),
    )
    for cid, pid in ((c_big, photo_ids[0]), (c_big, photo_ids[1]), (c_vip, photo_ids[2]), (c_vip, photo_ids[3])):
        fid = db.ex(
            """INSERT INTO faces (photo_id, x1, y1, x2, y2, det_score, quality, size_px, embedding, match_status)
               VALUES (?,?,?,?,?,?,?,?,?, 'unassigned')""",
            (pid, 0, 0, 10, 10, 0.9, 0.8, 100, vec),
        )
        db.ex("INSERT INTO cluster_faces (cluster_id, face_id) VALUES (?,?)", (cid, fid))
    cluster_ids = [c["id"] for c in client.get(f"/api/libraries/{lib_id}/clusters").json()["clusters"]]
    assert cluster_ids.index(c_vip) < cluster_ids.index(c_big)

    # Merging a high-priority person into another preserves the higher priority
    merged = client.post(
        "/api/people/merge",
        json={"source_id": vip["id"], "target_id": crowd["id"]},
    ).json()
    assert merged["priority"] == 100


def test_active_learning_review_feedback_anchor_negatives_clusters_and_rescore(client, make_library, make_image):
    lib_id, root, _ = make_library("ActiveFeedback")
    front_base = _unit_vec(200)
    vecs_front = [_unit_vec(201 + i, base=front_base, noise=0.05) for i in range(3)]
    angle_vec = _unit_vec(301)
    lookalike_vec = _unit_vec(302)

    def _mix(a: np.ndarray, b: np.ndarray, w_b: float) -> np.ndarray:
        v = (1.0 - w_b) * a + w_b * b
        return (v / np.linalg.norm(v)).astype(np.float32)

    person = people_service.create_person(lib_id, "Priya")
    for idx, fv in enumerate(vecs_front):
        ref_path = REF_DIR / str(person["id"]) / f"front_{idx}.jpg"
        make_image(ref_path, size=(64, 64))
        db.ex(
            "INSERT INTO person_refs (person_id, ref_path, embedding, is_auto, quality) VALUES (?,?,?,0,0.95)",
            (person["id"], str(ref_path), fv.tobytes()),
        )

    def _add_face(name: str, emb: np.ndarray) -> int:
        p = make_image(root / name)
        pid = db.ex(
            "INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime) VALUES (?,?,?,?,?,?,?)",
            (lib_id, str(p), name, name, ".jpg", 100, 1.0),
        )
        crop = FACE_DIR / str(pid) / "f0.jpg"
        make_image(crop, size=(64, 64))
        return db.ex(
            """INSERT INTO faces (photo_id, x1, y1, x2, y2, det_score, quality, size_px, embedding, crop_path)
               VALUES (?,0,0,100,100,0.95,0.90,100,?,?)""",
            (pid, emb.tobytes(), str(crop)),
        )

    # 1. Two new-angle faces (score ~0.35 against front refs -> review; confirm 1 boosts sibling via anchor >=0.65)
    f_angle_confirmed = _add_face("angle_confirm.jpg", _mix(angle_vec, front_base, 0.27))
    f_angle_sibling = _add_face("angle_sibling.jpg", _mix(angle_vec, front_base, 0.25))

    # 2. Two lookalike faces (score ~0.37 against front refs -> review; reject 1 suppresses sibling lookalike)
    look_base = _mix(lookalike_vec, front_base, 0.28)
    f_look_rejected = _add_face("look_reject.jpg", look_base)
    f_look_sibling = _add_face("look_sibling.jpg", _mix(look_base, vecs_front[1], 0.03))

    # 3. Cluster sibling propagation test: cluster of 3 borderline faces (~0.39 -> review), confirm 2 -> 3rd gets +0.05 boost (>= 0.42 auto)
    cluster_base = _mix(_unit_vec(303), front_base, 0.29)
    f_cl_1 = _add_face("cl1.jpg", _mix(cluster_base, front_base, 0.01))
    f_cl_2 = _add_face("cl2.jpg", _mix(cluster_base, front_base, 0.02))
    f_cl_3 = _add_face("cl3.jpg", _mix(cluster_base, front_base, 0.015))
    cid = db.ex(
        "INSERT INTO clusters (library_id, size, centroid, status) VALUES (?,?,?, 'unreviewed')",
        (lib_id, 3, cluster_base.tobytes()),
    )
    for fid in (f_cl_1, f_cl_2, f_cl_3):
        db.ex("INSERT INTO cluster_faces (cluster_id, face_id) VALUES (?,?)", (cid, fid))

    ctx = JobContext(
        db.ex(
            "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
            (lib_id, "match", "running", "{}", "2026-12-16T00:00:00+00:00"),
        ),
        lib_id,
    )
    matching.run_matching(ctx, lib_id)

    # Confirm 1 new-angle face without adding extra refs (testing confirmed-anchor boost against k=3 dilution)
    db.ex(
        "UPDATE faces SET person_id=?, match_status='confirmed', is_confirmed=1, match_score=1.0 WHERE id=?",
        (person["id"], f_angle_confirmed),
    )
    # Reject 1 lookalike face -> acts as negative prototype for sibling lookalike
    people_service.reject_faces(lib_id, [f_look_rejected], rematch=False)
    # Confirm 2 cluster members -> triggers cluster +0.05 boost for 3rd sibling
    db.ex(
        "UPDATE faces SET person_id=?, match_status='confirmed', is_confirmed=1, match_score=1.0 WHERE id IN (?,?)",
        (person["id"], f_cl_1, f_cl_2),
    )

    # Rescore via API endpoint
    res = client.post(f"/api/libraries/{lib_id}/faces/rescore")
    assert res.status_code == 200
    payload = res.json()
    assert payload["ok"] is True
    assert payload["updated_faces"] >= 2

    # Confirmed-anchor boost promoted the single-angle sibling to auto
    r_angle = db.q1("SELECT person_id, match_status FROM faces WHERE id=?", (f_angle_sibling,))
    assert r_angle["person_id"] == person["id"] and r_angle["match_status"] == "auto"

    # Negative prototype suppressed the lookalike sibling out of review -> unassigned
    r_look = db.q1("SELECT person_id, match_status FROM faces WHERE id=?", (f_look_sibling,))
    assert r_look["person_id"] is None and r_look["match_status"] == "unassigned"

    # Cluster propagation boosted the 3rd cluster sibling over 0.42 -> auto
    r_cl3 = db.q1("SELECT person_id, match_status FROM faces WHERE id=?", (f_cl_3,))
    assert r_cl3["person_id"] == person["id"] and r_cl3["match_status"] == "auto"

    # Second immediate rescore performs delta-only DB updates (0 unchanged rows written)
    res2 = client.post(f"/api/libraries/{lib_id}/faces/rescore")
    assert res2.status_code == 200
    assert res2.json()["updated_faces"] == 0
