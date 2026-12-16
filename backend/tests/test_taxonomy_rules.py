"""Tests for rule validation, SQL compilation, priority evaluation, and taxonomy reordering."""
from __future__ import annotations

import pytest

from app import db
from app.services import taxonomy


def _insert_photo(lib_id: int, root, filename: str, **kwargs) -> int:
    defaults = {
        "path": str(root / filename),
        "rel_path": filename,
        "filename": filename,
        "ext": ".jpg",
        "size": 1000,
        "mtime": 1.0,
        "taken_at": "2026-11-05T12:00:00",
        "face_count": 0,
        "body_count": 0,
        "recognized_count": 0,
        "unknown_face_count": 0,
        "is_favorite": 0,
        "is_missing": 0,
        "analysis_status": "indexed",
        "duplicate_group_id": None,
        "dupe_status": None,
    }
    defaults.update(kwargs)
    cols = ["library_id"] + list(defaults.keys())
    vals = [lib_id] + list(defaults.values())
    return db.ex(
        f"INSERT INTO photos ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
        vals,
    )


def test_validate_rule_accepts_nested_and_rejects_invalid():
    taxonomy.validate_rule({
        "op": "and",
        "children": [
            {"type": "person_any", "person_ids": [1, 2]},
            {"op": "not", "children": [{"type": "is_duplicate", "value": True}]},
        ],
    })

    for bad in [
        "not-a-dict",
        {"op": "xor", "children": [{"type": "all"}]},
        {"op": "and", "children": []},
        {"op": "not", "children": [{"type": "all"}, {"type": "all"}]},
        {"type": "totally_unknown"},
    ]:
        with pytest.raises(ValueError):
            taxonomy.validate_rule(bad)

    deep = {"type": "all"}
    for _ in range(10):
        deep = {"op": "and", "children": [deep]}
    with pytest.raises(ValueError):
        taxonomy.validate_rule(deep)


def test_conditions_and_priority_first_match_wins(make_library):
    lib_id, root, _ = make_library("Rules")
    taxonomy.seed_taxonomy(lib_id)

    alice = db.ex("INSERT INTO people (library_id, name, color) VALUES (?,?,?)", (lib_id, "Alice", "#E4572E"))
    bob = db.ex("INSERT INTO people (library_id, name, color) VALUES (?,?,?)", (lib_id, "Bob", "#3E7CB1"))
    taxonomy.ensure_person_node(lib_id, alice, "Alice")
    taxonomy.ensure_person_node(lib_id, bob, "Bob")

    cat_id = db.ex(
        "INSERT INTO categories (library_id, name, slug, prompts_json) VALUES (?,?,?,?)",
        (lib_id, "Beach", "beach", '["a beach"]'),
    )

    p_duo = _insert_photo(lib_id, root, "duo.jpg", face_count=2, recognized_count=2, is_favorite=1)
    p_alice = _insert_photo(lib_id, root, "alice.jpg", face_count=1, recognized_count=1, taken_at="2026-11-06T10:00:00")
    p_beach = _insert_photo(lib_id, root, "beach.jpg", face_count=0, body_count=0, recognized_count=0)
    p_other = _insert_photo(lib_id, root, "stranger.jpg", face_count=1, recognized_count=0)
    p_dupe = _insert_photo(lib_id, root, "dup.jpg", face_count=1, recognized_count=1, duplicate_group_id=99, dupe_status="candidate")
    p_err = _insert_photo(lib_id, root, "broken.jpg", analysis_status="error")

    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_duo, alice))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_duo, bob))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_alice, alice))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_dupe, alice))
    db.ex("INSERT INTO photo_tags (photo_id, category_id, score, margin) VALUES (?,?,0.25,0.05)", (p_beach, cat_id))

    # Custom priority-20 combo rule must beat Groups (500) and Solo rules (100+)
    combo_id = db.ex(
        "INSERT INTO taxonomy_nodes (library_id, name, rule_json, priority) VALUES (?,?,?,20)",
        (lib_id, "Alice & Bob", db.dumps({"type": "person_exact", "person_ids": [alice, bob]})),
    )
    beach_node = db.ex(
        "INSERT INTO taxonomy_nodes (library_id, name, rule_json, priority) VALUES (?,?,?,30)",
        (lib_id, "Beach days", db.dumps({
            "op": "and",
            "children": [
                {"type": "category_any", "category_ids": [cat_id]},
                {"type": "filename_contains", "text": "beach"},
            ],
        })),
    )

    res_skip = taxonomy.compute_assignment(lib_id, include_duplicates=False)
    assignments = res_skip["assignments"]
    assert assignments[p_duo] == combo_id
    assert assignments[p_beach] == beach_node
    assert p_dupe not in assignments
    assert res_skip["blocked"] == 1

    # Verify Alice solo, Other people, Needs attention
    solo_alice = db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND auto_person_id=?", (lib_id, alice))["id"]
    other_node = db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='Other people'", (lib_id,))["id"]
    err_node = db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='Needs attention'", (lib_id,))["id"]
    assert assignments[p_alice] == solo_alice
    assert assignments[p_other] == other_node
    assert assignments[p_err] == err_node

    # With include_duplicates=True, duplicate candidate gets assigned too
    res_inc = taxonomy.compute_assignment(lib_id, include_duplicates=True)
    assert res_inc["assignments"][p_dupe] == solo_alice

    # Date range + favorite filters
    assert taxonomy.match_photo_ids({"type": "is_favorite", "value": True}, lib_id) == [p_duo]
    assert taxonomy.match_photo_ids({"type": "date_range", "start": "2026-11-06", "end": "2026-11-07"}, lib_id) == [p_alice]


def test_person_exact_excludes_group_photos_with_unnamed_faces(client, make_library):
    lib_id, root, _ = make_library("SoloExcludeGroup")
    taxonomy.seed_taxonomy(lib_id)
    alice = db.ex("INSERT INTO people (library_id, name, color) VALUES (?,?,?)", (lib_id, "Alice", "#E4572E"))
    taxonomy.ensure_person_node(lib_id, alice, "Alice")

    p_true_solo = _insert_photo(lib_id, root, "solo.jpg", face_count=1, recognized_count=1, unknown_face_count=0)
    p_group_with_strangers = _insert_photo(lib_id, root, "group.jpg", face_count=5, recognized_count=1, unknown_face_count=4)
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_true_solo, alice))
    db.ex("INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,0.9,1)", (p_group_with_strangers, alice))

    solo_node = db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND auto_person_id=?", (lib_id, alice))["id"]
    other_node = db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='Other people'", (lib_id,))
    assignments = taxonomy.compute_assignment(lib_id)["assignments"]

    assert assignments[p_true_solo] == solo_node
    assert assignments.get(p_group_with_strangers) != solo_node
    if other_node:
        assert assignments.get(p_group_with_strangers) != solo_node

    # Gallery API honors the same exact/solo rule without leaking group shots
    exact_res = client.get(f"/api/libraries/{lib_id}/photos?person_id={alice}&person_mode=exact").json()
    assert [item["id"] for item in exact_res["items"]] == [p_true_solo]
    any_res = client.get(f"/api/libraries/{lib_id}/photos?person_id={alice}&person_mode=any").json()
    assert {item["id"] for item in any_res["items"]} == {p_true_solo, p_group_with_strangers}


def test_subset_reorder_preserves_other_priority_tiers(client, make_library):
    lib_id, _, _ = make_library("Reorder")
    taxonomy.seed_taxonomy(lib_id)
    alice = db.ex("INSERT INTO people (library_id, name, color) VALUES (?,?,?)", (lib_id, "Alice", "#E4572E"))
    bob = db.ex("INSERT INTO people (library_id, name, color) VALUES (?,?,?)", (lib_id, "Bob", "#3E7CB1"))
    taxonomy.ensure_person_node(lib_id, alice, "Alice")
    taxonomy.ensure_person_node(lib_id, bob, "Bob")
    combo_id = db.ex(
        "INSERT INTO taxonomy_nodes (library_id, name, rule_json, priority) VALUES (?,?,?,20)",
        (lib_id, "Combo", db.dumps({"type": "person_exact", "person_ids": [alice, bob]})),
    )

    a_node = db.q1("SELECT id, priority FROM taxonomy_nodes WHERE library_id=? AND auto_person_id=?", (lib_id, alice))
    b_node = db.q1("SELECT id, priority FROM taxonomy_nodes WHERE library_id=? AND auto_person_id=?", (lib_id, bob))
    groups_node = db.q1("SELECT id, priority FROM taxonomy_nodes WHERE library_id=? AND name='Groups'", (lib_id,))

    # Swap only Bob and Alice (subset reorder)
    resp = client.post(f"/api/libraries/{lib_id}/taxonomy/reorder", json={"node_ids": [b_node["id"], a_node["id"]]})
    assert resp.status_code == 200

    b_after = db.q1("SELECT priority FROM taxonomy_nodes WHERE id=?", (b_node["id"],))["priority"]
    a_after = db.q1("SELECT priority FROM taxonomy_nodes WHERE id=?", (a_node["id"],))["priority"]
    combo_after = db.q1("SELECT priority FROM taxonomy_nodes WHERE id=?", (combo_id,))["priority"]
    groups_after = db.q1("SELECT priority FROM taxonomy_nodes WHERE id=?", (groups_node["id"],))["priority"]

    assert b_after < a_after
    assert combo_after == 20
    assert groups_after == groups_node["priority"]


def test_builtin_taxonomy_nodes_can_be_deleted_and_stay_deleted(client, make_library):
    lib_id, _, _ = make_library("BuiltinDelete")
    taxonomy.seed_taxonomy(lib_id)

    groups_parent = db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='Groups & combos'", (lib_id,))
    no_people = db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='No people'", (lib_id,))
    other_people = db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='Other people'", (lib_id,))
    needs_att = db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='Needs attention'", (lib_id,))
    assert groups_parent and no_people and other_people and needs_att

    # Deleting built-in leaf & built-in parent group cascades children cleanly
    for nid in (no_people["id"], other_people["id"], needs_att["id"], groups_parent["id"]):
        resp = client.delete(f"/api/taxonomy/nodes/{nid}")
        assert resp.status_code == 200

    assert db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='Groups'", (lib_id,)) is None
    assert db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='No people'", (lib_id,)) is None

    # Deleting remaining 'People' root and re-calling seed_taxonomy / creating a person will NOT resurrect deleted built-ins
    people_root = db.q1("SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='People'", (lib_id,))
    assert client.delete(f"/api/taxonomy/nodes/{people_root['id']}").status_code == 200
    assert db.scalar("SELECT COUNT(*) FROM taxonomy_nodes WHERE library_id=?", (lib_id,)) == 0

    taxonomy.seed_taxonomy(lib_id)
    assert db.scalar("SELECT COUNT(*) FROM taxonomy_nodes WHERE library_id=?", (lib_id,)) == 0

    p_id = db.ex("INSERT INTO people (library_id, name, color) VALUES (?,?,?)", (lib_id, "Cara", "#2563EB"))
    taxonomy.ensure_person_node(lib_id, p_id, "Cara")
    names = [r["name"] for r in db.q("SELECT name FROM taxonomy_nodes WHERE library_id=?", (lib_id,))]
    assert names == ["Solo – Cara"]
