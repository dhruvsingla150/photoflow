"""Dashboard stats, smart albums and constellation data."""
from __future__ import annotations

import math

from .. import db
from . import taxonomy
from .people_service import person_cover_data
from .scanner import library_settings

FOLDER_PALETTE = [
    "#2563EB",
    "#10B981",
    "#F59E0B",
    "#0EA5E9",
    "#EC4899",
    "#8B5CF6",
    "#64748B",
]


def get_stats(library_id: int) -> dict:
    lib = db.q1("SELECT * FROM libraries WHERE id=?", (library_id,))
    if not lib:
        raise ValueError("Library not found")
    excluded = db.loads(lib["excluded_json"], {}) or {}
    photos = db.scalar(
        "SELECT COUNT(*) FROM photos WHERE library_id=? AND is_missing=0", (library_id,), default=0
    )
    analyzed = db.scalar(
        "SELECT COUNT(*) FROM photos WHERE library_id=? AND is_missing=0 AND faces_analyzed=1", (library_id,), default=0
    )
    people = db.scalar("SELECT COUNT(*) FROM people", default=0)
    faces = db.scalar(
        "SELECT COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id WHERE p.library_id=? AND p.is_missing=0",
        (library_id,), default=0,
    )
    favorites = db.scalar(
        "SELECT COUNT(*) FROM photos WHERE library_id=? AND is_favorite=1 AND is_missing=0",
        (library_id,), default=0,
    )
    dupe_groups = db.scalar(
        "SELECT COUNT(*) FROM duplicate_groups WHERE library_id=? AND status='open'", (library_id,), default=0
    )
    dupe_photos = db.scalar(
        "SELECT COUNT(*) FROM photos WHERE library_id=? AND dupe_status='candidate' AND is_missing=0",
        (library_id,), default=0,
    )
    saved = db.scalar(
        "SELECT COALESCE(SUM(size),0) FROM photos WHERE library_id=? AND dupe_status='candidate' AND is_missing=0",
        (library_id,), default=0,
    )
    category_count = db.scalar(
        "SELECT COUNT(*) FROM categories WHERE library_id=? AND enabled=1", (library_id,), default=0
    )
    size = db.scalar(
        "SELECT COALESCE(SUM(size),0) FROM photos WHERE library_id=? AND is_missing=0", (library_id,), default=0
    )
    ignored_size = (excluded.get("total_size") or 0)
    other_people = db.scalar(
        """SELECT COUNT(*) FROM photos WHERE library_id=? AND is_missing=0 AND recognized_count=0
           AND (face_count>0 OR body_count>0)""",
        (library_id,), default=0,
    )
    lib_settings = library_settings(library_id)
    is_past = lib_settings.get("analysis_mode") == "past"
    no_people_clause = (
        "faces_analyzed=1 AND recognized_count=0 AND face_count=0 AND body_count=0"
        if is_past
        else "faces_analyzed=1 AND bodies_analyzed=1 AND recognized_count=0 AND face_count=0 AND body_count=0"
    )
    no_people = db.scalar(
        f"SELECT COUNT(*) FROM photos WHERE library_id=? AND is_missing=0 AND {no_people_clause}",
        (library_id,), default=0,
    )
    unassigned_faces = db.scalar(
        """SELECT COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id
           WHERE p.library_id=? AND p.is_missing=0 AND f.match_status IN ('unassigned','review')""",
        (library_id,), default=0,
    )
    review_faces = db.scalar(
        """SELECT COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id
           WHERE p.library_id=? AND p.is_missing=0 AND f.match_status='review'""",
        (library_id,), default=0,
    )
    analyzed_pct = round(100 * analyzed / photos, 1) if photos else 0
    return {
        "photos": photos,
        "analyzed": analyzed,
        "analyzed_pct": analyzed_pct,
        "discovered_images": excluded.get("discovered_images"),
        "scope_limited": bool(excluded.get("scope_limited", False)),
        "people": people,
        "faces": faces,
        "favorites": favorites,
        "category_count": category_count,
        "duplicate_groups": dupe_groups,
        "duplicate_photos": dupe_photos,
        "duplicate_saved_bytes": int(saved or 0),
        "library_size_bytes": int(size or 0) + int(ignored_size),
        "ignored": excluded,
        "other_people": other_people,
        "no_people": no_people,
        "unassigned_faces": unassigned_faces,
        "review_faces": review_faces,
        "videos": (excluded.get("counts") or {}).get("videos", 0),
        "last_analyzed_at": lib["last_analyzed_at"],
        "status": lib["status"],
    }


def get_albums(library_id: int) -> dict:
    people = db.q("SELECT * FROM people ORDER BY id")
    person_map = {p["id"]: p for p in people}

    photo_counts = {
        int(r["person_id"]): int(r["n"])
        for r in db.q(
            """SELECT pp.person_id, COUNT(*) AS n FROM photo_people pp
               JOIN photos p ON p.id=pp.photo_id
               WHERE p.library_id=? AND p.is_missing=0
               GROUP BY pp.person_id""",
            (library_id,),
        )
    }
    review_counts = {
        int(r["person_id"]): int(r["n"])
        for r in db.q(
            """SELECT f.person_id, COUNT(*) AS n FROM faces f
               JOIN photos p ON p.id=f.photo_id
               WHERE p.library_id=? AND p.is_missing=0 AND f.match_status='review' AND f.person_id IS NOT NULL
               GROUP BY f.person_id""",
            (library_id,),
        )
    }

    people_cards = []
    for person in people:
        pid = int(person["id"])
        cover_info = person_cover_data(person, library_id=library_id)
        people_cards.append(
            {
                "id": pid, "name": person["name"], "color": person["color"],
                "priority": int(person.get("priority") or 0),
                "count": photo_counts.get(pid, 0),
                "cover_face_ids": cover_info["cover_face_ids"],
                "cover_ref_ids": cover_info["cover_ref_ids"],
                "avatar_url": cover_info["avatar_url"],
                "threshold": person["threshold"],
                "review_count": review_counts.get(pid, 0),
            }
        )
    people_cards.sort(key=lambda p: (-int(p.get("priority") or 0), -p["count"], p["name"].lower()))

    pair_rows = db.q(
        """SELECT pa.person_id AS a, pb.person_id AS b, COUNT(*) AS n
           FROM photo_people pa
           JOIN photo_people pb ON pb.photo_id=pa.photo_id AND pb.person_id > pa.person_id
           JOIN photos ph ON ph.id=pa.photo_id AND ph.is_missing=0 AND ph.library_id=?
           GROUP BY pa.person_id, pb.person_id
           ORDER BY n DESC LIMIT 48""",
        (library_id,),
    )
    pair_rows = [r for r in pair_rows if r["a"] in person_map and r["b"] in person_map]
    pair_rows.sort(
        key=lambda r: (
            -max(int(person_map[r["a"]].get("priority") or 0), int(person_map[r["b"]].get("priority") or 0)),
            -(int(person_map[r["a"]].get("priority") or 0) + int(person_map[r["b"]].get("priority") or 0)),
            -int(r["n"]),
        )
    )
    pairs = []
    for row in pair_rows[:12]:
        a, b = person_map[row["a"]], person_map[row["b"]]
        cover = db.q1(
            """SELECT ph.id FROM photo_people pa JOIN photo_people pb ON pb.photo_id=pa.photo_id
               JOIN photos ph ON ph.id=pa.photo_id
               WHERE pa.person_id=? AND pb.person_id=? AND ph.library_id=? AND ph.is_missing=0
               ORDER BY COALESCE(ph.top_face_quality,0) DESC LIMIT 1""",
            (a["id"], b["id"], library_id),
        )
        pairs.append(
            {
                "id": f"{a['id']}-{b['id']}", "kind": "pair", "name": f"{a['name']} + {b['name']}",
                "person_ids": [a["id"], b["id"]], "count": row["n"],
                "color": a["color"], "cover_photo_id": cover["id"] if cover else None,
                "colors": [a["color"], b["color"]],
            }
        )

    cat_rows = db.q("SELECT * FROM categories WHERE library_id=? AND enabled=1 ORDER BY id", (library_id,))
    cat_counts = {
        int(r["category_id"]): int(r["n"])
        for r in db.q(
            """SELECT pt.category_id, COUNT(*) AS n FROM photo_tags pt
               JOIN categories c ON c.id=pt.category_id
               WHERE c.library_id=? AND c.enabled=1
               GROUP BY pt.category_id""",
            (library_id,),
        )
    }
    categories = []
    for cat in cat_rows:
        cnt = cat_counts.get(int(cat["id"]), 0)
        covers = (
            [
                r["photo_id"] for r in db.q(
                    """SELECT pt.photo_id FROM photo_tags pt JOIN photos p ON p.id=pt.photo_id
                       WHERE pt.category_id=? AND p.is_missing=0 ORDER BY pt.score DESC LIMIT 12""",
                    (cat["id"],),
                )
            ]
            if cnt > 0
            else []
        )
        categories.append(
            {
                "id": cat["id"], "name": cat["name"], "slug": cat["slug"], "icon": cat["icon"],
                "color": cat["color"], "count": cnt, "cover_photo_ids": covers,
                "threshold": cat["threshold"], "is_default": bool(cat["is_default"]),
                "prompts": db.loads(cat["prompts_json"], []),
            }
        )
    categories.sort(key=lambda c: (-c["count"], c["name"].lower()))

    stats = get_stats(library_id)
    system = [
        {
            "id": "duplicates", "kind": "cleanup", "name": "Duplicates",
            "count": stats["duplicate_groups"], "photo_count": stats["duplicate_photos"],
            "saved_bytes": stats["duplicate_saved_bytes"], "color": "#C44536", "icon": "copy",
        },
        {
            "id": "other-people", "kind": "other_people", "name": "Other people",
            "count": stats["other_people"], "color": "#8E6C88", "icon": "users",
        },
        {
            "id": "no-people", "kind": "no_people", "name": "No people",
            "count": stats["no_people"], "color": "#7A8B6F", "icon": "image",
        },
        {
            "id": "favorites", "kind": "favorites", "name": "Favorites",
            "count": stats["favorites"], "color": "#D68C45", "icon": "heart",
        },
        {
            "id": "review", "kind": "review", "name": "Needs review",
            "count": stats["review_faces"], "color": "#3E7CB1", "icon": "scan-face",
        },
    ]
    return {
        "people": people_cards,
        "pairs": pairs,
        "categories": categories,
        "system": system,
        "stats": stats,
    }


def _build_constellation(library_id: int, max_items: int = 900) -> tuple[list[dict], list[dict]]:
    total = db.scalar("SELECT COUNT(*) FROM photos WHERE library_id=? AND is_missing=0", (library_id,), default=0)
    order_sql = "ORDER BY (recognized_count > 0) DESC, (thumb_128 IS NOT NULL) DESC, id ASC"
    if total <= max_items:
        rows = db.q(
            f"SELECT id, thumb_128, filename FROM photos WHERE library_id=? AND is_missing=0 {order_sql}",
            (library_id,),
        )
    else:
        rows = db.q(
            f"SELECT id, thumb_128, filename FROM photos WHERE library_id=? AND is_missing=0 {order_sql} LIMIT ?",
            (library_id, max_items),
        )
    ids = [r["id"] for r in rows]

    person_info: dict[int, tuple[int, str, str, float]] = {}
    people_color_by_id: dict[int, str] = {
        int(p["id"]): p["color"] for p in db.q("SELECT id, color FROM people")
    }
    tag_info: dict[int, tuple[int, str, str, float]] = {}
    if ids:
        marks = ",".join("?" for _ in ids)
        for row in db.q(
            f"""SELECT pp.photo_id, pp.person_id, pp.score, pe.name, pe.color FROM photo_people pp
                JOIN people pe ON pe.id=pp.person_id WHERE pp.photo_id IN ({marks})
                ORDER BY pp.score DESC""",
            ids,
        ):
            people_color_by_id[int(row["person_id"])] = row["color"]
            person_info.setdefault(row["photo_id"], (int(row["person_id"]), row["name"], row["color"], row["score"]))

        for row in db.q(
            f"""SELECT pt.photo_id, pt.category_id, pt.score, c.name, c.color FROM photo_tags pt
                JOIN categories c ON c.id=pt.category_id WHERE pt.photo_id IN ({marks})
                ORDER BY pt.score DESC""",
            ids,
        ):
            tag_info.setdefault(row["photo_id"], (int(row["category_id"]), row["name"], row["color"], row["score"]))

    assignment = taxonomy.compute_assignment(library_id)
    photo_to_folder = assignment.get("assignments", {})
    all_nodes = {n["id"]: n for n in db.q("SELECT * FROM taxonomy_nodes WHERE library_id=?", (library_id,))}
    leaf_rows: list[tuple[tuple, dict]] = []
    leaf_meta: dict[int, dict] = {}
    for idx, leaf in enumerate(assignment.get("leaves", [])):
        nid = leaf["id"]
        count = int(assignment["counts"].get(nid, 0))
        auto_pid = leaf.get("auto_person_id")
        color = (
            leaf.get("color")
            or (people_color_by_id.get(int(auto_pid)) if auto_pid else None)
            or FOLDER_PALETTE[idx % len(FOLDER_PALETTE)]
        )
        path_parts = taxonomy.node_path(leaf, all_nodes)
        meta = {
            "id": nid,
            "name": leaf["name"],
            "path": "/".join(path_parts),
            "count": count,
            "color": color,
            "sample_ids": assignment["samples"].get(nid, [])[:12],
        }
        leaf_meta[nid] = meta
        sort_key = (count == 0, bool(leaf.get("is_system")), -count, int(leaf.get("priority") or 0), nid)
        leaf_rows.append((sort_key, meta))

    out = []
    for row in rows:
        pid = row["id"]
        p_match = person_info.get(pid)
        t_match = tag_info.get(pid)
        f_id = photo_to_folder.get(pid)
        f_meta = leaf_meta.get(f_id) if f_id else None
        if p_match:
            color = p_match[2]
            kind = "person"
        elif t_match:
            color = t_match[2]
            kind = "tag"
        else:
            color = f_meta["color"] if f_meta else "#94A3B8"
            kind = "other"
        out.append({
            "id": pid,
            "thumb": f"/api/media/photo/{pid}/thumb/128",
            "filename": row["filename"],
            "color": color,
            "kind": kind,
            "person_id": p_match[0] if p_match else None,
            "person_name": p_match[1] if p_match else None,
            "category_id": t_match[0] if t_match else None,
            "category_name": t_match[1] if t_match else None,
            "folder_id": f_id if f_meta else None,
            "folder_name": f_meta["name"] if f_meta else None,
            "folder_color": f_meta["color"] if f_meta else None,
        })
    order = sorted(range(len(out)), key=lambda i: (out[i]["kind"] != "person", i))
    items = [out[i] for i in order]
    leaf_rows.sort(key=lambda entry: entry[0])
    folders = [entry[1] for entry in leaf_rows[:8]]
    return items, folders


def get_constellation(library_id: int, max_items: int = 900) -> list[dict]:
    items, _folders = _build_constellation(library_id, max_items)
    return items


def get_constellation_bundle(library_id: int, max_items: int = 900) -> dict:
    items, folders = _build_constellation(library_id, max_items)
    return {"items": items, "folders": folders}


def format_bytes(value: int) -> str:
    if not value:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    exp = min(int(math.log(value, 1024)), len(units) - 1)
    return f"{value / (1024 ** exp):.1f} {units[exp]}"
