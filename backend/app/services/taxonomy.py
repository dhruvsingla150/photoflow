"""Rule engine, taxonomy assignment, and physical organize/undo."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from .. import db
from ..config import IMAGE_EXTENSIONS, SKIP_DIRS
from .fileops import (
    create_batch,
    record_move,
    safe_move,
    sanitize_component,
    unique_destination,
    update_photo_path,
)
from .scanner import library_settings

log = logging.getLogger("photoflow.taxonomy")

CONDITION_TYPES = {
    "person_any", "person_all", "person_none", "person_exact", "person_count",
    "face_count", "body_count", "unknown_faces", "category_any", "category_all",
    "category_none", "duplicate_status", "is_duplicate", "is_favorite",
    "date_range", "filename_contains", "analysis_error", "analyzed", "all",
}


def validate_rule(rule, depth: int = 0) -> None:
    if depth > 8:
        raise ValueError("Rule nesting is too deep")
    if not isinstance(rule, dict):
        raise ValueError("Rule must be an object")
    if "op" in rule:
        op = rule.get("op")
        if op not in ("and", "or", "not"):
            raise ValueError(f"Unsupported group operator: {op}")
        children = rule.get("children")
        if not isinstance(children, list) or not children:
            raise ValueError("Rule groups need a non-empty children array")
        if op == "not" and len(children) != 1:
            raise ValueError("NOT groups take exactly one child")
        for child in children:
            validate_rule(child, depth + 1)
        return
    kind = rule.get("type")
    if kind not in CONDITION_TYPES:
        raise ValueError(f"Unsupported condition type: {kind}")


def _in_clause(values: list, cast=str) -> tuple[str, list]:
    if not values:
        return "NULL", []
    return ",".join("?" for _ in values), [cast(v) for v in values]


def condition_sql(cond: dict) -> tuple[str, list]:
    kind = cond.get("type")
    params: list = []
    if kind == "all":
        return "1=1", []
    if kind in ("person_any", "person_all", "person_none"):
        ids = cond.get("person_ids") or []
        if not ids:
            return ("1=0" if kind == "person_all" else "1=1"), []
        marks, params = _in_clause(ids, int)
        if kind == "person_any":
            return f"EXISTS (SELECT 1 FROM photo_people pp WHERE pp.photo_id=p.id AND pp.person_id IN ({marks}))", params
        if kind == "person_none":
            return f"NOT EXISTS (SELECT 1 FROM photo_people pp WHERE pp.photo_id=p.id AND pp.person_id IN ({marks}))", params
        clauses = []
        all_params: list = []
        for pid in ids:
            clauses.append("EXISTS (SELECT 1 FROM photo_people pp WHERE pp.photo_id=p.id AND pp.person_id=?)")
            all_params.append(int(pid))
        return " AND ".join(clauses), all_params
    if kind == "person_exact":
        ids = [int(x) for x in (cond.get("person_ids") or [])]
        if not ids:
            return (
                "NOT EXISTS (SELECT 1 FROM photo_people pp WHERE pp.photo_id=p.id) "
                "AND COALESCE(p.face_count,0)=0 AND COALESCE(p.body_count,0)=0",
                [],
            )
        marks, params = _in_clause(ids, int)
        return (
            f"(SELECT COUNT(*) FROM photo_people pp WHERE pp.photo_id=p.id AND pp.person_id IN ({marks})) = ? AND "
            f"(SELECT COUNT(*) FROM photo_people pp WHERE pp.photo_id=p.id) = ? AND "
            f"COALESCE(p.unknown_face_count, 0) = 0 AND "
            f"COALESCE(p.face_count, 0) <= ?",
            params + [len(ids), len(ids), len(ids)],
        )
    if kind == "person_count":
        lo = int(cond.get("min") or 0)
        hi = cond.get("max")
        sql = "p.recognized_count >= ?"
        params = [lo]
        if hi is not None:
            sql += " AND p.recognized_count <= ?"
            params.append(int(hi))
        return sql, params
    if kind == "face_count":
        lo = int(cond.get("min") or 0)
        hi = cond.get("max")
        sql = "p.face_count >= ?"
        params = [lo]
        if hi is not None:
            sql += " AND p.face_count <= ?"
            params.append(int(hi))
        return sql, params
    if kind == "body_count":
        lo = int(cond.get("min") or 0)
        hi = cond.get("max")
        sql = "p.body_count >= ?"
        params = [lo]
        if hi is not None:
            sql += " AND p.body_count <= ?"
            params.append(int(hi))
        return sql, params
    if kind == "unknown_faces":
        value = bool(cond.get("value"))
        return ("p.unknown_face_count > 0" if value else "p.unknown_face_count = 0"), []
    if kind in ("category_any", "category_all", "category_none"):
        ids = cond.get("category_ids") or []
        if not ids:
            return ("1=0" if kind == "category_all" else "1=1"), []
        marks, params = _in_clause(ids, int)
        if kind == "category_any":
            return f"EXISTS (SELECT 1 FROM photo_tags pt WHERE pt.photo_id=p.id AND pt.category_id IN ({marks}))", params
        if kind == "category_none":
            return f"NOT EXISTS (SELECT 1 FROM photo_tags pt WHERE pt.photo_id=p.id AND pt.category_id IN ({marks}))", params
        clauses = []
        all_params: list = []
        for cid in ids:
            clauses.append("EXISTS (SELECT 1 FROM photo_tags pt WHERE pt.photo_id=p.id AND pt.category_id=?)")
            all_params.append(int(cid))
        return " AND ".join(clauses), all_params
    if kind == "duplicate_status":
        statuses = cond.get("statuses") or []
        marks, params = _in_clause(statuses, str)
        return f"p.dupe_status IN ({marks})", params
    if kind == "is_duplicate":
        return ("p.duplicate_group_id IS NOT NULL" if cond.get("value") else "p.duplicate_group_id IS NULL"), []
    if kind == "is_favorite":
        return ("p.is_favorite = 1" if cond.get("value") else "p.is_favorite = 0"), []
    if kind == "date_range":
        clauses = []
        if cond.get("start"):
            clauses.append("p.taken_at >= ?")
            params.append(str(cond["start"]))
        if cond.get("end"):
            clauses.append("p.taken_at < ?")
            params.append(str(cond["end"]))
        return (" AND ".join(clauses) if clauses else "1=1"), params
    if kind == "filename_contains":
        value = f"%{str(cond.get('text') or '').lower()}%"
        return "LOWER(p.filename) LIKE ?", [value]
    if kind == "analysis_error":
        return ("p.analysis_status = 'error'" if cond.get("value", True) else "p.analysis_status != 'error'"), []
    if kind == "analyzed":
        if cond.get("value", True):
            return (
                "p.faces_analyzed = 1 AND "
                "(p.bodies_analyzed = 1 OR COALESCE(json_extract((SELECT settings_json FROM libraries WHERE id=p.library_id), '$.analysis_mode'), 'past') = 'past')"
            ), []
        return "(p.faces_analyzed = 0 OR p.bodies_analyzed = 0)", []
    raise ValueError(f"Unsupported condition: {kind}")


def rule_sql(rule: dict) -> tuple[str, list]:
    validate_rule(rule)
    if "op" in rule:
        op = rule["op"]
        parts = []
        params: list = []
        for child in rule["children"]:
            sql, child_params = rule_sql(child)
            parts.append(f"({sql})")
            params.extend(child_params)
        if op == "not":
            return f"NOT ({parts[0]})", params
        joiner = " AND " if op == "and" else " OR "
        return joiner.join(parts), params
    return condition_sql(rule)


def match_photo_ids(rule: dict, library_id: int) -> list[int]:
    sql, params = rule_sql(rule)
    query = f"SELECT p.id FROM photos p WHERE p.library_id=? AND p.is_missing=0 AND ({sql})"
    return [r["id"] for r in db.q(query, [library_id] + params)]


def _strict_mapped_enabled(library_id: int) -> bool:
    settings = library_settings(library_id)
    return bool(settings.get("organize_strict_mapped", False))


def seed_taxonomy(library_id: int, force: bool = False) -> None:
    if not force:
        lib = db.q1("SELECT settings_json FROM libraries WHERE id=?", (library_id,))
        settings = db.loads(lib["settings_json"], {}) if lib else {}
        if isinstance(settings, dict) and (
            settings.get("taxonomy_customized") or settings.get("organize_strict_mapped")
        ):
            return
    existing = db.scalar("SELECT COUNT(*) FROM taxonomy_nodes WHERE library_id=?", (library_id,), default=0)
    if existing:
        return
    people_parent = db.ex(
        "INSERT INTO taxonomy_nodes (library_id, name, rule_json, priority, is_system) VALUES (?,?,?,?,1)",
        (library_id, "People", db.dumps({"op": "and", "children": [{"type": "all"}]}), 50),
    )
    groups_parent = db.ex(
        "INSERT INTO taxonomy_nodes (library_id, name, rule_json, priority, is_system) VALUES (?,?,?,?,1)",
        (library_id, "Groups & combos", db.dumps({"op": "and", "children": [{"type": "all"}]}), 60),
    )
    other_rule = {
        "op": "and",
        "children": [
            {"type": "person_count", "min": 0, "max": 0},
            {"op": "or", "children": [{"type": "face_count", "min": 1}, {"type": "body_count", "min": 1}]},
            {"type": "analysis_error", "value": False},
        ],
    }
    no_people_rule = {
        "op": "and",
        "children": [
            {"type": "analyzed", "value": True},
            {"type": "person_count", "min": 0, "max": 0},
            {"type": "face_count", "min": 0, "max": 0},
            {"type": "body_count", "min": 0, "max": 0},
            {"type": "analysis_error", "value": False},
        ],
    }
    db.ex(
        "INSERT INTO taxonomy_nodes (library_id, parent_id, name, rule_json, priority, is_system) VALUES (?,?,?,?,?,1)",
        (library_id, groups_parent, "Groups", db.dumps({"type": "person_count", "min": 2}), 500),
    )
    db.ex(
        "INSERT INTO taxonomy_nodes (library_id, parent_id, name, rule_json, priority, is_system) VALUES (?,?,?,?,?,1)",
        (library_id, people_parent, "Other people", db.dumps(other_rule), 800),
    )
    db.ex(
        "INSERT INTO taxonomy_nodes (library_id, parent_id, name, rule_json, priority, is_system) VALUES (?,?,?,?,?,1)",
        (library_id, people_parent, "No people", db.dumps(no_people_rule), 900),
    )
    db.ex(
        "INSERT INTO taxonomy_nodes (library_id, parent_id, name, rule_json, priority, is_system) VALUES (?,?,?,?,?,1)",
        (library_id, people_parent, "Needs attention", db.dumps({"type": "analysis_error", "value": True}), 950),
    )
    sync_shared_person_nodes(library_id=library_id)


def upgrade_system_rules() -> int:
    """Ensure legacy seeded 'No people' system rules require completed face+body analysis."""
    updated = 0
    rows = db.q(
        "SELECT id, rule_json FROM taxonomy_nodes WHERE is_system=1 AND name='No people'",
    )
    for row in rows:
        rule = db.loads(row["rule_json"], {})
        if not isinstance(rule, dict) or rule.get("op") != "and" or not isinstance(rule.get("children"), list):
            continue
        children = rule["children"]
        has_analyzed = any(isinstance(c, dict) and c.get("type") == "analyzed" for c in children)
        has_zero_faces = any(isinstance(c, dict) and c.get("type") == "face_count" and c.get("max") == 0 for c in children)
        if not has_analyzed and has_zero_faces:
            rule["children"] = [{"type": "analyzed", "value": True}, *children]
            db.ex("UPDATE taxonomy_nodes SET rule_json=? WHERE id=?", (db.dumps(rule), row["id"]))
            updated += 1
    if updated:
        log.info("Upgraded %d legacy 'No people' system taxonomy rule(s) to require completed AI analysis", updated)
    return updated


def ensure_person_node(library_id: int, person_id: int, name: str) -> None:
    node = db.q1("SELECT * FROM taxonomy_nodes WHERE library_id=? AND auto_person_id=?", (library_id, person_id))
    node_name = f"Solo – {name}"
    rule = db.dumps({"type": "person_exact", "person_ids": [person_id]})
    if node:
        db.ex("UPDATE taxonomy_nodes SET name=?, rule_json=? WHERE id=?", (node_name, rule, node["id"]))
        return
    if _strict_mapped_enabled(library_id):
        return
    parent = db.q1(
        "SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='People' AND parent_id IS NULL LIMIT 1",
        (library_id,),
    )
    if not parent:
        seed_taxonomy(library_id)
        parent = db.q1(
            "SELECT id FROM taxonomy_nodes WHERE library_id=? AND name='People' AND parent_id IS NULL LIMIT 1",
            (library_id,),
        )
    person_leaves = db.q(
        "SELECT COUNT(*) AS n, COALESCE(MAX(priority),0) AS maxp FROM taxonomy_nodes WHERE library_id=? AND auto_person_id IS NOT NULL",
        (library_id,),
    )[0]
    priority = min(490, 100 + person_leaves["n"])
    db.ex(
        """INSERT INTO taxonomy_nodes (library_id, parent_id, name, rule_json, priority, auto_person_id)
           VALUES (?,?,?,?,?,?)""",
        (library_id, parent["id"] if parent else None, node_name, rule, priority, person_id),
    )


def sync_shared_person_nodes(
    library_id: int | None = None,
    person_id: int | None = None,
    include_customized: bool = False,
) -> None:
    """Ensure shared people have Solo taxonomy nodes in eligible (non-strict) libraries."""
    if library_id is not None:
        lib_ids = [library_id]
    else:
        lib_ids = [int(r["id"]) for r in db.q("SELECT id FROM libraries ORDER BY id")]
    if person_id is not None:
        people_rows = db.q("SELECT id, name FROM people WHERE id=? AND is_ignored=0", (person_id,))
    else:
        people_rows = db.q("SELECT id, name FROM people WHERE is_ignored=0 ORDER BY id")
    if not people_rows:
        return
    for lid in lib_ids:
        settings = library_settings(lid)
        if settings.get("organize_strict_mapped"):
            continue
        if not include_customized and settings.get("taxonomy_customized"):
            continue
        for person in people_rows:
            ensure_person_node(lid, int(person["id"]), person["name"])


def remove_person_node(library_id: int | None, person_id: int) -> None:
    if library_id is None:
        db.ex("DELETE FROM taxonomy_nodes WHERE auto_person_id=?", (person_id,))
    else:
        db.ex("DELETE FROM taxonomy_nodes WHERE library_id=? AND auto_person_id=?", (library_id, person_id))


def replace_person_in_rules(source_id: int, target_id: int) -> None:
    """Rewrite manual taxonomy rules referencing source_id so they point to target_id."""
    for row in db.q("SELECT id, rule_json FROM taxonomy_nodes WHERE auto_person_id IS NULL"):
        rule = db.loads(row["rule_json"], {})
        updated_rule, changed = db._rewrite_rule_person_id(rule, source_id, target_id)
        if changed:
            db.ex("UPDATE taxonomy_nodes SET rule_json=? WHERE id=?", (db.dumps(updated_rule), row["id"]))


def list_tree(library_id: int) -> list[dict]:
    nodes = db.q(
        "SELECT * FROM taxonomy_nodes WHERE library_id=? ORDER BY parent_id IS NOT NULL, priority, id",
        (library_id,),
    )
    for node in nodes:
        node["rule"] = db.loads(node["rule_json"], {})
        node["children"] = []
    by_id = {n["id"]: n for n in nodes}
    roots = []
    for node in nodes:
        parent = by_id.get(node["parent_id"]) if node["parent_id"] else None
        if parent:
            parent["children"].append(node)
        else:
            roots.append(node)
    return roots


def _leaf_nodes(library_id: int) -> list[dict]:
    rows = db.q(
        """SELECT n.* FROM taxonomy_nodes n
           WHERE n.library_id=? AND n.enabled=1
           AND NOT EXISTS (SELECT 1 FROM taxonomy_nodes c WHERE c.parent_id=n.id)
           ORDER BY n.priority, n.id""",
        (library_id,),
    )
    for row in rows:
        row["rule"] = db.loads(row["rule_json"], {})
    return rows


def node_path(node: dict, by_id: dict[int, dict]) -> list[str]:
    parts = []
    current = node
    seen = set()
    while current and current["id"] not in seen:
        seen.add(current["id"])
        parts.append(sanitize_component(current["name"]))
        current = by_id.get(current["parent_id"]) if current.get("parent_id") else None
    return list(reversed(parts))


def _output_root_for(library_id: int, settings: dict | None = None) -> Path:
    lib = db.q1("SELECT root_path, output_dir FROM libraries WHERE id=?", (library_id,))
    if not lib:
        raise ValueError("library not found")
    cfg = settings if settings is not None else library_settings(library_id)
    return Path(lib["output_dir"] or cfg.get("output_dir") or (Path(lib["root_path"]) / "PhotoFlow Sorted"))


def compute_assignment(library_id: int, include_duplicates: bool = None) -> dict:
    settings = library_settings(library_id)
    if include_duplicates is None:
        skip_dupes = bool(settings.get("organize_skip_duplicates", True))
    else:
        skip_dupes = not include_duplicates
    output_root = _output_root_for(library_id, settings)
    out_real = Path(os.path.realpath(output_root))
    all_nodes = {n["id"]: n for n in db.q("SELECT * FROM taxonomy_nodes WHERE library_id=?", (library_id,))}
    leaves = _leaf_nodes(library_id)
    all_rows = db.q(
        "SELECT id, path FROM photos WHERE library_id=? AND is_missing=0 AND dupe_status IS NOT 'moved'",
        (library_id,),
    )
    all_ids = {r["id"] for r in all_rows}
    path_by_id = {r["id"]: r["path"] for r in all_rows}
    if skip_dupes:
        blocked = {
            r["id"] for r in db.q(
                "SELECT id FROM photos WHERE library_id=? AND dupe_status='candidate'",
                (library_id,),
            )
        }
    else:
        blocked = set()

    leaf_dirs: dict[int, str] = {}
    for leaf in leaves:
        leaf_dirs[leaf["id"]] = str(out_real.joinpath(*node_path(leaf, all_nodes)))

    assigned: dict[int, int] = {}
    counts: dict[int, int] = {}
    samples: dict[int, list[int]] = {}
    for leaf in leaves:
        if not leaf["rule"]:
            continue
        ids = match_photo_ids(leaf["rule"], library_id)
        fresh = [pid for pid in ids if pid in all_ids and pid not in assigned and pid not in blocked]
        for pid in fresh:
            assigned[pid] = leaf["id"]
        counts[leaf["id"]] = len(fresh)
        samples[leaf["id"]] = fresh[:12]

    parent_real_cache: dict[str, str] = {}
    in_place_ids: set[int] = set()
    move_assignments: dict[int, int] = {}
    to_move_counts: dict[int, int] = {leaf["id"]: 0 for leaf in leaves}
    for pid, node_id in assigned.items():
        target_dir = leaf_dirs.get(node_id)
        raw_path = path_by_id.get(pid)
        is_in_place = False
        if target_dir and raw_path:
            parent_str = os.path.dirname(raw_path)
            if parent_str == target_dir:
                is_in_place = True
            else:
                parent_real = parent_real_cache.get(parent_str)
                if parent_real is None:
                    parent_real = os.path.realpath(parent_str)
                    parent_real_cache[parent_str] = parent_real
                is_in_place = parent_real == target_dir
        if is_in_place:
            in_place_ids.add(pid)
        else:
            move_assignments[pid] = node_id
            to_move_counts[node_id] = to_move_counts.get(node_id, 0) + 1

    unmatched = [pid for pid in all_ids if pid not in assigned and pid not in blocked]
    return {
        "assignments": assigned,
        "move_assignments": move_assignments,
        "counts": counts,
        "to_move_counts": to_move_counts,
        "already_in_place": len(in_place_ids),
        "in_place_ids": in_place_ids,
        "samples": samples,
        "unmatched": unmatched,
        "blocked": len(blocked),
        "total": len(all_ids),
        "leaves": leaves,
    }


def assignment_with_paths(library_id: int, include_duplicates: bool = None) -> dict:
    result = compute_assignment(library_id, include_duplicates=include_duplicates)
    nodes = {n["id"]: n for n in db.q("SELECT * FROM taxonomy_nodes WHERE library_id=?", (library_id,))}
    by_node: dict[int, list[int]] = {}
    for pid, node_id in result["assignments"].items():
        by_node.setdefault(node_id, []).append(pid)
    folders = []
    for node_id, ids in by_node.items():
        node = nodes[node_id]
        path = node_path(node, nodes)
        folders.append({"node_id": node_id, "name": node["name"], "path": "/".join(path), "count": len(ids)})
    folders.sort(key=lambda f: f["path"])
    result["folders"] = folders
    result["unmatched"] = len(result["unmatched"])
    return result


def move_files(ctx, library_id: int, meta: dict | None = None) -> dict:
    t0 = time.monotonic()
    lib = db.q1("SELECT * FROM libraries WHERE id=?", (library_id,))
    if not lib:
        raise ValueError("library not found")
    settings = library_settings(library_id)
    output_root = _output_root_for(library_id, settings)
    include_duplicates = bool((meta or {}).get("include_duplicates", False))
    result = compute_assignment(library_id, include_duplicates=include_duplicates)
    nodes = {n["id"]: n for n in db.q("SELECT * FROM taxonomy_nodes WHERE library_id=?", (library_id,))}
    assignments = result["move_assignments"]
    already_in_place = int(result.get("already_in_place", 0))
    unmatched = result["unmatched"]
    unmatched_count = len(unmatched) if isinstance(unmatched, list) else int(unmatched or 0)
    total = len(assignments)
    ctx.set_total(total)
    ctx.stage("organize", f"Moving {total:,} photos into folders", 0)
    batch_id = create_batch(library_id, "organize", total, {"include_duplicates": include_duplicates})
    log.info(
        "Organize batch %s starting (library=#%d, to_move=%d, in_place=%d, unmatched=%d, include_duplicates=%s, output=%s)",
        batch_id,
        library_id,
        total,
        already_in_place,
        unmatched_count,
        include_duplicates,
        output_root,
    )
    processed = 0
    moved = 0
    missing_sources = 0
    move_failures = 0
    for photo_id, node_id in assignments.items():
        ctx.check_cancel()
        processed += 1
        photo = db.q1("SELECT id, path, filename FROM photos WHERE id=?", (photo_id,))
        if not photo:
            continue
        src = Path(photo["path"])
        if not src.exists():
            missing_sources += 1
            db.ex("UPDATE photos SET is_missing=1 WHERE id=?", (photo_id,))
            continue
        node = nodes.get(node_id)
        if not node:
            continue
        path_parts = node_path(node, nodes)
        dest_dir = output_root.joinpath(*path_parts)
        if src.parent.resolve() == dest_dir.resolve():
            already_in_place += 1
            continue
        dest = dest_dir / photo["filename"]
        try:
            final_path = safe_move(src, dest)
            record_move(batch_id, photo_id, src, final_path)
            update_photo_path(photo_id, final_path, Path(lib["root_path"]))
            moved += 1
        except Exception as exc:
            move_failures += 1
            log.error("move failed for %s: %s", src, exc)
        if processed % 10 == 0 or processed == total:
            ctx.progress(processed, total, f"Organizing · {processed:,}/{total:,}")
        if total > 250 and processed % 250 == 0 and processed < total:
            log.info(
                "Organize batch %s progress: %d/%d processed (moved=%d, errors=%d)",
                batch_id, processed, total, moved, move_failures,
            )
    db.ex(
        "UPDATE move_batches SET status='done', total=?, done=?, completed_at=datetime('now') WHERE id=?",
        (moved, moved, batch_id),
    )
    ctx.progress(processed, total, "Organize complete")
    log.info(
        "Organize batch %s completed in %.2fs (library=#%d, moved=%d/%d, in_place=%d, unmatched=%d, missing=%d, errors=%d, output=%s)",
        batch_id,
        time.monotonic() - t0,
        library_id,
        moved,
        total,
        already_in_place,
        unmatched_count,
        missing_sources,
        move_failures,
        output_root,
    )
    return {
        "batch_id": batch_id,
        "moved": moved,
        "already_in_place": already_in_place,
        "unmatched": unmatched_count,
    }


def undo_batch(ctx, library_id: int, meta: dict | None = None) -> dict:
    t0 = time.monotonic()
    batch_id = (meta or {}).get("batch_id")
    if not batch_id:
        raise ValueError("batch_id required")
    batch = db.q1("SELECT * FROM move_batches WHERE id=?", (batch_id,))
    if not batch:
        raise ValueError("batch not found")
    if batch["undo_status"] == "done":
        raise ValueError("batch already undone")
    lib = db.q1("SELECT * FROM libraries WHERE id=?", (batch["library_id"],))
    moves = db.q("SELECT * FROM moves WHERE batch_id=? AND status='done' ORDER BY id DESC", (batch_id,))
    ctx.set_total(len(moves))
    ctx.stage("undo", f"Undoing {len(moves):,} moves", 0)
    log.info("Undo batch %s starting for library #%d (%d move(s))", batch_id, library_id, len(moves))
    done = 0
    for move in moves:
        ctx.check_cancel()
        current = Path(move["to_path"])
        original = Path(move["from_path"])
        extra = db.loads(move["extra_json"], {}) or {}
        if not current.exists():
            done += 1
            continue
        try:
            final = safe_move(current, original)
            db.ex("UPDATE moves SET status='undone', undone_at=datetime('now') WHERE id=?", (move["id"],))
            if move["photo_id"]:
                update_photo_path(move["photo_id"], final, Path(lib["root_path"]))
            if extra.get("kind") == "duplicate" and move["photo_id"]:
                db.ex("UPDATE photos SET dupe_status=? WHERE id=?", (extra.get("prev_status", "candidate"), move["photo_id"]))
                if extra.get("group_id"):
                    db.ex("UPDATE duplicate_groups SET status='open' WHERE id=?", (extra["group_id"],))
        except Exception as exc:
            log.error("undo failed %s -> %s: %s", current, original, exc)
        done += 1
        ctx.progress(done, len(moves), f"Undoing · {done:,}/{len(moves):,}")
        if len(moves) > 250 and done % 250 == 0 and done < len(moves):
            log.info("Undo batch %s progress: %d/%d", batch_id, done, len(moves))
    db.ex(
        "UPDATE move_batches SET undo_status='done', status='undone' WHERE id=?",
        (batch_id,),
    )
    ctx.progress(done, len(moves), "Undo complete")
    log.info("Undo batch %s restored %d/%d file(s) in %.2fs (library=#%d)", batch_id, done, len(moves), time.monotonic() - t0, library_id)
    return {"batch_id": batch_id, "restored": done}


def delete_batch_history(library_id: int) -> None:
    db.ex("DELETE FROM move_batches WHERE library_id=?", (library_id,))


def _count_dir_images(folder: Path) -> int:
    count = 0
    for _dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for filename in filenames:
            if Path(filename).suffix.lower() in IMAGE_EXTENSIONS:
                count += 1
    return count


_INTERNAL_FOLDER_NAMES = {
    "face_sort",
    "heic_originals",
    "whatsapp_sort",
    "my_phone_work",
    "venv",
    ".venv",
    "__pycache__",
}


def _is_internal_dir(folder: Path) -> bool:
    if folder.name.lower() in _INTERNAL_FOLDER_NAMES:
        return True
    try:
        return (
            (folder / "pyvenv.cfg").exists()
            or (folder / "venv").is_dir()
            or (folder / ".venv").is_dir()
            or (folder / "package.json").exists()
        )
    except OSError:
        return False


def _child_dir_count(folder: Path) -> int:
    count = 0
    try:
        for child in folder.iterdir():
            if child.is_symlink() or not child.is_dir():
                continue
            if child.name.startswith(".") or child.name in SKIP_DIRS or child.name == "PhotoFlow Sorted":
                continue
            if _is_internal_dir(child):
                continue
            count += 1
    except OSError:
        return 0
    return count


def scan_existing_subfolders(library_id: int, base_dir: str | None = None) -> dict:
    """List direct child subfolders inside the selected folder (default: library root)."""
    lib = db.q1("SELECT * FROM libraries WHERE id=?", (library_id,))
    if not lib:
        raise ValueError("library not found")
    root = Path(lib["root_path"]).resolve()
    target = Path(base_dir).expanduser().resolve() if base_dir else root
    if not target.is_dir():
        raise ValueError(f"Folder does not exist: {target}")

    existing_nodes = db.q(
        "SELECT id, name, parent_id, enabled, rule_json FROM taxonomy_nodes WHERE library_id=? AND parent_id IS NULL",
        (library_id,),
    )
    existing_by_name = {n["name"].strip().lower(): n for n in existing_nodes}

    folders = []
    try:
        entries = sorted(target.iterdir(), key=lambda p: p.name.lower())
    except PermissionError as exc:
        raise ValueError(f"Permission denied: {target}") from exc

    suggested_dir: str | None = None
    for entry in entries:
        try:
            if entry.is_symlink() or not entry.is_dir():
                continue
        except OSError:
            continue
        if entry.name.startswith(".") or entry.name in SKIP_DIRS or entry.name == "PhotoFlow Sorted":
            continue
        internal = _is_internal_dir(entry)
        child_dirs = _child_dir_count(entry)
        img_count = _count_dir_images(entry)
        matched = existing_by_name.get(entry.name.lower())
        if (
            base_dir is None
            and not internal
            and entry.name.lower() in {"photos", "images"}
            and child_dirs >= 2
            and suggested_dir is None
        ):
            suggested_dir = str(entry)
        folders.append({
            "name": entry.name,
            "path": str(entry),
            "image_count": img_count,
            "child_dir_count": child_dirs,
            "is_internal": internal,
            "existing_node_id": matched["id"] if matched else None,
            "already_mapped": bool(matched and db.loads(matched["rule_json"], {})),
        })

    out_path = Path(lib["output_dir"]).resolve() if lib.get("output_dir") else None
    if (
        base_dir is None
        and out_path
        and out_path != root
        and out_path != (root / "PhotoFlow Sorted")
        and out_path.is_dir()
    ):
        suggested_dir = str(out_path)

    return {
        "root_path": lib["root_path"],
        "output_dir": lib["output_dir"],
        "scanned_dir": str(target),
        "parent_dir": str(target.parent) if target != target.parent else None,
        "suggested_dir": suggested_dir,
        "strict_mapped": _strict_mapped_enabled(library_id),
        "folders": folders,
    }


def preset_to_rule(preset: str, person_ids: list[int] | None = None) -> tuple[dict, bool]:
    """Build a validated rule object and default enabled flag from an import preset."""
    ids = list(dict.fromkeys(int(x) for x in (person_ids or []) if int(x) > 0))
    if preset == "person_solo":
        return ({"type": "person_exact", "person_ids": ids}, True) if ids else ({}, False)
    if preset == "person_all":
        return ({"type": "person_all", "person_ids": ids}, True) if ids else ({}, False)
    if preset == "person_any":
        return ({"type": "person_any", "person_ids": ids}, True) if ids else ({}, False)
    if preset == "any_people":
        return {"op": "or", "children": [{"type": "face_count", "min": 1}, {"type": "body_count", "min": 1}]}, True
    if preset == "no_people":
        return {
            "op": "and",
            "children": [
                {"type": "analyzed", "value": True},
                {"type": "face_count", "min": 0, "max": 0},
                {"type": "body_count", "min": 0, "max": 0},
            ],
        }, True
    if preset == "all":
        return {"type": "all"}, True
    return {}, False


def import_existing_folders(library_id: int, payload: dict) -> dict:
    """Configure taxonomy folders from existing directories and optionally enforce strict mapping."""
    lib = db.q1("SELECT * FROM libraries WHERE id=?", (library_id,))
    if not lib:
        raise ValueError("library not found")

    raw_folders = payload.get("folders") or []
    if not raw_folders:
        raise ValueError("Pick at least one folder to keep")

    use_in_place = bool(payload.get("use_in_place", True))
    strict_mapped = bool(payload.get("strict_mapped", True))
    replace_existing = bool(payload.get("replace_existing", True))
    base_dir = payload.get("base_dir")
    if use_in_place:
        new_output = str(Path(base_dir).expanduser().resolve()) if base_dir else str(Path(lib["root_path"]).resolve())
    elif base_dir:
        new_output = str(Path(base_dir).expanduser().resolve())
    else:
        new_output = str(_output_root_for(library_id))

    cleaned_items: list[dict] = []
    seen_names: set[str] = set()
    for item in raw_folders:
        raw_name = str(item.get("name") or "").strip()
        if not raw_name:
            continue
        safe_name = sanitize_component(raw_name)
        key = safe_name.lower()
        if key in seen_names:
            continue
        seen_names.add(key)
        preset = str(item.get("preset") or "unmapped")
        rule, default_enabled = preset_to_rule(preset, item.get("person_ids") or [])
        if rule:
            validate_rule(rule)
        enabled = bool(item.get("enabled", True)) and default_enabled and bool(rule)
        cleaned_items.append({"name": safe_name, "rule": rule, "enabled": enabled})

    if not cleaned_items:
        raise ValueError("Pick at least one valid folder name")

    settings = library_settings(library_id)
    settings["organize_strict_mapped"] = strict_mapped
    settings["taxonomy_customized"] = True
    settings["output_dir"] = new_output

    created = 0
    updated = 0
    with db.tx() as conn:
        conn.execute(
            "UPDATE libraries SET output_dir=?, settings_json=?, updated_at=datetime('now') WHERE id=?",
            (new_output, db.dumps(settings), library_id),
        )
        if replace_existing:
            conn.execute(
                "DELETE FROM taxonomy_nodes WHERE library_id=? AND (is_system=1 OR auto_person_id IS NOT NULL)",
                (library_id,),
            )
            # Clean up now-empty system parent groups if they have no children left
            conn.execute(
                """DELETE FROM taxonomy_nodes WHERE library_id=? AND is_system=1
                   AND id NOT IN (SELECT DISTINCT parent_id FROM taxonomy_nodes WHERE parent_id IS NOT NULL)""",
                (library_id,),
            )

        existing_top = {
            row["name"].strip().lower(): row
            for row in conn.execute(
                "SELECT * FROM taxonomy_nodes WHERE library_id=? AND parent_id IS NULL",
                (library_id,),
            ).fetchall()
        }
        for idx, item in enumerate(cleaned_items):
            priority = 10 + idx * 10
            existing = existing_top.get(item["name"].lower())
            if existing:
                conn.execute(
                    """UPDATE taxonomy_nodes
                       SET name=?, rule_json=?, priority=?, enabled=?, is_system=0, auto_person_id=NULL
                       WHERE id=?""",
                    (item["name"], db.dumps(item["rule"]), priority, 1 if item["enabled"] else 0, existing["id"]),
                )
                updated += 1
            else:
                conn.execute(
                    """INSERT INTO taxonomy_nodes
                       (library_id, parent_id, name, rule_json, priority, enabled, is_system)
                       VALUES (?,NULL,?,?,?,?,0)""",
                    (library_id, item["name"], db.dumps(item["rule"]), priority, 1 if item["enabled"] else 0),
                )
                created += 1

    log.info(
        "Imported %d folder(s) (created=%d, updated=%d, strict=%s, output=%s) for library #%d",
        len(cleaned_items),
        created,
        updated,
        strict_mapped,
        new_output,
        library_id,
    )
    return {
        "ok": True,
        "output_dir": new_output,
        "strict_mapped": strict_mapped,
        "created": created,
        "updated": updated,
        "total_imported": len(cleaned_items),
    }


def _extract_person_roles(rule: dict) -> list[tuple[int, str]]:
    """Extract (person_id, role) pairs referenced directly by top-level person rules."""
    if not isinstance(rule, dict) or not rule:
        return []
    rtype = rule.get("type")
    if rtype == "person_exact":
        ids = [int(x) for x in (rule.get("person_ids") or []) if int(x) > 0]
        if len(ids) == 1:
            return [(ids[0], "solo")]
        return [(pid, "combo") for pid in ids]
    if rtype == "person_all":
        ids = [int(x) for x in (rule.get("person_ids") or []) if int(x) > 0]
        return [(pid, "combo") for pid in ids]
    if rtype == "person_any":
        ids = [int(x) for x in (rule.get("person_ids") or []) if int(x) > 0]
        role = "solo" if len(ids) == 1 else "include"
        return [(pid, role) for pid in ids]
    return []


def person_folder_mappings(library_id: int) -> dict[int, list[dict]]:
    """Map person_id -> list of leaf folder descriptors that route that person."""
    nodes = db.q("SELECT * FROM taxonomy_nodes WHERE library_id=? ORDER BY priority, id", (library_id,))
    by_id = {n["id"]: n for n in nodes}
    has_children = {n["parent_id"] for n in nodes if n["parent_id"] is not None}
    out: dict[int, list[dict]] = {}
    for node in nodes:
        if node["id"] in has_children:
            continue
        rule = db.loads(node["rule_json"], {})
        roles = _extract_person_roles(rule)
        if not roles:
            continue
        path = "/".join(node_path(node, by_id))
        for pid, role in roles:
            out.setdefault(pid, []).append({
                "node_id": node["id"],
                "name": node["name"],
                "path": path,
                "enabled": bool(node["enabled"]),
                "role": role,
                "auto_person": node.get("auto_person_id") == pid,
            })
    return out


def assign_person_folder(
    person_id: int,
    node_id: int | None,
    mode: str = "solo",
    library_id: int | None = None,
) -> dict:
    """Point a person to a chosen folder node in a library (or clear their solo folder mapping)."""
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise ValueError("Person not found")
    if mode not in ("solo", "include"):
        raise ValueError(f"Unsupported mapping mode: {mode}")

    target_node = None
    if node_id is not None:
        if library_id is not None:
            target_node = db.q1(
                "SELECT * FROM taxonomy_nodes WHERE id=? AND library_id=?",
                (node_id, library_id),
            )
        else:
            target_node = db.q1("SELECT * FROM taxonomy_nodes WHERE id=?", (node_id,))
        if not target_node:
            raise ValueError("Target folder not found in this library")
        has_child = db.scalar(
            "SELECT COUNT(*) FROM taxonomy_nodes WHERE parent_id=?", (node_id,), default=0
        )
        if has_child:
            raise ValueError("Pick a destination folder rather than a folder group")
        target_library_id = int(target_node["library_id"])
    else:
        raw_lib_id = library_id if library_id is not None else person.get("library_id")
        if raw_lib_id is None:
            raise ValueError("library_id is required when clearing folder mapping")
        target_library_id = int(raw_lib_id)

    # Clear previous solo mappings for this person across other nodes in this library
    all_nodes = db.q("SELECT * FROM taxonomy_nodes WHERE library_id=?", (target_library_id,))
    with db.tx() as conn:
        for existing in all_nodes:
            eid = existing["id"]
            if target_node and eid == target_node["id"]:
                continue
            if existing["auto_person_id"] == person_id:
                conn.execute("DELETE FROM taxonomy_nodes WHERE id=?", (eid,))
                continue
            rule = db.loads(existing["rule_json"], {})
            if isinstance(rule, dict) and rule.get("type") in ("person_exact", "person_any"):
                ids = [int(x) for x in (rule.get("person_ids") or []) if int(x) > 0]
                if person_id in ids:
                    remaining = [x for x in ids if x != person_id]
                    if not remaining:
                        conn.execute(
                            "UPDATE taxonomy_nodes SET rule_json=?, enabled=0 WHERE id=?",
                            ("{}", eid),
                        )
                    elif mode == "solo" and len(ids) == 1:
                        conn.execute(
                            "UPDATE taxonomy_nodes SET rule_json=?, enabled=0 WHERE id=?",
                            ("{}", eid),
                        )
                    else:
                        conn.execute(
                            "UPDATE taxonomy_nodes SET rule_json=? WHERE id=?",
                            (db.dumps({**rule, "person_ids": remaining}), eid),
                        )

        if target_node is not None:
            existing_rule = db.loads(target_node["rule_json"], {})
            if mode == "include" and isinstance(existing_rule, dict) and existing_rule.get("type") in ("person_exact", "person_any"):
                merged_ids = list(
                    dict.fromkeys([int(x) for x in (existing_rule.get("person_ids") or []) if int(x) > 0] + [person_id])
                )
                new_rule = {"type": "person_any", "person_ids": merged_ids}
            else:
                new_rule = {"type": "person_exact", "person_ids": [person_id]}
            conn.execute(
                "UPDATE taxonomy_nodes SET rule_json=?, enabled=1, auto_person_id=NULL WHERE id=?",
                (db.dumps(new_rule), target_node["id"]),
            )

    log.info(
        "Updated person #%d '%s' folder mapping -> node=%s (mode=%s, library=#%d)",
        person_id,
        person["name"],
        target_node["id"] if target_node else None,
        mode,
        target_library_id,
    )
    return {
        "ok": True,
        "person_id": person_id,
        "node_id": target_node["id"] if target_node else None,
        "mapped_folders": person_folder_mappings(target_library_id).get(person_id, []),
    }
