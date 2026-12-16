"""Taxonomy editor, organize preview, moves and undo endpoints."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from .. import db
from ..schemas import (
    ImportFoldersRequest,
    OrganizeRequest,
    TaxonomyNodeCreate,
    TaxonomyNodePatch,
    TaxonomyReorder,
)
from ..services import jobs, taxonomy
from ..services.albums import get_albums
from .helpers import get_library, photo_items

router = APIRouter(prefix="/api", tags=["organize"])
log = logging.getLogger("photoflow.api.organize")


def _rule_person_sets(library_id: int) -> set[tuple[int, ...]]:
    found: set[tuple[int, ...]] = set()

    def walk(rule):
        if not isinstance(rule, dict):
            return
        if rule.get("type") == "person_exact":
            ids = tuple(sorted(int(x) for x in (rule.get("person_ids") or [])))
            if ids:
                found.add(ids)
        for child in rule.get("children") or []:
            walk(child)

    for node in db.q("SELECT rule_json FROM taxonomy_nodes WHERE library_id=?", (library_id,)):
        walk(db.loads(node["rule_json"], {}))
    return found


def _decorate_tree(library_id: int, assignment: dict) -> list[dict]:
    nodes = db.q("SELECT * FROM taxonomy_nodes WHERE library_id=? ORDER BY parent_id IS NOT NULL, priority, id", (library_id,))
    by_id = {n["id"]: n for n in nodes}
    samples = assignment["samples"]
    counts = assignment["counts"]
    sample_ids = {pid for ids in samples.values() for pid in ids}
    if sample_ids:
        rows = db.q(
            f"SELECT * FROM photos WHERE id IN ({','.join('?' for _ in sample_ids)})", list(sample_ids)
        )
        item_map = {item["id"]: item for item in photo_items(library_id, rows)}
    else:
        item_map = {}
    for node in nodes:
        node["rule"] = db.loads(node["rule_json"], {})
        node.pop("rule_json", None)
        node["children"] = []
        node["direct_count"] = int(counts.get(node["id"], 0))
        node["count"] = node["direct_count"]
        node["sample_photos"] = [item_map[i] for i in samples.get(node["id"], []) if i in item_map]
    for node in reversed(nodes):
        if node["parent_id"] and node["parent_id"] in by_id:
            by_id[node["parent_id"]]["count"] += node["count"]
    roots = []
    for node in sorted(nodes, key=lambda n: (n["priority"], n["id"])):
        if node["parent_id"] and node["parent_id"] in by_id:
            by_id[node["parent_id"]]["children"].append(node)
        else:
            roots.append(node)
    return roots


@router.get("/libraries/{library_id}/taxonomy/existing-folders")
def list_existing_folders(library_id: int, base_dir: str | None = None):
    get_library(library_id)
    try:
        return taxonomy.scan_existing_subfolders(library_id, base_dir)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/libraries/{library_id}/taxonomy/import-folders")
def import_folders(library_id: int, payload: ImportFoldersRequest):
    get_library(library_id)
    try:
        return taxonomy.import_existing_folders(library_id, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/libraries/{library_id}/taxonomy")
def taxonomy_tree(library_id: int):
    get_library(library_id)
    assignment = taxonomy.compute_assignment(library_id)
    tree = _decorate_tree(library_id, assignment)
    return {
        "tree": tree,
        "unmatched": len(assignment["unmatched"]),
        "blocked": assignment["blocked"],
        "total": assignment["total"],
        "assigned": sum(assignment["counts"].values()),
    }


@router.post("/libraries/{library_id}/taxonomy/nodes")
def create_node(library_id: int, payload: TaxonomyNodeCreate):
    get_library(library_id)
    name = payload.name.strip()
    if not name:
        raise HTTPException(400, "Folder name is required")
    if payload.parent_id:
        parent = db.q1(
            "SELECT * FROM taxonomy_nodes WHERE id=? AND library_id=?", (payload.parent_id, library_id)
        )
        if not parent:
            raise HTTPException(400, "Parent folder not found in this library")
    if payload.rule:
        try:
            taxonomy.validate_rule(payload.rule)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    elif payload.enabled:
        raise HTTPException(400, "Add a rule or leave the folder paused until mapped")
    priority = payload.priority
    if priority is None:
        max_custom = db.scalar(
            """SELECT MAX(priority) FROM taxonomy_nodes
               WHERE library_id=? AND is_system=0 AND auto_person_id IS NULL AND priority < 95""",
            (library_id,),
            default=None,
        )
        priority = min(95, (int(max_custom) + 5) if max_custom is not None else 20)
    node_id = db.ex(
        """INSERT INTO taxonomy_nodes (library_id, parent_id, name, rule_json, priority, enabled, color, icon)
           VALUES (?,?,?,?,?,?,?,?)""",
        (
            library_id, payload.parent_id, name, db.dumps(payload.rule),
            int(priority), 1 if payload.enabled else 0, payload.color, payload.icon,
        ),
    )
    nodes = db.q("SELECT * FROM taxonomy_nodes WHERE library_id=?", (library_id,))
    log.info("Created taxonomy node #%d '%s' (library=#%d, parent=%s, enabled=%s)", node_id, name, library_id, payload.parent_id, payload.enabled)
    return {"node": next(n for n in nodes if n["id"] == node_id)}


@router.patch("/taxonomy/nodes/{node_id}")
def patch_node(node_id: int, payload: TaxonomyNodePatch):
    node = db.q1("SELECT * FROM taxonomy_nodes WHERE id=?", (node_id,))
    if not node:
        raise HTTPException(404, "Folder not found")
    fields = {}
    data = payload.model_dump(exclude_none=True)
    if "name" in data:
        name = str(data["name"]).strip()
        if not name:
            raise HTTPException(400, "Folder name cannot be empty")
        fields["name"] = name
    if "parent_id" in data:
        if data["parent_id"] == node_id:
            raise HTTPException(400, "A folder cannot be its own parent")
        parent = db.q1(
            "SELECT * FROM taxonomy_nodes WHERE id=? AND library_id=?",
            (data["parent_id"], node["library_id"]),
        )
        if not parent:
            raise HTTPException(400, "Parent folder not found in this library")
        walk = parent
        seen = set()
        while walk and walk["id"] not in seen:
            if walk["id"] == node_id:
                raise HTTPException(400, "That would create a folder loop")
            seen.add(walk["id"])
            walk = db.q1("SELECT * FROM taxonomy_nodes WHERE id=?", (walk["parent_id"],)) if walk["parent_id"] else None
        fields["parent_id"] = data["parent_id"]
    if "rule" in data:
        if data["rule"]:
            try:
                taxonomy.validate_rule(data["rule"])
            except ValueError as exc:
                raise HTTPException(400, str(exc))
        elif data.get("enabled", bool(node["enabled"])):
            raise HTTPException(400, "Add a rule or leave the folder paused until mapped")
        fields["rule_json"] = db.dumps(data["rule"])
    for key in ("priority", "color", "icon"):
        if key in data:
            fields[key] = data[key]
    if "enabled" in data:
        fields["enabled"] = 1 if data["enabled"] else 0
    if fields:
        assignments = ", ".join(f"{k}=?" for k in fields)
        db.ex(f"UPDATE taxonomy_nodes SET {assignments} WHERE id=?", list(fields.values()) + [node_id])
        log.info("Updated taxonomy node #%d (library=#%d, fields=%s)", node_id, node["library_id"], list(fields.keys()))
    return db.q1("SELECT * FROM taxonomy_nodes WHERE id=?", (node_id,))


@router.delete("/taxonomy/nodes/{node_id}")
def delete_node(node_id: int):
    node = db.q1("SELECT * FROM taxonomy_nodes WHERE id=?", (node_id,))
    if not node:
        raise HTTPException(404, "Folder not found")
    lib = db.q1("SELECT settings_json FROM libraries WHERE id=?", (node["library_id"],))
    settings = db.loads(lib["settings_json"], {}) if lib else {}
    if not isinstance(settings, dict):
        settings = {}
    settings["taxonomy_customized"] = True
    with db.tx() as conn:
        conn.execute("UPDATE libraries SET settings_json=? WHERE id=?", (db.dumps(settings), node["library_id"]))
        conn.execute("DELETE FROM taxonomy_nodes WHERE id=?", (node_id,))
    log.info("Deleted taxonomy node #%d '%s' (library=#%d)", node_id, node["name"], node["library_id"])
    return {"ok": True}


@router.post("/libraries/{library_id}/taxonomy/reorder")
def reorder(library_id: int, payload: TaxonomyReorder):
    get_library(library_id)
    leaves = db.q(
        """SELECT n.id, n.priority FROM taxonomy_nodes n WHERE n.library_id=?
           AND NOT EXISTS (SELECT 1 FROM taxonomy_nodes c WHERE c.parent_id=n.id)
           ORDER BY n.priority, n.id""",
        (library_id,),
    )
    leaf_map = {r["id"]: int(r["priority"] or 0) for r in leaves}
    requested = list(dict.fromkeys(nid for nid in payload.node_ids if nid in leaf_map))
    if not requested:
        return {"ok": True, "order": list(leaf_map.keys())}
    if len(requested) == len(leaves):
        for index, node_id in enumerate(requested):
            db.ex("UPDATE taxonomy_nodes SET priority=? WHERE id=?", (10 + index * 10, node_id))
        return {"ok": True, "order": requested}
    pool = sorted(leaf_map[nid] for nid in requested)
    strict_pool: list[int] = []
    for p in pool:
        if strict_pool and p <= strict_pool[-1]:
            strict_pool.append(strict_pool[-1] + 1)
        else:
            strict_pool.append(p)
    for node_id, priority in zip(requested, strict_pool):
        db.ex("UPDATE taxonomy_nodes SET priority=? WHERE id=?", (priority, node_id))
    return {"ok": True, "order": requested}


@router.get("/libraries/{library_id}/organize/preview")
def organize_preview(library_id: int, include_duplicates: bool = False):
    get_library(library_id)
    result = taxonomy.compute_assignment(library_id, include_duplicates=include_duplicates)
    nodes = {n["id"]: n for n in db.q("SELECT * FROM taxonomy_nodes WHERE library_id=?", (library_id,))}
    all_nodes = db.q("SELECT * FROM taxonomy_nodes WHERE library_id=?", (library_id,))
    leaf_ids = {n["id"] for n in result["leaves"]}
    sample_ids = [pid for ids in result["samples"].values() for pid in ids][:400]
    sample_map = {}
    if sample_ids:
        rows = db.q(
            f"SELECT * FROM photos WHERE id IN ({','.join('?' for _ in sample_ids)})", sample_ids
        )
        sample_map = {item["id"]: item for item in photo_items(library_id, rows)}
    to_move_counts = result.get("to_move_counts", result["counts"])
    folders = []
    for node in all_nodes:
        if node["id"] not in leaf_ids:
            continue
        path = "/".join(taxonomy.node_path(node, nodes))
        samples = [sample_map[i] for i in result["samples"].get(node["id"], []) if i in sample_map]
        matched_count = int(result["counts"].get(node["id"], 0))
        pending_count = int(to_move_counts.get(node["id"], matched_count))
        folders.append(
            {
                "node_id": node["id"], "name": node["name"], "path": path,
                "count": matched_count,
                "pending_count": pending_count,
                "in_place_count": max(0, matched_count - pending_count),
                "samples": samples,
            }
        )
    folders.sort(key=lambda f: f["path"])
    unmatched_ids = result["unmatched"][:16]
    unmatched_items = []
    if unmatched_ids:
        rows = db.q(
            f"SELECT * FROM photos WHERE id IN ({','.join('?' for _ in unmatched_ids)})", unmatched_ids
        )
        unmatched_items = photo_items(library_id, rows)
    return {
        "folders": folders,
        "assigned": sum(result["counts"].values()),
        "pending_moves": len(result.get("move_assignments", result["assignments"])),
        "already_in_place": int(result.get("already_in_place", 0)),
        "unmatched": len(result["unmatched"]),
        "unmatched_items": unmatched_items,
        "blocked_duplicates": result["blocked"],
        "total": result["total"],
        "include_duplicates": include_duplicates,
        "output_dir": db.q1("SELECT output_dir FROM libraries WHERE id=?", (library_id,))["output_dir"],
    }


@router.post("/libraries/{library_id}/organize")
def organize(library_id: int, payload: OrganizeRequest):
    lib = get_library(library_id)
    active = jobs.active_job(library_id)
    if active:
        raise HTTPException(409, f"A job is already running: {active['kind']}")
    result = taxonomy.compute_assignment(library_id, include_duplicates=payload.include_duplicates)
    total = sum(result["counts"].values())
    if total == 0:
        raise HTTPException(400, "Nothing matches the current folders yet")
    pending = len(result.get("move_assignments", result["assignments"]))
    if pending == 0:
        raise HTTPException(400, "All matching photos are already inside their target folders")
    job = jobs.create_job(
        library_id, "organize", {"include_duplicates": payload.include_duplicates}
    )
    log.info(
        "Queued organize job #%d for library #%d (planned=%d, already_in_place=%d, include_duplicates=%s)",
        job["id"], library_id, pending, int(result.get("already_in_place", 0)), payload.include_duplicates,
    )
    return {
        "job": job,
        "planned": pending,
        "already_in_place": int(result.get("already_in_place", 0)),
        "output_dir": lib["output_dir"],
    }


@router.get("/libraries/{library_id}/moves")
def move_batches(library_id: int, limit: int = 20):
    get_library(library_id)
    rows = db.q(
        "SELECT * FROM move_batches WHERE library_id=? ORDER BY created_at DESC, rowid DESC LIMIT ?",
        (library_id, max(1, min(100, limit))),
    )
    for row in rows:
        row["moves"] = db.scalar(
            "SELECT COUNT(*) FROM moves WHERE batch_id=? AND status='done'", (row["id"],), default=0
        )
        row["can_undo"] = bool(
            row["status"] == "done" and not row["undo_status"] and row["moves"] > 0
        )
    return {"batches": rows}


@router.get("/moves/{batch_id}")
def move_batch_detail(batch_id: str):
    batch = db.q1("SELECT * FROM move_batches WHERE id=?", (batch_id,))
    if not batch:
        raise HTTPException(404, "Move batch not found")
    moves = db.q(
        """SELECT m.*, p.filename, p.id AS live_photo_id FROM moves m
           LEFT JOIN photos p ON p.id=m.photo_id WHERE m.batch_id=? ORDER BY m.id""",
        (batch_id,),
    )
    for move in moves:
        move["to_name"] = Path(move["to_path"]).name
        move["folder"] = str(Path(move["to_path"]).parent)
        if move["live_photo_id"]:
            move["thumb_url"] = f"/api/media/photo/{move['live_photo_id']}/thumb/128"
    batch["moves_list"] = moves
    batch["can_undo"] = bool(
        batch["status"] == "done" and not batch["undo_status"] and any(m["status"] == "done" for m in moves)
    )
    return batch


@router.post("/moves/{batch_id}/undo")
def undo_moves(batch_id: str):
    batch = db.q1("SELECT * FROM move_batches WHERE id=?", (batch_id,))
    if not batch:
        raise HTTPException(404, "Move batch not found")
    if batch["undo_status"] == "done":
        raise HTTPException(400, "This move was already undone")
    active = jobs.active_job(batch["library_id"])
    if active:
        raise HTTPException(409, f"A job is already running: {active['kind']}")
    job = jobs.create_job(batch["library_id"], "undo", {"batch_id": batch_id})
    return {"job": job}


@router.get("/libraries/{library_id}/suggestions")
def suggestions(library_id: int):
    get_library(library_id)
    albums = get_albums(library_id)
    existing = _rule_person_sets(library_id)
    out = []
    for pair in albums["pairs"]:
        ids = tuple(sorted(pair["person_ids"]))
        if ids in existing:
            continue
        out.append(
            {
                "kind": "pair", "person_ids": list(ids),
                "name": pair["name"], "count": pair["count"],
                "colors": pair["colors"], "cover_photo_id": pair["cover_photo_id"],
            }
        )
    return {"suggestions": out[:8]}
