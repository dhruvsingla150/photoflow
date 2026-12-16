"""SQLite persistence layer for PhotoFlow."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Iterable

from .config import DB_PATH

log = logging.getLogger("photoflow.db")
_local = threading.local()
_init_lock = threading.Lock()
_initialized = False

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS libraries (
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

CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    rel_path TEXT NOT NULL DEFAULT '',
    filename TEXT NOT NULL,
    ext TEXT NOT NULL DEFAULT '',
    size INTEGER NOT NULL DEFAULT 0,
    mtime REAL NOT NULL DEFAULT 0,
    sha256 TEXT,
    width INTEGER,
    height INTEGER,
    taken_at TEXT,
    camera TEXT,
    thumb_512 TEXT,
    thumb_128 TEXT,
    preview TEXT,
    sharpness REAL,
    brightness REAL,
    phash TEXT,
    clip_embedding BLOB,
    clip_model TEXT,
    clip_analyzed INTEGER NOT NULL DEFAULT 0,
    face_count INTEGER NOT NULL DEFAULT 0,
    faces_analyzed INTEGER NOT NULL DEFAULT 0,
    body_count INTEGER NOT NULL DEFAULT 0,
    bodies_analyzed INTEGER NOT NULL DEFAULT 0,
    unknown_face_count INTEGER NOT NULL DEFAULT 0,
    recognized_count INTEGER NOT NULL DEFAULT 0,
    top_face_quality REAL,
    duplicate_group_id INTEGER,
    dupe_status TEXT,
    is_favorite INTEGER NOT NULL DEFAULT 0,
    is_missing INTEGER NOT NULL DEFAULT 0,
    analysis_status TEXT NOT NULL DEFAULT 'indexed',
    error TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(library_id, path)
);
CREATE INDEX IF NOT EXISTS idx_photos_lib ON photos(library_id);
CREATE INDEX IF NOT EXISTS idx_photos_lib_taken ON photos(library_id, taken_at);
CREATE INDEX IF NOT EXISTS idx_photos_sha ON photos(library_id, sha256);
CREATE INDEX IF NOT EXISTS idx_photos_dupe ON photos(duplicate_group_id);
CREATE INDEX IF NOT EXISTS idx_photos_missing ON photos(library_id, is_missing);

CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    det_score REAL NOT NULL DEFAULT 0,
    quality REAL NOT NULL DEFAULT 0,
    blur REAL NOT NULL DEFAULT 0,
    size_px REAL NOT NULL DEFAULT 0,
    kps_json TEXT,
    embedding BLOB NOT NULL,
    person_id INTEGER,
    match_score REAL,
    match_margin REAL,
    match_status TEXT NOT NULL DEFAULT 'unassigned',
    is_confirmed INTEGER NOT NULL DEFAULT 0,
    crop_path TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);
CREATE INDEX IF NOT EXISTS idx_faces_status ON faces(match_status);

CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id INTEGER REFERENCES libraries(id) ON DELETE SET NULL,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    color TEXT NOT NULL DEFAULT '#E4572E',
    threshold REAL,
    notes TEXT,
    priority INTEGER NOT NULL DEFAULT 0,
    is_ignored INTEGER NOT NULL DEFAULT 0,
    avatar_face_id INTEGER,
    avatar_ref_id INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS person_refs (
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
CREATE INDEX IF NOT EXISTS idx_refs_person ON person_refs(person_id);

CREATE TABLE IF NOT EXISTS clusters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    label TEXT,
    size INTEGER NOT NULL DEFAULT 0,
    medoid_face_id INTEGER,
    centroid BLOB NOT NULL,
    suggested_person_id INTEGER,
    suggestion_score REAL,
    status TEXT NOT NULL DEFAULT 'unreviewed',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_clusters_lib ON clusters(library_id, status);

CREATE TABLE IF NOT EXISTS cluster_faces (
    cluster_id INTEGER NOT NULL REFERENCES clusters(id) ON DELETE CASCADE,
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    PRIMARY KEY (cluster_id, face_id)
);
CREATE INDEX IF NOT EXISTS idx_cluster_faces_face ON cluster_faces(face_id);

CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    slug TEXT NOT NULL,
    icon TEXT NOT NULL DEFAULT 'sparkles',
    color TEXT NOT NULL DEFAULT '#3E7CB1',
    prompts_json TEXT NOT NULL DEFAULT '[]',
    negative_prompts_json TEXT NOT NULL DEFAULT '[]',
    text_embedding BLOB,
    negative_embedding BLOB,
    embedding_model TEXT,
    threshold REAL NOT NULL DEFAULT 0.10,
    margin REAL NOT NULL DEFAULT 0.015,
    is_default INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    kind TEXT NOT NULL DEFAULT 'clip',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(library_id, slug)
);

CREATE TABLE IF NOT EXISTS photo_tags (
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    category_id INTEGER NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
    score REAL NOT NULL,
    margin REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'clip',
    PRIMARY KEY (photo_id, category_id)
);
CREATE INDEX IF NOT EXISTS idx_tags_cat ON photo_tags(category_id);

CREATE TABLE IF NOT EXISTS photo_people (
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    score REAL NOT NULL DEFAULT 0,
    face_count INTEGER NOT NULL DEFAULT 0,
    method TEXT NOT NULL DEFAULT 'face',
    PRIMARY KEY (photo_id, person_id)
);
CREATE INDEX IF NOT EXISTS idx_pp_person ON photo_people(person_id);

CREATE TABLE IF NOT EXISTS duplicate_groups (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    kind TEXT NOT NULL DEFAULT 'near',
    member_count INTEGER NOT NULL DEFAULT 0,
    recommended_photo_id INTEGER,
    bytes_saved INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_dupegroups_lib ON duplicate_groups(library_id, kind, status);

CREATE TABLE IF NOT EXISTS taxonomy_nodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    parent_id INTEGER REFERENCES taxonomy_nodes(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    rule_json TEXT NOT NULL DEFAULT '{}',
    priority INTEGER NOT NULL DEFAULT 0,
    color TEXT,
    icon TEXT,
    auto_person_id INTEGER,
    enabled INTEGER NOT NULL DEFAULT 1,
    is_system INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_tax_lib ON taxonomy_nodes(library_id, priority);

CREATE TABLE IF NOT EXISTS move_batches (
    id TEXT PRIMARY KEY,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    kind TEXT NOT NULL DEFAULT 'organize',
    status TEXT NOT NULL DEFAULT 'running',
    total INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    completed_at TEXT,
    undo_status TEXT
);

CREATE TABLE IF NOT EXISTS moves (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL REFERENCES move_batches(id) ON DELETE CASCADE,
    photo_id INTEGER REFERENCES photos(id) ON DELETE SET NULL,
    from_path TEXT NOT NULL,
    to_path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'done',
    extra_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    undone_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_moves_batch ON moves(batch_id);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id INTEGER REFERENCES libraries(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    stage TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0,
    total INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    error TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}',
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_lib ON jobs(library_id, status);

CREATE TABLE IF NOT EXISTS face_rejections (
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (face_id, person_id)
);

CREATE TABLE IF NOT EXISTS ignored_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    reason TEXT NOT NULL,
    size INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_ignored_lib ON ignored_files(library_id);
"""


def connect() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(str(DB_PATH), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=30000")
        _local.conn = conn
    return conn


def _rewrite_rule_person_id(rule: Any, source_id: int, target_id: int) -> tuple[Any, bool]:
    if not isinstance(rule, dict):
        return rule, False
    changed = False
    out = dict(rule)
    if "person_ids" in out and isinstance(out["person_ids"], list):
        new_ids: list[int] = []
        seen: set[int] = set()
        for raw in out["person_ids"]:
            try:
                pid = int(raw)
            except (TypeError, ValueError):
                continue
            mapped = target_id if pid == source_id else pid
            if pid != mapped:
                changed = True
            if mapped not in seen:
                seen.add(mapped)
                new_ids.append(mapped)
        if len(new_ids) != len(out["person_ids"]):
            changed = True
        out["person_ids"] = new_ids
    if "children" in out and isinstance(out["children"], list):
        new_children = []
        for child in out["children"]:
            mapped_child, child_changed = _rewrite_rule_person_id(child, source_id, target_id)
            if child_changed:
                changed = True
            new_children.append(mapped_child)
        out["children"] = new_children
    return out, changed


def _migrate_shared_people(conn: sqlite3.Connection) -> bool:
    """Migrate legacy per-library `people` table to global shared people profiles."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='people'"
    ).fetchone()
    ddl = (row[0] if row else "") or ""
    if "ON DELETE SET NULL" in ddl and "COLLATE NOCASE" in ddl and "ON DELETE CASCADE" not in ddl:
        return False

    conn.commit()
    conn.execute("PRAGMA foreign_keys=OFF")
    try:
        with conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM people ORDER BY id").fetchall()]
            by_name: dict[str, list[dict]] = {}
            for person in rows:
                key = str(person["name"]).strip().lower()
                by_name.setdefault(key, []).append(person)

            for group in by_name.values():
                if len(group) <= 1:
                    continue
                def _score(p: dict) -> tuple[int, int]:
                    refs = conn.execute(
                        "SELECT COUNT(*) FROM person_refs WHERE person_id=?", (p["id"],)
                    ).fetchone()[0]
                    faces = conn.execute(
                        "SELECT COUNT(*) FROM faces WHERE person_id=?", (p["id"],)
                    ).fetchone()[0]
                    return (int(refs) + int(faces), -int(p["id"]))

                group_sorted = sorted(group, key=_score, reverse=True)
                keeper = group_sorted[0]
                keep_id = int(keeper["id"])
                for dup in group_sorted[1:]:
                    dup_id = int(dup["id"])
                    conn.execute("UPDATE person_refs SET person_id=? WHERE person_id=?", (keep_id, dup_id))
                    conn.execute("UPDATE faces SET person_id=? WHERE person_id=?", (keep_id, dup_id))
                    conn.execute(
                        """INSERT OR IGNORE INTO photo_people (photo_id, person_id, score, face_count, method)
                           SELECT photo_id, ?, score, face_count, method FROM photo_people WHERE person_id=?""",
                        (keep_id, dup_id),
                    )
                    conn.execute("DELETE FROM photo_people WHERE person_id=?", (dup_id,))
                    conn.execute(
                        """INSERT OR IGNORE INTO face_rejections (face_id, person_id, created_at)
                           SELECT face_id, ?, created_at FROM face_rejections WHERE person_id=?""",
                        (keep_id, dup_id),
                    )
                    conn.execute("DELETE FROM face_rejections WHERE person_id=?", (dup_id,))
                    conn.execute(
                        "UPDATE clusters SET suggested_person_id=? WHERE suggested_person_id=?",
                        (keep_id, dup_id),
                    )
                    auto_nodes = conn.execute(
                        "SELECT id, library_id FROM taxonomy_nodes WHERE auto_person_id=?",
                        (dup_id,),
                    ).fetchall()
                    for node in auto_nodes:
                        has_keep = conn.execute(
                            "SELECT id FROM taxonomy_nodes WHERE library_id=? AND auto_person_id=?",
                            (node["library_id"], keep_id),
                        ).fetchone()
                        if has_keep:
                            conn.execute("DELETE FROM taxonomy_nodes WHERE id=?", (node["id"],))
                        else:
                            conn.execute(
                                "UPDATE taxonomy_nodes SET auto_person_id=? WHERE id=?",
                                (keep_id, node["id"]),
                            )
                    for tax_row in conn.execute("SELECT id, rule_json FROM taxonomy_nodes").fetchall():
                        rule = loads(tax_row["rule_json"], {})
                        updated_rule, changed = _rewrite_rule_person_id(rule, dup_id, keep_id)
                        if changed:
                            conn.execute(
                                "UPDATE taxonomy_nodes SET rule_json=? WHERE id=?",
                                (dumps(updated_rule), tax_row["id"]),
                            )
                    if not keeper.get("avatar_face_id") and not keeper.get("avatar_ref_id"):
                        if dup.get("avatar_face_id") or dup.get("avatar_ref_id"):
                            conn.execute(
                                "UPDATE people SET avatar_face_id=?, avatar_ref_id=? WHERE id=?",
                                (dup.get("avatar_face_id"), dup.get("avatar_ref_id"), keep_id),
                            )
                            keeper["avatar_face_id"] = dup.get("avatar_face_id")
                            keeper["avatar_ref_id"] = dup.get("avatar_ref_id")
                    conn.execute("DELETE FROM people WHERE id=?", (dup_id,))

            conn.execute("DROP TABLE IF EXISTS people_new")
            conn.execute(
                """CREATE TABLE people_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    library_id INTEGER REFERENCES libraries(id) ON DELETE SET NULL,
                    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    color TEXT NOT NULL DEFAULT '#E4572E',
                    threshold REAL,
                    notes TEXT,
                    priority INTEGER NOT NULL DEFAULT 0,
                    is_ignored INTEGER NOT NULL DEFAULT 0,
                    avatar_face_id INTEGER,
                    avatar_ref_id INTEGER,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                )"""
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(people)").fetchall()}
            priority_expr = "COALESCE(priority, 0)" if "priority" in cols else "0"
            conn.execute(
                f"""INSERT INTO people_new
                    (id, library_id, name, color, threshold, notes, priority, is_ignored, avatar_face_id, avatar_ref_id, created_at, updated_at)
                    SELECT id, library_id, TRIM(name), color, threshold, notes, {priority_expr}, is_ignored,
                           avatar_face_id, avatar_ref_id, created_at, updated_at
                    FROM people"""
            )
            conn.execute("DROP TABLE people")
            conn.execute("ALTER TABLE people_new RENAME TO people")
        return True
    finally:
        conn.execute("PRAGMA foreign_keys=ON")


def init_db() -> None:
    global _initialized
    if _initialized:
        return
    with _init_lock:
        if _initialized:
            return
        conn = connect()
        conn.executescript(SCHEMA)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(people)").fetchall()}
        if "avatar_face_id" not in cols:
            conn.execute("ALTER TABLE people ADD COLUMN avatar_face_id INTEGER")
        if "avatar_ref_id" not in cols:
            conn.execute("ALTER TABLE people ADD COLUMN avatar_ref_id INTEGER")
        if "priority" not in cols:
            conn.execute("ALTER TABLE people ADD COLUMN priority INTEGER NOT NULL DEFAULT 0")
        conn.commit()
        migrated = _migrate_shared_people(conn)
        _initialized = True
        log.debug("Database initialized (path=%s, shared_people_migrated=%s)", DB_PATH, migrated)
        if migrated:
            log.info("Migrated legacy per-library people into global shared profiles")
            try:
                from .services.taxonomy import sync_shared_person_nodes

                sync_shared_person_nodes()
            except Exception as exc:
                log.warning("Failed syncing shared person taxonomy nodes after migration: %s", exc)


def q(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    cur = connect().execute(sql, tuple(params))
    return [dict(row) for row in cur.fetchall()]


def q1(sql: str, params: Iterable[Any] = ()) -> dict | None:
    cur = connect().execute(sql, tuple(params))
    row = cur.fetchone()
    return dict(row) if row else None


def scalar(sql: str, params: Iterable[Any] = (), default: Any = None) -> Any:
    cur = connect().execute(sql, tuple(params))
    row = cur.fetchone()
    if row is None:
        return default
    return row[0]


def ex(sql: str, params: Iterable[Any] = ()) -> int:
    conn = connect()
    cur = conn.execute(sql, tuple(params))
    conn.commit()
    return int(cur.lastrowid or 0)


def ex_many(sql: str, rows: Iterable[Iterable[Any]]) -> None:
    conn = connect()
    conn.executemany(sql, rows)
    conn.commit()


@contextmanager
def tx():
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def loads(value: Any, default: Any = None) -> Any:
    if value is None or value == "":
        return default
    try:
        return json.loads(value)
    except Exception:
        return default


def dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
