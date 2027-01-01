"""Exact, near-duplicate and burst grouping, and cleanup moves."""
from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import db
from .fileops import create_batch, record_move, safe_move, update_photo_path
from .images import sha256_file
from .scanner import library_settings

log = logging.getLogger("photoflow.duplicates")


class UnionFind:
    def __init__(self):
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for item in list(self.parent):
            out.setdefault(self.find(item), []).append(item)
        return out


def _phash_int(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value, 16)
    except ValueError:
        return None


def _quality_score(photo: dict) -> float:
    pixels = max(1, (photo.get("width") or 1) * (photo.get("height") or 1))
    res = min(1.0, (pixels / 12_000_000) ** 0.55)
    sharp = min(1.0, (photo.get("sharpness") or 0) / 900.0)
    face = min(1.0, photo.get("top_face_quality") or 0)
    size = min(1.0, (photo.get("size") or 0) / 4_000_000)
    return 0.42 * res + 0.28 * sharp + 0.20 * face + 0.10 * size


def _aspect(photo: dict) -> float:
    w = photo.get("width") or 1
    h = photo.get("height") or 1
    return w / h


def _clip_vectors(photos: list[dict]) -> tuple[list[int], np.ndarray | None]:
    ids_with = []
    vectors = []
    dim = None
    for photo in photos:
        blob = photo.get("clip_embedding")
        if not blob:
            continue
        if dim is None:
            dim = len(blob) // 2
        if len(blob) // 2 != dim:
            continue
        vec = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            continue
        ids_with.append(photo["id"])
        vectors.append(vec / norm)
    if not vectors:
        return [], None
    return ids_with, np.vstack(vectors)


def compute_exact_duplicates(ctx, library_id: int, start: float = 0.0, end: float = 1.0) -> dict:
    """Fast Past-mode duplicate check: only SHA256-hashes files sharing an exact byte size."""
    t0 = time.monotonic()
    ctx.set_band(start, end)
    ctx.stage("duplicates", "Finding exact duplicate copies", start)
    photos = db.q(
        """SELECT id, path, filename, size, width, height, sha256, sharpness, top_face_quality, dupe_status
           FROM photos WHERE library_id=? AND is_missing=0 AND dupe_status IS NOT 'moved'
           ORDER BY id""",
        (library_id,),
    )
    total = len(photos)
    ctx.set_total(total)
    db.ex(
        "UPDATE photos SET duplicate_group_id=NULL, dupe_status=NULL WHERE library_id=? AND dupe_status IS NOT 'moved'",
        (library_id,),
    )
    db.ex("DELETE FROM duplicate_groups WHERE library_id=? AND status != 'cleaned'", (library_id,))
    if total < 2:
        return {"groups": 0, "duplicates": 0, "saved_bytes": 0}

    by_size: dict[int, list[dict]] = {}
    for p in photos:
        sz = int(p.get("size") or 0)
        if sz > 0:
            by_size.setdefault(sz, []).append(p)

    candidates = [p for group in by_size.values() if len(group) > 1 for p in group]
    ctx.set_total(max(1, len(candidates)))
    sha_updates: list[tuple[str, int]] = []
    groups_by_sha: dict[str, list[dict]] = {}
    for idx, p in enumerate(candidates):
        ctx.check_cancel()
        sha = p.get("sha256")
        if not sha:
            src = Path(p["path"])
            if src.is_file():
                try:
                    sha = sha256_file(src)
                    p["sha256"] = sha
                    sha_updates.append((sha, p["id"]))
                except Exception:
                    continue
        if sha:
            groups_by_sha.setdefault(sha, []).append(p)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(candidates):
            ctx.progress(idx + 1, len(candidates), f"Hashing matching file sizes · {idx + 1:,}/{len(candidates):,}")

    if sha_updates:
        db.ex_many("UPDATE photos SET sha256=? WHERE id=?", sha_updates)

    exact_groups = [members for members in groups_by_sha.values() if len(members) > 1]
    saved_total = 0
    with db.tx() as conn:
        for members in exact_groups:
            ranked = sorted(members, key=lambda p: (_quality_score(p), p["size"] or 0), reverse=True)
            keep = ranked[0]
            saved = sum(int(p["size"] or 0) for p in ranked[1:])
            saved_total += saved
            cur = conn.execute(
                """INSERT INTO duplicate_groups (library_id, kind, member_count, recommended_photo_id,
                   bytes_saved, status) VALUES (?, 'exact', ?, ?, ?, 'open')""",
                (library_id, len(members), keep["id"], saved),
            )
            gid = int(cur.lastrowid or 0)
            for member in members:
                status = "keep" if member["id"] == keep["id"] else "candidate"
                conn.execute(
                    "UPDATE photos SET duplicate_group_id=?, dupe_status=? WHERE id=?",
                    (gid, status, member["id"]),
                )

    total_dupes = sum(len(g) for g in exact_groups)
    ctx.progress(max(1, len(candidates)), max(1, len(candidates)), f"Found {len(exact_groups):,} exact duplicate groups")
    log.info(
        "Exact duplicate scan complete for library #%d in %.2fs: hashed=%d/%d, groups=%d, duplicates=%d, recoverable=%.2f MB",
        library_id, time.monotonic() - t0, len(sha_updates), len(candidates), len(exact_groups), total_dupes, saved_total / (1024 * 1024),
    )
    return {"groups": len(exact_groups), "duplicates": total_dupes, "saved_bytes": saved_total}


def compute_duplicates(ctx, library_id: int, start: float = 0.0, end: float = 1.0) -> dict:
    t0 = time.monotonic()
    ctx.set_band(start, end)
    ctx.stage("duplicates", "Finding duplicates & similar shots", start)
    settings = library_settings(library_id)
    near_hamming = int(settings.get("duplicate_hamming", 7))
    burst_hamming = int(settings.get("burst_hamming", 14))
    burst_seconds = int(settings.get("burst_seconds", 12))

    photos = db.q(
        """SELECT id, path, filename, size, width, height, sha256, phash, sharpness, brightness,
                  taken_at, top_face_quality, clip_embedding, dupe_status
           FROM photos WHERE library_id=? AND is_missing=0 AND dupe_status IS NOT 'moved'
           ORDER BY id""",
        (library_id,),
    )
    total = len(photos)
    ctx.set_total(total)
    ctx.progress(0, total, "Resetting duplicate groups")
    db.ex(
        "UPDATE photos SET duplicate_group_id=NULL, dupe_status=NULL WHERE library_id=? AND dupe_status IS NOT 'moved'",
        (library_id,),
    )
    db.ex("DELETE FROM duplicate_groups WHERE library_id=? AND status != 'cleaned'", (library_id,))
    if total < 2:
        log.info("Duplicate check skipped for library #%d in %.2fs: only %d photo(s)", library_id, time.monotonic() - t0, total)
        return {"groups": 0, "duplicates": 0, "saved_bytes": 0}

    clip_ids, clip_mat = _clip_vectors(photos)
    clip_index = {pid: i for i, pid in enumerate(clip_ids)}
    by_id = {p["id"]: p for p in photos}

    assigned: set[int] = set()
    group_records: list[dict] = []

    groups_by_sha: dict[str, list[int]] = {}
    for p in photos:
        if p["sha256"]:
            groups_by_sha.setdefault(p["sha256"], []).append(p["id"])
    for sha, ids in groups_by_sha.items():
        if len(ids) > 1:
            group_records.append({"kind": "exact", "ids": ids})
            assigned.update(ids)

    remaining = [p for p in photos if p["id"] not in assigned and _phash_int(p["phash"]) is not None]
    uf = UnionFind()
    for p in remaining:
        uf.find(p["id"])

    def bucketize(photos_subset: list[dict]) -> dict[tuple[int, int], list[int]]:
        buckets: dict[tuple[int, int], list[int]] = {}
        for p in photos_subset:
            ph = _phash_int(p["phash"])
            if ph is None:
                continue
            for band in range(8):
                key = (band, (ph >> (band * 8)) & 0xFF)
                buckets.setdefault(key, []).append(p["id"])
        return buckets

    buckets = bucketize(remaining)
    checked: set[tuple[int, int]] = set()
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                key = (a, b) if a < b else (b, a)
                if key in checked:
                    continue
                checked.add(key)
                pa, pb = by_id[a], by_id[b]
                ha, hb = _phash_int(pa["phash"]), _phash_int(pb["phash"])
                if ha is None or hb is None:
                    continue
                dist = (ha ^ hb).bit_count()
                if dist > near_hamming:
                    continue
                if abs(_aspect(pa) - _aspect(pb)) > 0.07:
                    continue
                if clip_mat is not None and a in clip_index and b in clip_index:
                    cos = float(np.dot(clip_mat[clip_index[a]], clip_mat[clip_index[b]]))
                    if cos < 0.90:
                        continue
                elif dist > 4:
                    continue
                uf.union(a, b)

    for ids in uf.groups().values():
        if len(ids) > 1:
            group_records.append({"kind": "near", "ids": ids})
            assigned.update(ids)

    def parse_time(value: str | None):
        if not value:
            return None
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None

    timed = sorted(
        [p for p in photos if p["id"] not in assigned and p["taken_at"]],
        key=lambda p: p["taken_at"],
    )
    burst_uf = UnionFind()
    for i, a in enumerate(timed):
        t_a = parse_time(a["taken_at"])
        if not t_a:
            continue
        for b in timed[i + 1:i + 9]:
            t_b = parse_time(b["taken_at"])
            if not t_b:
                continue
            delta = abs((t_b - t_a).total_seconds())
            if delta > burst_seconds:
                break
            ha, hb = _phash_int(a["phash"]), _phash_int(b["phash"])
            if ha is None or hb is None:
                continue
            dist = (ha ^ hb).bit_count()
            if dist > burst_hamming:
                continue
            if abs(_aspect(a) - _aspect(b)) > 0.06:
                continue
            if clip_mat is not None and a["id"] in clip_index and b["id"] in clip_index:
                cos = float(np.dot(clip_mat[clip_index[a["id"]]], clip_mat[clip_index[b["id"]]]))
                if cos < 0.87:
                    continue
            burst_uf.union(a["id"], b["id"])
    for ids in burst_uf.groups().values():
        if len(ids) > 1:
            group_records.append({"kind": "burst", "ids": ids})

    saved_total = 0
    ctx.progress(0, max(1, len(group_records)), "Creating cleanup groups")
    conn = db.connect()
    pending_commits = 0
    for index, record in enumerate(group_records):
        ctx.check_cancel()
        members = [by_id[i] for i in record["ids"]]
        ranked = sorted(members, key=lambda p: (_quality_score(p), p["size"] or 0), reverse=True)
        keep = ranked[0]
        candidates = ranked[1:]
        saved = sum(int(p["size"] or 0) for p in candidates)
        saved_total += saved
        cur = conn.execute(
            """INSERT INTO duplicate_groups (library_id, kind, member_count, recommended_photo_id,
               bytes_saved, status) VALUES (?,?,?,?,?, 'open')""",
            (library_id, record["kind"], len(members), keep["id"], saved),
        )
        group_id = int(cur.lastrowid or 0)
        for member in members:
            status = "keep" if member["id"] == keep["id"] else "candidate"
            conn.execute(
                "UPDATE photos SET duplicate_group_id=?, dupe_status=? WHERE id=?",
                (group_id, status, member["id"]),
            )
        pending_commits += 1
        if pending_commits >= 100:
            conn.commit()
            pending_commits = 0
        ctx.progress(index + 1, len(group_records), f"Cleanup groups · {index + 1:,}/{len(group_records):,}")
    if pending_commits:
        conn.commit()
    kind_counts = {
        k: sum(1 for g in group_records if g["kind"] == k)
        for k in ("exact", "near", "burst")
    }
    total_dupes = sum(len(g["ids"]) for g in group_records)
    log.info(
        "Duplicate detection complete for library #%d in %.2fs across %d photos: groups=%d (exact=%d, near=%d, burst=%d), photos_in_groups=%d, recoverable=%.2f MB",
        library_id,
        time.monotonic() - t0,
        total,
        len(group_records),
        kind_counts["exact"],
        kind_counts["near"],
        kind_counts["burst"],
        total_dupes,
        saved_total / (1024 * 1024),
    )
    return {"groups": len(group_records), "duplicates": total_dupes, "saved_bytes": saved_total}


def move_rejected_duplicates(ctx, library_id: int, meta: dict | None = None) -> dict:
    t0 = time.monotonic()
    lib = db.q1("SELECT * FROM libraries WHERE id=?", (library_id,))
    if not lib:
        raise ValueError("library not found")
    settings = library_settings(library_id)
    output_root = Path(lib["output_dir"] or settings.get("output_dir") or (Path(lib["root_path"]) / "PhotoFlow Sorted"))
    cleanup_root = output_root / "Duplicate cleanup"
    group_ids = (meta or {}).get("group_ids")

    sql = """SELECT p.id, p.path, p.filename, p.duplicate_group_id, p.dupe_status
             FROM photos p WHERE p.library_id=? AND p.is_missing=0 AND p.dupe_status='candidate'"""
    params: list = [library_id]
    if group_ids:
        sql += f" AND p.duplicate_group_id IN ({','.join('?' for _ in group_ids)})"
        params.extend(group_ids)
    rows = db.q(sql, params)
    ctx.set_total(len(rows))
    ctx.stage("cleanup", f"Moving {len(rows):,} duplicate candidates", 0)
    batch_id = create_batch(library_id, "duplicates", len(rows), {"group_ids": group_ids})
    log.info(
        "Duplicate cleanup batch %s starting (library=#%d, candidates=%d, dest=%s)",
        batch_id, library_id, len(rows), cleanup_root,
    )
    done = 0
    for row in rows:
        ctx.check_cancel()
        src = Path(row["path"])
        if not src.exists():
            done += 1
            continue
        group = db.q1("SELECT kind FROM duplicate_groups WHERE id=?", (row["duplicate_group_id"],))
        kind = group["kind"] if group else "near"
        dest = cleanup_root / kind / f"group_{row['duplicate_group_id']:04d}" / row["filename"]
        try:
            final_path = safe_move(src, dest)
            record_move(
                batch_id, row["id"], src, final_path,
                {"kind": "duplicate", "group_id": row["duplicate_group_id"], "prev_status": "candidate"},
            )
            update_photo_path(row["id"], final_path, Path(lib["root_path"]))
            db.ex("UPDATE photos SET dupe_status='moved', updated_at=datetime('now') WHERE id=?", (row["id"],))
        except Exception as exc:
            log.error("failed moving duplicate %s: %s", src, exc)
        done += 1
        ctx.progress(done, len(rows), f"Moving duplicates · {done:,}/{len(rows):,}")

    for group_id in {row["duplicate_group_id"] for row in rows}:
        left = db.scalar(
            "SELECT COUNT(*) FROM photos WHERE duplicate_group_id=? AND dupe_status='candidate'",
            (group_id,), default=0,
        )
        if left == 0:
            db.ex("UPDATE duplicate_groups SET status='cleaned' WHERE id=?", (group_id,))
    db.ex(
        "UPDATE move_batches SET status='done', done=?, completed_at=datetime('now') WHERE id=?",
        (done, batch_id),
    )
    ctx.overall(1.0, "Duplicate cleanup complete")
    log.info("Moved %d/%d duplicate candidate(s) in %.2fs (library=#%d, batch=%s)", done, len(rows), time.monotonic() - t0, library_id, batch_id)
    return {"batch_id": batch_id, "moved": done}
