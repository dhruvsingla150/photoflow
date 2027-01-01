"""Library scanning and indexing."""
from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .. import db
from ..config import DEFAULT_SETTINGS, SKIP_DIRS
from .images import (
    classify_file,
    generate_cache_images,
    sha256_file,
    summarize_image_meta,
)

log = logging.getLogger("photoflow.scan")


def library_settings(library_id: int) -> dict:
    row = db.q1("SELECT settings_json FROM libraries WHERE id=?", (library_id,))
    stored = db.loads(row["settings_json"], {}) if row else {}
    return {**DEFAULT_SETTINGS, **(stored or {})}


def _normalize_subdirs(include_subdirs: list[str] | None) -> list[str]:
    if not include_subdirs:
        return []
    out: list[str] = []
    for raw in include_subdirs:
        cleaned = str(raw).strip().replace("\\", "/").strip("/")
        if cleaned:
            out.append(cleaned)
    return out


def _dir_selected(rel_dir: str, prefixes: list[str]) -> bool:
    if not prefixes:
        return True
    if rel_dir == ".":
        return "." in prefixes
    return any(rel_dir == p or rel_dir.startswith(p + "/") for p in prefixes)


def _dir_needed(child_rel: str, prefixes: list[str]) -> bool:
    if not prefixes:
        return True
    return any(
        p == child_rel or p.startswith(child_rel + "/") or child_rel.startswith(p + "/")
        for p in prefixes
    )


def _walk_images(root: Path, include_subdirs: list[str] | None = None):
    prefixes = _normalize_subdirs(include_subdirs)
    images: list[Path] = []
    ignored: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        kept_dirs = []
        for d in sorted(dirnames):
            if d in SKIP_DIRS or d.startswith("."):
                continue
            child_rel = d if rel_dir == "." else f"{rel_dir}/{d}"
            if _dir_needed(child_rel, prefixes):
                kept_dirs.append(d)
        dirnames[:] = kept_dirs

        if not _dir_selected(rel_dir, prefixes):
            continue

        for name in sorted(filenames):
            path = Path(dirpath) / name
            try:
                if path.is_symlink() or not path.is_file():
                    continue
            except OSError:
                continue
            kind, reason = classify_file(path)
            if kind == "image":
                images.append(path)
            else:
                ignored.append((path, reason or "other"))
    return images, ignored


def list_subfolders(root: Path, max_depth: int = 2) -> list[dict]:
    """Return subfolder summaries with direct/recursive image counts for scope selection."""
    if not root.is_dir():
        return []
    counts: dict[str, int] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        depth = 0 if rel_dir == "." else len(rel_dir.split("/"))
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        if depth > 0:
            counts.setdefault(rel_dir, 0)
        for name in filenames:
            path = Path(dirpath) / name
            try:
                if path.is_symlink() or not path.is_file():
                    continue
            except OSError:
                continue
            kind, _ = classify_file(path)
            if kind == "image":
                target = "(Root folder)" if rel_dir == "." else rel_dir
                counts[target] = counts.get(target, 0) + 1

    # Roll counts up to folders within max_depth
    top_folders: dict[str, int] = {}
    for rel, cnt in counts.items():
        if rel == "(Root folder)":
            top_folders["."] = top_folders.get(".", 0) + cnt
            continue
        parts = rel.split("/")
        for i in range(1, min(len(parts), max_depth) + 1):
            ancestor = "/".join(parts[:i])
            top_folders[ancestor] = top_folders.get(ancestor, 0) + cnt

    out = []
    for rel, cnt in sorted(top_folders.items(), key=lambda kv: (kv[0] != ".", kv[0].lower())):
        if cnt <= 0:
            continue
        out.append({
            "rel_path": rel,
            "name": "Top-level files" if rel == "." else rel,
            "image_count": cnt,
        })
    return out


def _process_one(
    path: Path,
    root: Path,
    stop_event: threading.Event | None = None,
    lightweight: bool = False,
) -> dict:
    if stop_event is not None and stop_event.is_set():
        return {"skipped": True, "path": str(path)}
    rel = str(path.relative_to(root))
    stat = path.stat()
    result: dict = {
        "path": str(path),
        "rel_path": rel,
        "filename": path.name,
        "ext": path.suffix.lower(),
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "error": None,
    }
    try:
        result.update(summarize_image_meta(path))
        if stop_event is not None and stop_event.is_set():
            return {"skipped": True, "path": str(path)}
        if lightweight:
            # Past mode skips full-file hashing and upfront thumbnail/pHash generation;
            # thumbnails and sha256 are computed lazily if viewed or scanned for duplicates.
            result["sha256"] = None
        else:
            sha = sha256_file(path)
            if stop_event is not None and stop_event.is_set():
                return {"skipped": True, "path": str(path)}
            result["sha256"] = sha
            result.update(generate_cache_images(path, sha))
        result["analysis_status"] = "indexed"
    except Exception as exc:
        result["analysis_status"] = "error"
        result["error"] = str(exc)[:500]
        result["sha256"] = None
    return result


def scan_library(ctx, library_id: int, lightweight: bool = False) -> dict:
    lib = db.q1("SELECT * FROM libraries WHERE id=?", (library_id,))
    if not lib:
        raise ValueError("library not found")
    root = Path(lib["root_path"])
    if not root.is_dir():
        raise ValueError(f"library root does not exist: {root}")
    settings = library_settings(library_id)
    include_subdirs = _normalize_subdirs(settings.get("include_subdirs"))
    raw_limit = settings.get("max_photos")
    max_photos = int(raw_limit) if raw_limit and int(raw_limit) > 0 else None

    t0 = time.monotonic()
    ctx.stage("scan", "Walking folders", 0, 1)
    log.info(
        "Scanning library #%d (root=%s, subdirs=%s, max_photos=%s, lightweight=%s)",
        library_id,
        root,
        include_subdirs or "all",
        max_photos or "unlimited",
        lightweight,
    )
    all_images, ignored = _walk_images(root, include_subdirs=include_subdirs)
    discovered_total = len(all_images)

    existing_rows = db.q(
        """SELECT id, path, size, mtime, is_missing, analysis_status, sha256, phash,
                  thumb_512, thumb_128, sharpness, brightness
           FROM photos WHERE library_id=?""",
        (library_id,),
    )
    existing = {row["path"]: row for row in existing_rows}

    images = all_images
    if max_photos is not None and len(all_images) > max_photos:
        already = [p for p in all_images if str(p) in existing]
        fresh = [p for p in all_images if str(p) not in existing]
        images = (already + fresh)[:max_photos]

    total = len(images)
    scope_limited = bool(include_subdirs) or (max_photos is not None and discovered_total > total)
    log.info(
        "Library #%d walk found %d image(s) (indexing %d) and %d other file(s) in %.2fs",
        library_id,
        discovered_total,
        total,
        len(ignored),
        time.monotonic() - t0,
    )
    ctx.message(
        f"Found {discovered_total:,} images"
        + (f" (indexing {total:,})" if total < discovered_total else "")
        + f" and {len(ignored):,} other files"
    )
    ctx.set_total(total)
    db.ex("UPDATE libraries SET status='scanning', updated_at=datetime('now') WHERE id=?", (library_id,))

    seen_paths: set[str] = set()
    to_process: list[Path] = []
    processed = new_count = updated_count = error_count = skipped_unchanged = 0

    for path in images:
        ctx.check_cancel()
        p_str = str(path)
        prior = existing.get(p_str)
        if prior and prior["is_missing"] == 0 and prior["analysis_status"] != "error":
            has_full_index = bool(prior["sha256"] and prior["phash"] and prior["thumb_512"])
            if lightweight or has_full_index:
                try:
                    st = path.stat()
                    if abs(float(prior["mtime"]) - float(st.st_mtime)) < 0.001 and int(prior["size"]) == int(st.st_size):
                        seen_paths.add(p_str)
                        processed += 1
                        skipped_unchanged += 1
                        continue
                except OSError:
                    pass
        to_process.append(path)

    if skipped_unchanged:
        log.info("Library #%d skipped %d unchanged image(s); %d queued to process", library_id, skipped_unchanged, len(to_process))
        ctx.progress(processed, total, f"Skipped {skipped_unchanged:,} unchanged · Indexing {processed:,}/{total:,}")

    stop_event = threading.Event()
    cancelled = False
    if to_process:
        workers = min(8, max(4, os.cpu_count() or 4))
        pool = ThreadPoolExecutor(max_workers=workers)
        futures = {pool.submit(_process_one, path, root, stop_event, lightweight): path for path in to_process}
        conn = db.connect()
        pending_commits = 0
        commit_interval = 250 if lightweight else 100
        scan_label = "Discovering files" if lightweight else "Indexing photos"
        last_log = time.monotonic()
        try:
            for fut in as_completed(futures):
                ctx.check_cancel()
                res = fut.result()
                if res.get("skipped"):
                    continue
                processed += 1
                seen_paths.add(res["path"])
                prior = existing.get(res["path"])
                cols = [
                    "library_id", "path", "rel_path", "filename", "ext", "size", "mtime", "sha256",
                    "width", "height", "taken_at", "camera", "thumb_512", "thumb_128", "sharpness",
                    "brightness", "phash", "analysis_status", "error",
                ]
                vals = [
                    library_id, res["path"], res["rel_path"], res["filename"], res["ext"], res["size"],
                    res["mtime"], res.get("sha256"), res.get("width"), res.get("height"),
                    res.get("taken_at"), res.get("camera"), res.get("thumb_512"), res.get("thumb_128"),
                    res.get("sharpness"), res.get("brightness"), res.get("phash"),
                    res.get("analysis_status", "indexed"), res.get("error"),
                ]
                if prior:
                    if lightweight:
                        # Preserve existing hashes/thumbnails if the file was previously full-indexed
                        for idx_col, col_name in enumerate(cols):
                            if col_name in ("sha256", "thumb_512", "thumb_128", "sharpness", "brightness", "phash") and vals[idx_col] is None:
                                vals[idx_col] = prior.get(col_name)
                    file_changed = (
                        abs(float(prior["mtime"]) - float(res["mtime"])) >= 0.001
                        or int(prior["size"]) != int(res["size"])
                    )
                    extra_reset = ", faces_analyzed=0, bodies_analyzed=0, clip_analyzed=0" if file_changed else ""
                    conn.execute(
                        f"UPDATE photos SET {', '.join(c + '=?' for c in cols[1:])}, is_missing=0{extra_reset}, updated_at=datetime('now') WHERE id=?",
                        vals[1:] + [prior["id"]],
                    )
                    updated_count += 1
                else:
                    conn.execute(
                        f"INSERT INTO photos ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                        vals,
                    )
                    new_count += 1
                pending_commits += 1
                if pending_commits >= commit_interval:
                    conn.commit()
                    pending_commits = 0
                if res.get("analysis_status") == "error":
                    error_count += 1
                    log.warning("Indexing error for %s: %s", res["path"], res.get("error"))
                ctx.progress(processed, total, f"{scan_label} · {processed:,}/{total:,}")
                now = time.monotonic()
                if (processed % 500 == 0 or now - last_log >= 20.0) and processed < total:
                    last_log = now
                    log.info(
                        "Scan progress for library #%d: %d/%d (new=%d, updated=%d, errors=%d)",
                        library_id, processed, total, new_count, updated_count, error_count,
                    )
            if pending_commits:
                conn.commit()
        except BaseException:
            cancelled = True
            stop_event.set()
            if pending_commits:
                try:
                    conn.commit()
                except Exception:
                    pass
            for pending in futures:
                pending.cancel()
            raise
        finally:
            pool.shutdown(wait=not cancelled, cancel_futures=cancelled)

    for path in seen_paths:
        existing.pop(path, None)
    missing = 0
    for row in existing.values():
        if not Path(row["path"]).exists():
            db.ex("UPDATE photos SET is_missing=1, updated_at=datetime('now') WHERE id=?", (row["id"],))
            missing += 1

    counts: dict[str, int] = {}
    sizes: dict[str, int] = {}
    db.ex("DELETE FROM ignored_files WHERE library_id=?", (library_id,))
    ignored_rows = []
    for path, reason in ignored:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        counts[reason] = counts.get(reason, 0) + 1
        sizes[reason] = sizes.get(reason, 0) + size
        ignored_rows.append((library_id, str(path), reason, size))
    if ignored_rows:
        db.ex_many("INSERT INTO ignored_files (library_id, path, reason, size) VALUES (?,?,?,?)", ignored_rows)

    excluded = {
        "counts": counts,
        "sizes": sizes,
        "total_count": len(ignored),
        "total_size": sum(sizes.values()),
        "discovered_images": discovered_total,
        "indexed_scope_total": total,
        "scope_limited": scope_limited,
    }
    db.ex(
        "UPDATE libraries SET status='ready', excluded_json=?, updated_at=datetime('now') WHERE id=?",
        (db.dumps(excluded), library_id),
    )
    ctx.message(f"Indexed {new_count:,} new, {updated_count:,} updated, {error_count:,} errors")
    log.info(
        "Scan complete for library #%d in %.2fs: images=%d/%d, unchanged=%d, new=%d, updated=%d, errors=%d, missing=%d",
        library_id,
        time.monotonic() - t0,
        total,
        discovered_total,
        skipped_unchanged,
        new_count,
        updated_count,
        error_count,
        missing,
    )
    return {
        "images": total,
        "discovered": discovered_total,
        "unchanged": skipped_unchanged,
        "new": new_count,
        "updated": updated_count,
        "errors": error_count,
        "ignored": counts,
        "missing": missing,
    }
