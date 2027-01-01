"""Scalable face clustering for the review queue."""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable

import numpy as np

from .. import db
from .scanner import library_settings

log = logging.getLogger("photoflow.clusters")
DIM = 512
ASSIGN_CHUNK = 4096

ProgressCallback = Callable[[float, str], None]
CancelCheck = Callable[[], None]


def _normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    return matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8, None)


def _sample_indices(total: int, max_faces: int) -> tuple[np.ndarray, bool]:
    if max_faces <= 0 or total <= max_faces:
        return np.arange(total, dtype=np.int64), False
    return np.unique(np.linspace(0, total - 1, max_faces, dtype=np.int64)), True


def cluster_face_embeddings(
    embeddings: np.ndarray,
    eps: float = 0.45,
    min_samples: int = 3,
    max_faces: int = 8000,
    progress: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> dict:
    """DBSCAN a bounded sample, then assign remaining faces to close centroids."""
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2 or not emb.size:
        return {
            "clusters": [], "sampled_faces": 0, "clustered_faces": 0,
            "unassigned_faces": 0, "capped": False,
        }
    total = len(emb)
    emb = _normalize(emb)
    sample_idx, capped = _sample_indices(total, max(2, int(max_faces)))
    sample_mask = np.zeros(total, dtype=bool)
    sample_mask[sample_idx] = True

    def report(fraction: float, message: str) -> None:
        if progress:
            progress(max(0.0, min(1.0, fraction)), message)

    report(0.1, f"Clustering {len(sample_idx):,} of {total:,} quality faces")
    from sklearn.cluster import DBSCAN

    # Unit-normalized vectors satisfy ||u - v||^2 = 2 * (1 - u.v), avoiding full O(N^2) cosine buffers.
    euc_eps = math.sqrt(max(0.0, min(4.0, 2.0 * float(eps))))
    model = DBSCAN(
        eps=euc_eps,
        min_samples=max(2, int(min_samples)),
        metric="euclidean",
        n_jobs=1,
    )
    sample_labels = model.fit_predict(emb[sample_idx])
    report(0.55, "Building face groups")

    labels = np.full(total, -1, dtype=np.int64)
    cluster_members: list[np.ndarray] = []
    for raw_label in sorted(set(int(label) for label in sample_labels)):
        if raw_label == -1:
            continue
        member_positions = np.nonzero(sample_labels == raw_label)[0]
        if len(member_positions) < min_samples:
            continue
        cluster_id = len(cluster_members)
        members = sample_idx[member_positions]
        labels[members] = cluster_id
        cluster_members.append(members)

    if cluster_members:
        centroids = _normalize(np.stack([
            emb[labels == cluster_id].mean(axis=0)
            for cluster_id in range(len(cluster_members))
        ]))
        remaining = np.nonzero(~sample_mask)[0]
        threshold = 1.0 - float(eps)
        for offset in range(0, len(remaining), ASSIGN_CHUNK):
            if cancel_check:
                cancel_check()
            chunk = remaining[offset:offset + ASSIGN_CHUNK]
            scores = emb[chunk] @ centroids.T
            best = np.argmax(scores, axis=1)
            best_scores = scores[np.arange(len(chunk)), best]
            accepted = best_scores >= threshold
            labels[chunk[accepted]] = best[accepted]
            report(
                0.55 + 0.4 * min(1.0, (offset + len(chunk)) / max(1, len(remaining))),
                f"Assigning similar faces · {offset + len(chunk):,}/{len(remaining):,}",
            )

    clusters: list[dict] = []
    for cluster_id in range(len(cluster_members)):
        indices = np.nonzero(labels == cluster_id)[0]
        if len(indices) < min_samples:
            continue
        vectors = emb[indices]
        centroid = vectors.mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
        sims = vectors @ centroid
        medoid_index = int(indices[int(np.argmax(sims))])
        clusters.append(
            {
                "indices": indices.tolist(),
                "centroid": centroid.astype(np.float32).tobytes(),
                "medoid_index": medoid_index,
            }
        )
    clusters.sort(key=lambda item: (-len(item["indices"]), item["medoid_index"]))
    clustered = int((labels >= 0).sum())
    report(1.0, f"Found {len(clusters):,} face groups")
    return {
        "clusters": clusters,
        "sampled_faces": len(sample_idx),
        "clustered_faces": clustered,
        "unassigned_faces": total - clustered,
        "capped": capped,
    }


def _load_face_matrix(face_ids: list[int]) -> tuple[list[int], np.ndarray]:
    if not face_ids:
        return [], np.zeros((0, DIM), dtype=np.float32)
    expected_bytes = DIM * 4
    valid_ids: list[int] = []
    vectors: list[np.ndarray] = []
    for offset in range(0, len(face_ids), 500):
        batch_ids = face_ids[offset:offset + 500]
        marks = ",".join("?" for _ in batch_ids)
        rows = db.q(f"SELECT id, embedding FROM faces WHERE id IN ({marks}) ORDER BY id", batch_ids)
        for row in rows:
            blob = row["embedding"]
            if not blob or len(blob) != expected_bytes:
                continue
            valid_ids.append(int(row["id"]))
            vectors.append(np.frombuffer(blob, dtype=np.float32))
    if not vectors:
        return [], np.zeros((0, DIM), dtype=np.float32)
    mat = np.empty((len(vectors), DIM), dtype=np.float32)
    for idx, vec in enumerate(vectors):
        mat[idx] = vec
    return valid_ids, mat


def run_clustering(ctx, library_id: int, start: float = 0.0, end: float = 1.0) -> dict:
    t0 = time.monotonic()
    ctx.set_band(start, end)
    ctx.stage("clusters", "Grouping unknown faces", start)
    settings = library_settings(library_id)
    eps = float(settings.get("cluster_eps", 0.45))
    min_samples = int(settings.get("cluster_min_samples", 3))
    max_faces = int(settings.get("cluster_max_faces", 8000))
    max_faces = max(min_samples * 10, min(60000, max_faces))

    face_where = """FROM faces f JOIN photos p ON p.id=f.photo_id
                    WHERE p.library_id=? AND p.is_missing=0 AND f.quality>=0.42
                    AND f.det_score>=0.55 AND f.size_px>=28"""
    id_rows = db.q(f"SELECT f.id, f.match_status {face_where} ORDER BY f.id", (library_id,))
    all_ids = [int(row["id"]) for row in id_rows]
    total = len(all_ids)
    ctx.set_total(total)
    ctx.progress(0, total, f"Clustering {total:,} quality faces")
    db.ex("DELETE FROM clusters WHERE library_id=?", (library_id,))
    if total < min_samples:
        log.info(
            "Skipping clustering for library #%d: %d quality face(s) < min_samples=%d",
            library_id, total, min_samples,
        )
        ctx.progress(total, total, "Not enough faces to cluster")
        return {
            "clusters": 0, "faces": 0, "sampled_faces": 0,
            "unassigned_faces": total, "capped": False,
        }

    if total <= max_faces:
        sample_idx, capped = _sample_indices(total, max_faces)
    else:
        # Prioritize unassigned/review faces so large libraries don't starve unknown people
        unk_pos = np.array([i for i, r in enumerate(id_rows) if r["match_status"] in ("unassigned", "review")], dtype=np.int64)
        known_pos = np.array([i for i, r in enumerate(id_rows) if r["match_status"] not in ("unassigned", "review")], dtype=np.int64)
        unk_budget = min(len(unk_pos), max(min_samples * 5, int(max_faces * 0.75)))
        known_budget = min(len(known_pos), max_faces - unk_budget)
        if known_budget < (max_faces - unk_budget) and len(unk_pos) > unk_budget:
            unk_budget = min(len(unk_pos), max_faces - known_budget)
        picked_parts = []
        if unk_budget > 0:
            sel, _ = _sample_indices(len(unk_pos), unk_budget)
            picked_parts.append(unk_pos[sel])
        if known_budget > 0:
            sel, _ = _sample_indices(len(known_pos), known_budget)
            picked_parts.append(known_pos[sel])
        sample_idx = np.sort(np.concatenate(picked_parts)) if picked_parts else np.arange(0, dtype=np.int64)
        capped = True
    sampled_face_ids = [all_ids[int(idx)] for idx in sample_idx]
    sample_id_set = set(sampled_face_ids)
    valid_sample_ids, sample_emb = _load_face_matrix(sampled_face_ids)
    if len(valid_sample_ids) < min_samples:
        ctx.progress(total, total, "Not enough valid faces to cluster")
        return {
            "clusters": 0, "faces": 0, "sampled_faces": len(valid_sample_ids),
            "unassigned_faces": total, "capped": capped,
        }

    sample_result = cluster_face_embeddings(
        sample_emb,
        eps=eps,
        min_samples=min_samples,
        max_faces=len(valid_sample_ids),
        progress=lambda fraction, message: ctx.progress(
            int(fraction * (0.55 if capped else 1.0) * total), total, message
        ),
        cancel_check=ctx.check_cancel,
    )

    sample_emb_norm = _normalize(sample_emb)
    cluster_entries: list[dict] = []
    for cluster in sample_result["clusters"]:
        indices = cluster["indices"]
        member_ids = [valid_sample_ids[index] for index in indices]
        centroid_vec = np.frombuffer(cluster["centroid"], dtype=np.float32).copy()
        centroid_vec /= max(float(np.linalg.norm(centroid_vec)), 1e-8)
        best_sim = float(np.dot(sample_emb_norm[cluster["medoid_index"]], centroid_vec))
        cluster_entries.append({
            "face_ids": member_ids,
            "sum_vec": sample_emb_norm[indices].sum(axis=0),
            "ref_centroid": centroid_vec,
            "best_sim": best_sim,
            "medoid_face_id": valid_sample_ids[cluster["medoid_index"]],
        })

    if capped and cluster_entries:
        centroids = _normalize(np.stack([entry["ref_centroid"] for entry in cluster_entries]))
        threshold = 1.0 - float(eps)
        last_id = 0
        expected_bytes = DIM * 4
        remaining_total = max(1, total - len(valid_sample_ids))
        scanned_remaining = 0
        while True:
            ctx.check_cancel()
            chunk_rows = db.q(
                f"SELECT f.id, f.embedding {face_where} AND f.id > ? ORDER BY f.id LIMIT ?",
                (library_id, last_id, ASSIGN_CHUNK),
            )
            if not chunk_rows:
                break
            last_id = int(chunk_rows[-1]["id"])
            rem_ids: list[int] = []
            rem_vecs: list[np.ndarray] = []
            for row in chunk_rows:
                fid = int(row["id"])
                if fid in sample_id_set:
                    continue
                blob = row["embedding"]
                if not blob or len(blob) != expected_bytes:
                    continue
                rem_ids.append(fid)
                rem_vecs.append(np.frombuffer(blob, dtype=np.float32))
            if rem_ids:
                chunk_mat = np.empty((len(rem_vecs), DIM), dtype=np.float32)
                for idx, vec in enumerate(rem_vecs):
                    chunk_mat[idx] = vec
                chunk_mat = _normalize(chunk_mat)
                scores = chunk_mat @ centroids.T
                best = np.argmax(scores, axis=1)
                best_scores = scores[np.arange(len(rem_ids)), best]
                for row_pos, sim in enumerate(best_scores):
                    if float(sim) < threshold:
                        continue
                    cid = int(best[row_pos])
                    entry = cluster_entries[cid]
                    entry["face_ids"].append(rem_ids[row_pos])
                    entry["sum_vec"] += chunk_mat[row_pos]
                    if float(sim) > entry["best_sim"]:
                        entry["best_sim"] = float(sim)
                        entry["medoid_face_id"] = rem_ids[row_pos]
                scanned_remaining += len(rem_ids)
                fraction = 0.55 + 0.4 * min(1.0, scanned_remaining / remaining_total)
                ctx.progress(
                    int(fraction * total), total,
                    f"Assigning similar faces · {min(scanned_remaining, remaining_total):,}/{remaining_total:,}",
                )

    cluster_entries = [entry for entry in cluster_entries if len(entry["face_ids"]) >= min_samples]
    cluster_entries.sort(key=lambda item: (-len(item["face_ids"]), item["medoid_face_id"]))
    clustered_total = 0
    for entry in cluster_entries:
        face_ids = entry["face_ids"]
        centroid = entry["sum_vec"]
        centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
        cluster_id = db.ex(
            """INSERT INTO clusters (library_id, size, medoid_face_id, centroid, status)
               VALUES (?,?,?,?, 'unreviewed')""",
            (
                library_id,
                len(face_ids),
                entry["medoid_face_id"],
                centroid.astype(np.float32).tobytes(),
            ),
        )
        db.ex_many(
            "INSERT OR IGNORE INTO cluster_faces (cluster_id, face_id) VALUES (?,?)",
            [(cluster_id, fid) for fid in face_ids],
        )
        clustered_total += len(face_ids)

    unassigned = max(0, total - clustered_total)
    ctx.progress(total, total, f"Found {len(cluster_entries):,} face groups")
    log.info(
        "Clustering complete for library #%d in %.2fs: input_faces=%d, sampled=%d, "
        "clusters=%d, clustered_faces=%d, unassigned=%d, capped=%s (eps=%.2f, min_samples=%d, cap=%d)",
        library_id,
        time.monotonic() - t0,
        total,
        len(valid_sample_ids),
        len(cluster_entries),
        clustered_total,
        unassigned,
        capped,
        eps,
        min_samples,
        max_faces,
    )
    return {
        "clusters": len(cluster_entries),
        "faces": clustered_total,
        "sampled_faces": len(valid_sample_ids),
        "unassigned_faces": unassigned,
        "capped": capped,
    }
