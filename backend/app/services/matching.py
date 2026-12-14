"""Identity matching: faces -> named people, with lookalike rejection."""
from __future__ import annotations

import logging
import time

import numpy as np

from .. import db
from .scanner import library_settings

log = logging.getLogger("photoflow.matching")
DIM = 512


def _norm(mat: np.ndarray) -> np.ndarray:
    return mat / np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8, None)


def _person_prototypes(library_id: int, person: dict) -> np.ndarray | None:
    vectors = []
    for ref in db.q("SELECT embedding FROM person_refs WHERE person_id=?", (person["id"],)):
        try:
            vectors.append(np.frombuffer(ref["embedding"], dtype=np.float32))
        except Exception:
            continue
    confirmed = db.q(
        """SELECT f.embedding FROM faces f JOIN photos p ON p.id=f.photo_id
           WHERE f.person_id=? AND f.match_status='confirmed' AND p.is_missing=0
           ORDER BY (CASE WHEN p.library_id=? THEN 0 ELSE 1 END), f.quality DESC LIMIT 400""",
        (person["id"], library_id),
    )
    for row in confirmed:
        try:
            vectors.append(np.frombuffer(row["embedding"], dtype=np.float32))
        except Exception:
            continue
    if not vectors:
        return None
    mat = np.vstack([v for v in vectors if v.size == DIM])
    if not mat.size:
        return None
    mat = _norm(mat.astype(np.float32))
    picked = []
    for vec in mat:
        if not picked:
            picked.append(vec)
            continue
        sims = np.dot(np.stack(picked), vec)
        if float(sims.max()) < 0.985:
            picked.append(vec)
        if len(picked) >= 250:
            break
    return _norm(np.stack(picked))


def _topk_mean(sims: np.ndarray, k: int = 3) -> np.ndarray:
    if sims.ndim == 1:
        return sims
    k = max(1, min(k, sims.shape[1]))
    if k == sims.shape[1]:
        return sims.mean(axis=1)
    part = np.partition(sims, -k, axis=1)[:, -k:]
    return part.mean(axis=1)


def run_matching(ctx, library_id: int, start: float = 0.0, end: float = 1.0) -> dict:
    t0 = time.monotonic()
    ctx.set_band(start, end)
    ctx.stage("matching", "Matching faces to people", start)
    settings = library_settings(library_id)
    global_threshold = float(settings.get("match_threshold", 0.42))
    margin_req = float(settings.get("match_margin", 0.06))
    high_conf = float(settings.get("high_conf", 0.55))
    review_band = float(settings.get("review_band", 0.09))

    people = db.q("SELECT * FROM people WHERE is_ignored=0 ORDER BY id")
    protos: list[tuple[dict, np.ndarray]] = []
    for person in people:
        proto = _person_prototypes(library_id, person)
        if proto is not None:
            protos.append((person, proto))

    all_faces = db.q(
        """SELECT f.id, f.embedding, f.quality, f.det_score, f.size_px, f.person_id, f.match_status,
                  f.match_score, f.match_margin
           FROM faces f JOIN photos p ON p.id=f.photo_id
           WHERE p.library_id=? AND p.is_missing=0""",
        (library_id,),
    )
    total = len(all_faces)
    ctx.set_total(total)
    ctx.progress(0, total, f"Matching {total:,} faces")

    negative_centroids: np.ndarray | None = None
    if protos:
        all_proto = np.vstack([p[1] for p in protos])
        proto_person_idx = np.concatenate([[i] * len(p[1]) for i, p in enumerate(protos)])
        clusters = db.q(
            "SELECT id, centroid, suggested_person_id, status, size FROM clusters WHERE library_id=? AND size>=3",
            (library_id,),
        )
        neg = []
        for c in clusters:
            if c["suggested_person_id"]:
                continue
            try:
                vec = np.frombuffer(c["centroid"], dtype=np.float32)
            except Exception:
                continue
            if vec.size != DIM:
                continue
            vec = vec / max(float(np.linalg.norm(vec)), 1e-8)
            max_sim_to_people = float(np.max(all_proto @ vec)) if len(all_proto) else 0.0
            if c["status"] == "ignored":
                if max_sim_to_people < 0.52:
                    neg.append(vec)
            elif max_sim_to_people < 0.38:
                neg.append(vec)
        if neg:
            negative_centroids = _norm(np.stack(neg))

    updates = []
    stats = {"auto": 0, "review": 0, "unassigned": 0, "rejected": 0, "confirmed": 0, "people": len(protos)}
    if not all_faces:
        db.ex(
            """UPDATE photos SET recognized_count=0, unknown_face_count=0
               WHERE library_id=? AND is_missing=0""",
            (library_id,),
        )
        ctx.progress(total, total, "No faces to match")
        return stats

    eligible_idx, eligible_emb, eligible_meta = [], [], []
    for i, face in enumerate(all_faces):
        if face["match_status"] in ("confirmed", "rejected"):
            stats["confirmed" if face["match_status"] == "confirmed" else "rejected"] += 1
            continue
        try:
            emb = np.frombuffer(face["embedding"], dtype=np.float32)
        except Exception:
            continue
        if emb.size != DIM:
            continue
        eligible_idx.append(i)
        eligible_emb.append(emb)
        eligible_meta.append(face)
    if eligible_emb:
        emb_mat = _norm(np.vstack(eligible_emb).astype(np.float32))
    else:
        emb_mat = np.zeros((0, DIM), dtype=np.float32)

    person_scores: list[np.ndarray] = []
    for person, proto in protos:
        sims = emb_mat @ proto.T
        person_scores.append(_topk_mean(sims, k=3).astype(np.float32))

    if person_scores:
        score_mat = np.stack(person_scores, axis=1)
        if protos and len(eligible_meta):
            rejected_pairs = {
                (int(r["face_id"]), int(r["person_id"]))
                for r in db.q(
                    """SELECT fr.face_id, fr.person_id FROM face_rejections fr
                       JOIN faces f ON f.id=fr.face_id
                       JOIN photos p ON p.id=f.photo_id
                       WHERE p.library_id=?""",
                    (library_id,),
                )
            }
            if rejected_pairs:
                pid_to_col = {int(p[0]["id"]): col for col, p in enumerate(protos)}
                for row_idx, face in enumerate(eligible_meta):
                    fid = int(face["id"])
                    for pid, col_idx in pid_to_col.items():
                        if (fid, pid) in rejected_pairs:
                            score_mat[row_idx, col_idx] = -1.0
        best_idx = np.argmax(score_mat, axis=1)
        best_score = score_mat[np.arange(len(best_idx)), best_idx]
        if len(protos) > 1:
            second = np.partition(score_mat, -2, axis=1)[:, -2]
            margins = best_score - np.maximum(second, 0.0)
        else:
            margins = np.full(len(best_idx), 1.0, dtype=np.float32)
    else:
        best_idx = np.zeros(len(eligible_meta), dtype=np.int64)
        best_score = np.zeros(len(eligible_meta), dtype=np.float32)
        margins = np.zeros(len(eligible_meta), dtype=np.float32)

    unknown_sim = np.full(len(eligible_meta), -1.0, dtype=np.float32)
    if negative_centroids is not None and len(eligible_meta):
        unknown_sim = (emb_mat @ negative_centroids.T).max(axis=1)

    for j, face in enumerate(eligible_meta):
        score = float(best_score[j])
        margin = float(margins[j])
        quality = float(face["quality"] or 0)
        det_score = float(face["det_score"] or 0)
        size_px = float(face["size_px"] or 0)
        person = protos[int(best_idx[j])][0] if protos else None
        threshold = float(person["threshold"]) if person and person["threshold"] is not None else global_threshold
        neg = float(unknown_sim[j])
        strong_quality = quality >= 0.32 and det_score >= 0.52 and size_px >= 20

        person_id = None
        status = "unassigned"
        if person is not None:
            person_id = person["id"]
            qualifies = score >= threshold and (margin >= margin_req or score >= high_conf)
            blocked = neg >= score - 0.015 and score < 0.62
            if qualifies and strong_quality and not blocked:
                status = "auto"
            elif score >= threshold - review_band and (margin >= 0.02 or score >= threshold):
                status = "review"
            else:
                status = "unassigned"
                if score < threshold - review_band:
                    person_id = None
        if status == "auto":
            stats["auto"] += 1
        elif status == "review":
            stats["review"] += 1
        else:
            stats["unassigned"] += 1
        if status == "unassigned":
            person_id = None
        updates.append((person_id, score, margin, status, int(face["id"])))

    if updates:
        db.ex_many(
            "UPDATE faces SET person_id=?, match_score=?, match_margin=?, match_status=? WHERE id=?",
            updates,
        )
    db.ex(
        """UPDATE faces SET person_id=NULL, match_score=NULL, match_margin=NULL,
           match_status='unassigned'
           WHERE match_status='auto' AND person_id NOT IN (SELECT id FROM people WHERE is_ignored=0)
           AND id IN (SELECT f.id FROM faces f JOIN photos p ON p.id=f.photo_id WHERE p.library_id=?)""",
        (library_id,),
    )

    ctx.progress(total, total, "Rebuilding per-photo identities")
    rebuild_photo_people(library_id)
    ctx.progress(total, total, f"Matching done · {stats}")
    log.info(
        "Matching complete for library #%d in %.2fs (faces=%d, people=%d): auto=%d, review=%d, confirmed=%d, rejected=%d, unassigned=%d",
        library_id,
        time.monotonic() - t0,
        total,
        stats["people"],
        stats["auto"],
        stats["review"],
        stats["confirmed"],
        stats["rejected"],
        stats["unassigned"],
    )
    return stats


def rebuild_photo_people(library_id: int) -> None:
    settings = library_settings(library_id)
    db.ex(
        "DELETE FROM photo_people WHERE photo_id IN (SELECT id FROM photos WHERE library_id=?)",
        (library_id,),
    )
    db.ex(
        """INSERT INTO photo_people (photo_id, person_id, score, face_count, method)
           SELECT f.photo_id, f.person_id, MAX(COALESCE(f.match_score,0)), COUNT(*), 'face'
           FROM faces f JOIN photos p ON p.id=f.photo_id
           WHERE p.library_id=? AND f.person_id IS NOT NULL AND f.match_status IN ('auto','confirmed')
           GROUP BY f.photo_id, f.person_id""",
        (library_id,),
    )
    unknown_min_quality = float(settings.get("unknown_face_min_quality", 0.45))
    with db.tx() as conn:
        conn.execute(
            """UPDATE photos SET
               recognized_count=(SELECT COUNT(*) FROM photo_people pp WHERE pp.photo_id=photos.id),
               unknown_face_count=(SELECT COUNT(*) FROM faces f WHERE f.photo_id=photos.id
                                  AND f.match_status NOT IN ('auto','confirmed') AND f.quality>=?),
               top_face_quality=(SELECT MAX(quality) FROM faces f WHERE f.photo_id=photos.id),
               updated_at=datetime('now')
               WHERE library_id=? AND is_missing=0""",
            (unknown_min_quality, library_id),
        )
