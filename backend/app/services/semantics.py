"""SigLIP image embeddings and semantic tag assignment."""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .. import db
from ..config import CACHE_DIR, CLIP_BATCH_SIZE, CLIP_MODEL_NAME, GENERIC_CLIP_PROMPTS
from ..ml.clip import get_clip_engine
from .images import load_image_rgb
from .scanner import library_settings

log = logging.getLogger("photoflow.semantics")

DEFAULT_CATEGORIES = [
    {
        "name": "Night & moody", "slug": "night-moody", "icon": "moon", "color": "#5B5F97",
        "prompts": ["a photo taken at night", "a nighttime scene", "a dark moody photo", "city lights at night",
                    "a dimly lit room at night", "neon lights at night", "a night sky with stars"],
        "negative_prompts": ["a bright sunny daytime photo", "a photo taken in broad daylight"],
        "threshold": 0.075, "margin": 0.012,
    },
    {
        "name": "Sky & sea", "slug": "sky-sea", "icon": "waves", "color": "#3E7CB1",
        "prompts": ["a photo of the ocean", "a beach with waves", "a clear blue sky", "a seascape",
                    "clouds in the sky", "a tropical beach", "water and horizon"],
        "negative_prompts": ["an indoor room", "a close up of food"],
        "threshold": 0.09, "margin": 0.014,
    },
    {
        "name": "Sunsets", "slug": "sunsets", "icon": "sunset", "color": "#E4572E",
        "prompts": ["a sunset", "a sunrise over the horizon", "golden hour sky", "orange and pink sky at dusk",
                    "the sun setting over water"],
        "negative_prompts": ["a midday blue sky"], "threshold": 0.09, "margin": 0.012,
    },
    {
        "name": "Food & drink", "slug": "food-drink", "icon": "utensils", "color": "#D68C45",
        "prompts": ["food on a table", "a meal at a restaurant", "a drink in a glass", "a plate of food",
                    "coffee and dessert", "street food", "a close up of food"],
        "negative_prompts": [], "threshold": 0.10, "margin": 0.015,
    },
    {
        "name": "Selfies & portraits", "slug": "selfies", "icon": "user-round", "color": "#8E6C88",
        "prompts": ["a selfie", "a close up portrait of a person", "a person posing for a photo",
                    "a face looking at the camera", "a portrait photo of a person"],
        "negative_prompts": ["a landscape without people"], "threshold": 0.085, "margin": 0.012,
    },
    {
        "name": "Screenshots", "slug": "screenshots", "icon": "smartphone", "color": "#4C956C",
        "prompts": ["a smartphone screenshot", "a screenshot of a phone app", "a screenshot of a chat",
                    "a screenshot with text on screen", "a social media screenshot"],
        "negative_prompts": ["a photograph of a real scene", "a photo of a person outdoors"],
        "threshold": 0.105, "margin": 0.02,
    },
    {
        "name": "Documents & text", "slug": "documents", "icon": "file-text", "color": "#6D597A",
        "prompts": ["a scanned document", "a photo of a printed page with text", "a paper form",
                    "a whiteboard with writing", "a receipt", "a document with small text"],
        "negative_prompts": ["a photograph of nature"], "threshold": 0.10, "margin": 0.018,
    },
    {
        "name": "City & streets", "slug": "city-streets", "icon": "building-2", "color": "#B56576",
        "prompts": ["a city street", "buildings in a city", "an urban scene", "a street with shops",
                    "city architecture", "a road in a town"],
        "negative_prompts": ["a forest with trees"], "threshold": 0.095, "margin": 0.012,
    },
    {
        "name": "Nature & outdoors", "slug": "nature", "icon": "trees", "color": "#4C956C",
        "prompts": ["a forest", "mountains", "a garden with plants", "nature scenery", "trees and greenery",
                    "a landscape with hills"],
        "negative_prompts": ["an indoor room"], "threshold": 0.095, "margin": 0.012,
    },
    {
        "name": "Pets & animals", "slug": "pets", "icon": "paw-print", "color": "#D68C45",
        "prompts": ["a pet cat", "a pet dog", "an animal", "a bird", "animals in nature"],
        "negative_prompts": ["a person"], "threshold": 0.10, "margin": 0.015,
    },
    {
        "name": "Vehicles", "slug": "vehicles", "icon": "car", "color": "#6D597A",
        "prompts": ["a car", "a motorcycle", "a scooter", "a bus on the road", "a vehicle on a street"],
        "negative_prompts": [], "threshold": 0.115, "margin": 0.02,
    },
    {
        "name": "Party & nightlife", "slug": "party", "icon": "party-popper", "color": "#C44536",
        "prompts": ["a party with people dancing", "a club with colorful lights", "people celebrating with drinks",
                    "a concert crowd", "a birthday party"],
        "negative_prompts": [], "threshold": 0.10, "margin": 0.015,
    },
    {
        "name": "Art & murals", "slug": "art-murals", "icon": "palette", "color": "#B56576",
        "prompts": ["street art", "a colorful mural", "a painting", "graffiti on a wall"],
        "negative_prompts": [], "threshold": 0.10, "margin": 0.015,
    },
    {
        "name": "Travel & landmarks", "slug": "travel", "icon": "landmark", "color": "#D9A441",
        "prompts": ["a famous landmark", "a temple", "a tourist attraction", "an old building",
                    "a scenic travel destination", "a monument"],
        "negative_prompts": [], "threshold": 0.095, "margin": 0.012,
    },
]


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "category"


def seed_categories(library_id: int) -> None:
    existing = db.scalar("SELECT COUNT(*) FROM categories WHERE library_id=?", (library_id,), default=0)
    if existing:
        return
    for cat in DEFAULT_CATEGORIES:
        db.ex(
            """INSERT INTO categories (library_id, name, slug, icon, color, prompts_json, negative_prompts_json,
               threshold, margin, is_default) VALUES (?,?,?,?,?,?,?,?,?,1)""",
            (
                library_id, cat["name"], cat["slug"], cat["icon"], cat["color"],
                db.dumps(cat["prompts"]), db.dumps(cat["negative_prompts"]),
                cat["threshold"], cat["margin"],
            ),
        )


def _embedding_matrix(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    for dtype in (np.float32, np.float16):
        try:
            arr = np.frombuffer(blob, dtype=dtype)
            if arr.size % 1152 == 0 or arr.size % 768 == 0 or arr.size % 512 == 0:
                dim = 1152 if arr.size % 1152 == 0 else (768 if arr.size % 768 == 0 else 512)
                return arr.astype(np.float32).reshape(-1, dim)
        except Exception:
            continue
    return None


def ensure_category_embeddings(category_id: int) -> bool:
    cat = db.q1("SELECT * FROM categories WHERE id=?", (category_id,))
    if not cat:
        return False
    if cat["text_embedding"] and cat["negative_embedding"] and cat["embedding_model"] == CLIP_MODEL_NAME:
        return True
    positives = db.loads(cat["prompts_json"], []) or []
    negatives = list(db.loads(cat["negative_prompts_json"], []) or []) + GENERIC_CLIP_PROMPTS
    if not positives:
        return False
    clip = get_clip_engine()
    pos_emb = clip.embed_texts(positives)
    neg_emb = clip.embed_texts(negatives)
    db.ex(
        "UPDATE categories SET text_embedding=?, negative_embedding=?, embedding_model=? WHERE id=?",
        (pos_emb.astype(np.float32).tobytes(), neg_emb.astype(np.float32).tobytes(), CLIP_MODEL_NAME, category_id),
    )
    return True


def apply_categories(library_id: int, category_ids: list[int] | None = None) -> dict:
    t0 = time.monotonic()
    cats = db.q(
        "SELECT * FROM categories WHERE library_id=? AND enabled=1" + (
            f" AND id IN ({','.join('?' for _ in category_ids)})" if category_ids else ""
        ),
        [library_id] + (category_ids or []),
    )
    if not cats:
        return {}
    rows = db.q(
        "SELECT id, clip_embedding FROM photos WHERE library_id=? AND clip_analyzed=1 AND clip_embedding IS NOT NULL",
        (library_id,),
    )
    if not rows:
        return {c["id"]: 0 for c in cats}
    dim = None
    valid_rows = []
    for r in rows:
        blob = r["clip_embedding"]
        if not blob:
            continue
        row_dim = len(blob) // 2
        if dim is None:
            dim = row_dim
        if row_dim == dim and row_dim > 0:
            valid_rows.append(r)
    if not dim or not valid_rows:
        return {c["id"]: 0 for c in cats}
    ids = [r["id"] for r in valid_rows]
    emb = np.frombuffer(b"".join(r["clip_embedding"] for r in valid_rows), dtype=np.float16).reshape(-1, dim).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.clip(norms, 1e-8, None)

    counts: dict[int, int] = {}
    for cat in cats:
        if not ensure_category_embeddings(cat["id"]):
            counts[cat["id"]] = 0
            continue
        cat = db.q1("SELECT * FROM categories WHERE id=?", (cat["id"],))
        pos = np.frombuffer(cat["text_embedding"], dtype=np.float32)
        pos_dim = pos.size // max(1, len(db.loads(cat["prompts_json"], []) or []))
        if pos_dim <= 0:
            counts[cat["id"]] = 0
            continue
        pos = pos.reshape(-1, pos_dim)
        neg = np.frombuffer(cat["negative_embedding"], dtype=np.float32).reshape(-1, pos_dim)
        pos_n = pos / np.clip(np.linalg.norm(pos, axis=1, keepdims=True), 1e-8, None)
        neg_n = neg / np.clip(np.linalg.norm(neg, axis=1, keepdims=True), 1e-8, None)
        pos_scores = (emb @ pos_n.T).max(axis=1)
        neg_scores = (emb @ neg_n.T).max(axis=1) if neg_n.size else np.zeros(len(ids), dtype=np.float32)
        margins = pos_scores - neg_scores
        mask = (pos_scores >= cat["threshold"]) & (margins >= cat["margin"])
        db.ex("DELETE FROM photo_tags WHERE category_id=?", (cat["id"],))
        inserts = [
            (ids[i], cat["id"], float(pos_scores[i]), float(margins[i]), "clip")
            for i in np.nonzero(mask)[0]
        ]
        if inserts:
            db.ex_many(
                "INSERT OR REPLACE INTO photo_tags (photo_id, category_id, score, margin, source) VALUES (?,?,?,?,?)",
                inserts,
            )
        counts[cat["id"]] = len(inserts)
    log.info(
        "Applied %d semantic category rule(s) across %d photos for library #%d in %.2fs",
        len(counts),
        len(ids),
        library_id,
        time.monotonic() - t0,
    )
    return counts


def run_semantics(ctx, library_id: int, start: float = 0.0, end: float = 1.0) -> dict:
    t0 = time.monotonic()
    ctx.set_band(start, end)
    ctx.stage("semantics", "Loading vision-language model", start)
    clip = get_clip_engine()
    rows = db.q(
        """SELECT id, path, sha256, thumb_512 FROM photos
           WHERE library_id=? AND clip_analyzed=0 AND is_missing=0 AND analysis_status != 'error'
           ORDER BY id""",
        (library_id,),
    )
    total = len(rows)
    log.info("Semantic pass starting for library #%d: %d photo(s) pending (model=%s, batch=%d)", library_id, total, CLIP_MODEL_NAME, CLIP_BATCH_SIZE)
    ctx.set_total(total)
    ctx.progress(0, total, f"Understanding photos · 0/{total:,}")
    known: dict[str, bytes] = {}
    for r in db.q(
        "SELECT sha256, clip_embedding FROM photos WHERE library_id=? AND clip_analyzed=1 AND clip_embedding IS NOT NULL AND sha256 IS NOT NULL",
        (library_id,),
    ):
        known.setdefault(r["sha256"], r["clip_embedding"])

    batch_size = CLIP_BATCH_SIZE
    processed = 0
    done_count = 0
    last_log = time.monotonic()
    for offset in range(0, len(rows), batch_size):
        ctx.check_cancel()
        batch = rows[offset:offset + batch_size]
        to_embed = []
        batch_images = []
        for row in batch:
            sha = row["sha256"]
            if sha and sha in known:
                db.ex(
                    "UPDATE photos SET clip_embedding=?, clip_model=?, clip_analyzed=1, updated_at=datetime('now') WHERE id=?",
                    (known[sha], CLIP_MODEL_NAME, row["id"]),
                )
                processed += 1
                continue
            try:
                thumb_rel = row.get("thumb_512")
                thumb_file = (CACHE_DIR / thumb_rel) if thumb_rel else None
                if thumb_file is not None and thumb_file.is_file():
                    img = load_image_rgb(thumb_file, max_side=512)
                else:
                    img = load_image_rgb(Path(row["path"]), max_side=512)
                to_embed.append((row, img))
                batch_images.append(img)
            except Exception as exc:
                log.warning("semantic decode failed for %s: %s", row["path"], exc)
                db.ex("UPDATE photos SET clip_analyzed=1, updated_at=datetime('now') WHERE id=?", (row["id"],))
                processed += 1
        if batch_images:
            features = clip.embed_images(batch_images)
            for (row, img), feat in zip(to_embed, features):
                if feat.size:
                    blob = feat.astype(np.float16).tobytes()
                    db.ex(
                        """UPDATE photos SET clip_embedding=?, clip_model=?, clip_analyzed=1,
                           updated_at=datetime('now') WHERE id=?""",
                        (blob, CLIP_MODEL_NAME, row["id"]),
                    )
                    if row["sha256"]:
                        known[row["sha256"]] = blob
                    done_count += 1
                else:
                    db.ex("UPDATE photos SET clip_analyzed=1, updated_at=datetime('now') WHERE id=?", (row["id"],))
                processed += 1
                img.close()
        ctx.progress(processed, total, f"Understanding photos · {processed:,}/{total:,}")
        now = time.monotonic()
        if (processed % 250 == 0 or now - last_log >= 20.0) and processed < total:
            last_log = now
            log.info("Semantic pass progress for library #%d: %d/%d (embedded=%d)", library_id, processed, total, done_count)
    ctx.progress(total, total, "Tagging categories")
    counts = apply_categories(library_id)
    log.info(
        "Semantic pass complete for library #%d in %.2fs: total=%d, newly_embedded=%d, categories=%d",
        library_id,
        time.monotonic() - t0,
        total,
        done_count,
        len(counts),
    )
    return {"photos": total, "embedded": done_count, "tags": counts}



_QUERY_CACHE: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
_QUERY_CACHE_LOCK = threading.Lock()
_QUERY_CACHE_MAX = 32


def embed_search_query(query: str) -> np.ndarray:
    cleaned = " ".join(str(query).split())
    if not cleaned:
        raise ValueError("Search query cannot be empty")
    key = (CLIP_MODEL_NAME, cleaned.casefold())
    with _QUERY_CACHE_LOCK:
        cached = _QUERY_CACHE.get(key)
        if cached is not None:
            _QUERY_CACHE.move_to_end(key)
            return cached
    vector = get_clip_engine().embed_texts([cleaned])
    if not vector.size:
        raise ValueError("Could not embed that search query")
    vec = np.asarray(vector[0], dtype=np.float32)
    vec /= max(float(np.linalg.norm(vec)), 1e-8)
    with _QUERY_CACHE_LOCK:
        _QUERY_CACHE[key] = vec
        _QUERY_CACHE.move_to_end(key)
        while len(_QUERY_CACHE) > _QUERY_CACHE_MAX:
            _QUERY_CACHE.popitem(last=False)
    return vec


def rank_photo_embeddings(
    rows: list[dict],
    query: str,
    min_score: float = 0.0,
) -> tuple[list[dict], int]:
    """Rank photo rows by SigLIP text/image cosine similarity."""
    if not rows:
        return [], 0
    dim = len(rows[0]["clip_embedding"]) // 2 if rows[0].get("clip_embedding") else 0
    valid_rows = [
        row for row in rows
        if row.get("clip_embedding") and len(row["clip_embedding"]) // 2 == dim
    ]
    if dim <= 0 or not valid_rows:
        return [], 0
    query_vec = embed_search_query(query)
    if query_vec.size != dim:
        log.warning(
            "Semantic search dimension mismatch: query=%d, photos=%d (model=%s)",
            query_vec.size, dim, CLIP_MODEL_NAME,
        )
        return [], len(valid_rows)
    emb = np.frombuffer(
        b"".join(row["clip_embedding"] for row in valid_rows),
        dtype=np.float16,
    ).reshape(-1, dim).astype(np.float32)
    emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    scores = emb @ query_vec
    threshold = float(min_score)
    ranked = [
        {"id": valid_rows[i]["id"], "score": float(scores[i])}
        for i in np.nonzero(scores >= threshold)[0]
    ]
    ranked.sort(key=lambda item: (-item["score"], item["id"]))
    log.debug("Semantic query %r (min_score=%.2f) matched %d/%d photo(s)", query, threshold, len(ranked), len(valid_rows))
    return ranked, len(valid_rows)



def preview_prompt_scores(library_id: int, prompts: list[str], negative_prompts: list[str],
                          threshold: float, margin: float, limit: int = 24) -> dict:
    prompts = [p.strip() for p in prompts if str(p).strip()]
    if not prompts:
        return {"count": 0, "photo_ids": [], "top_ids": []}
    clips = get_clip_engine()
    pos = clips.embed_texts(prompts)
    neg_prompts = list(negative_prompts or []) + GENERIC_CLIP_PROMPTS
    neg = clips.embed_texts(neg_prompts)
    pos = pos / np.clip(np.linalg.norm(pos, axis=1, keepdims=True), 1e-8, None)
    neg = neg / np.clip(np.linalg.norm(neg, axis=1, keepdims=True), 1e-8, None)
    rows = db.q(
        "SELECT id, clip_embedding FROM photos WHERE library_id=? AND clip_analyzed=1 AND clip_embedding IS NOT NULL",
        (library_id,),
    )
    if not rows:
        return {"count": 0, "photo_ids": [], "top_ids": [], "mean_score": 0.0, "p90": 0.0}
    dim = len(rows[0]["clip_embedding"]) // 2
    valid_rows = [r for r in rows if r["clip_embedding"] and len(r["clip_embedding"]) // 2 == dim]
    if not dim or not valid_rows:
        return {"count": 0, "photo_ids": [], "top_ids": [], "mean_score": 0.0, "p90": 0.0}
    emb = np.frombuffer(b"".join(r["clip_embedding"] for r in valid_rows), dtype=np.float16).reshape(-1, dim).astype(np.float32)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    pos_scores = (emb @ pos.T).max(axis=1)
    neg_scores = (emb @ neg.T).max(axis=1)
    margins = pos_scores - neg_scores
    mask = (pos_scores >= threshold) & (margins >= margin)
    order = np.argsort(-pos_scores)
    top_ids = [valid_rows[int(i)]["id"] for i in order[:limit]]
    matched_ids = [valid_rows[int(i)]["id"] for i in order if mask[int(i)]][:limit]
    return {
        "count": int(mask.sum()),
        "photo_ids": matched_ids,
        "top_ids": top_ids,
        "mean_score": float(pos_scores.mean()),
        "p90": float(np.percentile(pos_scores, 90)),
    }
