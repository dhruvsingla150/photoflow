"""Semantic category CRUD."""
from __future__ import annotations

import logging

from .. import db
from ..config import GENERIC_CLIP_PROMPTS
from .semantics import apply_categories, ensure_category_embeddings, slugify

log = logging.getLogger("photoflow.categories")


def list_categories(library_id: int) -> list[dict]:
    out = []
    for cat in db.q("SELECT * FROM categories WHERE library_id=? ORDER BY id", (library_id,)):
        cat["prompts"] = db.loads(cat["prompts_json"], [])
        cat["negative_prompts"] = db.loads(cat["negative_prompts_json"], [])
        cat.pop("prompts_json", None)
        cat.pop("negative_prompts_json", None)
        cat.pop("text_embedding", None)
        cat.pop("negative_embedding", None)
        cat["count"] = db.scalar(
            "SELECT COUNT(*) FROM photo_tags WHERE category_id=?", (cat["id"],), default=0
        )
        cat["cover_photo_ids"] = [
            r["photo_id"] for r in db.q(
                """SELECT pt.photo_id FROM photo_tags pt JOIN photos p ON p.id=pt.photo_id
                   WHERE pt.category_id=? AND p.is_missing=0 ORDER BY pt.score DESC LIMIT 4""",
                (cat["id"],),
            )
        ]
        out.append(cat)
    return out


def get_category(category_id: int) -> dict:
    cat = db.q1("SELECT * FROM categories WHERE id=?", (category_id,))
    if not cat:
        raise ValueError("Category not found")
    cat["prompts"] = db.loads(cat["prompts_json"], [])
    cat["negative_prompts"] = db.loads(cat["negative_prompts_json"], [])
    for key in ("prompts_json", "negative_prompts_json", "text_embedding", "negative_embedding"):
        cat.pop(key, None)
    cat["count"] = db.scalar(
        "SELECT COUNT(*) FROM photo_tags WHERE category_id=?", (category_id,), default=0
    )
    return cat


def create_category(library_id: int, data: dict) -> dict:
    name = (data.get("name") or "").strip()
    prompts = [p.strip() for p in (data.get("prompts") or []) if str(p).strip()]
    if not name:
        raise ValueError("Category name is required")
    if not prompts:
        raise ValueError("Add at least one descriptive prompt")
    slug = slugify(name)
    existing = db.q1("SELECT id FROM categories WHERE library_id=? AND slug=?", (library_id, slug))
    if existing:
        raise ValueError("A category with that name already exists")
    cat_id = db.ex(
        """INSERT INTO categories (library_id, name, slug, icon, color, prompts_json,
           negative_prompts_json, threshold, margin)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (
            library_id, name, slug, data.get("icon") or "sparkles", data.get("color") or "#3E7CB1",
            db.dumps(prompts), db.dumps(data.get("negative_prompts") or []),
            float(data.get("threshold", 0.10)), float(data.get("margin", 0.015)),
        ),
    )
    try:
        ensure_category_embeddings(cat_id)
        apply_categories(library_id, [cat_id])
    except Exception as exc:
        log.warning("could not embed/apply new category %s: %s", cat_id, exc)
    log.info("Created category #%d '%s' in library #%d (%d prompt(s))", cat_id, name, library_id, len(prompts))
    return get_category(cat_id)


def update_category(category_id: int, data: dict) -> dict:
    cat = db.q1("SELECT * FROM categories WHERE id=?", (category_id,))
    if not cat:
        raise ValueError("Category not found")
    fields = {}
    for key in ("name", "icon", "color", "threshold", "margin", "enabled"):
        if key in data and data[key] is not None:
            fields[key] = data[key]
    if "prompts" in data and data["prompts"] is not None:
        prompts = [p.strip() for p in data["prompts"] if str(p).strip()]
        if not prompts:
            raise ValueError("Add at least one descriptive prompt")
        fields["prompts_json"] = db.dumps(prompts)
        fields["text_embedding"] = None
        fields["negative_embedding"] = None
    if "negative_prompts" in data and data["negative_prompts"] is not None:
        fields["negative_prompts_json"] = db.dumps([p.strip() for p in data["negative_prompts"] if str(p).strip()])
        fields["negative_embedding"] = None
    if "name" in fields:
        fields["slug"] = slugify(fields["name"])
        dup = db.q1(
            "SELECT id FROM categories WHERE library_id=? AND slug=? AND id!=?",
            (cat["library_id"], fields["slug"], category_id),
        )
        if dup:
            raise ValueError("A category with that name already exists")
    if fields:
        assignments = ", ".join(f"{k}=?" for k in fields)
        db.ex(f"UPDATE categories SET {assignments} WHERE id=?", list(fields.values()) + [category_id])
        if int(fields.get("enabled", cat["enabled"])):
            ensure_category_embeddings(category_id)
            apply_categories(cat["library_id"], [category_id])
        else:
            db.ex("DELETE FROM photo_tags WHERE category_id=?", (category_id,))
        log.info("Updated category #%d (library=#%d, fields=%s)", category_id, cat["library_id"], list(fields.keys()))
    return get_category(category_id)


def delete_category(category_id: int) -> None:
    db.ex("DELETE FROM categories WHERE id=?", (category_id,))
    log.info("Deleted category #%d", category_id)


def category_photos(category_id: int, limit: int = 60) -> list[int]:
    return [
        r["photo_id"] for r in db.q(
            """SELECT pt.photo_id FROM photo_tags pt JOIN photos p ON p.id=pt.photo_id
               WHERE pt.category_id=? AND p.is_missing=0 ORDER BY pt.score DESC LIMIT ?""",
            (category_id, limit),
        )
    ]


def category_samples(library_id: int, category_id: int) -> dict:
    cat = get_category(category_id)
    positives = db.q(
        """SELECT pt.photo_id, pt.score, pt.margin FROM photo_tags pt JOIN photos p ON p.id=pt.photo_id
           WHERE pt.category_id=? AND p.is_missing=0 ORDER BY pt.score DESC LIMIT 24""",
        (category_id,),
    )
    return {"category": cat, "positives": positives, "generic": GENERIC_CLIP_PROMPTS}
