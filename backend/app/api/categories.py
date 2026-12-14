"""Semantic category endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..schemas import CategoryCreate, CategoryPatch, CategoryPreview
from ..services.categories import (
    category_photos,
    create_category,
    delete_category,
    get_category,
    list_categories,
    update_category,
)
from ..services.semantics import preview_prompt_scores
from .helpers import get_library

router = APIRouter(prefix="/api", tags=["categories"])


@router.get("/libraries/{library_id}/categories")
def categories(library_id: int):
    get_library(library_id)
    return {"categories": list_categories(library_id)}


@router.post("/libraries/{library_id}/categories")
def create(library_id: int, payload: CategoryCreate):
    get_library(library_id)
    try:
        return create_category(library_id, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.post("/libraries/{library_id}/categories/preview")
def preview(library_id: int, payload: CategoryPreview):
    get_library(library_id)
    result = preview_prompt_scores(
        library_id, payload.prompts, payload.negative_prompts, payload.threshold, payload.margin
    )
    ids = result.get("photo_ids", [])
    if ids:
        from .. import db
        from .helpers import photo_items

        rows = db.q(
            f"SELECT * FROM photos WHERE id IN ({','.join('?' for _ in ids)})",
            ids,
        )
        order = {pid: idx for idx, pid in enumerate(ids)}
        rows.sort(key=lambda r: order.get(r["id"], 0))
        result["items"] = photo_items(library_id, rows)
    else:
        result["items"] = []
    return result


@router.get("/categories/{category_id}")
def category(category_id: int):
    try:
        return get_category(category_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc))


@router.patch("/categories/{category_id}")
def patch(category_id: int, payload: CategoryPatch):
    try:
        return update_category(category_id, payload.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.delete("/categories/{category_id}")
def remove(category_id: int):
    delete_category(category_id)
    return {"ok": True}


@router.get("/categories/{category_id}/photos")
def photos(category_id: int, limit: int = 60):
    from .. import db
    from .helpers import photo_items

    cat = get_category(category_id)
    ids = category_photos(category_id, limit=min(200, limit))
    if not ids:
        return {"items": []}
    rows = db.q(f"SELECT * FROM photos WHERE id IN ({','.join('?' for _ in ids)})", ids)
    order = {pid: i for i, pid in enumerate(ids)}
    rows.sort(key=lambda r: order.get(r["id"], 0))
    return {"items": photo_items(cat["library_id"], rows)}
