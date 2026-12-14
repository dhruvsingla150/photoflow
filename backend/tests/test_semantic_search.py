"""Semantic free-text gallery search."""
from __future__ import annotations

import numpy as np

from app import db
from app.services import semantics


class _FakeSearchClip:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        out = []
        for text in texts:
            low = text.lower()
            if "beach" in low or "ocean" in low:
                vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "food" in low:
                vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            else:
                vec = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            out.append(vec / np.linalg.norm(vec))
        return np.stack(out)


def _insert_photo(
    lib_id: int,
    path,
    vec,
    favorite: bool = False,
    size: int = 500,
    taken_at: str | None = None,
    person_id: int | None = None,
) -> int:
    arr = np.asarray(vec, dtype=np.float32)
    arr = (arr / np.linalg.norm(arr)).astype(np.float16).tobytes()
    photo_id = db.ex(
        """INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime,
           taken_at, is_favorite, recognized_count, clip_embedding, clip_model, clip_analyzed)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,1)""",
        (lib_id, str(path), path.name, path.name, ".jpg", size, 1.0,
         taken_at, 1 if favorite else 0, 1 if person_id else 0, arr, semantics.CLIP_MODEL_NAME),
    )
    if person_id is not None:
        db.ex(
            "INSERT INTO photo_people (photo_id, person_id, score, face_count) VALUES (?,?,?,1)",
            (photo_id, person_id, 0.9),
        )
    return photo_id


def test_semantic_search_ranks_paginates_and_combines_filters(
    client, make_library, make_image, monkeypatch,
):
    lib_id, root, _ = make_library("SemanticSearch")
    monkeypatch.setattr(semantics, "get_clip_engine", lambda: _FakeSearchClip())
    semantics._QUERY_CACHE.clear()
    person_id = db.ex("INSERT INTO people (library_id, name, color) VALUES (?,?,?)", (lib_id, "Me", "#E4572E"))

    beach = make_image(root / "beach.jpg")
    close_beach = make_image(root / "beach_rocks.jpg")
    later_beach = make_image(root / "beach_later.jpg")
    food = make_image(root / "food.jpg")
    id_beach = _insert_photo(
        lib_id, beach, [1, 0, 0, 0], favorite=True, size=1200,
        taken_at="2025-05-10T18:30:00", person_id=person_id,
    )
    id_close = _insert_photo(
        lib_id, close_beach, [0.86, 0.0, 0.51, 0.0], size=800,
        taken_at="2025-05-09T10:00:00", person_id=person_id,
    )
    id_later = _insert_photo(
        lib_id, later_beach, [0.95, 0.0, 0.31, 0.0], favorite=True, size=900,
        taken_at="2025-06-01T12:00:00",
    )
    id_food = _insert_photo(lib_id, food, [0, 1, 0, 0], size=400, taken_at="2025-05-10T12:00:00")

    resp = client.get(
        f"/api/libraries/{lib_id}/photos",
        params={"semantic_query": "a beach at sunset", "semantic_min_score": 0.5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert body["total_bytes"] == 2900
    assert [item["id"] for item in body["items"]] == [id_beach, id_later, id_close]
    assert body["items"][0]["semantic_score"] == 1.0
    assert body["semantic_search"]["analyzed"] == 4
    assert body["semantic_search"]["matched"] == 3

    page2 = client.get(
        f"/api/libraries/{lib_id}/photos",
        params={"semantic_query": "a beach at sunset", "semantic_min_score": 0.5, "page_size": 1, "page": 2},
    ).json()
    assert [item["id"] for item in page2["items"]] == [id_later]
    assert page2["pages"] == 3

    combined = client.get(
        f"/api/libraries/{lib_id}/photos",
        params={
            "semantic_query": "a beach at sunset",
            "album": "favorites",
            "person_id": person_id,
            "start": "2025-05-10",
            "end": "2025-05-10",
        },
    ).json()
    assert [item["id"] for item in combined["items"]] == [id_beach]

    date_filtered = client.get(
        f"/api/libraries/{lib_id}/photos",
        params={
            "semantic_query": "a beach at sunset",
            "person_id": person_id,
            "start": "2025-05-09",
            "end": "2025-05-10",
        },
    ).json()
    assert [item["id"] for item in date_filtered["items"]] == [id_beach, id_close]

    unrelated = client.get(
        f"/api/libraries/{lib_id}/photos",
        params={"semantic_query": "a beach at sunset", "semantic_min_score": 1.1},
    ).json()
    assert unrelated["total"] == 0
    assert unrelated["items"] == []
    assert id_food not in [item["id"] for item in body["items"]]


def test_semantic_search_without_embeddings_returns_empty(
    client, make_library, make_image, monkeypatch,
):
    lib_id, root, _ = make_library("SemanticEmpty")
    monkeypatch.setattr(semantics, "get_clip_engine", lambda: _FakeSearchClip())
    semantics._QUERY_CACHE.clear()
    image = make_image(root / "plain.jpg")
    db.ex(
        """INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime)
           VALUES (?,?,?,?,?,?,?)""",
        (lib_id, str(image), image.name, image.name, ".jpg", 500, 1.0),
    )
    body = client.get(
        f"/api/libraries/{lib_id}/photos",
        params={"semantic_query": "a beach"},
    ).json()
    assert body["total"] == 0
    assert body["semantic_search"]["analyzed"] == 0


def test_rank_photo_embeddings_handles_dimension_mismatch(monkeypatch):
    monkeypatch.setattr(semantics, "get_clip_engine", lambda: _FakeSearchClip())
    semantics._QUERY_CACHE.clear()
    rows = [
        {"id": 1, "clip_embedding": np.ones(3, dtype=np.float16).tobytes()},
        {"id": 2, "clip_embedding": None},
    ]
    ranked, analyzed = semantics.rank_photo_embeddings(rows, "beach")
    assert analyzed == 1
    assert ranked == []
