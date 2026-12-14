"""Tests for library CRUD, filesystem picker, and semantic category score ordering."""
from __future__ import annotations

import numpy as np

from app import db
from app.services import categories as cat_service
from app.services import semantics


class _FakeClipEngine:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            low = t.lower()
            if "beach" in low or "ocean" in low:
                v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "food" in low:
                v = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            else:
                v = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            out.append(v)
        return np.stack(out)


def test_category_scoring_preview_order_and_disable(client, make_library, make_image, monkeypatch):
    lib_id, root, _ = make_library("Categories")
    monkeypatch.setattr(semantics, "get_clip_engine", lambda: _FakeClipEngine())
    monkeypatch.setattr(cat_service, "get_clip_engine", lambda: _FakeClipEngine(), raising=False)

    p1 = make_image(root / "low_beach.jpg")
    p2 = make_image(root / "high_beach.jpg")
    p3 = make_image(root / "food.jpg")

    def ins(path, vec):
        v = np.asarray(vec, dtype=np.float32)
        v = (v / np.linalg.norm(v)).astype(np.float16).tobytes()
        return db.ex(
            """INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime,
               clip_embedding, clip_model, clip_analyzed) VALUES (?,?,?,?,?,?,?,?,?,1)""",
            (lib_id, str(path), path.name, path.name, ".jpg", 500, 1.0, v, semantics.CLIP_MODEL_NAME),
        )

    id_low = ins(p1, [0.55, 0.0, 0.1, 0.83])
    id_high = ins(p2, [0.98, 0.0, 0.05, 0.19])
    id_food = ins(p3, [0.05, 0.99, 0.05, 0.05])

    # Preview returns matches sorted by score descending (high_beach BEFORE low_beach)
    prev = client.post(
        f"/api/libraries/{lib_id}/categories/preview",
        json={"prompts": ["a photo of the beach"], "negative_prompts": [], "threshold": 0.4, "margin": 0.05},
    )
    assert prev.status_code == 200
    body = prev.json()
    assert body["count"] == 2
    assert body["photo_ids"] == [id_high, id_low]
    assert [item["id"] for item in body["items"]] == [id_high, id_low]

    # Create category applies tags immediately
    created = client.post(
        f"/api/libraries/{lib_id}/categories",
        json={"name": "Beach", "prompts": ["a photo of the beach"], "threshold": 0.4, "margin": 0.05},
    )
    assert created.status_code == 200
    cat_id = created.json()["id"]
    assert created.json()["count"] == 2

    photos_resp = client.get(f"/api/categories/{cat_id}/photos")
    assert [item["id"] for item in photos_resp.json()["items"]] == [id_high, id_low]
    assert id_food not in photos_resp.json()["items"]

    # Disabling category removes photo_tags cleanly
    patched = client.patch(f"/api/categories/{cat_id}", json={"enabled": False})
    assert patched.status_code == 200
    assert patched.json()["count"] == 0


def test_library_create_list_patch_delete_and_fs_dirs(client, tmp_path):
    photos_dir = tmp_path / "trip"
    sub = photos_dir / "day1"
    sub.mkdir(parents=True)

    fs_resp = client.get("/api/fs/dirs", params={"path": str(photos_dir)})
    assert fs_resp.status_code == 200
    assert any(entry["name"] == "day1" for entry in fs_resp.json()["entries"])

    create_resp = client.post(
        "/api/libraries",
        json={"name": "Trip", "root_path": str(photos_dir), "analyze": False},
    )
    assert create_resp.status_code == 200
    lib_id = create_resp.json()["library"]["id"]

    # Duplicate root_path rejected with 409
    dup_resp = client.post(
        "/api/libraries",
        json={"name": "Trip 2", "root_path": str(photos_dir), "analyze": False},
    )
    assert dup_resp.status_code == 409

    # Patch library name and settings
    patch_resp = client.patch(
        f"/api/libraries/{lib_id}",
        json={"name": "Thailand 2026", "settings": {"match_threshold": 0.42}},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["library"]["name"] == "Thailand 2026"
    assert patch_resp.json()["library"]["settings"]["match_threshold"] == 0.42

    # Delete library leaves files on disk untouched
    del_resp = client.delete(f"/api/libraries/{lib_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["files_untouched"] is True
    assert photos_dir.exists()
