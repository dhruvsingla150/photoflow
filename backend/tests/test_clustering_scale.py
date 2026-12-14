"""Bounded clustering for large libraries."""
from __future__ import annotations

import numpy as np

from app import db
from app.services.clustering import cluster_face_embeddings, run_clustering
from app.services.cluster_review import list_clusters


def _synthetic_faces(per_person: int = 200, identities: int = 3, outliers: int = 20) -> np.ndarray:
    rng = np.random.default_rng(42)
    bases = rng.normal(size=(identities, 512)).astype(np.float32)
    bases /= np.linalg.norm(bases, axis=1, keepdims=True)
    vectors = []
    for base in bases:
        noise = rng.normal(scale=0.03, size=(per_person, 512)).astype(np.float32)
        vectors.append(base + noise)
    vectors.append(rng.normal(scale=0.6, size=(outliers, 512)).astype(np.float32))
    out = np.vstack(vectors)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def test_capped_clustering_assigns_compatible_faces():
    embeddings = _synthetic_faces()
    result = cluster_face_embeddings(
        embeddings, eps=0.35, min_samples=3, max_faces=120,
    )
    assert result["capped"] is True
    assert result["sampled_faces"] == 120
    assert result["clustered_faces"] >= 600
    assert result["unassigned_faces"] == len(embeddings) - result["clustered_faces"]
    assert 3 <= len(result["clusters"]) <= 5

    seen: set[int] = set()
    for cluster in result["clusters"]:
        indices = set(cluster["indices"])
        assert len(indices) >= 3
        assert not seen.intersection(indices)
        seen.update(indices)
        assert cluster["medoid_index"] in indices
    assert len(seen) == result["clustered_faces"]


def test_small_clustering_uses_full_sample():
    embeddings = _synthetic_faces(per_person=20, identities=3, outliers=3)
    result = cluster_face_embeddings(
        embeddings, eps=0.35, min_samples=3, max_faces=1000,
    )
    assert result["capped"] is False
    assert result["sampled_faces"] == len(embeddings)
    assert result["clustered_faces"] == 60
    assert result["unassigned_faces"] == 3


class _StubCtx:
    def set_band(self, *_args): pass
    def stage(self, *_args): pass
    def set_total(self, *_args): pass
    def progress(self, *_args): pass
    def check_cancel(self): pass


def test_run_clustering_streams_capped_db_and_reports_coverage(make_library, make_image):
    lib_id, root, _ = make_library("StreamingCluster")
    image = make_image(root / "group.jpg")
    photo_id = db.ex(
        """INSERT INTO photos (library_id, path, rel_path, filename, ext, size, mtime)
           VALUES (?,?,?,?,?,?,?)""",
        (lib_id, str(image), image.name, image.name, ".jpg", 1000, 1.0),
    )
    db.ex(
        "UPDATE libraries SET settings_json=? WHERE id=?",
        (db.dumps({"cluster_eps": 0.35, "cluster_min_samples": 3, "cluster_max_faces": 30}), lib_id),
    )
    embeddings = _synthetic_faces(per_person=25, identities=2, outliers=5)
    db.ex_many(
        """INSERT INTO faces (photo_id, x1, y1, x2, y2, det_score, quality, size_px, embedding, match_status)
           VALUES (?, 0, 0, 100, 100, 0.9, 0.9, 100, ?, 'unassigned')""",
        [(photo_id, vec.astype(np.float32).tobytes()) for vec in embeddings],
    )

    summary = run_clustering(_StubCtx(), lib_id)
    assert summary["capped"] is True
    assert summary["sampled_faces"] == 30
    assert summary["clusters"] == 2
    assert summary["faces"] == 50
    assert summary["unassigned_faces"] == 5

    queue = list_clusters(lib_id)
    assert queue["total"] == 2
    assert queue["coverage"]["quality_faces"] == 55
    assert queue["coverage"]["clustered_faces"] == 50
    assert queue["coverage"]["unclustered_faces"] == 5
    assert queue["coverage"]["capped"] is True
