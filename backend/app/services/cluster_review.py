"""Cluster review queue helpers."""
from __future__ import annotations

from .. import db
from .scanner import library_settings


def _suggestion(cluster_id: int) -> dict | None:
    rows = db.q(
        """SELECT f.person_id, COUNT(*) AS n, AVG(f.quality) AS q, pe.name, pe.color
           FROM cluster_faces cf JOIN faces f ON f.id=cf.face_id
           LEFT JOIN people pe ON pe.id=f.person_id
           WHERE cf.cluster_id=? AND f.match_status IN ('auto','confirmed') AND f.person_id IS NOT NULL
           GROUP BY f.person_id ORDER BY n DESC LIMIT 1""",
        (cluster_id,),
    )
    if not rows:
        return None
    row = rows[0]
    total = db.scalar("SELECT COUNT(*) FROM cluster_faces WHERE cluster_id=?", (cluster_id,), default=1)
    ratio = row["n"] / max(1, total)
    if ratio >= 0.6 and row["name"]:
        return {"person_id": row["person_id"], "name": row["name"], "color": row["color"], "ratio": round(ratio, 2)}
    return None


def list_clusters(library_id: int, status: str = "open", limit: int = 40, offset: int = 0) -> dict:
    if status == "open":
        where = (
            "c.status='unreviewed' AND ("
            "SELECT COUNT(*) FROM cluster_faces cf JOIN faces f ON f.id=cf.face_id "
            "WHERE cf.cluster_id=c.id AND f.match_status IN ('unassigned','review')"
            ") >= 2"
        )
        params: list = [library_id]
    elif status == "ignored":
        where = "c.status='ignored'"
        params = [library_id]
    elif status == "named":
        where = "c.status='named'"
        params = [library_id]
    else:
        where = "1=1"
        params = [library_id]
    total = db.scalar(
        f"SELECT COUNT(*) FROM clusters c WHERE c.library_id=? AND {where}", params, default=0
    )
    clusters = db.q(
        f"""SELECT c.*, COALESCE(pe.priority, 0) AS person_priority
            FROM clusters c
            LEFT JOIN people pe ON pe.id=c.suggested_person_id
            WHERE c.library_id=? AND {where}
            ORDER BY person_priority DESC, c.size DESC, c.id LIMIT ? OFFSET ?""",
        params + [limit, offset],
    )
    for cluster in clusters:
        cluster.pop("centroid", None)
        cluster.pop("person_priority", None)
        faces = db.q(
            """SELECT f.id, f.quality, f.person_id, f.match_status, f.crop_path
               FROM cluster_faces cf JOIN faces f ON f.id=cf.face_id
               WHERE cf.cluster_id=? ORDER BY f.quality DESC LIMIT 8""",
            (cluster["id"],),
        )
        cluster["face_ids"] = [f["id"] for f in faces]
        cluster["suggestion"] = _suggestion(cluster["id"])
    settings = library_settings(library_id)
    cap = max(1, int(settings.get("cluster_max_faces", 8000)))
    quality_faces = db.scalar(
        """SELECT COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id
           WHERE p.library_id=? AND p.is_missing=0 AND f.quality>=0.42
           AND f.det_score>=0.55 AND f.size_px>=28""",
        (library_id,), default=0,
    )
    clustered_faces = db.scalar(
        """SELECT COUNT(DISTINCT cf.face_id) FROM cluster_faces cf
           JOIN clusters c ON c.id=cf.cluster_id WHERE c.library_id=?""",
        (library_id,), default=0,
    )
    coverage = {
        "quality_faces": quality_faces,
        "clustered_faces": clustered_faces,
        "unclustered_faces": max(0, quality_faces - clustered_faces),
        "cap": cap,
        "capped": quality_faces > cap,
    }
    return {"clusters": clusters, "total": total, "coverage": coverage}


def cluster_detail(cluster_id: int) -> dict:
    cluster = db.q1("SELECT * FROM clusters WHERE id=?", (cluster_id,))
    if not cluster:
        raise ValueError("Cluster not found")
    cluster.pop("centroid", None)
    faces = db.q(
        """SELECT f.id, f.photo_id, f.quality, f.det_score, f.person_id, f.match_status, f.x1, f.y1, f.x2, f.y2,
                  p.filename, p.taken_at, p.thumb_512, p.thumb_128
           FROM cluster_faces cf JOIN faces f ON f.id=cf.face_id JOIN photos p ON p.id=f.photo_id
           WHERE cf.cluster_id=? ORDER BY f.quality DESC""",
        (cluster_id,),
    )
    cluster["faces"] = faces
    cluster["suggestion"] = _suggestion(cluster_id)
    return cluster
