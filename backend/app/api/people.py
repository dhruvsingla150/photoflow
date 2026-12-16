"""People, references and cluster review endpoints."""
from __future__ import annotations

import io
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, ImageOps

from .. import db
from ..services import images as _images  # noqa: F401 - register HEIF opener
from ..schemas import (
    ClusterAssign,
    ClusterIgnore,
    FromFaceRef,
    MergePeople,
    PeoplePriorityRequest,
    PersonAvatarSet,
    PersonCreate,
    PersonFolderAssign,
    PersonPatch,
)
from ..services import cluster_review, taxonomy
from ..services.people_service import (
    add_reference_face,
    add_reference_upload,
    assign_clusters,
    create_person,
    delete_person,
    get_person,
    ignore_clusters,
    list_people,
    list_references,
    merge_people,
    remove_reference,
    schedule_rematch,
    set_people_priorities,
    set_person_avatar,
    update_person,
)
from .helpers import face_item, get_library, photo_items

router = APIRouter(prefix="/api", tags=["people"])
log = logging.getLogger("photoflow.api.people")
Image.MAX_IMAGE_PIXELS = None


@router.get("/libraries/{library_id}/people")
def people(library_id: int):
    get_library(library_id)
    return {"people": list_people(library_id)}


@router.post("/libraries/{library_id}/people")
def create(library_id: int, payload: PersonCreate):
    get_library(library_id)
    person = create_person(library_id, payload.name, payload.color, payload.threshold, payload.priority)
    return person


@router.post("/people/priorities")
def update_people_priorities(payload: PeoplePriorityRequest, library_id: int | None = None):
    if library_id is not None:
        get_library(library_id)
    updated = set_people_priorities(
        [item.model_dump() for item in payload.items],
        library_id=library_id,
    )
    return {"ok": True, "people": updated}


@router.get("/people/{person_id}")
def person_detail(person_id: int, library_id: int | None = None):
    if library_id is not None:
        get_library(library_id)
    try:
        person = get_person(person_id, library_id=library_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    refs = list_references(person_id)
    for ref in refs:
        ref.pop("embedding", None)
        ref["crop_url"] = f"/api/media/ref/{ref['id']}"
        ref.pop("ref_path", None)
    if library_id is not None:
        faces = db.q(
            """SELECT f.*, p.filename FROM faces f JOIN photos p ON p.id=f.photo_id
               WHERE f.person_id=? AND p.library_id=? AND f.match_status IN ('auto','confirmed') AND p.is_missing=0
               ORDER BY f.quality DESC LIMIT 120""",
            (person_id, library_id),
        )
        photos = photo_items(
            library_id,
            db.q(
                """SELECT p.* FROM photos p JOIN photo_people pp ON pp.photo_id=p.id
                   WHERE pp.person_id=? AND p.library_id=? AND p.is_missing=0
                   ORDER BY COALESCE(p.top_face_quality,0) DESC LIMIT 24""",
                (person_id, library_id),
            ),
        )
    else:
        faces = db.q(
            """SELECT f.*, p.filename FROM faces f JOIN photos p ON p.id=f.photo_id
               WHERE f.person_id=? AND f.match_status IN ('auto','confirmed') AND p.is_missing=0
               ORDER BY f.quality DESC LIMIT 120""",
            (person_id,),
        )
        photos = photo_items(
            person.get("library_id") or 0,
            db.q(
                """SELECT p.* FROM photos p JOIN photo_people pp ON pp.photo_id=p.id
                   WHERE pp.person_id=? AND p.is_missing=0
                   ORDER BY COALESCE(p.top_face_quality,0) DESC LIMIT 24""",
                (person_id,),
            ),
        )
    person["refs"] = refs
    person["faces"] = [face_item(f) for f in faces]
    person["photos"] = photos
    return person


@router.patch("/people/{person_id}")
def patch_person(person_id: int, payload: PersonPatch, library_id: int | None = None):
    return update_person(person_id, payload.model_dump(exclude_none=True), library_id=library_id)


@router.delete("/people/{person_id}")
def remove_person(person_id: int, library_id: int | None = None):
    delete_person(person_id, library_id=library_id)
    return {"ok": True}


@router.post("/people/{person_id}/folder")
def set_person_folder(person_id: int, payload: PersonFolderAssign):
    try:
        return taxonomy.assign_person_folder(
            person_id, payload.node_id, payload.mode, library_id=payload.library_id
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/people/{person_id}/avatar")
def update_person_avatar(person_id: int, payload: PersonAvatarSet, library_id: int | None = None):
    try:
        return set_person_avatar(person_id, payload.face_id, payload.ref_id, library_id=library_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/people/merge")
def merge(payload: MergePeople, library_id: int | None = None):
    return merge_people(payload.source_id, payload.target_id, library_id=library_id)


@router.post("/people/{person_id}/refs")
async def upload_refs(
    person_id: int,
    files: list[UploadFile] = File(...),
    library_id: int | None = None,
):
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise HTTPException(404, "Person not found")
    results = []
    errors = []
    for upload in files[:10]:
        data = await upload.read()
        if len(data) > 40 * 1024 * 1024:
            errors.append({"filename": upload.filename, "error": "File too large"})
            continue
        try:
            with Image.open(io.BytesIO(data)) as img:
                transposed = ImageOps.exif_transpose(img) or img
                results.append(add_reference_upload(person_id, transposed.copy()))
        except Exception as exc:
            log.warning("Reference upload failed for person #%d (%s): %s", person_id, upload.filename, exc)
            errors.append({"filename": upload.filename, "error": str(exc)})
    if results:
        schedule_rematch(library_id, all_libraries=True)
    return {"added": results, "errors": errors}


@router.post("/people/{person_id}/refs/from-face")
def add_ref_from_face(person_id: int, payload: FromFaceRef, library_id: int | None = None):
    person = db.q1("SELECT * FROM people WHERE id=?", (person_id,))
    if not person:
        raise HTTPException(404, "Person not found")
    result = add_reference_face(person_id, payload.face_id, is_auto=True)
    if not result:
        raise HTTPException(400, "Could not use that face as a reference")
    face_lib = library_id or db.scalar(
        "SELECT p.library_id FROM faces f JOIN photos p ON p.id=f.photo_id WHERE f.id=?",
        (payload.face_id,),
    )
    schedule_rematch(face_lib, all_libraries=True)
    return result


@router.delete("/people/{person_id}/refs/{ref_id}")
def delete_ref(person_id: int, ref_id: int, library_id: int | None = None):
    return remove_reference(person_id, ref_id, library_id=library_id)


@router.get("/libraries/{library_id}/clusters")
def clusters(library_id: int, status: str = "open", limit: int = 40, offset: int = 0):
    get_library(library_id)
    return cluster_review.list_clusters(library_id, status, limit, offset)


@router.get("/clusters/{cluster_id}")
def cluster_detail(cluster_id: int):
    cluster = cluster_review.cluster_detail(cluster_id)
    for face in cluster["faces"]:
        face["face_url"] = f"/api/media/face/{face['id']}"
    return cluster


@router.post("/clusters/assign")
def assign(cluster_ids_payload: ClusterAssign):
    clusters_rows = db.q(
        f"SELECT library_id FROM clusters WHERE id IN ({','.join('?' for _ in cluster_ids_payload.cluster_ids)})",
        cluster_ids_payload.cluster_ids,
    ) if cluster_ids_payload.cluster_ids else []
    if not clusters_rows:
        raise HTTPException(400, "Select at least one cluster")
    library_id = clusters_rows[0]["library_id"]
    return assign_clusters(
        library_id,
        cluster_ids_payload.cluster_ids,
        cluster_ids_payload.person_id,
        cluster_ids_payload.new_name,
        cluster_ids_payload.add_refs,
    )


@router.post("/clusters/ignore")
def ignore(payload: ClusterIgnore):
    clusters_rows = db.q(
        f"SELECT library_id FROM clusters WHERE id IN ({','.join('?' for _ in payload.cluster_ids)})",
        payload.cluster_ids,
    ) if payload.cluster_ids else []
    if not clusters_rows:
        return {"ok": True}
    ignore_clusters(clusters_rows[0]["library_id"], payload.cluster_ids)
    return {"ok": True}
