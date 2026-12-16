"""Pydantic request models."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class LibraryCreate(BaseModel):
    name: str | None = None
    root_path: str
    output_dir: str | None = None
    analyze: bool = True
    settings: dict[str, Any] = Field(default_factory=dict)


class LibraryPatch(BaseModel):
    name: str | None = None
    root_path: str | None = None
    output_dir: str | None = None
    settings: dict[str, Any] | None = None


class ResetLibraryRequest(BaseModel):
    scope: str = "analysis"
    clear_people: bool = False


class AnalyzeRequest(BaseModel):
    mode: str = "full"


class PersonCreate(BaseModel):
    name: str
    color: str | None = None
    threshold: float | None = None
    priority: int = 0


class PersonPatch(BaseModel):
    name: str | None = None
    color: str | None = None
    threshold: float | None = None
    notes: str | None = None
    priority: int | None = None
    is_ignored: bool | None = None


class PersonPriorityItem(BaseModel):
    person_id: int
    priority: int


class PeoplePriorityRequest(BaseModel):
    items: list[PersonPriorityItem]


class PersonAvatarSet(BaseModel):
    face_id: int | None = None
    ref_id: int | None = None


class MergePeople(BaseModel):
    source_id: int
    target_id: int


class FromFaceRef(BaseModel):
    face_id: int


class ClusterAssign(BaseModel):
    cluster_ids: list[int]
    person_id: int | None = None
    new_name: str | None = None
    add_refs: bool = True


class ClusterIgnore(BaseModel):
    cluster_ids: list[int]


class FaceConfirm(BaseModel):
    person_id: int | None = None
    new_name: str | None = None


class FacesConfirm(BaseModel):
    face_ids: list[int]
    person_id: int | None = None
    new_name: str | None = None


class FaceReject(BaseModel):
    face_ids: list[int]


class CategoryCreate(BaseModel):
    name: str
    prompts: list[str]
    negative_prompts: list[str] = Field(default_factory=list)
    color: str | None = None
    icon: str | None = None
    threshold: float = 0.10
    margin: float = 0.015


class CategoryPatch(BaseModel):
    name: str | None = None
    prompts: list[str] | None = None
    negative_prompts: list[str] | None = None
    color: str | None = None
    icon: str | None = None
    threshold: float | None = None
    margin: float | None = None
    enabled: bool | None = None


class CategoryPreview(BaseModel):
    prompts: list[str]
    negative_prompts: list[str] = Field(default_factory=list)
    threshold: float = 0.10
    margin: float = 0.015


class PhotoPatch(BaseModel):
    is_favorite: bool | None = None
    reject_person_id: int | None = None


class TaxonomyNodeCreate(BaseModel):
    name: str
    parent_id: int | None = None
    rule: dict[str, Any]
    priority: int | None = None
    enabled: bool = True
    color: str | None = None
    icon: str | None = None


class TaxonomyNodePatch(BaseModel):
    name: str | None = None
    parent_id: int | None = None
    rule: dict[str, Any] | None = None
    priority: int | None = None
    enabled: bool | None = None
    color: str | None = None
    icon: str | None = None


class TaxonomyReorder(BaseModel):
    node_ids: list[int]


class OrganizeRequest(BaseModel):
    include_duplicates: bool = False


class ImportFolderItem(BaseModel):
    name: str
    preset: str = "unmapped"
    person_ids: list[int] = Field(default_factory=list)
    enabled: bool = True


class ImportFoldersRequest(BaseModel):
    base_dir: str | None = None
    use_in_place: bool = True
    strict_mapped: bool = True
    replace_existing: bool = True
    folders: list[ImportFolderItem]


class PersonFolderAssign(BaseModel):
    node_id: int | None = None
    mode: str = "solo"
    library_id: int | None = None


class DuplicateMoveRequest(BaseModel):
    group_ids: list[int] | None = None


class DuplicateFolderScanRequest(BaseModel):
    folder_path: str
    name: str | None = None


class DuplicateGroupPatch(BaseModel):
    keep_photo_id: int
