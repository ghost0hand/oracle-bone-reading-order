"""Schemas for image operations."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from pydantic import BaseModel

if TYPE_CHECKING:
    from backend.schemas.annotation import AnnotationData


class ImageMetadata(BaseModel):
    id: str
    filename: str
    width: int
    height: int
    url: str
    thumbnail_url: str


class ImageWithAnnotations(BaseModel):
    image: ImageMetadata
    annotations: Optional["AnnotationData"] = None


# Resolve forward reference — must be called after AnnotationData is importable
from backend.schemas.annotation import AnnotationData  # noqa: E402
ImageWithAnnotations.model_rebuild()
