"""Schemas for annotation data."""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class CharacterAnnotation(BaseModel):
    id: int = Field(..., ge=0)
    bbox: List[float] = Field(..., min_length=4, max_length=4)  # [x, y, w, h]
    category: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    chain_id: int = Field(default=0, ge=0)
    order_in_chain: int = Field(default=0, ge=0)
    is_head: bool = False

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, v: List[float]) -> List[float]:
        if v[2] <= 0 or v[3] <= 0:
            raise ValueError("bbox width and height must be positive")
        return v


class AnnotationData(BaseModel):
    pre_annotated: bool = False
    user_modified: bool = False
    characters: List[CharacterAnnotation] = Field(default_factory=list)
    edges: List[List[int]] = Field(default_factory=list)  # [[src, tgt], ...]
    chains: List[List[int]] = Field(default_factory=list)  # [[idx1, idx2, ...], ...]


class AnnotationSaveRequest(BaseModel):
    characters: List[CharacterAnnotation]
    edges: List[List[int]]
    chains: List[List[int]]


class AnnotationSaveResponse(BaseModel):
    status: str  # "saved"
    version: int
    user_modified: bool


class ImageAnnotationEntry(BaseModel):
    """Per-image entry inside annotations.json"""
    pre_annotated: bool = False
    user_modified: bool = False
    characters: List[CharacterAnnotation] = Field(default_factory=list)
    edges: List[List[int]] = Field(default_factory=list)
    chains: List[List[int]] = Field(default_factory=list)


class ProjectAnnotations(BaseModel):
    """Top-level annotations.json structure"""
    project_id: str
    project_name: str = ""
    created_at: str = ""
    images: Dict[str, ImageAnnotationEntry] = Field(default_factory=dict)
