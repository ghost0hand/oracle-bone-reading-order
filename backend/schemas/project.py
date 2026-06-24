"""Schemas for project CRUD operations."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class ImageInfo(BaseModel):
    id: str
    filename: str
    thumbnail_url: str
    pre_annotated: bool = False
    user_modified: bool = False
    char_count: int = 0


class ProjectCreate(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=200)


class ProjectSummary(BaseModel):
    project_id: str
    project_name: str
    created_at: datetime
    image_count: int
    last_modified_at: Optional[datetime] = None


class ProjectDetail(BaseModel):
    project_id: str
    project_name: str
    created_at: datetime
    images: List[ImageInfo]


class ProjectListResponse(BaseModel):
    projects: List[ProjectSummary]
