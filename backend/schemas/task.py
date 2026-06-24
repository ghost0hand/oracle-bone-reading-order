"""Schemas for async pre-annotation tasks."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class PreannotateRequest(BaseModel):
    image_ids: Optional[List[str]] = None  # None = all non-annotated
    model_name: str = "v5"
    det_conf: float = 0.2
    decode_mode: str = "beam"
    decode_beam_width: int = 8
    decode_beta: float = 0.0
    decode_gamma: float = 0.5
    topk: int = 10


class TaskStatus(BaseModel):
    task_id: str
    project_id: str
    status: str  # "pending" | "running" | "completed" | "failed"
    total_images: int
    completed: int
    errors: List[Dict[str, str]] = Field(default_factory=list)
    created_at: str = ""
    finished_at: Optional[str] = None

    @field_validator("created_at", "finished_at", mode="before")
    @classmethod
    def coerce_timestamp(cls, v):
        """Coerce float timestamps to ISO strings."""
        if v is None:
            return None
        if isinstance(v, (int, float)):
            from datetime import datetime, timezone
            return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()
        return str(v)
