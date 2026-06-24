"""Schemas for character search."""
from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class CharacterResult(BaseModel):
    id: str  # e.g. "p8w7ujqanz"
    codepoint: str  # Unicode character, e.g. "日"
    lidings: List[str] = Field(default_factory=list)  # transcription variants


class CharacterSearchResponse(BaseModel):
    results: List[CharacterResult]
    total: int
