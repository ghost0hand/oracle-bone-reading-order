"""Router for /api/characters endpoint."""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from backend.schemas.character import CharacterSearchResponse
from backend.services import character_service

router = APIRouter(prefix="/api/characters", tags=["characters"])


class ResolveRequest(BaseModel):
    categories: List[str]


@router.get("/search", response_model=CharacterSearchResponse)
async def search_characters(q: str = Query(..., min_length=1)):
    results = character_service.search_characters(q)
    return CharacterSearchResponse(results=results, total=len(results))


@router.post("/resolve")
async def resolve_characters(body: ResolveRequest):
    """Batch resolve category strings to display characters.

    Accepts a list of category strings (which may be YOLO class names or
    字头.json IDs) and returns a mapping to display forms.
    """
    mapping = character_service.resolve_categories(body.categories)
    return {"mapping": mapping}


@router.get("/{char_id}")
async def get_character(char_id: str):
    info = character_service.get_character_info(char_id)
    if info is None:
        raise HTTPException(status_code=404, detail="Character not found")
    return info
