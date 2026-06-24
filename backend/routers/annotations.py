"""Router for /api/images/<id>/annotations endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.schemas.annotation import (
    AnnotationData,
    AnnotationSaveRequest,
    AnnotationSaveResponse,
)
from backend.services import annotation_service

router = APIRouter(prefix="/api/images", tags=["annotations"])


@router.get("/{project_id}/{filename}/annotations")
async def get_annotations(project_id: str, filename: str):
    ann = annotation_service.get_annotations(project_id, filename)
    if ann is None:
        return AnnotationData()
    return ann


@router.put("/{project_id}/{filename}/annotations", response_model=AnnotationSaveResponse)
async def save_annotations(
    project_id: str,
    filename: str,
    body: AnnotationSaveRequest,
):
    char_ids = {c.id for c in body.characters}
    for u, v in body.edges:
        if u not in char_ids or v not in char_ids:
            raise HTTPException(
                status_code=422,
                detail=f"Edge [{u},{v}] references non-existent character ID",
            )
    for chain in body.chains:
        for idx in chain:
            if idx not in char_ids:
                raise HTTPException(
                    status_code=422,
                    detail=f"Chain references non-existent character ID {idx}",
                )

    data = AnnotationData(
        pre_annotated=True,
        user_modified=True,
        characters=body.characters,
        edges=body.edges,
        chains=body.chains,
    )

    try:
        result = annotation_service.save_annotations(project_id, filename, data)
        return result
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
