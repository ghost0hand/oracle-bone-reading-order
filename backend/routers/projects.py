"""Router for /api/projects endpoints."""
from __future__ import annotations

import json
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from backend.schemas.project import ProjectListResponse, ProjectSummary
from backend.services import project_service

router = APIRouter(prefix="/api/projects", tags=["projects"])


@router.post("", status_code=201)
async def create_project(
    project_name: str = Form(...),
    files: List[UploadFile] = File(...),
):
    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required")
    if len(files) > 500:
        raise HTTPException(status_code=400, detail="Maximum 500 files per project")

    filenames = []
    image_data = []
    for f in files:
        content = await f.read()
        if len(content) > 100 * 1024 * 1024:
            raise HTTPException(status_code=400, detail=f"File {f.filename} exceeds 100MB limit")
        filenames.append(f.filename or "unknown.jpg")
        image_data.append(content)

    result = project_service.create_project(project_name, filenames, image_data)
    return result


@router.get("", response_model=ProjectListResponse)
async def list_projects():
    projects = project_service.list_projects()
    return ProjectListResponse(projects=projects)


@router.delete("/{project_id}")
async def delete_project(project_id: str):
    ok = project_service.delete_project(project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Project not found")
    return {"status": "deleted"}


@router.get("/{project_id}/images")
async def get_project_images(project_id: str):
    try:
        return project_service.get_project_images(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")


@router.get("/{project_id}/export")
async def export_project(project_id: str, fmt: str = Query("raw", alias="format")):
    """Download annotations. format=raw (internal JSON) or format=data (data.json-compatible)."""
    from fastapi.responses import Response
    from backend.services.annotation_service import export_as_data_json

    if fmt == "data":
        data = export_as_data_json(project_id)
        content = json.dumps(data, ensure_ascii=False, indent=2)
        return Response(
            content=content, media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="data_{project_id}.json"'},
        )

    # raw format
    from fastapi.responses import FileResponse
    path = project_service.get_annotations_path(project_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="No annotations found")
    return FileResponse(
        str(path),
        media_type="application/json",
        filename=f"annotations_{project_id}.json",
        headers={"Content-Disposition": f'attachment; filename="annotations_{project_id}.json"'},
    )


@router.get("/{project_id}/search")
async def search_project(project_id: str, q: str = ""):
    """Search for text in annotated chains."""
    from backend.services.annotation_service import search_in_project
    if not q.strip():
        return {"results": [], "query": q}
    results = search_in_project(project_id, q)
    return {"results": results, "query": q}
