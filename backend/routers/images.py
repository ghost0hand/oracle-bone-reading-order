"""Router for /api/images endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.schemas.image import ImageWithAnnotations, ImageMetadata
from backend.services import project_service, annotation_service

router = APIRouter(prefix="/api/images", tags=["images"])


@router.get("/{project_id}/{filename}")
async def get_image_with_annotations(project_id: str, filename: str):
    img_path = project_service.get_image_file_path(project_id, filename)
    if img_path is None:
        raise HTTPException(status_code=404, detail="Image not found")

    size = project_service.get_image_size(project_id, filename)
    width, height = size if size else (0, 0)

    image = ImageMetadata(
        id=filename,
        filename=filename,
        width=width,
        height=height,
        url=f"/api/images/{project_id}/{filename}/file",
        thumbnail_url=f"/api/images/{project_id}/{filename}/thumbnail",
    )

    annotations = annotation_service.get_annotations(project_id, filename)
    return ImageWithAnnotations(image=image, annotations=annotations)


@router.get("/{project_id}/{filename}/file")
async def get_image_file(project_id: str, filename: str):
    img_path = project_service.get_image_file_path(project_id, filename)
    if img_path is None:
        raise HTTPException(status_code=404, detail="Image not found")

    ext = img_path.suffix.lower()
    media_type_map = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".bmp": "image/bmp",
        ".gif": "image/gif", ".webp": "image/webp",
    }
    return FileResponse(str(img_path), media_type=media_type_map.get(ext, "image/jpeg"))


@router.get("/{project_id}/{filename}/thumbnail")
async def get_image_thumbnail(project_id: str, filename: str):
    thumb_path = project_service.get_thumbnail_path(project_id, filename)
    if thumb_path is None:
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    return FileResponse(str(thumb_path), media_type="image/jpeg")
