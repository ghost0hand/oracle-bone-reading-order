"""Project CRUD operations: create, list, delete projects."""
from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from backend.config import (
    get_project_dir, get_images_dir, get_thumbnails_dir, get_annotations_path, projects_dir,
)
from backend.schemas.annotation import ProjectAnnotations, ImageAnnotationEntry
from backend.schemas.project import ProjectSummary, ImageInfo


def _generate_id() -> str:
    return uuid.uuid4().hex[:12]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_annotations(project_id: str) -> ProjectAnnotations:
    path = get_annotations_path(project_id)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return ProjectAnnotations(**data)
        except (json.JSONDecodeError, Exception) as e:
            print(f"[WARN] Failed to load annotations.json for {project_id}: {e}")
            # Backup the corrupt file
            backup = str(path) + ".bak"
            try: os.replace(path, backup)
            except: pass

    # If no annotations.json, rebuild from disk images
    ann = ProjectAnnotations(project_id=project_id, project_name=project_id, created_at=_now_iso(), images={})
    _repair_from_disk(project_id, ann)
    return ann


def _repair_from_disk(project_id: str, ann: ProjectAnnotations) -> None:
    """Rebuild image list from files on disk."""
    images_dir = get_images_dir(project_id)
    if not images_dir.exists():
        return
    for f in sorted(images_dir.iterdir()):
        if f.is_file() and f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'):
            if f.name not in ann.images:
                ann.images[f.name] = ImageAnnotationEntry()
    if ann.images:
        _save_annotations(project_id, ann)


def _save_annotations(project_id: str, data: ProjectAnnotations) -> None:
    path = get_annotations_path(project_id)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data.model_dump(), f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def create_project(project_name: str, filenames: List[str], image_data: List[bytes]) -> dict:
    project_id = _generate_id()
    images_dir = get_images_dir(project_id)
    thumbs_dir = get_thumbnails_dir(project_id)

    saved = []
    for fname, data in zip(filenames, image_data):
        safe_name = Path(fname).name
        dest = images_dir / safe_name
        dest.write_bytes(data)
        saved.append(safe_name)
        _generate_thumbnail(dest, thumbs_dir / safe_name)

    annotations = ProjectAnnotations(
        project_id=project_id,
        project_name=project_name,
        created_at=_now_iso(),
        images={fname: ImageAnnotationEntry() for fname in saved},
    )
    _save_annotations(project_id, annotations)

    return {
        "project_id": project_id,
        "project_name": project_name,
        "created_at": annotations.created_at,
        "image_count": len(saved),
    }


def list_projects() -> List[ProjectSummary]:
    root = projects_dir()
    results = []
    for d in sorted(root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        pid = d.name
        ann = _load_annotations(pid)
        image_count = len(ann.images)
        results.append(ProjectSummary(
            project_id=pid,
            project_name=ann.project_name or pid,
            created_at=datetime.fromisoformat(ann.created_at or _now_iso()),
            image_count=image_count,
            last_modified_at=datetime.fromtimestamp(d.stat().st_mtime, tz=timezone.utc),
        ))
    return results


def get_project_images(project_id: str) -> dict:
    ann = _load_annotations(project_id)
    images = []
    for fname, entry in ann.images.items():
        char_count = len(entry.characters) if entry.characters else 0
        images.append(ImageInfo(
            id=fname,
            filename=fname,
            thumbnail_url=f"/api/images/{project_id}/{fname}/thumbnail",
            pre_annotated=entry.pre_annotated,
            user_modified=entry.user_modified,
            char_count=char_count,
        ))
    return {"project_id": project_id, "images": images}


def delete_project(project_id: str) -> bool:
    proj_dir = get_project_dir(project_id)
    if not proj_dir.exists():
        return False
    shutil.rmtree(proj_dir)
    return True


def get_image_file_path(project_id: str, filename: str) -> Optional[Path]:
    p = get_images_dir(project_id) / filename
    return p if p.exists() else None


def get_thumbnail_path(project_id: str, filename: str) -> Optional[Path]:
    t = get_thumbnails_dir(project_id) / filename
    if t.exists():
        return t
    img = get_image_file_path(project_id, filename)
    if img:
        _generate_thumbnail(img, t)
        return t
    return None


def _generate_thumbnail(src: Path, dst: Path, max_size: int = 300) -> None:
    from PIL import Image
    img = Image.open(src).convert("RGB")
    w, h = img.size
    if w > h:
        new_w, new_h = max_size, int(h * max_size / w)
    else:
        new_w, new_h = int(w * max_size / h), max_size
    img.resize((new_w, new_h), Image.LANCZOS).save(dst, "JPEG", quality=85)


def get_image_size(project_id: str, filename: str) -> Optional[tuple]:
    from PIL import Image
    p = get_image_file_path(project_id, filename)
    if p:
        with Image.open(p) as img:
            return img.size
    return None
