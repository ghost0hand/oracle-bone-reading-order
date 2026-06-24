"""Router for /api/tasks and pre-annotation endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.schemas.task import PreannotateRequest, TaskStatus
from backend.services.preannotation_service import get_task, run_preannotation

router = APIRouter(prefix="/api", tags=["tasks"])


@router.post("/projects/{project_id}/preannotate", status_code=202)
async def start_preannotation(project_id: str, body: PreannotateRequest):
    try:
        task_id = run_preannotation(
            project_id=project_id,
            image_ids=body.image_ids,
            model_name=body.model_name,
            det_conf=body.det_conf,
            decode_mode=body.decode_mode,
            decode_beam_width=body.decode_beam_width,
            decode_beta=body.decode_beta,
            decode_gamma=body.decode_gamma,
            topk=body.topk,
        )
        return get_task(task_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/tasks/{task_id}", response_model=TaskStatus)
async def poll_task(task_id: str):
    task = get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return task
