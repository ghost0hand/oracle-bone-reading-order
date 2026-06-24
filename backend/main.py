"""
FastAPI application entry point for the Oracle Bone Annotation Tool.

Usage:
    # From project root:
    python -m backend.main

    # From backend/ directory:
    python main.py

    # With uvicorn:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `backend.xxx` imports work
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import HOST, PORT, ensure_import_paths, projects_dir
from backend.routers import projects, images, annotations, characters, tasks


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown events."""
    ensure_import_paths()
    projects_dir()
    yield


app = FastAPI(
    title="Oracle Bone Annotation Tool",
    description="Backend API for annotating oracle bone rubbing reading order",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(projects.router)
app.include_router(images.router)
app.include_router(annotations.router)
app.include_router(characters.router)
app.include_router(tasks.router)


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "service": "oracle-annotation-backend"}


if __name__ == "__main__":
    import uvicorn
    ensure_import_paths()
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)
