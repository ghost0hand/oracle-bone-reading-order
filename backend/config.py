"""
Configuration for the annotation tool backend.
All paths are resolved relative to the project root.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional


# ---- Project root detection ----
# backend/ is inside the project root (workflow_pipeline/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_project_root() -> Path:
    return _PROJECT_ROOT


# ---- Path configuration for importing existing modules ----
# The existing code relies on "split-seq-yolo" being on sys.path.
# We handle this at import time rather than module level.
_IMPORT_PATHS_CONFIGURED = False


def ensure_import_paths() -> None:
    """Ensure sys.path includes directories needed by existing modules."""
    global _IMPORT_PATHS_CONFIGURED
    if _IMPORT_PATHS_CONFIGURED:
        return

    # The rubbingdet module may need split-seq-yolo on the path
    split_seq_yolo = _PROJECT_ROOT / "split-seq-yolo"
    if split_seq_yolo.exists() and str(split_seq_yolo) not in sys.path:
        sys.path.append(str(split_seq_yolo))

    # Also ensure the project root itself is importable
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

    _IMPORT_PATHS_CONFIGURED = True


# ---- Model paths ----
# Default paths for the pre-annotation pipeline. Override via environment variables.

DEFAULT_DATA_JSON = str(_PROJECT_ROOT / "data.json")
DEFAULT_ZITOU_JSON = str(_PROJECT_ROOT / "字头.json")

# GNN checkpoint paths — adjust to your best model
DEFAULT_CHECKPOINT = os.environ.get(
    "ANNOTATION_CHECKPOINT",
    str(_PROJECT_ROOT / "v5m_ablation_v5_modules_full" / "checkpoints" / "model_200.pth"),
)
DEFAULT_CONFIG = os.environ.get(
    "ANNOTATION_CONFIG",
    str(_PROJECT_ROOT / "v5m_ablation_v5_modules_full" / "logs" / "config.json"),
)

DEFAULT_MODEL_NAME = os.environ.get("ANNOTATION_MODEL_NAME", "v5")
# ---- Auto-detect CUDA ----
import torch as _torch
_DEFAULT_DEVICE = "cuda:0" if _torch.cuda.is_available() else "cpu"
DEFAULT_DEVICE = os.environ.get("ANNOTATION_DEVICE", _DEFAULT_DEVICE)
print(f"[config] Auto-detected device: {DEFAULT_DEVICE} (CUDA available: {_torch.cuda.is_available()})")

# Detection thresholds
DEFAULT_DET_CONF = float(os.environ.get("ANNOTATION_DET_CONF", "0.2"))

# Decode parameters
DEFAULT_TOP_K = int(os.environ.get("ANNOTATION_TOPK", "10"))
DEFAULT_DECODE_BETA = float(os.environ.get("ANNOTATION_DECODE_BETA", "0.0"))
DEFAULT_DECODE_GAMMA = float(os.environ.get("ANNOTATION_DECODE_GAMMA", "0.5"))
DEFAULT_DECODE_MODE = os.environ.get("ANNOTATION_DECODE_MODE", "beam")
DEFAULT_DECODE_BEAM_WIDTH = int(os.environ.get("ANNOTATION_DECODE_BEAM_WIDTH", "8"))
DEFAULT_DECODE_BEAM_MAX_CANDIDATES = int(os.environ.get("ANNOTATION_DECODE_BEAM_MAX_CANDIDATES", "32"))


# ---- Server settings ----
HOST = os.environ.get("ANNOTATION_HOST", "0.0.0.0")
PORT = int(os.environ.get("ANNOTATION_PORT", "8000"))

# Storage root for user projects
PROJECTS_ROOT = _PROJECT_ROOT / "backend" / "projects"

# Thumbnail settings
THUMBNAIL_MAX_SIZE = 300  # pixels on longest side

# File upload limits
MAX_UPLOAD_SIZE = 100 * 1024 * 1024  # 100 MB per file
MAX_FILES_PER_PROJECT = 500


# ---- Derived paths ----
def projects_dir() -> Path:
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    return PROJECTS_ROOT


def get_project_dir(project_id: str) -> Path:
    return projects_dir() / project_id


def get_images_dir(project_id: str) -> Path:
    d = get_project_dir(project_id) / "images"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_thumbnails_dir(project_id: str) -> Path:
    d = get_project_dir(project_id) / "thumbnails"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_annotations_path(project_id: str) -> Path:
    return get_project_dir(project_id) / "annotations.json"
