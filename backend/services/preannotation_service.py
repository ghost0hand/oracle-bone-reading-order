"""
Pre-annotation service: wraps YOLO (RubbingDet) + GNN model for inference.
Reuses the existing pipeline from visual_pipeline.py without modifying it.
"""
from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from backend.config import (
    ensure_import_paths, DEFAULT_DATA_JSON, DEFAULT_ZITOU_JSON,
    DEFAULT_CHECKPOINT, DEFAULT_CONFIG, DEFAULT_MODEL_NAME, DEFAULT_DEVICE,
    DEFAULT_DET_CONF, DEFAULT_TOP_K, DEFAULT_DECODE_BETA, DEFAULT_DECODE_GAMMA,
    DEFAULT_DECODE_MODE, DEFAULT_DECODE_BEAM_WIDTH, DEFAULT_DECODE_BEAM_MAX_CANDIDATES,
)
from backend.services.annotation_service import save_preannotation_result
from backend.services.project_service import get_image_file_path

_task_store: Dict[str, dict] = {}
_task_lock = threading.Lock()


def _create_task(project_id: str, total: int) -> str:
    task_id = uuid.uuid4().hex[:16]
    with _task_lock:
        _task_store[task_id] = {
            "task_id": task_id,
            "project_id": project_id,
            "status": "pending",
            "total_images": total,
            "completed": 0,
            "errors": [],
            "created_at": time.time(),
            "finished_at": None,
        }
    return task_id


def get_task(task_id: str) -> dict | None:
    with _task_lock:
        return _task_store.get(task_id)


_model_cache: Dict[str, Any] = {}
_model_lock = threading.Lock()


def _get_or_load_models(
    model_name: str, checkpoint_path: str, config_path: str, device: str, det_conf: float,
) -> dict:
    cache_key = f"{model_name}|{checkpoint_path}|{device}|{det_conf}"
    with _model_lock:
        if cache_key in _model_cache:
            return _model_cache[cache_key]

        ensure_import_paths()

        from rubbingdet import RubbingDet
        detector = RubbingDet(device=device, stage1_conf=det_conf)

        from utils.dataset import getLoader
        test_loader, encoder = getLoader(
            json_path=DEFAULT_DATA_JSON, batch_size=1, shuffle=False,
            num_workers=0, mode="test", seed=42, test_size=0.1,
        )

        from model_eval_visual import (
            build_model_from_cfg, load_checkpoint, build_zitou_mapping,
        )
        from model_eval_visual import load_json as _load_json

        user_cfg = _load_json(config_path) if config_path and Path(config_path).exists() else {}
        model = build_model_from_cfg(
            model_name, num_classes=len(encoder.class_to_idx), cfg=user_cfg,
        )
        model = model.to(torch.device(device))
        load_checkpoint(model, checkpoint_path, torch.device(device))
        model.eval()

        idx_to_char = build_zitou_mapping(DEFAULT_ZITOU_JSON, encoder)

        result = {
            "detector": detector, "encoder": encoder,
            "idx_to_char": idx_to_char, "model": model, "device": device,
        }
        _model_cache[cache_key] = result
        return result


def _normalize_boxes_for_gnn(det_boxes_cxcywh: List[List[float]]) -> Tuple[torch.Tensor, torch.Tensor]:
    if not det_boxes_cxcywh:
        return torch.zeros(0, 4), torch.zeros(0, dtype=torch.long)
    bboxes_raw = np.array(det_boxes_cxcywh, dtype=np.float32)
    left_x = bboxes_raw[:, 0] - bboxes_raw[:, 2] / 2.0
    top_y = bboxes_raw[:, 1] - bboxes_raw[:, 3] / 2.0
    min_x_val = float(np.min(left_x))
    min_y_val = float(np.min(top_y))
    mean_h = float(np.mean(bboxes_raw[:, 3]))
    bboxes_norm = torch.tensor(bboxes_raw, dtype=torch.float)
    bboxes_norm[:, 0] = (bboxes_norm[:, 0] - min_x_val) / mean_h
    bboxes_norm[:, 1] = (bboxes_norm[:, 1] - min_y_val) / mean_h
    bboxes_norm[:, 2] = bboxes_norm[:, 2] / mean_h
    bboxes_norm[:, 3] = bboxes_norm[:, 3] / mean_h
    return bboxes_norm, torch.zeros(len(bboxes_norm), dtype=torch.long)


def _run_preannotation_on_image(image_path: Path, models: dict, decode_params: dict) -> dict:
    detector = models["detector"]
    encoder = models["encoder"]
    model = models["model"]
    device = torch.device(models["device"])

    img = Image.open(image_path).convert("RGB")
    det_result = detector.predict(img)
    characters = det_result.get("characters", [])
    if not characters:
        return {"characters": [], "edges": [], "chains": []}

    det_boxes_cxcywh = []
    det_labels_str = []
    for ch in characters:
        x1, y1, x2, y2 = ch["bbox"]
        det_boxes_cxcywh.append([x1 + (x2 - x1) / 2.0, y1 + (y2 - y1) / 2.0, x2 - x1, y2 - y1])
        det_labels_str.append(str(ch.get("class_name", "?")))

    label_ids = [encoder.class_to_idx.get(cls, encoder.get_unk()) for cls in det_labels_str]

    ann_chars = []
    for i, ch in enumerate(characters):
        x1, y1, x2, y2 = ch["bbox"]
        ann_chars.append({
            "id": i,
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            "category": det_labels_str[i] or "?",
            "confidence": round(float(ch.get("confidence", 0.0)), 4),
            "chain_id": 0, "order_in_chain": 0, "is_head": False,
        })

    n = len(det_boxes_cxcywh)
    if n > 0:
        bboxes_norm, batch_ids = _normalize_boxes_for_gnn(det_boxes_cxcywh)
        label_t = torch.tensor(label_ids, dtype=torch.long).to(device)
        bboxes_t = bboxes_norm.to(device)
        batch_t = batch_ids.to(device)

        with torch.no_grad():
            try:
                head_logits, link_logits, mask = model(
                    bboxes_t, label_t, batch_t, topk=decode_params.get("topk", 10),
                )
            except TypeError:
                head_logits, link_logits, mask = model(bboxes_t, label_t, batch_t)

        from model_eval_visual import (
            _decode_with_struct_prior, _edges_to_chains,
            _next_to_edges, _heads_from_edges,
        )

        head_np = head_logits[0][:n].detach().cpu().numpy()
        link_np = link_logits[0][:n, :n + 1].detach().cpu().numpy()
        bbox_np = bboxes_norm[:n].numpy()

        _, corrected_next, _, _ = _decode_with_struct_prior(
            head_logits=head_np, link_logits=link_np, bbox=bbox_np,
            topk=decode_params.get("topk", 10),
            beta=decode_params.get("beta", 0.0),
            gamma=decode_params.get("gamma", 0.5),
            decode_mode=decode_params.get("decode_mode", "beam"),
            beam_width=decode_params.get("beam_width", 8),
            beam_max_candidates=decode_params.get("beam_max_candidates", 32),
            force_single_chain=False,
        )

        eos_idx = n
        pred_edges = _next_to_edges(corrected_next[:n], eos_idx=eos_idx)
        pred_heads = _heads_from_edges(n=n, edges=pred_edges)
        pred_chains = _edges_to_chains(pred_edges, n)

        for chain_idx, chain in enumerate(pred_chains):
            for order, node_id in enumerate(chain):
                if node_id < len(ann_chars):
                    ann_chars[node_id]["chain_id"] = chain_idx
                    ann_chars[node_id]["order_in_chain"] = order
                    ann_chars[node_id]["is_head"] = (order == 0)

        edges_list = [[int(u), int(v)] for u, v in pred_edges]
        chains_list = [[int(idx) for idx in c] for c in pred_chains]
    else:
        edges_list, chains_list = [], []

    return {"characters": ann_chars, "edges": edges_list, "chains": chains_list}


def run_preannotation(
    project_id: str,
    image_ids: Optional[List[str]] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    config_path: str = DEFAULT_CONFIG,
    device: str = DEFAULT_DEVICE,
    det_conf: float = DEFAULT_DET_CONF,
    topk: int = DEFAULT_TOP_K,
    decode_mode: str = DEFAULT_DECODE_MODE,
    decode_beam_width: int = DEFAULT_DECODE_BEAM_WIDTH,
    decode_beta: float = DEFAULT_DECODE_BETA,
    decode_gamma: float = DEFAULT_DECODE_GAMMA,
) -> str:
    if image_ids:
        filenames = image_ids
    else:
        from backend.services.annotation_service import get_unannotated_filenames
        filenames = get_unannotated_filenames(project_id)

    if not filenames:
        raise ValueError("No images to pre-annotate")

    task_id = _create_task(project_id, len(filenames))
    decode_params = {
        "topk": topk, "beta": decode_beta, "gamma": decode_gamma,
        "decode_mode": decode_mode, "beam_width": decode_beam_width,
        "beam_max_candidates": DEFAULT_DECODE_BEAM_MAX_CANDIDATES,
    }

    def _worker():
        try:
            with _task_lock:
                _task_store[task_id]["status"] = "running"
            models = _get_or_load_models(
                model_name, checkpoint_path, config_path, device, det_conf,
            )
            for i, fname in enumerate(filenames):
                try:
                    img_path = get_image_file_path(project_id, fname)
                    if img_path is None:
                        with _task_lock:
                            _task_store[task_id]["errors"].append(
                                {"filename": fname, "error": "Image not found"})
                        continue
                    result = _run_preannotation_on_image(img_path, models, decode_params)
                    save_preannotation_result(
                        project_id, fname,
                        chars=result["characters"],
                        edges=result["edges"],
                        chains=result["chains"],
                    )
                    with _task_lock:
                        _task_store[task_id]["completed"] = i + 1
                except Exception as e:
                    with _task_lock:
                        _task_store[task_id]["errors"].append(
                            {"filename": fname, "error": str(e)})
            with _task_lock:
                _task_store[task_id]["status"] = "completed"
                _task_store[task_id]["finished_at"] = time.time()
        except Exception as e:
            with _task_lock:
                _task_store[task_id]["status"] = "failed"
                _task_store[task_id]["errors"].append(
                    {"filename": "*", "error": str(e)})
                _task_store[task_id]["finished_at"] = time.time()

    threading.Thread(target=_worker, daemon=True).start()
    return task_id
