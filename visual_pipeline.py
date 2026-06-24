"""
YOLO检测 + GNN 语序排列 全流程可视化脚本。

对每张输入图片：
  1. YOLO (RubbingDet) 检测字符框 + 句子分组
  2. GNN 模型（与 model_eval_visual.py 一致）预测阅读顺序
  3. 对比 Ground Truth（来自 data.json 标注）

输出 4 宫格图：
  ┌──────────────────┬──────────────────┐
  │  原始图像         │  YOLO 检测结果    │
  ├──────────────────┼──────────────────┤
  │  预测阅读顺序      │  GT 阅读顺序      │
  └──────────────────┴──────────────────┘

箭头样式与 model_eval_visual.py 保持一致。

用法（从项目根目录运行）:
    python visual_pipeline.py \
        --img-dir split-seq-yolo/rubbing \
        --output-dir outputs/pipeline_visual \
        --device cuda:0 \
        --max-images 50
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

# ---- 路径设置 ----
# 需要 split-seq-yolo 目录来 import rubbingdet
_split_seq_yolo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "split-seq-yolo")
if _split_seq_yolo not in sys.path:
    sys.path.append(_split_seq_yolo)

import torch
from utils.dataset import getLoader

from model_eval_visual import (
    build_model_from_cfg,
    load_checkpoint,
    _decode_with_struct_prior,
    _edges_to_chains,
    _next_to_edges,
    _heads_from_edges,
    _f1_from_sets,
    build_zitou_mapping,
    _node_labels_from_batch,
)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_tab20_cmap(n_colors: int):
    """Return a tab20 colormap with a stable number of bins across versions."""
    cmap = matplotlib.colormaps.get_cmap("tab20")
    if hasattr(cmap, "resampled"):
        return cmap.resampled(max(20, int(n_colors)))
    return plt.get_cmap("tab20", max(20, int(n_colors)))


def chains_to_text(chains: Optional[List[List[int]]], labels: Optional[List[str]]) -> Optional[List[str]]:
    if not chains or not labels:
        return None
    out: List[str] = []
    for chain in chains:
        parts = []
        for idx in chain:
            if 0 <= int(idx) < len(labels):
                parts.append(labels[int(idx)])
            else:
                parts.append("?")
        out.append("".join(parts))
    return out


# ============================================================
#  GT 加载：从 data.json 提取每张图的阅读顺序真值
# ============================================================

def load_gt_reading_order(data_json_path: str) -> Dict[str, dict]:
    """
    扫描 data.json，为每张拓片建立：
      filename -> {
          "bboxes": [[cx, cy, w, h], ...],   # 像素坐标
          "labels": ["字1", "字2", ...],
          "chains": [[0,1,2], [3,4], ...],   # GT 链
          "edges": {(0,1), (1,2), ...},
          "heads": {0, 3},
      }
    其中 filename 为 RubbingName 字段（如 "h00017"）。
    """
    if not os.path.exists(data_json_path):
        print(f"[WARN] data.json 不存在: {data_json_path}，跳过 GT 加载")
        return {}

    with open(data_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    gt_map: Dict[str, dict] = {}

    for sample in raw:
        fname = sample.get("RubbingName") or sample.get("Facsimile") or ""
        if not fname:
            continue

        groups = sample.get("RecordUtilSentenceGroupVoList", [])
        all_boxes: List[List[float]] = []
        all_labels: List[str] = []
        all_chains: List[List[int]] = []
        all_heads: Set[int] = set()
        all_edges: Set[Tuple[int, int]] = set()

        offset = 0
        for g in groups:
            chars = g.get("RecordUtilOracleCharVoList", [])
            valid = [c for c in chars if c.get("SeatFont", 0) == 0 or c.get("Label") is not None]
            valid.sort(key=lambda x: x.get("OrderNumber", 0))
            if not valid:
                continue

            chain: List[int] = []
            for i, c in enumerate(valid):
                pos_str = c.get("Position", "0,0,0,0")
                try:
                    x, y, w, h = map(float, pos_str.split(","))
                except Exception:
                    x = y = w = h = 0.0
                cx = x + w / 2.0
                cy = y + h / 2.0
                all_boxes.append([cx, cy, w, h])
                all_labels.append(c.get("Label") or "[UNK]")
                idx = offset + i
                chain.append(idx)

            if chain:
                all_heads.add(chain[0])
                for u, v in zip(chain[:-1], chain[1:]):
                    all_edges.add((u, v))
                all_chains.append(chain)
                offset += len(chain)

        if all_boxes:
            gt_map[fname] = {
                "bboxes": all_boxes,
                "labels": all_labels,
                "chains": all_chains,
                "edges": all_edges,
                "heads": all_heads,
            }

    print(f"[INFO] 加载 GT 阅读顺序: {len(gt_map)} 张图片")
    return gt_map


def _extract_gt_local_sets(batch) -> tuple[Set[int], Set[Tuple[int, int]]]:
    gt_heads: Set[int] = set()
    gt_edges: Set[Tuple[int, int]] = set()

    ptr = getattr(batch, "ptr", None)
    if ptr is not None and len(ptr) >= 2:
        start = int(ptr[0].item())
        end = int(ptr[1].item())
    else:
        start = 0
        end = int(batch.img_bboxs.shape[0])

    n = max(end - start, 0)

    head_ids = getattr(batch, "head_ids", None)
    if isinstance(head_ids, torch.Tensor) and head_ids.numel() > 0:
        for h in head_ids.detach().cpu().tolist():
            hl = int(h) - start
            if 0 <= hl < n:
                gt_heads.add(hl)

    link_edges = getattr(batch, "link_edges", None)
    if isinstance(link_edges, torch.Tensor) and link_edges.numel() > 0:
        for u, v in link_edges.detach().cpu().tolist():
            ul = int(u) - start
            vl = int(v) - start
            if 0 <= ul < n and 0 <= vl < n:
                gt_edges.add((ul, vl))

    return gt_heads, gt_edges


def _extract_filename(batch) -> Optional[str]:
    raw = getattr(batch, "filename", None)
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and raw:
        return str(raw[0])
    return str(raw)


def _resolve_image_path(
    img_dir: Path,
    filename: str,
    relpath_map: Optional[Dict[str, str]] = None,
) -> Optional[Path]:
    if not filename:
        return None
    candidate = img_dir / filename
    if candidate.exists():
        return candidate
    if relpath_map and filename in relpath_map:
        candidate = img_dir / relpath_map[filename]
        if candidate.exists():
            return candidate
    stem = Path(filename).stem
    for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
        alt = img_dir / f"{stem}{ext}"
        if alt.exists():
            return alt
    return None


def build_image_relpath_map(data_json_path: str) -> Dict[str, str]:
    """Map basename -> relative image path (prefer Rubbing, fallback Facsimile)."""
    if not os.path.exists(data_json_path):
        return {}
    with open(data_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    out: Dict[str, str] = {}
    for item in raw:
        rel = item.get("Rubbing") or item.get("Facsimile") or ""
        if not rel:
            continue
        base = os.path.basename(rel)
        if base and base not in out:
            out[base] = rel
    return out


# ============================================================
#  主可视化函数（4 宫格）
# ============================================================

def draw_pipeline_figure(
    out_path: str,
    img: Image.Image,
    img_name: str,
    # YOLO 检测结果
    det_boxes: List[List[float]],      # [[cx, cy, w, h], ...] 像素坐标
    det_labels: List[str],
    det_sentence_ids: List[int],
    # 排序预测结果
    pred_chains: List[List[int]],
    pred_edges: Set[Tuple[int, int]],
    pred_heads: Set[int],
    pred_labels: Optional[List[str]] = None,
    # GT 结果（可选）
    gt_boxes: Optional[List[List[float]]] = None,    # 像素坐标
    gt_labels: Optional[List[str]] = None,
    gt_chains: Optional[List[List[int]]] = None,
    gt_edges: Optional[Set[Tuple[int, int]]] = None,
    gt_heads: Optional[Set[int]] = None,
) -> None:
    """绘制 4 宫格全流程对比图。"""
    img_w, img_h = img.size

    fig, axes = plt.subplots(2, 2, figsize=(24, 20))
    ((ax_img, ax_det), (ax_pred, ax_gt)) = axes

    # 通用颜色
    box_color = "#00c8ff"
    head_color = "#ff6464"
    arrow_color = "#32ff64"
    text_bg_alpha = 0.75

    # ---- Panel 1: 原始图像 ----
    ax_img.imshow(img)
    ax_img.set_title(f"原始图像: {img_name}", fontsize=14)
    ax_img.set_axis_off()

    # ---- Panel 2: YOLO 检测结果 ----
    ax_det.imshow(img)

    for i, (box, label, sid) in enumerate(zip(det_boxes, det_labels, det_sentence_ids)):
        cx, cy, w, h = box
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        color = box_color
        rect = patches.Rectangle((x1, y1), w, h, linewidth=2, edgecolor=color, facecolor="none")
        ax_det.add_patch(rect)
        ax_det.text(x1, y1 - 2, f"{i}:{label}", fontsize=7, color=color,
                    bbox={"facecolor": "white", "alpha": text_bg_alpha, "edgecolor": "none", "pad": 0})

    ax_det.set_title(f"YOLO 检测结果 ({len(det_boxes)} 字)", fontsize=14)
    ax_det.set_xlim(0, img_w)
    ax_det.set_ylim(img_h, 0)
    ax_det.set_aspect("equal", adjustable="box")
    ax_det.set_axis_off()

    # ---- Panel 3: 预测阅读顺序 ----
    ax_pred.imshow(img)

    for i, box in enumerate(det_boxes):
        cx, cy, w, h = box
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        is_head = i in pred_heads
        ec = head_color if is_head else box_color
        lw = 2.5 if is_head else 1.5
        rect = patches.Rectangle((x1, y1), w, h, linewidth=lw, edgecolor=ec, facecolor="none")
        ax_pred.add_patch(rect)
        label = (
            pred_labels[i]
            if pred_labels and i < len(pred_labels)
            else (det_labels[i] if i < len(det_labels) else "?")
        )
        ax_pred.text(x1, y1 - 2, f"{i}:{label}", fontsize=7, color=ec,
                    bbox={"facecolor": "white", "alpha": text_bg_alpha, "edgecolor": "none", "pad": 0})

    for u, v in pred_edges:
        if u < len(det_boxes) and v < len(det_boxes):
            sx, sy = det_boxes[u][0], det_boxes[u][1]
            tx, ty = det_boxes[v][0], det_boxes[v][1]
            arrow = patches.FancyArrowPatch(
                (sx, sy), (tx, ty),
                arrowstyle="->,head_width=0.3,head_length=0.5",
                mutation_scale=14,
                color=arrow_color,
                linewidth=2.5,
                alpha=0.8,
            )
            ax_pred.add_patch(arrow)

    ax_pred.set_title(f"预测阅读顺序 ({len(pred_chains)} 链)", fontsize=14)
    ax_pred.set_xlim(0, img_w)
    ax_pred.set_ylim(img_h, 0)
    ax_pred.set_aspect("equal", adjustable="box")
    ax_pred.set_axis_off()

    # ---- Panel 4: GT 阅读顺序 ----
    if gt_boxes and gt_edges is not None:
        ax_gt.imshow(img)
        for i, box in enumerate(gt_boxes):
            cx, cy, w, h = box
            x1 = cx - w / 2.0
            y1 = cy - h / 2.0
            is_head = gt_heads is not None and i in gt_heads
            ec = head_color if is_head else box_color
            lw = 2.5 if is_head else 1.5
            rect = patches.Rectangle((x1, y1), w, h, linewidth=lw, edgecolor=ec, facecolor="none")
            ax_gt.add_patch(rect)
            lbl = gt_labels[i] if gt_labels and i < len(gt_labels) else "?"
            ax_gt.text(x1, y1 - 2, f"{i}:{lbl}", fontsize=7, color=ec,
                       bbox={"facecolor": "white", "alpha": text_bg_alpha, "edgecolor": "none", "pad": 0})

        for u, v in gt_edges:
            if u < len(gt_boxes) and v < len(gt_boxes):
                sx, sy = gt_boxes[u][0], gt_boxes[u][1]
                tx, ty = gt_boxes[v][0], gt_boxes[v][1]
                arrow = patches.FancyArrowPatch(
                    (sx, sy), (tx, ty),
                    arrowstyle="->,head_width=0.3,head_length=0.5",
                    mutation_scale=14,
                    color=arrow_color,
                    linewidth=2.5,
                    alpha=0.8,
                )
                ax_gt.add_patch(arrow)

        n_gt_chains = len(gt_chains) if gt_chains else 0
        ax_gt.set_title(f"GT 阅读顺序 ({n_gt_chains} 链)", fontsize=14)
    else:
        ax_gt.text(0.5, 0.5, "无 GT 数据", transform=ax_gt.transAxes,
                   ha="center", va="center", fontsize=18, color="gray")
        ax_gt.set_title("GT 阅读顺序 (无)", fontsize=14)

    ax_gt.set_xlim(0, img_w)
    ax_gt.set_ylim(img_h, 0)
    ax_gt.set_aspect("equal", adjustable="box")
    ax_gt.set_axis_off()

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def draw_detection_view(
    out_path: str,
    img: Image.Image,
    det_boxes: List[List[float]],
    det_labels: List[str],
    det_sentence_ids: List[int],
) -> None:
    """单独绘制 YOLO 检测结果视图（与总图一致的样式）。"""
    img_w, img_h = img.size
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(img)

    for i, (box, label, sid) in enumerate(zip(det_boxes, det_labels, det_sentence_ids)):
        cx, cy, w, h = box
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        color = "#00c8ff"
        rect = patches.Rectangle((x1, y1), w, h, linewidth=2, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        ax.text(
            x1,
            y1 - 2,
            f"{i}:{label}",
            fontsize=7,
            color=color,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0},
        )

    ax.set_title(f"YOLO 检测结果 ({len(det_boxes)} 字)", fontsize=14)
    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()

    fig.tight_layout(pad=1.0)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def draw_order_view(
    out_path: str,
    img: Image.Image,
    boxes: List[List[float]],
    labels: Optional[List[str]],
    heads: Set[int],
    edges: Set[Tuple[int, int]],
    title: str,
) -> None:
    """单独绘制阅读顺序连线图（与总图一致的箭头样式）。"""
    img_w, img_h = img.size
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(img)

    box_color = "#00c8ff"
    head_color = "#ff6464"
    arrow_color = "#32ff64"

    for i, box in enumerate(boxes):
        cx, cy, w, h = box
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        is_head = i in heads
        ec = head_color if is_head else box_color
        lw = 2.5 if is_head else 1.5
        rect = patches.Rectangle((x1, y1), w, h, linewidth=lw, edgecolor=ec, facecolor="none")
        ax.add_patch(rect)
        label = labels[i] if labels and i < len(labels) else "?"
        ax.text(
            x1,
            y1 - 2,
            f"{i}:{label}",
            fontsize=7,
            color=ec,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0},
        )

    for u, v in edges:
        if u < len(boxes) and v < len(boxes):
            sx, sy = boxes[u][0], boxes[u][1]
            tx, ty = boxes[v][0], boxes[v][1]
            arrow = patches.FancyArrowPatch(
                (sx, sy),
                (tx, ty),
                arrowstyle="->,head_width=0.3,head_length=0.5",
                mutation_scale=14,
                color=arrow_color,
                linewidth=2.5,
                alpha=0.8,
            )
            ax.add_patch(arrow)

    ax.set_title(title, fontsize=14)
    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()

    fig.tight_layout(pad=1.0)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
#  YOLO bbox → GNN 模型输入格式转换
# ============================================================

def normalize_boxes_for_gnn(
    det_boxes_cxcywh: List[List[float]],
) -> Tuple[torch.Tensor, List[int], torch.Tensor]:
    """
    将 YOLO 检测到的像素坐标 bbox 归一化为 GNN 模型需要的格式。
    与 utils/dataset.py 中 OBIMDGraphDataset.get() 的归一化方式一致。

    返回:
        bboxes_t: (N, 4) cxcywh 归一化后的 tensor
        label_ids: List[int]
        batch_ids: (N,) 全零 tensor
    """
    if not det_boxes_cxcywh:
        return (torch.zeros(0, 4), [], torch.zeros(0, dtype=torch.long))

    bboxes_raw = np.array(det_boxes_cxcywh, dtype=np.float32)

    # 计算 min_x, min_y（左上角 x, y）
    left_x = bboxes_raw[:, 0] - bboxes_raw[:, 2] / 2.0
    top_y = bboxes_raw[:, 1] - bboxes_raw[:, 3] / 2.0
    min_x_val = float(np.min(left_x))
    min_y_val = float(np.min(top_y))

    # mean_h 为所有 box 高度的均值
    mean_h = float(np.mean(bboxes_raw[:, 3]))

    bboxes_norm = torch.tensor(bboxes_raw, dtype=torch.float)
    bboxes_norm[:, 0] = (bboxes_norm[:, 0] - min_x_val) / mean_h
    bboxes_norm[:, 1] = (bboxes_norm[:, 1] - min_y_val) / mean_h
    bboxes_norm[:, 2] = bboxes_norm[:, 2] / mean_h
    bboxes_norm[:, 3] = bboxes_norm[:, 3] / mean_h

    # 构建 label_ids：全部用 UNK（因为我们不知道真实 label 映射）
    # 实际使用时可以从 data.json 的 encoder 获取
    batch_ids = torch.zeros(len(bboxes_norm), dtype=torch.long)

    return bboxes_norm, batch_ids


# ============================================================
#  主流程
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO + 语序排列全流程可视化")
    parser.add_argument("--img-dir", type=str, default="split-seq-yolo/rubbing",
                        help="输入图片文件夹路径")
    parser.add_argument("--data-json", type=str, default="data.json",
                        help="包含 GT 阅读顺序的 JSON 文件")
    parser.add_argument("--checkpoint", type=str, default="experiment_set/experiments_v5.6/ablation_backbone_v5/checkpoints/model_380.pth",
                        help="GNN 模型 checkpoint 路径（如 experiments/.../model_xxx.pth）")
    parser.add_argument("--config", type=str, default="experiment_set/experiments_v5.6/ablation_backbone_v5/logs/config.json",
                        help="实验 config.json（用于恢复模型开关）")
    parser.add_argument("--model", type=str, default="v5",
                        help="模型名: v4 / v5 / gat / gcn / mlp")
    parser.add_argument("--output-dir", type=str, default="outputs/pipeline_visual",
                        help="输出文件夹")
    parser.add_argument("--device", type=str, default="cuda:7")
    parser.add_argument("--max-images", type=int, default=2000,
                        help="最多处理图片数")
    parser.add_argument("--det-conf", type=float, default=0.2,
                        help="YOLO 检测置信度阈值")
    parser.add_argument("--image-stem", type=str, default="",
                        help="只处理指定图片名（不含扩展名）")
    parser.add_argument("--use-test-set", action=argparse.BooleanOptionalAction, default=True,
                        help="直接使用 data.json 的测试集生成 GT")
    parser.add_argument("--seed", type=int, default=42,
                        help="测试集划分随机种子")
    parser.add_argument("--test-size", type=float, default=0.1,
                        help="测试集比例")
    parser.add_argument("--zitou-path", type=str, default="字头.json",
                        help="字头映射 JSON（用于 GT 字符标签）")
    # 解码参数
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--decode-beta", type=float, default=0.0)
    parser.add_argument("--decode-gamma", type=float, default=0.5)
    parser.add_argument("--decode-mode", type=str, default="beam", choices=["greedy", "beam"])
    parser.add_argument("--decode-beam-width", type=int, default=8)
    parser.add_argument("--decode-beam-max-candidates", type=int, default=32)

    args = parser.parse_args()
    ensure_dir(args.output_dir)

    # ---- 加载 GT ----
    gt_map = {}
    if not args.use_test_set:
        gt_map = load_gt_reading_order(args.data_json)

    # ---- 加载 YOLO 检测器 ----
    from rubbingdet import RubbingDet
    detector = RubbingDet(device=args.device, stage1_conf=args.det_conf)

    # ---- 加载 GNN 模型（与 model_eval_visual.py 一致） ----
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 通过 getLoader 获取 encoder（用于 num_classes）
    test_loader, encoder = getLoader(
        json_path=args.data_json,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        mode="test",
        seed=args.seed,
        test_size=args.test_size,
    )
    idx_to_char = build_zitou_mapping(args.zitou_path, encoder)

    from model_eval_visual import load_json
    user_cfg = load_json(args.config) if args.config else {}
    model = build_model_from_cfg(args.model, num_classes=len(encoder.class_to_idx), cfg=user_cfg)
    model = model.to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()
    print(f"[INFO] GNN 模型已加载: {args.checkpoint}")

    # ---- 扫描图片 ----
    img_dir = Path(args.img_dir)
    relpath_map = {}
    if args.use_test_set:
        relpath_map = build_image_relpath_map(args.data_json)
        sample_iter = []
        for batch_idx, batch in enumerate(test_loader):
            filename = _extract_filename(batch)
            if not filename:
                continue
            stem = Path(filename).stem
            if args.image_stem and stem != args.image_stem:
                continue
            img_path = _resolve_image_path(img_dir, filename, relpath_map)
            if not img_path:
                print(f"  [WARN] 找不到图片文件: {filename} (img-dir={img_dir})")
                continue
            sample_iter.append((batch_idx, batch, img_path))
            if len(sample_iter) >= args.max_images:
                break
        print(f"[INFO] 共处理 {len(sample_iter)} 张图片（测试集）")
    else:
        img_paths = sorted([
            p for p in img_dir.glob("*")
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
        ])
        if args.image_stem:
            img_paths = [p for p in img_paths if p.stem == args.image_stem]
        img_paths = img_paths[: args.max_images]
        sample_iter = [(idx, None, p) for idx, p in enumerate(img_paths)]
        print(f"[INFO] 共处理 {len(img_paths)} 张图片")

    for idx, batch, img_path in sample_iter:
        img_name = img_path.stem
        print(f"\n[{idx+1}/{len(sample_iter)}] 处理: {img_name}")

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"  [WARN] 无法打开图片: {e}")
            continue

        # ---- Step 1: YOLO 检测 ----
        try:
            det_result = detector.predict(img)
        except Exception as e:
            print(f"  [ERROR] YOLO 检测失败: {e}")
            continue

        characters = det_result.get("characters", [])
        if not characters:
            print(f"  [WARN] 未检测到任何字符，跳过")
            continue

        # 提取检测结果
        det_boxes: List[List[float]] = []
        det_labels: List[str] = []
        det_sids: List[int] = []
        for ch in characters:
            x1, y1, x2, y2 = ch["bbox"]
            w = x2 - x1
            h = y2 - y1
            cx = x1 + w / 2.0
            cy = y1 + h / 2.0
            det_boxes.append([cx, cy, w, h])
            det_labels.append(str(ch.get("class_name", "?")))
            det_sids.append(int(ch.get("sentence_id", 0)))

        # ---- Step 2: GNN 语序排列 ----
        # 归一化 bbox（与 dataset 一致）
        bboxes_norm, batch_ids = normalize_boxes_for_gnn(det_boxes)
        n = len(det_boxes)

        # 编码 label：将 YOLO 检测到的 class_name 映射为 encoder 索引
        label_ids = []
        for ch in characters:
            cls_name = str(ch.get("class_name", ""))
            lb = encoder.class_to_idx.get(cls_name, encoder.get_unk())
            label_ids.append(lb)
        label_ids_t = torch.tensor(label_ids, dtype=torch.long)
        pred_labels = []
        for lb in label_ids:
            ch = idx_to_char.get(int(lb), "")
            if not ch:
                label_id = encoder.idx_to_class.get(int(lb), f"c{int(lb)}")
                ch = str(label_id)
            pred_labels.append(ch)

        if n > 0:
            bboxes_t = bboxes_norm.to(device)
            label_t = label_ids_t.to(device)
            batch_t = batch_ids.to(device)

            with torch.no_grad():
                try:
                    head_logits, link_logits, mask = model(
                        bboxes_t, label_t, batch_t,
                        topk=args.topk,
                    )
                except TypeError:
                    head_logits, link_logits, mask = model(
                        bboxes_t, label_t, batch_t,
                    )

            # 解码
            head_np = head_logits[0][:n].detach().cpu().numpy()
            link_np = link_logits[0][:n, : n + 1].detach().cpu().numpy()
            bbox_np = bboxes_norm[:n].numpy()

            raw_next, corrected_next, changed_nodes, _ = _decode_with_struct_prior(
                head_logits=head_np,
                link_logits=link_np,
                bbox=bbox_np,
                topk=args.topk,
                beta=args.decode_beta,
                gamma=args.decode_gamma,
                decode_mode=args.decode_mode,
                beam_width=args.decode_beam_width,
                beam_max_candidates=args.decode_beam_max_candidates,
                force_single_chain=False,
            )

            eos_idx = n
            pred_edges = _next_to_edges(corrected_next[:n], eos_idx=eos_idx)
            pred_heads = _heads_from_edges(n=n, edges=pred_edges)

            # 构建 chains 用于展示
            pred_chains = _edges_to_chains(pred_edges, n)
        else:
            pred_edges = set()
            pred_heads = set()
            pred_chains = []

        # ---- Step 3: 匹配 GT 并计算指标 ----
        gt_data = gt_map.get(img_name, None) if gt_map else None
        gt_boxes_px = None
        gt_labels_px = None
        gt_chains_px = None
        gt_edges_px = None
        gt_heads_px = None

        head_f1 = 0.0
        link_f1 = 0.0
        sentence_acc = 0.0

        if batch is not None:
            n_gt = int(batch.img_bboxs_noaug_px.shape[0])
            gt_boxes_px = batch.img_bboxs_noaug_px[:n_gt].detach().cpu().numpy().tolist()
            gt_heads_px, gt_edges_px = _extract_gt_local_sets(batch)
            gt_chains_px = _edges_to_chains(gt_edges_px, n_gt)
            gt_labels_px = _node_labels_from_batch(batch, encoder, idx_to_char, n_gt)
            head_f1 = _f1_from_sets(pred_heads, gt_heads_px)
            link_f1 = _f1_from_sets(pred_edges, gt_edges_px) if gt_edges_px else 0.0
            sentence_acc = 1.0 if (pred_heads == gt_heads_px and pred_edges == gt_edges_px) else 0.0
        elif gt_data:
            gt_boxes_px = []
            for b in gt_data["bboxes"]:
                cx, cy, w, h = b
                gt_boxes_px.append([cx, cy, w, h])
            gt_labels_px = gt_data["labels"]
            gt_chains_px = gt_data["chains"]
            gt_edges_px = gt_data["edges"]
            gt_heads_px = gt_data["heads"]
            head_f1 = _f1_from_sets(pred_heads, gt_heads_px)
            link_f1 = _f1_from_sets(pred_edges, gt_edges_px) if gt_edges_px else 0.0
            sentence_acc = 1.0 if (pred_heads == gt_heads_px and pred_edges == gt_edges_px) else 0.0

        # ---- Step 4: 绘图 ----
        sample_out_dir = os.path.join(args.output_dir, img_name)
        ensure_dir(sample_out_dir)

        # 保存原始图片
        img.save(os.path.join(sample_out_dir, "input.jpg"))

        out_png = os.path.join(sample_out_dir, "pipeline_overview.png")
        draw_pipeline_figure(
            out_path=out_png,
            img=img,
            img_name=img_name,
            det_boxes=det_boxes,
            det_labels=pred_labels,
            det_sentence_ids=det_sids,
            pred_chains=pred_chains,
            pred_edges=pred_edges,
            pred_heads=pred_heads,
            pred_labels=pred_labels,
            gt_boxes=gt_boxes_px,
            gt_labels=gt_labels_px,
            gt_chains=gt_chains_px,
            gt_edges=gt_edges_px,
            gt_heads=gt_heads_px,
        )

        # 单独保存检测结果与阅读顺序图
        draw_detection_view(
            out_path=os.path.join(sample_out_dir, "det_result.png"),
            img=img,
            det_boxes=det_boxes,
            det_labels=pred_labels,
            det_sentence_ids=det_sids,
        )
        draw_order_view(
            out_path=os.path.join(sample_out_dir, "pred_order.png"),
            img=img,
            boxes=det_boxes,
            labels=pred_labels,
            heads=pred_heads,
            edges=pred_edges,
            title=f"预测阅读顺序 ({len(pred_chains)} 链)",
        )
        if gt_boxes_px and gt_edges_px is not None:
            draw_order_view(
                out_path=os.path.join(sample_out_dir, "gt_order.png"),
                img=img,
                boxes=gt_boxes_px,
                labels=gt_labels_px,
                heads=gt_heads_px or set(),
                edges=gt_edges_px,
                title=f"GT 阅读顺序 ({len(gt_chains_px) if gt_chains_px else 0} 链)",
            )

        # ---- 保存 JSON ----
        info = {
            "image": img_name,
            "num_detections": len(det_boxes),
            "num_sentences": len(set(det_sids)),
            "pred_chains": pred_chains,
            "pred_edges": sorted(list(pred_edges)),
            "pred_heads": sorted(list(pred_heads)),
            "pred_text": chains_to_text(pred_chains, pred_labels),
            "head_f1": round(head_f1, 4),
            "link_f1": round(link_f1, 4),
            "sentence_acc": round(sentence_acc, 4),
            "gt_chains": gt_chains_px if gt_chains_px is not None else None,
            "gt_edges": sorted(list(gt_edges_px)) if gt_edges_px is not None else None,
            "gt_heads": sorted(list(gt_heads_px)) if gt_heads_px is not None else None,
            "gt_text": chains_to_text(gt_chains_px, gt_labels_px),
        }
        with open(os.path.join(sample_out_dir, "info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

        print(f"  [OK] 输出到 {sample_out_dir}")

    print(f"\n[DONE] 全部完成，结果保存在: {args.output_dir}")


if __name__ == "__main__":
    main()
