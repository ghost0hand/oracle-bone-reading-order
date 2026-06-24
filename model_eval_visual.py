import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")  # 无头环境避免 GUI 挂起
import matplotlib.pyplot as plt
import matplotlib.font_manager as mfm
import matplotlib.patches as patches

# --- CJK 字体配置：优先使用文泉驿微米黑 ---
_cjk_font_candidates = [
    "WenQuanYi Micro Hei",
    "Noto Sans CJK SC",
    "Noto Sans CJK TC",
    "SimHei",
    "Microsoft YaHei",
    "AR PL UMing CN",
    "AR PL UKai CN",
]
_available_fonts = {f.name for f in mfm.fontManager.ttflist}
_cjk_font = None
for _f in _cjk_font_candidates:
    if _f in _available_fonts:
        _cjk_font = _f
        break
if _cjk_font:
    matplotlib.rcParams["font.sans-serif"] = [_cjk_font, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    print(f"[INFO] 使用 CJK 字体: {_cjk_font}")
else:
    print("[WARN] 未找到 CJK 字体，汉字将显示为方框")
import numpy as np
import torch
import torch.multiprocessing as mp

from seqgnn.models import build_model_by_name
from utils.graph_struct_dist import (
    build_edge_score,
    solve_chains_beam_search,
    solve_chains_global_greedy,
    solve_single_chain_greedy,
)
from utils.dataset import getLoader
from PIL import Image
from collections import Counter

@dataclass
class RuntimeConfig:
    model_name: str = "v5"
    data_path: str = "data.json"
    checkpoint: str = ""
    output_dir: str = "outputs/model_eval_visual"
    device: str = "cuda:0"
    seed: int = 42
    test_size: float = 0.1
    topk: int = 10
    num_samples: int = 8
    start_index: int = 0
    decode_beta: float = 2.0
    decode_gamma: float = 0.5
    decode_mode: str = "greedy"
    decode_beam_width: int = 8
    decode_beam_max_candidates: int = 32
    decode_force_single_chain: bool = False
    bad_case_metric: str = "link_f1"
    keep_if_below: float = 1.01
    rubbing_image_folder: str = None
    node_length: int = 0
    zitou_path: str = "字头.json"
    # 'pdf' | 'png' | 'both' | 'none'
    individual_save: str = "pdf"
    # 'png' | 'none'
    combined_save: str = "png"


DEFAULT_MODEL_FLAGS = {
    "v5_use_root_slot": True,
    "v5_use_geom_attn": True,
    "v5_use_prev_link": True,
    "v5_use_head_group": True,
    "v5_use_slot_link_bias": True,
}


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def choose_device(device_str: str) -> torch.device:
    if "cuda" in device_str and not torch.cuda.is_available():
        print("[WARN] CUDA 不可用，自动切到 CPU")
        return torch.device("cpu")
    return torch.device(device_str)


def load_json(path: Optional[str]) -> Dict:
    if not path:
        return {}
    if not os.path.exists(path):
        print(f"[WARN] 配置文件不存在，忽略: {path}")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_model_from_cfg(model_name: str, num_classes: int, cfg: Dict) -> torch.nn.Module:
    kwargs = dict(DEFAULT_MODEL_FLAGS)
    for k in list(kwargs.keys()):
        if k in cfg:
            kwargs[k] = bool(cfg[k])
    model = build_model_by_name(model_name=model_name, num_classes=num_classes, 
                                v5_moe_num_experts=cfg.get("v5_moe_num_experts", 1), **kwargs)
    return model


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> None:
    if not checkpoint_path:
        raise ValueError("请提供 --checkpoint")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"checkpoint 不存在: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location=device)
    remove_error_key_state = {}
    for key, value in state.items():
        if "total_ops" in key or "total_params" in key:
            continue
        remove_error_key_state[key] = value
    
    model.load_state_dict(remove_error_key_state)


def _to_numpy(t: Optional[torch.Tensor]) -> Optional[np.ndarray]:
    if t is None:
        return None
    return t.detach().cpu().numpy()


def _valid_count(mask_1d: torch.Tensor) -> int:
    return int(mask_1d.bool().sum().item())


def _bbox_to_xyxy(bbox_cxcywh: np.ndarray) -> np.ndarray:
    out = np.zeros_like(bbox_cxcywh)
    cx = bbox_cxcywh[:, 0]
    cy = bbox_cxcywh[:, 1]
    w = bbox_cxcywh[:, 2]
    h = bbox_cxcywh[:, 3]
    out[:, 0] = cx - 0.5 * w
    out[:, 1] = cy - 0.5 * h
    out[:, 2] = cx + 0.5 * w
    out[:, 3] = cy + 0.5 * h
    return out


def _decode_with_struct_prior(
    head_logits: np.ndarray,
    link_logits: np.ndarray,
    bbox: np.ndarray,
    topk: int,
    beta: float,
    gamma: float,
    decode_mode: str,
    beam_width: int,
    beam_max_candidates: int,
    force_single_chain: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid_len = int(head_logits.shape[0])
    raw_next = np.argmax(link_logits[:, : valid_len + 1], axis=-1).astype(np.int64)
    centers = np.asarray(bbox[:valid_len, :2], dtype=np.float32)

    edge_scores_t = build_edge_score(
        torch.tensor(head_logits, dtype=torch.float32),
        torch.tensor(link_logits[:, : valid_len + 1], dtype=torch.float32),
        torch.tensor(bbox[:valid_len], dtype=torch.float32),
        valid_len=valid_len,
        topk=topk,
        beta=beta,
        gamma=gamma,
    )
    corrected_scores = edge_scores_t.detach().cpu().numpy()

    if force_single_chain:
        corrected_next = solve_single_chain_greedy(
            edge_scores_t,
            torch.tensor(head_logits, dtype=torch.float32),
            valid_len,
        )
    elif str(decode_mode).lower() == "beam":
        head_probs_t = torch.sigmoid(torch.tensor(head_logits, dtype=torch.float32)).squeeze(-1)
        corrected_next = solve_chains_beam_search(
            edge_scores_t,
            valid_len,
            head_probs=head_probs_t,
            beam_width=beam_width,
            beam_max_candidates=beam_max_candidates,
            centers=centers,
            enforce_non_crossing=True,
        )
    else:
        corrected_next = solve_chains_global_greedy(
            edge_scores_t,
            valid_len,
            centers=centers,
            enforce_non_crossing=True,
        )

    corrected_next = np.asarray(corrected_next, dtype=np.int64)
    changed_nodes = np.where(raw_next != corrected_next)[0].astype(np.int64)
    return raw_next, corrected_next, changed_nodes, corrected_scores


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


def _next_to_edges(next_arr: np.ndarray, eos_idx: int) -> Set[Tuple[int, int]]:
    out: Set[Tuple[int, int]] = set()
    for i, v in enumerate(next_arr.tolist()):
        if int(v) < eos_idx:
            out.add((int(i), int(v)))
    return out


def _heads_from_edges(n: int, edges: Set[Tuple[int, int]]) -> Set[int]:
    incoming = [0] * n
    for _u, v in edges:
        if 0 <= v < n:
            incoming[v] += 1
    return {i for i in range(n) if incoming[i] == 0}


def _f1_from_sets(pred: Set, gt: Set) -> float:
    tp = len(pred & gt)
    fp = len(pred - gt)
    fn = len(gt - pred)
    return float((2.0 * tp) / (2.0 * tp + fp + fn + 1e-6))


def _edges_to_chains(edge_set: Set[Tuple[int, int]], num_nodes: int) -> List[List[int]]:
    next_of = [-1] * num_nodes
    in_deg = [0] * num_nodes

    for u, v in edge_set:
        if 0 <= u < num_nodes and 0 <= v < num_nodes:
            if next_of[u] == -1:
                next_of[u] = v
                in_deg[v] += 1

    heads = [i for i in range(num_nodes) if in_deg[i] == 0]
    if not heads:
        heads = list(range(num_nodes))

    chains: List[List[int]] = []
    visited_global = set()
    for h in heads:
        if h in visited_global:
            continue
        cur = h
        chain: List[int] = []
        visited_local = set()
        while cur != -1 and cur not in visited_local:
            visited_local.add(cur)
            visited_global.add(cur)
            chain.append(cur)
            cur = next_of[cur]
        if chain:
            chains.append(chain)

    for i in range(num_nodes):
        if i not in visited_global:
            chains.append([i])

    return chains


def _chains_to_labels(edge_set: Set[Tuple[int, int]], num_nodes: int) -> np.ndarray:
    chains = _edges_to_chains(edge_set, num_nodes)
    labels = np.full((num_nodes,), -1, dtype=np.int32)
    cid = 0
    for chain in chains:
        for node in chain:
            if 0 <= node < num_nodes:
                labels[node] = cid
        cid += 1

    for node in range(num_nodes):
        if labels[node] < 0:
            labels[node] = cid
            cid += 1
    return labels


def _is_subsequence(subseq: List[int], seq: List[int]) -> bool:
    if len(subseq) == 0:
        return False
    seq_iter = iter(seq)
    for item in subseq:
        for candidate in seq_iter:
            if candidate == item:
                break
        else:
            return False
    return True


def _build_overlap_matrix_by_blocks(gt_chains: List[List[int]], pred_chains: List[List[int]]) -> np.ndarray:
    n_gt = len(gt_chains)
    n_pred = len(pred_chains)
    if n_gt == 0 or n_pred == 0:
        return np.zeros((n_gt, n_pred))

    def common_blocks_cover(gc, pc):
        if len(gc) == 1 or len(pc) == 1:
            if set(gc) & set(pc):
                return 1
            return 0

        pc_index = {v: i for i, v in enumerate(pc)}
        n = len(gc)
        total_cover = 0
        i = 0
        while i < n:
            if gc[i] not in pc_index:
                i += 1
                continue

            j = i
            pc_pos = pc_index[gc[i]]
            while (j < n and gc[j] in pc_index and pc_index[gc[j]] == pc_pos + (j - i)):
                j += 1

            block_len = j - i
            if block_len > 1:
                total_cover += block_len
                i = j
            else:
                i += 1
        return total_cover

    def node_overlap_count(gc, pc):
        return len(set(gc) & set(pc))

    def block_overlap_with_fallback(gc, pc):
        overlap = common_blocks_cover(gc, pc)
        if overlap == 0:
            return node_overlap_count(gc, pc)
        return overlap

    weight_matrix = np.zeros((n_gt, n_pred))
    for gi, gc in enumerate(gt_chains):
        for pi, pc in enumerate(pred_chains):
            weight_matrix[gi, pi] = block_overlap_with_fallback(gc, pc)
    return weight_matrix


def _classify_sentence_error_type(gt_chain: List[int], pred_chain: List[int], gt_labels: np.ndarray) -> str:
    def is_proper_prefix(prefix, seq):
        return len(prefix) < len(seq) and seq[:len(prefix)] == prefix

    def is_proper_suffix(suffix, seq):
        return len(suffix) < len(seq) and seq[-len(suffix):] == suffix

    def is_strict_internal_contiguous_subchain(gt_chain, pred_chain):
        if len(pred_chain) == 0 or len(gt_chain) <= 2:
            return False
        pred_len = len(pred_chain)
        if pred_len >= len(gt_chain):
            return False
        for start in range(1, len(gt_chain) - pred_len):
            block = gt_chain[start:start + pred_len]
            if block == pred_chain:
                return True
        return False

    def is_proper_subsequence(subseq, seq):
        return len(subseq) < len(seq) and _is_subsequence(subseq, seq)

    def is_contiguous_block_permutation(gt_chain, pred_chain):
        if len(pred_chain) < 2 or len(gt_chain) < 2 or len(pred_chain) > len(gt_chain):
            return False
        pred_set = set(pred_chain)
        pred_len = len(pred_chain)
        for start in range(len(gt_chain) - pred_len + 1):
            block = gt_chain[start:start + pred_len]
            if set(block) == pred_set and pred_chain != block:
                return True
        return False

    if gt_chain and pred_chain == gt_chain:
        return "correct"

    pred_labels = [gt_labels[node] for node in pred_chain if 0 <= node < len(gt_labels)]

    if gt_chain and len(pred_chain) > len(gt_chain):
        ordered = bool(_is_subsequence(gt_chain, pred_chain))
        same_label_only = bool(len(set(pred_labels)) <= 1)
        if ordered and same_label_only:
            return "overlong_ordered"
        return "overlong_mixed"

    same_label_only = bool(len(set(pred_labels)) <= 1)

    flags = {
        "order_inversion": bool(gt_chain and is_contiguous_block_permutation(gt_chain, pred_chain)),
        "cross_sentence_confusion": bool(not same_label_only),
        "premature_termination": bool(gt_chain and is_proper_prefix(pred_chain, gt_chain)),
        "start_later": bool(gt_chain and is_proper_suffix(pred_chain, gt_chain)),
        "subset": bool(gt_chain and is_strict_internal_contiguous_subchain(gt_chain, pred_chain)),
        "in_sentence_noncontiguous": bool(
            gt_chain and same_label_only and is_proper_subsequence(pred_chain, gt_chain) and
            not is_proper_prefix(pred_chain, gt_chain) and
            not is_proper_suffix(pred_chain, gt_chain) and
            not is_strict_internal_contiguous_subchain(gt_chain, pred_chain)
        ),
    }

    active_flags = [name for name, enabled in flags.items() if enabled]
    if len(active_flags) > 1:
        return "other"
    if len(active_flags) == 1:
        return active_flags[0]
    return "cross_sentence_confusion"


def _analyze_sentence_error_types(gt_edges: Set[Tuple[int, int]], pred_edges: Set[Tuple[int, int]], num_nodes: int) -> Dict:
    gt_chains = _edges_to_chains(gt_edges, num_nodes)
    pred_chains = _edges_to_chains(pred_edges, num_nodes)
    gt_labels = _chains_to_labels(gt_edges, num_nodes)
    error_counter: Counter = Counter()
    wrong_pred_sentence_count = 0

    if len(gt_chains) > 0:
        overlap_matrix = _build_overlap_matrix_by_blocks(gt_chains, pred_chains)
        for pi, pred_chain in enumerate(pred_chains):
            gi = int(np.argmax(overlap_matrix[:, pi]))
            gt_chain = gt_chains[gi]
            if gt_chain == pred_chain:
                continue

            wrong_pred_sentence_count += 1
            error_type = _classify_sentence_error_type(gt_chain, pred_chain, gt_labels)
            if error_type != "correct":
                error_counter[error_type] += 1
    else:
        for pred_chain in pred_chains:
            wrong_pred_sentence_count += 1
            error_type = _classify_sentence_error_type([], pred_chain, gt_labels)
            if error_type != "correct":
                error_counter[error_type] += 1

    return {
        "wrong_pred_sentence_count": int(wrong_pred_sentence_count),
        "pred_sentence_count": int(len(pred_chains)),
        "gt_sentence_count": int(len(gt_chains)),
        "error_counter": error_counter,
    }


def build_zitou_mapping(zitou_path: str, encoder) -> Dict[int, str]:
    """Build a mapping from class_idx → Chinese character using 字头.json and encoder."""
    idx_to_char: Dict[int, str] = {}
    if not zitou_path or not os.path.exists(zitou_path):
        print(f"[WARN] 字头.json 不存在，跳过汉字标注: {zitou_path}")
        return idx_to_char

    zitou = load_json(zitou_path)
    for class_idx, label_id in encoder.idx_to_class.items():
        if label_id in zitou:
            char_info = zitou[label_id]
            ma_dian = char_info.get("码点", "")
            li_ding = char_info.get("隶定", [])
            # Prefer 隶定[0] if available, else 码点
            if li_ding:
                idx_to_char[int(class_idx)] = str(li_ding[0])
            elif ma_dian:
                idx_to_char[int(class_idx)] = str(ma_dian)
    print(f"[INFO] 字头映射构建完成，共 {len(idx_to_char)} 个字符")
    return idx_to_char


def _node_labels_from_batch(batch, encoder, idx_to_char: Dict[int, str], n: int) -> List[str]:
    """Extract Chinese character labels for each node."""
    labels: List[str] = []
    classes = batch.class_label_seq[:n].detach().cpu().tolist()
    for cls_idx in classes:
        ch = idx_to_char.get(int(cls_idx), "")
        if not ch:
            # Fallback: use label_id directly
            label_id = encoder.idx_to_class.get(int(cls_idx), f"c{int(cls_idx)}")
            ch = str(label_id)
        labels.append(ch)
    return labels


def draw_sample_figure(
    out_png: str,
    sample_idx: int,
    bbox: np.ndarray,
    head_logits: np.ndarray,
    link_logits: np.ndarray,
    root_logits: Optional[np.ndarray],
    head_gate: Optional[np.ndarray],
    link_gate: Optional[np.ndarray],
    head_hard: Optional[np.ndarray],
    link_hard: Optional[np.ndarray],
    head_sel_idx: Optional[np.ndarray],
    link_sel_idx: Optional[np.ndarray],
    head_sel_w: Optional[np.ndarray],
    link_sel_w: Optional[np.ndarray],
    eos_token_feat: Optional[np.ndarray],
    raw_next: Optional[np.ndarray],
    corrected_next: Optional[np.ndarray],
    changed_nodes: Optional[np.ndarray],
    corrected_scores: Optional[np.ndarray],
    gt_edges: Optional[Set[Tuple[int, int]]],
    pred_edges: Optional[Set[Tuple[int, int]]],
    gt_heads: Optional[Set[int]],
    pred_heads: Optional[Set[int]],
    quality_metric_name: str,
    quality_metric_value: float,
    image_path: str,
    node_labels: Optional[List[str]] = None,
    save_individual_format: str = "pdf",
    pdf_dir: str = "",
    save_combined_format: str = "png",
) -> None:
    n = bbox.shape[0]
    head_prob = 1.0 / (1.0 + np.exp(-head_logits.reshape(-1)))
    head_pred = (head_prob >= 0.5).astype(np.int64)

    link_prob = torch.softmax(torch.tensor(link_logits), dim=-1).numpy()
    node_to_node = link_prob[:, :n]
    eos_prob = link_prob[:, n]

    # Helper: build display label for a node index
    def _nl(i: int) -> str:
        if node_labels and i < len(node_labels) and node_labels[i]:
            return f"n{i}({node_labels[i]})"
        return f"n{i}"

    fig = plt.figure(figsize=(26, 18))
    gs = fig.add_gridspec(3, 4)

    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax6 = fig.add_subplot(gs[0, 3])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    ax5 = fig.add_subplot(gs[1, 2])
    ax7 = fig.add_subplot(gs[1, 3])
    ax8 = fig.add_subplot(gs[2, 0:2])
    ax9_pred = fig.add_subplot(gs[2, 2])
    ax9_gt = fig.add_subplot(gs[2, 3])

    # 1) 节点空间图 + head 概率 + node->slot 显式标注
    xyxy = _bbox_to_xyxy(bbox)
    if root_logits is not None:
        slot_assign = np.argmax(root_logits, axis=-1)
    else:
        slot_assign = np.zeros((n,), dtype=np.int64)

    unique_slots = np.unique(slot_assign)
    cmap = plt.cm.get_cmap("tab20", max(20, len(unique_slots)))

    ax0.set_title(f"Sample {sample_idx} | Node Layout / Slot / Head")
    centers_x = []
    centers_y = []
    for i in range(n):
        x1, y1, x2, y2 = xyxy[i]
        w = max(1e-6, x2 - x1)
        h = max(1e-6, y2 - y1)
        color = cmap(int(slot_assign[i] % cmap.N))
        rect = plt.Rectangle((x1, y1), w, h, fill=False, edgecolor=color, linewidth=1.5)
        ax0.add_patch(rect)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        centers_x.append(cx)
        centers_y.append(cy)
        ax0.plot(cx, cy, marker="o", markersize=3, color=color)
        ax0.text(x1, y1, f"{_nl(i)}->s{int(slot_assign[i])}|h={head_prob[i]:.2f}", fontsize=8, color=color)
        if changed_nodes is not None and np.any(changed_nodes == i):
            ax0.plot(cx, cy, marker="o", mfc="none", mec="red", mew=1.2, ms=9)

    # Explicitly set axis limits from real bbox extent so patches are never clipped.
    x_min = float(np.min(xyxy[:, 0]))
    y_min = float(np.min(xyxy[:, 1]))
    x_max = float(np.max(xyxy[:, 2]))
    y_max = float(np.max(xyxy[:, 3]))
    x_pad = max(1e-3, 0.05 * (x_max - x_min + 1e-6))
    y_pad = max(1e-3, 0.05 * (y_max - y_min + 1e-6))
    ax0.set_xlim(x_min - x_pad, x_max + x_pad)
    # Keep image-like coordinate direction (y downward).
    ax0.set_ylim(y_max + y_pad, y_min - y_pad)

    ax0.set_aspect("equal", adjustable="box")
    ax0.grid(alpha=0.2)

    # 2) head logits/prob
    ax1.set_title("head_logits / head_prob")
    xs = np.arange(n)
    ax1.bar(xs - 0.2, head_logits.reshape(-1), width=0.4, label="logit")
    ax1.bar(xs + 0.2, head_prob.reshape(-1), width=0.4, label="prob")
    ax1.set_xlabel("node idx")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([_nl(i) for i in range(n)], rotation=45, fontsize=7)
    ax1.legend()
    ax1.grid(alpha=0.2)

    # 3) 原始 link prob heatmap (包含 EOS 列)
    ax2.set_title("raw link_prob heatmap (cols: nodes + EOS)")
    im2 = ax2.imshow(link_prob, aspect="auto", cmap="coolwarm")
    ax2.set_xlabel("target idx (last=EOS)")
    ax2.set_ylabel("source idx")
    ax2.set_yticks(np.arange(n))
    ax2.set_yticklabels([_nl(i) for i in range(n)], fontsize=6)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # 4) 修正后的 edge_score heatmap (node->node)
    if corrected_scores is not None:
        corr_nodes = corrected_scores[:, :n]
        ax3.set_title("corrected edge_score (node->node)")
        im3 = ax3.imshow(corr_nodes, aspect="auto", cmap="viridis")
        ax3.set_xlabel("target node")
        ax3.set_ylabel("source node")
        ax3.set_xticks(np.arange(n))
        ax3.set_xticklabels([_nl(i) for i in range(n)], rotation=45, fontsize=6)
        ax3.set_yticks(np.arange(n))
        ax3.set_yticklabels([_nl(i) for i in range(n)], fontsize=6)
        plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
    else:
        ax3.set_title("link_prob (node->node)")
        im3 = ax3.imshow(node_to_node, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        ax3.set_xlabel("target node")
        ax3.set_ylabel("source node")
        ax3.set_xticks(np.arange(n))
        ax3.set_xticklabels([_nl(i) for i in range(n)], rotation=45, fontsize=6)
        ax3.set_yticks(np.arange(n))
        ax3.set_yticklabels([_nl(i) for i in range(n)], fontsize=6)
        plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    # 5) root logits / slot assignment
    if root_logits is not None:
        ax4.set_title("root_logits (node x slot)")
        im4 = ax4.imshow(root_logits, aspect="auto", cmap="magma")
        ax4.set_xlabel("slot id")
        ax4.set_ylabel("node id")
        ax4.set_yticks(np.arange(n))
        ax4.set_yticklabels([_nl(i) for i in range(n)], fontsize=6)
        # Highlight hard assignment (argmax slot) for each node.
        assigned_slot = np.argmax(root_logits, axis=-1)
        ax4.scatter(assigned_slot, np.arange(n), s=18, c="cyan", marker="o", linewidths=0.6, edgecolors="black")
        plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
    else:
        ax4.axis("off")
        ax4.set_title("root_logits unavailable")

    # 6) MoE gate
    ax5.set_title("MoE Gates (head/link)")
    if head_gate is not None:
        h = head_gate.reshape(-1)
        ax5.plot(np.arange(len(h)), h, marker="o", label="head_gate_prob")
    if link_gate is not None:
        l = link_gate.reshape(-1)
        ax5.plot(np.arange(len(l)), l, marker="s", label="link_gate_prob")
    if head_hard is not None:
        hh = head_hard.reshape(-1)
        ax5.step(np.arange(len(hh)), hh, where="mid", label="head_gate_hard", alpha=0.7)
    if link_hard is not None:
        lh = link_hard.reshape(-1)
        ax5.step(np.arange(len(lh)), lh, where="mid", label="link_gate_hard", alpha=0.7)
    if head_sel_idx is None and head_gate is not None:
        head_sel_idx = np.argsort(-np.asarray(head_gate).reshape(-1))[: min(3, len(np.asarray(head_gate).reshape(-1)))]
        head_sel_w = np.asarray(head_gate).reshape(-1)[head_sel_idx]
    if link_sel_idx is None and link_gate is not None:
        link_sel_idx = np.argsort(-np.asarray(link_gate).reshape(-1))[: min(3, len(np.asarray(link_gate).reshape(-1)))]
        link_sel_w = np.asarray(link_gate).reshape(-1)[link_sel_idx]

    if head_sel_idx is not None and head_sel_w is not None:
        head_text = "\n".join(
            [f"h{i}:{int(e)}({float(w):.2f})" for i, (e, w) in enumerate(zip(head_sel_idx.reshape(-1), head_sel_w.reshape(-1)))]
        )
        ax5.text(
            1.02,
            0.95,
            f"head top-k\n{head_text}",
            transform=ax5.transAxes,
            va="top",
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"},
        )
    if link_sel_idx is not None and link_sel_w is not None:
        link_text = "\n".join(
            [f"l{i}:{int(e)}({float(w):.2f})" for i, (e, w) in enumerate(zip(link_sel_idx.reshape(-1), link_sel_w.reshape(-1)))]
        )
        ax5.text(
            1.02,
            0.52,
            f"link top-k\n{link_text}",
            transform=ax5.transAxes,
            va="top",
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"},
        )
    ax5.set_xlabel("expert id")
    ax5.set_ylim(-0.05, 1.05)
    ax5.grid(alpha=0.2)
    if ax5.get_legend_handles_labels()[0]:
        ax5.legend()

    # 7) EOS 专项：每个源节点指向 EOS 的 logit/prob
    eos_logits = link_logits[:, n]
    src_idx = np.arange(n)
    ax6.set_title("EOS Column (per-source)")
    ax6.bar(src_idx - 0.2, eos_logits, width=0.4, label="eos_logit")
    ax6.bar(src_idx + 0.2, eos_prob, width=0.4, label="eos_prob")
    ax6.set_xlabel("source node")
    ax6.set_xticks(src_idx)
    ax6.set_xticklabels([_nl(i) for i in range(n)], rotation=45, fontsize=7)
    ax6.grid(alpha=0.2)
    ax6.legend()

    # 8) EOS 概览文本：比例、Top-k 来源、token 范数
    pred_next = np.argmax(link_prob, axis=-1)
    eos_idx = n
    topk_eos = np.argsort(-eos_prob)[: min(5, n)]
    topk_text = ", ".join([f"{_nl(int(i))}:{float(eos_prob[i]):.2f}" for i in topk_eos]) if n > 0 else "-"
    eos_feat_norm = float(np.linalg.norm(eos_token_feat.reshape(-1))) if eos_token_feat is not None else float("nan")
    changed_cnt = int(len(changed_nodes)) if changed_nodes is not None else 0
    changed_ratio = float(changed_cnt / max(n, 1))
    changed_preview = changed_nodes[:12].tolist() if changed_nodes is not None else []
    raw_eos_ratio = float(np.mean((raw_next == eos_idx).astype(np.float32))) if raw_next is not None and n > 0 else 0.0
    corrected_eos_ratio = float(np.mean((corrected_next == eos_idx).astype(np.float32))) if corrected_next is not None and n > 0 else 0.0
    ax7.axis("off")
    ax7.set_title("EOS Summary")
    ax7.text(
        0.02,
        0.98,
        "\n".join(
            [
                f"eos_pick_ratio: {float((pred_next == eos_idx).mean()):.3f}",
                f"eos_prob_mean: {float(np.mean(eos_prob)):.3f}",
                f"eos_prob_std: {float(np.std(eos_prob)):.3f}",
                f"eos_token_norm: {eos_feat_norm:.3f}",
                f"top_eos_sources: {topk_text}",
                f"changed_cnt: {changed_cnt}",
                f"changed_ratio: {changed_ratio:.3f}",
                f"changed_nodes[:12]: {changed_preview}",
                f"raw_eos_ratio: {raw_eos_ratio:.3f}",
                f"corrected_eos_ratio: {corrected_eos_ratio:.3f}",
            ]
        ),
        transform=ax7.transAxes,
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"},
    )

    raw_argmax_edges = [[int(i), int(v)] for i, v in enumerate(pred_next.tolist()) if int(v) < eos_idx]
    raw_edges = int((raw_next[:n] < eos_idx).sum()) if raw_next is not None else len(raw_argmax_edges)
    corrected_edges = int((corrected_next[:n] < eos_idx).sum()) if corrected_next is not None else raw_edges
    ax0.text(
        0.01,
        0.01,
        f"raw_edges={raw_edges} | corrected_edges={corrected_edges} | changed={changed_cnt}",
        transform=ax0.transAxes,
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
    )

    # 9) Filled box table by coordinates: color shows predicted head-node status.
    ax8.set_title("Filled Boxes by Coordinates (color = predicted head node)")
    head_color = "#d84b3e"   # predicted head
    non_head_color = "#3c7fb1"  # predicted non-head
    for i in range(n):
        x1, y1, x2, y2 = xyxy[i]
        w = max(1e-6, x2 - x1)
        h = max(1e-6, y2 - y1)
        is_head = int(head_pred[i]) == 1
        color = head_color if is_head else non_head_color
        rect = plt.Rectangle((x1, y1), w, h, fill=True, facecolor=color, edgecolor="black", linewidth=1.0, alpha=0.45)
        ax8.add_patch(rect)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        ax8.text(cx, cy, f"{_nl(i)}\nh={head_prob[i]:.2f}", ha="center", va="center", fontsize=8, color="black")

    x_min = float(np.min(xyxy[:, 0]))
    y_min = float(np.min(xyxy[:, 1]))
    x_max = float(np.max(xyxy[:, 2]))
    y_max = float(np.max(xyxy[:, 3]))
    x_pad = max(1e-3, 0.05 * (x_max - x_min + 1e-6))
    y_pad = max(1e-3, 0.05 * (y_max - y_min + 1e-6))
    ax8.set_xlim(x_min - x_pad, x_max + x_pad)
    ax8.set_ylim(y_max + y_pad, y_min - y_pad)
    ax8.set_aspect("equal", adjustable="box")
    ax8.grid(alpha=0.2)
    ax8.text(
        0.01,
        0.99,
        f"head_pred_count={int(head_pred.sum())}/{n} | gamma term uses -gamma*h(target)",
        transform=ax8.transAxes,
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "0.7"},
    )
    ax8.scatter([], [], c=head_color, label="pred head (h>=0.5)")
    ax8.scatter([], [], c=non_head_color, label="pred non-head (h<0.5)")
    ax8.legend(loc="lower left")

    # 10) Reconstructed reading order (side-by-side): prediction vs GT.

    # No titles for cleaner reading-order views

    # Determine image display limits
    if image_path:
        img = Image.open(image_path)
        img_w, img_h = img.size
        ax9_pred.imshow(img, cmap="gray", extent=[0, img_w, img_h, 0])
        ax9_gt.imshow(img, cmap="gray", extent=[0, img_w, img_h, 0])
        disp_xmin, disp_xmax = 0, img_w
        disp_ymin, disp_ymax = 0, img_h
    else:
        img_w, img_h = None, None
        disp_xmin, disp_xmax = x_min - x_pad, x_max + x_pad
        disp_ymin, disp_ymax = y_min - y_pad, y_max + y_pad

    for i in range(n):
        x1, y1, x2, y2 = xyxy[i]
        w = max(1e-6, x2 - x1)
        h = max(1e-6, y2 - y1)

        # Pred subplot: mark predicted heads.
        is_pred_head = pred_heads is not None and i in pred_heads
        edge_color = "purple" if is_pred_head else "gray"
        linewidth = 2.5 if is_pred_head else 1.0
        rect_pred = patches.Rectangle((x1, y1), w, h, linewidth=linewidth, edgecolor=edge_color, facecolor="none")
        ax9_pred.add_patch(rect_pred)
        ax9_pred.text(x1, y1, _nl(i), fontsize=9, color="black",
                      bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1})

        # GT subplot: mark GT heads.
        is_gt_head = gt_heads is not None and i in gt_heads
        gt_edge_color = "green" if is_gt_head else "gray"
        gt_linewidth = 2.5 if is_gt_head else 1.0
        rect_gt = patches.Rectangle((x1, y1), w, h, linewidth=gt_linewidth, edgecolor=gt_edge_color, facecolor="none")
        ax9_gt.add_patch(rect_gt)
        ax9_gt.text(x1, y1, _nl(i), fontsize=9, color="black",
                    bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1})

    if pred_edges is not None:
        for u, v in pred_edges:
            sx = float(0.5 * (xyxy[u, 0] + xyxy[u, 2]))
            sy = float(0.5 * (xyxy[u, 1] + xyxy[u, 3]))
            tx = float(0.5 * (xyxy[v, 0] + xyxy[v, 2]))
            ty = float(0.5 * (xyxy[v, 1] + xyxy[v, 3]))
            arrow = patches.FancyArrowPatch(
                (sx, sy),
                (tx, ty),
                arrowstyle="->,head_width=0.25,head_length=0.4",
                mutation_scale=16,
                color="purple",
                linewidth=2.8,
                alpha=0.8,
            )
            ax9_pred.add_patch(arrow)

    if gt_edges is not None:
        for u, v in gt_edges:
            sx = float(0.5 * (xyxy[u, 0] + xyxy[u, 2]))
            sy = float(0.5 * (xyxy[u, 1] + xyxy[u, 3]))
            tx = float(0.5 * (xyxy[v, 0] + xyxy[v, 2]))
            ty = float(0.5 * (xyxy[v, 1] + xyxy[v, 3]))
            arrow = patches.FancyArrowPatch(
                (sx, sy),
                (tx, ty),
                arrowstyle="->,head_width=0.25,head_length=0.4",
                mutation_scale=14,
                color="green",
                linewidth=2.8,
                alpha=0.8,
            )
            ax9_gt.add_patch(arrow)

    ax9_pred.set_xlim(disp_xmin, disp_xmax)
    ax9_pred.set_ylim(disp_ymax, disp_ymin)  # y-flipped for image
    ax9_pred.set_aspect("equal", adjustable="box")
    ax9_pred.set_axis_off()
    # Hide metric overlay in reading-order view

    ax9_gt.set_xlim(disp_xmin, disp_xmax)
    ax9_gt.set_ylim(disp_ymax, disp_ymin)  # y-flipped for image
    ax9_gt.set_aspect("equal", adjustable="box")
    ax9_gt.set_axis_off()

    fig.tight_layout()
    # Save combined overview only if requested
    if save_combined_format and save_combined_format.lower() == "png" and out_png:
        fig.savefig(out_png, dpi=180)
    plt.close(fig)

    # --- Save individual subplots as standalone PDFs ---
    if save_individual_format and save_individual_format.lower() != "none" and pdf_dir:
        ensure_dir(pdf_dir)
        _draw_standalone_pdfs(
            sample_idx=sample_idx,
            pdf_dir=pdf_dir,
            bbox=bbox,
            xyxy=xyxy,
            head_logits=head_logits,
            link_logits=link_logits,
            link_prob=link_prob,
            head_prob=head_prob,
            head_pred=head_pred,
            root_logits=root_logits,
            slot_assign=slot_assign,
            unique_slots=unique_slots,
            cmap=cmap,
            corrected_scores=corrected_scores,
            node_to_node=node_to_node,
            head_gate=head_gate,
            link_gate=link_gate,
            head_hard=head_hard,
            link_hard=link_hard,
            head_sel_idx=head_sel_idx,
            link_sel_idx=link_sel_idx,
            head_sel_w=head_sel_w,
            link_sel_w=link_sel_w,
            eos_token_feat=eos_token_feat,
            eos_logits=eos_logits,
            eos_prob=eos_prob,
            pred_next=pred_next,
            topk_eos=topk_eos,
            topk_text=topk_text,
            eos_feat_norm=eos_feat_norm,
            changed_nodes=changed_nodes,
            changed_cnt=changed_cnt,
            changed_ratio=changed_ratio,
            changed_preview=changed_preview,
            raw_next=raw_next,
            corrected_next=corrected_next,
            raw_eos_ratio=raw_eos_ratio,
            corrected_eos_ratio=corrected_eos_ratio,
            raw_edges=raw_edges,
            corrected_edges=corrected_edges,
            gt_edges=gt_edges,
            pred_edges=pred_edges,
            gt_heads=gt_heads,
            pred_heads=pred_heads,
            quality_metric_name=quality_metric_name,
            quality_metric_value=quality_metric_value,
            image_path=image_path,
            _nl=_nl,
            fmt=save_individual_format,
        )


# ============================================================
#  Standalone PDF drawing helpers — each creates its own figure
# ============================================================

def _save_individual_fig(fig: plt.Figure, out_dir: str, sample_idx: int, name: str, fmt: str = "pdf") -> None:
    """Save a standalone figure in given format, then close it."""
    ext = fmt.lower()
    if ext not in ("pdf", "png"):
        ext = "pdf"
    path = os.path.join(out_dir, f"sample_{sample_idx:04d}_{name}.{ext}")
    fig.tight_layout()
    # Use bbox_inches tight for png to reduce padding
    if ext == "png":
        fig.savefig(path, dpi=150, format=ext, bbox_inches="tight", pad_inches=0.05)
    else:
        fig.savefig(path, dpi=150, format=ext)
    plt.close(fig)


def _draw_standalone_pdfs(
    sample_idx: int,
    pdf_dir: str,
    bbox,
    xyxy,
    head_logits,
    link_logits,
    link_prob,
    head_prob,
    head_pred,
    root_logits,
    slot_assign,
    unique_slots,
    cmap,
    corrected_scores,
    node_to_node,
    head_gate,
    link_gate,
    head_hard,
    link_hard,
    head_sel_idx,
    link_sel_idx,
    head_sel_w,
    link_sel_w,
    eos_token_feat,
    eos_logits,
    eos_prob,
    pred_next,
    topk_eos,
    topk_text,
    eos_feat_norm,
    changed_nodes,
    changed_cnt,
    changed_ratio,
    changed_preview,
    raw_next,
    corrected_next,
    raw_eos_ratio,
    corrected_eos_ratio,
    raw_edges,
    corrected_edges,
    gt_edges,
    pred_edges,
    gt_heads,
    pred_heads,
    quality_metric_name,
    quality_metric_value,
    image_path,
    _nl,
    fmt: str = "pdf",
) -> None:
    """Create and save each of the 11 subplots as a standalone PDF."""

    n = bbox.shape[0]
    x_min = float(np.min(xyxy[:, 0])); y_min = float(np.min(xyxy[:, 1]))
    x_max = float(np.max(xyxy[:, 2])); y_max = float(np.max(xyxy[:, 3]))
    x_pad = max(1e-3, 0.05 * (x_max - x_min + 1e-6))
    y_pad = max(1e-3, 0.05 * (y_max - y_min + 1e-6))

    # ---- 01: node layout / slot / head ----
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_title(f"Sample {sample_idx} | Node Layout / Slot / Head")
    for i in range(n):
        x1, y1, x2, y2 = xyxy[i]; w = max(1e-6, x2 - x1); h = max(1e-6, y2 - y1)
        color = cmap(int(slot_assign[i] % cmap.N))
        ax.add_patch(plt.Rectangle((x1, y1), w, h, fill=False, edgecolor=color, linewidth=1.5))
        cx, cy = 0.5*(x1+x2), 0.5*(y1+y2)
        ax.plot(cx, cy, marker="o", markersize=3, color=color)
        ax.text(x1, y1, f"{_nl(i)}->s{int(slot_assign[i])}|h={head_prob[i]:.2f}", fontsize=8, color=color)
        if changed_nodes is not None and np.any(changed_nodes == i):
            ax.plot(cx, cy, marker="o", mfc="none", mec="red", mew=1.2, ms=9)
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_max + y_pad, y_min - y_pad)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.text(0.01, 0.01, f"raw_edges={raw_edges} | corrected_edges={corrected_edges} | changed={changed_cnt}",
            transform=ax.transAxes, fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"})
    _save_individual_fig(fig, pdf_dir, sample_idx, "01_node_layout_slot_head", fmt=fmt)

    # ---- 02: head logits/prob ----
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_title("head_logits / head_prob")
    xs = np.arange(n)
    ax.bar(xs - 0.2, head_logits.reshape(-1), width=0.4, label="logit")
    ax.bar(xs + 0.2, head_prob.reshape(-1), width=0.4, label="prob")
    ax.set_xlabel("node idx")
    ax.set_xticks(xs)
    ax.set_xticklabels([_nl(i) for i in range(n)], rotation=45, fontsize=7)
    ax.legend(); ax.grid(alpha=0.2)
    _save_individual_fig(fig, pdf_dir, sample_idx, "02_head_logits_prob", fmt=fmt)

    # ---- 03: link prob heatmap ----
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_title("raw link_prob heatmap (cols: nodes + EOS)")
    im = ax.imshow(link_prob, aspect="auto", cmap="coolwarm")
    ax.set_xlabel("target idx (last=EOS)"); ax.set_ylabel("source idx")
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([_nl(i) for i in range(n)], fontsize=6)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save_individual_fig(fig, pdf_dir, sample_idx, "03_link_prob_heatmap", fmt=fmt)

    # ---- 04: corrected edge_score ----
    fig, ax = plt.subplots(figsize=(8, 6))
    if corrected_scores is not None:
        ax.set_title("corrected edge_score (node->node)")
        im = ax.imshow(corrected_scores[:, :n], aspect="auto", cmap="viridis")
    else:
        ax.set_title("link_prob (node->node)")
        im = ax.imshow(node_to_node, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xlabel("target node"); ax.set_ylabel("source node")
    ax.set_xticks(np.arange(n)); ax.set_xticklabels([_nl(i) for i in range(n)], rotation=45, fontsize=6)
    ax.set_yticks(np.arange(n)); ax.set_yticklabels([_nl(i) for i in range(n)], fontsize=6)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save_individual_fig(fig, pdf_dir, sample_idx, "04_corrected_edge_score", fmt=fmt)

    # ---- 05: root_logits / slot ----
    fig, ax = plt.subplots(figsize=(8, 6))
    if root_logits is not None:
        ax.set_title("root_logits (node x slot)")
        im = ax.imshow(root_logits, aspect="auto", cmap="magma")
        ax.set_xlabel("slot id"); ax.set_ylabel("node id")
        ax.set_yticks(np.arange(n))
        ax.set_yticklabels([_nl(i) for i in range(n)], fontsize=6)
        assigned_slot = np.argmax(root_logits, axis=-1)
        ax.scatter(assigned_slot, np.arange(n), s=18, c="cyan", marker="o", linewidths=0.6, edgecolors="black")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        ax.axis("off"); ax.set_title("root_logits unavailable")
    _save_individual_fig(fig, pdf_dir, sample_idx, "05_root_logits_slot", fmt=fmt)

    # ---- 06: MoE gates ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title("MoE Gates (head/link)")
    has_any = False
    if head_gate is not None:
        ax.plot(np.arange(len(head_gate.reshape(-1))), head_gate.reshape(-1), marker="o", label="head_gate_prob"); has_any = True
    if link_gate is not None:
        ax.plot(np.arange(len(link_gate.reshape(-1))), link_gate.reshape(-1), marker="s", label="link_gate_prob"); has_any = True
    if head_hard is not None:
        ax.step(np.arange(len(head_hard.reshape(-1))), head_hard.reshape(-1), where="mid", label="head_gate_hard", alpha=0.7); has_any = True
    if link_hard is not None:
        ax.step(np.arange(len(link_hard.reshape(-1))), link_hard.reshape(-1), where="mid", label="link_gate_hard", alpha=0.7); has_any = True
    if head_sel_idx is not None and head_sel_w is not None:
        head_text = "\n".join([f"h{i}:{int(e)}({float(w):.2f})" for i, (e, w) in enumerate(zip(head_sel_idx.reshape(-1), head_sel_w.reshape(-1)))])
        ax.text(1.02, 0.95, f"head top-k\n{head_text}", transform=ax.transAxes, va="top", fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"})
    if link_sel_idx is not None and link_sel_w is not None:
        link_text = "\n".join([f"l{i}:{int(e)}({float(w):.2f})" for i, (e, w) in enumerate(zip(link_sel_idx.reshape(-1), link_sel_w.reshape(-1)))])
        ax.text(1.02, 0.52, f"link top-k\n{link_text}", transform=ax.transAxes, va="top", fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"})
    ax.set_xlabel("expert id"); ax.set_ylim(-0.05, 1.05); ax.grid(alpha=0.2)
    if has_any: ax.legend()
    _save_individual_fig(fig, pdf_dir, sample_idx, "06_moe_gates", fmt=fmt)

    # ---- 07: EOS column ----
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_title("EOS Column (per-source)")
    src_idx = np.arange(n)
    ax.bar(src_idx - 0.2, eos_logits, width=0.4, label="eos_logit")
    ax.bar(src_idx + 0.2, eos_prob, width=0.4, label="eos_prob")
    ax.set_xlabel("source node")
    ax.set_xticks(src_idx); ax.set_xticklabels([_nl(i) for i in range(n)], rotation=45, fontsize=7)
    ax.grid(alpha=0.2); ax.legend()
    _save_individual_fig(fig, pdf_dir, sample_idx, "07_eos_column", fmt=fmt)

    # ---- 08: EOS summary ----
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axis("off"); ax.set_title("EOS Summary")
    ax.text(0.02, 0.98,
            "\n".join([
                f"eos_pick_ratio: {float((pred_next == n).mean()):.3f}",
                f"eos_prob_mean: {float(np.mean(eos_prob)):.3f}",
                f"eos_prob_std: {float(np.std(eos_prob)):.3f}",
                f"eos_token_norm: {eos_feat_norm:.3f}",
                f"top_eos_sources: {topk_text}",
                f"changed_cnt: {changed_cnt}",
                f"changed_ratio: {changed_ratio:.3f}",
                f"changed_nodes[:12]: {changed_preview}",
                f"raw_eos_ratio: {raw_eos_ratio:.3f}",
                f"corrected_eos_ratio: {corrected_eos_ratio:.3f}",
            ]),
            transform=ax.transAxes, va="top", fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"})
    _save_individual_fig(fig, pdf_dir, sample_idx, "08_eos_summary", fmt=fmt)

    # ---- 09: filled boxes by head ----
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_title("Filled Boxes by Coordinates (color = predicted head node)")
    head_color = "#d84b3e"; non_head_color = "#3c7fb1"
    for i in range(n):
        x1, y1, x2, y2 = xyxy[i]; w = max(1e-6, x2 - x1); h = max(1e-6, y2 - y1)
        color = head_color if int(head_pred[i]) == 1 else non_head_color
        ax.add_patch(plt.Rectangle((x1, y1), w, h, fill=True, facecolor=color, edgecolor="black", linewidth=1.0, alpha=0.45))
        cx, cy = 0.5*(x1+x2), 0.5*(y1+y2)
        ax.text(cx, cy, f"{_nl(i)}\nh={head_prob[i]:.2f}", ha="center", va="center", fontsize=8, color="black")
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_max + y_pad, y_min - y_pad)
    ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=0.2)
    ax.text(0.01, 0.99, f"head_pred_count={int(head_pred.sum())}/{n}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "0.7"})
    ax.scatter([], [], c=head_color, label="pred head (h>=0.5)")
    ax.scatter([], [], c=non_head_color, label="pred non-head (h<0.5)")
    ax.legend(loc="lower left")
    _save_individual_fig(fig, pdf_dir, sample_idx, "09_filled_boxes_head", fmt=fmt)

    # ---- 10 & 11: reading order pred / GT ----
    _draw_reading_order_pdf(sample_idx, pdf_dir, "10_reading_order_pred", xyxy, n, x_min, x_max, y_min, y_max, x_pad, y_pad,
                            pred_heads, pred_edges, "purple", quality_metric_name, quality_metric_value, image_path, _nl, fmt=fmt)
    _draw_reading_order_pdf(sample_idx, pdf_dir, "11_reading_order_gt", xyxy, n, x_min, x_max, y_min, y_max, x_pad, y_pad,
                            gt_heads, gt_edges, "green", None, None, image_path, _nl, fmt=fmt)


def _draw_reading_order_pdf(sample_idx, pdf_dir, name, xyxy, n,
                            x_min, x_max, y_min, y_max, x_pad, y_pad,
                            heads, edges, edge_color, metric_name, metric_val, image_path, _nl,
                            fmt: str = "pdf"):
    """Standalone reading-order PDF (used for both pred and GT)."""
    fig, ax = plt.subplots(figsize=(10, 10))
    # No title for cleaner reading-order view

    # Determine image extent for imshow
    img_w, img_h = 1, 1
    if image_path:
        img = Image.open(image_path)
        img_w, img_h = img.size
        ax.imshow(img, cmap="gray", extent=[0, img_w, img_h, 0])  # y-flipped for image coords
    else:
        img = None

    # Compute display limits: use full image if available, else bbox extent
    if image_path:
        disp_xmin, disp_xmax = 0, img_w
        disp_ymin, disp_ymax = 0, img_h
    else:
        disp_xmin, disp_xmax = x_min - x_pad, x_max + x_pad
        disp_ymin, disp_ymax = y_min - y_pad, y_max + y_pad

    for i in range(n):
        x1, y1, x2, y2 = xyxy[i]; w = max(1e-6, x2 - x1); h = max(1e-6, y2 - y1)
        is_head = heads is not None and i in heads
        ec = edge_color if is_head else "gray"; lw = 2.5 if is_head else 1.0
        ax.add_patch(patches.Rectangle((x1, y1), w, h, linewidth=lw, edgecolor=ec, facecolor="none"))
        ax.text(x1, y1, _nl(i), fontsize=20, color="black",
                bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1})
    if edges is not None:
        for u, v in edges:
            sx = float(0.5*(xyxy[u, 0]+xyxy[u, 2])); sy = float(0.5*(xyxy[u, 1]+xyxy[u, 3]))
            tx = float(0.5*(xyxy[v, 0]+xyxy[v, 2])); ty = float(0.5*(xyxy[v, 1]+xyxy[v, 3]))
            ax.add_patch(patches.FancyArrowPatch((sx, sy), (tx, ty),
                arrowstyle="->,head_width=0.25,head_length=0.4", mutation_scale=14,
                color=edge_color, linewidth=2.8, alpha=0.8))

    ax.set_xlim(disp_xmin, disp_xmax)
    ax.set_ylim(disp_ymax, disp_ymin)  # y-flipped for image
    ax.set_aspect("equal", adjustable="box")

    # Remove axes, ticks, spines — clean image-only view
    ax.set_axis_off()

    # Hide metric overlay and title

    # Save with 0 padding to eliminate white border
    _save_individual_fig(fig, pdf_dir, sample_idx, name, fmt=fmt)


def dump_sample_json(
    out_json: str,
    sample_idx: int,
    bbox: np.ndarray,
    head_logits: np.ndarray,
    link_logits: np.ndarray,
    model_aux: Dict,
    raw_next: Optional[np.ndarray],
    corrected_next: Optional[np.ndarray],
    changed_nodes: Optional[np.ndarray],
    corrected_scores: Optional[np.ndarray],
    gt_heads: Optional[Set[int]],
    gt_edges: Optional[Set[Tuple[int, int]]],
    pred_heads: Optional[Set[int]],
    pred_edges: Optional[Set[Tuple[int, int]]],
    head_f1: float,
    link_f1: float,
    sentence_acc: float,
) -> None:
    head_prob = 1.0 / (1.0 + np.exp(-head_logits.reshape(-1)))
    link_prob = torch.softmax(torch.tensor(link_logits), dim=-1).numpy()
    n = bbox.shape[0]

    payload = {
        "sample_idx": sample_idx,
        "num_nodes": int(n),
        "bbox_cxcywh": bbox.tolist(),
        "head_logits": head_logits.reshape(-1).tolist(),
        "head_probs": head_prob.tolist(),
        "link_logits": link_logits.tolist(),
        "link_probs": link_prob.tolist(),
        "eos_logits": link_logits[:, n].tolist(),
        "eos_probs": link_prob[:, n].tolist(),
        "eos_prob_mean": float(np.mean(link_prob[:, n])) if n > 0 else 0.0,
        "eos_prob_std": float(np.std(link_prob[:, n])) if n > 0 else 0.0,
        "raw_next": raw_next.tolist() if raw_next is not None else None,
        "corrected_next": corrected_next.tolist() if corrected_next is not None else None,
        "changed_nodes": changed_nodes.tolist() if changed_nodes is not None else None,
        "changed_count": int(len(changed_nodes)) if changed_nodes is not None else 0,
        "corrected_scores": corrected_scores.tolist() if corrected_scores is not None else None,
        "gt_heads": sorted([int(x) for x in gt_heads]) if gt_heads is not None else None,
        "gt_edges": sorted([[int(u), int(v)] for u, v in gt_edges]) if gt_edges is not None else None,
        "pred_heads_corrected": sorted([int(x) for x in pred_heads]) if pred_heads is not None else None,
        "pred_edges_corrected": sorted([[int(u), int(v)] for u, v in pred_edges]) if pred_edges is not None else None,
        "head_f1_corrected": float(head_f1),
        "link_f1_corrected": float(link_f1),
        "sentence_acc_corrected": float(sentence_acc),
    }

    if "root_logits" in model_aux and model_aux["root_logits"] is not None:
        root_logits = _to_numpy(model_aux["root_logits"])
        if root_logits is not None:
            payload["root_logits"] = root_logits.tolist()
            payload["slot_assign"] = np.argmax(root_logits, axis=-1).tolist()

    if "head_group_repr" in model_aux and model_aux["head_group_repr"] is not None:
        hgr = _to_numpy(model_aux["head_group_repr"])
        if hgr is not None:
            payload["head_group_repr_shape"] = list(hgr.shape)

    for k in ["head_moe_gate", "link_moe_gate", "head_moe_hard", "link_moe_hard"]:
        if k in model_aux and model_aux[k] is not None:
            payload[k] = _to_numpy(model_aux[k]).tolist()
    for k in ["moe_head_selected_idx", "moe_link_selected_idx", "moe_head_selected_w", "moe_link_selected_w", "moe_bucket_id"]:
        if k in model_aux and model_aux[k] is not None:
            payload[k] = _to_numpy(model_aux[k]).tolist()
    if "eos_token_feat" in model_aux and model_aux["eos_token_feat"] is not None:
        eos_feat = _to_numpy(model_aux["eos_token_feat"])
        payload["eos_token_feat"] = eos_feat.tolist()
        payload["eos_token_norm"] = float(np.linalg.norm(eos_feat.reshape(-1)))

    eos_idx = n
    pred_next = np.argmax(link_prob, axis=-1)
    payload["pred_next"] = pred_next.tolist()
    payload["pred_edges"] = [[int(i), int(v)] for i, v in enumerate(pred_next.tolist()) if int(v) < eos_idx]

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def iter_target_samples(loader, start_index: int, num_samples: int):
    end_index = start_index + num_samples
    for idx, batch in enumerate(loader):
        if idx < start_index:
            continue
        if idx >= end_index:
            break
        yield idx, batch


def _run_worker(proc_id: int, num_proc: int, args: argparse.Namespace) -> None:
    run_cfg = RuntimeConfig(
        model_name=args.model,
        data_path=args.data_path,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        test_size=args.test_size,
        topk=args.topk,
        num_samples=args.num_samples,
        start_index=args.start_index,
        decode_beta=args.decode_beta,
        decode_gamma=args.decode_gamma,
        decode_mode=args.decode_mode,
        decode_beam_width=args.decode_beam_width,
        decode_beam_max_candidates=args.decode_beam_max_candidates,
        decode_force_single_chain=args.decode_force_single_chain,
        bad_case_metric=args.bad_case_metric,
        keep_if_below=args.keep_if_below,
        rubbing_image_folder=args.rubbing_image_folder,
        node_length=args.node_length,
        zitou_path=args.zitou_path,
        individual_save=args.individual_save,
        combined_save=args.combined_save,
    )

    ensure_dir(run_cfg.output_dir)
    device = choose_device(run_cfg.device)

    test_loader, encoder = getLoader(
        json_path=run_cfg.data_path,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        mode="test",
        seed=run_cfg.seed,
        test_size=run_cfg.test_size,
    )

    # Build char mapping from 字头.json
    idx_to_char = build_zitou_mapping(run_cfg.zitou_path, encoder)

    user_cfg = load_json(args.config)
    model = build_model_from_cfg(run_cfg.model_name, num_classes=len(encoder.class_to_idx), cfg=user_cfg)
    model = model.to(device)
    load_checkpoint(model, run_cfg.checkpoint, device)
    model.eval()

    with torch.no_grad():
        for sample_idx, batch in iter_target_samples(test_loader, run_cfg.start_index, run_cfg.num_samples):
            # Shard by process id
            if num_proc > 1 and ((sample_idx - run_cfg.start_index) % num_proc) != proc_id:
                continue

            if run_cfg.node_length > 0:
                node_len = batch.img_bboxs.shape[0]
                if node_len < run_cfg.node_length:
                    print(f"Skipping sample {sample_idx} due to node length {node_len} < {run_cfg.node_length}")
                    continue

            batch = batch.to(device)
            try:
                head_logits, link_logits, mask = model(
                    batch.img_bboxs,
                    batch.class_label_seq,
                    batch.batch,
                    topk=run_cfg.topk,
                )
            except TypeError:
                head_logits, link_logits, mask = model(
                    batch.img_bboxs,
                    batch.class_label_seq,
                    batch.batch,
                )

            m = mask[0].bool()
            n = _valid_count(m)
            if n <= 0:
                continue

            bbox_np = batch.img_bboxs[:n].detach().cpu().numpy()
            h_np = head_logits[0][:n].detach().cpu().numpy()
            l_np = link_logits[0][:n, : n + 1].detach().cpu().numpy()

            draw_bbox_np = bbox_np
            image_path = None if run_cfg.rubbing_image_folder is None else os.path.join(run_cfg.rubbing_image_folder, batch.filename[0])
            if image_path is not None:
                # Prefer un-augmented pixel bbox for overlay on original image.
                if hasattr(batch, "img_bboxs_noaug_px") and isinstance(batch.img_bboxs_noaug_px, torch.Tensor):
                    draw_bbox_np = batch.img_bboxs_noaug_px[:n].detach().cpu().numpy()
                elif hasattr(batch, "img_bboxs_noaug") and isinstance(batch.img_bboxs_noaug, torch.Tensor):
                    draw_bbox_np = batch.img_bboxs_noaug[:n].detach().cpu().numpy()

            aux = getattr(model, "last_aux", {})
            root_logits = None
            if isinstance(aux, dict) and aux.get("root_logits") is not None:
                root_logits = aux["root_logits"][0][:n]

            head_sel_idx = None
            link_sel_idx = None
            head_sel_w = None
            link_sel_w = None
            if isinstance(aux, dict):
                if aux.get("moe_head_selected_idx") is not None:
                    head_sel_idx = _to_numpy(aux["moe_head_selected_idx"][0])
                if aux.get("moe_link_selected_idx") is not None:
                    link_sel_idx = _to_numpy(aux["moe_link_selected_idx"][0])
                if aux.get("moe_head_selected_w") is not None:
                    head_sel_w = _to_numpy(aux["moe_head_selected_w"][0])
                if aux.get("moe_link_selected_w") is not None:
                    link_sel_w = _to_numpy(aux["moe_link_selected_w"][0])
                # Eval-time fallback: use gate logits to display top-k routing candidates.
                if head_sel_idx is None and aux.get("head_gate_logits") is not None:
                    hg = _to_numpy(aux["head_gate_logits"][0]).reshape(-1)
                    head_sel_idx = np.argsort(-hg)[: min(3, len(hg))]
                    head_sel_w = torch.softmax(torch.tensor(hg), dim=-1).numpy()[head_sel_idx]
                if link_sel_idx is None and aux.get("link_gate_logits") is not None:
                    lg = _to_numpy(aux["link_gate_logits"][0]).reshape(-1)
                    link_sel_idx = np.argsort(-lg)[: min(3, len(lg))]
                    link_sel_w = torch.softmax(torch.tensor(lg), dim=-1).numpy()[link_sel_idx]

            raw_next, corrected_next, changed_nodes, corrected_scores = _decode_with_struct_prior(
                head_logits=h_np,
                link_logits=l_np,
                bbox=bbox_np,
                topk=run_cfg.topk,
                beta=run_cfg.decode_beta,
                gamma=run_cfg.decode_gamma,
                decode_mode=run_cfg.decode_mode,
                beam_width=run_cfg.decode_beam_width,
                beam_max_candidates=run_cfg.decode_beam_max_candidates,
                force_single_chain=run_cfg.decode_force_single_chain,
            )

            gt_heads, gt_edges = _extract_gt_local_sets(batch)
            eos_idx = n
            pred_edges = _next_to_edges(corrected_next[:n], eos_idx=eos_idx)
            pred_heads = _heads_from_edges(n=n, edges=pred_edges)
            head_f1 = _f1_from_sets(pred_heads, gt_heads)
            link_f1 = _f1_from_sets(pred_edges, gt_edges)
            sentence_acc = 1.0 if (pred_heads == gt_heads and pred_edges == gt_edges) else 0.0

            if run_cfg.bad_case_metric == "head_f1":
                metric_val = head_f1
            elif run_cfg.bad_case_metric == "sentence_acc":
                metric_val = sentence_acc
            else:
                metric_val = link_f1

            if metric_val >= float(run_cfg.keep_if_below):
                continue

            # Error type classification (borrowed from eval.py logic)
            error_type = "correct" if sentence_acc == 1.0 else "unknown"
            if sentence_acc != 1.0:
                sentence_error_stats = _analyze_sentence_error_types(gt_edges, pred_edges, n)
                error_counter = sentence_error_stats.get("error_counter", Counter())
                if error_counter:
                    error_type = sorted(error_counter.items(), key=lambda x: (-x[1], x[0]))[0][0]
                else:
                    error_type = "other"

            out_prefix = os.path.join(run_cfg.output_dir, error_type, f"sample_{sample_idx:04d}")
            ensure_dir(out_prefix)

            node_labels = _node_labels_from_batch(batch, encoder, idx_to_char, n)

            draw_sample_figure(
                out_png=os.path.join(out_prefix, "overview.png"),
                sample_idx=sample_idx,
                bbox=draw_bbox_np,
                head_logits=h_np,
                link_logits=l_np,
                root_logits=_to_numpy(root_logits),
                head_gate=_to_numpy(aux.get("head_moe_gate")[0]) if isinstance(aux, dict) and aux.get("head_moe_gate") is not None else None,
                link_gate=_to_numpy(aux.get("link_moe_gate")[0]) if isinstance(aux, dict) and aux.get("link_moe_gate") is not None else None,
                head_hard=_to_numpy(aux.get("head_moe_hard")[0]) if isinstance(aux, dict) and aux.get("head_moe_hard") is not None else None,
                link_hard=_to_numpy(aux.get("link_moe_hard")[0]) if isinstance(aux, dict) and aux.get("link_moe_hard") is not None else None,
                head_sel_idx=head_sel_idx,
                link_sel_idx=link_sel_idx,
                head_sel_w=head_sel_w,
                link_sel_w=link_sel_w,
                eos_token_feat=_to_numpy(aux.get("eos_token_feat")[0]) if isinstance(aux, dict) and aux.get("eos_token_feat") is not None else None,
                raw_next=raw_next,
                corrected_next=corrected_next,
                changed_nodes=changed_nodes,
                corrected_scores=corrected_scores,
                gt_edges=gt_edges,
                pred_edges=pred_edges,
                gt_heads=gt_heads,
                pred_heads=pred_heads,
                quality_metric_name=run_cfg.bad_case_metric,
                quality_metric_value=metric_val,
                image_path=image_path,
                node_labels=node_labels,
                save_individual_format=run_cfg.individual_save,
                pdf_dir=os.path.join(out_prefix, "pdfs"),
                save_combined_format=run_cfg.combined_save,
            )

            aux_sample = {}
            if isinstance(aux, dict):
                for k, v in aux.items():
                    if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] > 0:
                        aux_sample[k] = v[0]
                    else:
                        aux_sample[k] = v

            dump_sample_json(
                out_json=os.path.join(out_prefix, "details.json"),
                sample_idx=sample_idx,
                bbox=bbox_np,
                head_logits=h_np,
                link_logits=l_np,
                model_aux=aux_sample,
                raw_next=raw_next,
                corrected_next=corrected_next,
                changed_nodes=changed_nodes,
                corrected_scores=corrected_scores,
                gt_heads=gt_heads,
                gt_edges=gt_edges,
                pred_heads=pred_heads,
                pred_edges=pred_edges,
                head_f1=head_f1,
                link_f1=link_f1,
                sentence_acc=sentence_acc,
            )

            print(f"[OK][P{proc_id}] sample={sample_idx} -> {out_prefix}")


def main() -> None:
    parser = argparse.ArgumentParser(description="V5 模型重点结果可视化（head/link/root-slot/MoE）")
    parser.add_argument("--model", type=str, default="v5")
    parser.add_argument("--data-path", type=str, default="data.json")
    parser.add_argument("--checkpoint", type=str, default="experiment_set/experiments_v6/ablation_backbone_v5/checkpoints/model_400.pth")
    parser.add_argument("--config", type=str, default="experiment_set/experiments_v6/ablation_backbone_v5/logs/config.json", help="可选：实验 config.json，用于恢复模型开关")
    parser.add_argument("--output-dir", type=str, default="outputs/model_eval_v6_1")
    parser.add_argument("--device", type=str, default="cuda:7")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--decode-beta", type=float, default=0.0)
    parser.add_argument("--decode-gamma", type=float, default=0.5)
    parser.add_argument("--decode-mode", type=str, default="beam", choices=["greedy", "beam"])
    parser.add_argument("--decode-beam-width", type=int, default=8)
    parser.add_argument("--decode-beam-max-candidates", type=int, default=32)
    parser.add_argument("--decode-force-single-chain", action="store_true")
    parser.add_argument("--bad-case-metric", type=str, choices=["link_f1", "head_f1", "sentence_acc"], default="link_f1")
    parser.add_argument("--keep-if-below", type=float, default=1.01, help="仅保留 metric < 该阈值的样本；默认1.01表示不过滤")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--rubbing-image-folder", type=str, default="/workspace/pc_pred/data/rubbing", help="拓片文件夹路径")
    parser.add_argument("--node-length", type=int, default=0, help="过滤节点长度小于该值的样本，0表示不过滤")
    parser.add_argument("--zitou-path", type=str, default="字头.json", help="字头.json 路径，用于标注汉字")
    parser.add_argument("--individual-save", type=str, choices=["pdf", "png", "both", "none"],
                        default="png", help="逐个子图保存格式: pdf|png|both|none")
    parser.add_argument("--combined-save", type=str, choices=["png", "none"],
                        default="png", help="overview 合并图保存格式: png|none")
    parser.add_argument("--num-proc", type=int, default=1, help="并行进程数（>1 会重复加载模型）")
    args = parser.parse_args()
    meta = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "data_path": args.data_path,
        "device": args.device,
        "seed": args.seed,
        "test_size": args.test_size,
        "topk": args.topk,
        "start_index": args.start_index,
        "num_samples": args.num_samples,
        "decode_beta": args.decode_beta,
        "decode_gamma": args.decode_gamma,
        "decode_mode": args.decode_mode,
        "decode_beam_width": args.decode_beam_width,
        "decode_beam_max_candidates": args.decode_beam_max_candidates,
        "decode_force_single_chain": args.decode_force_single_chain,
        "bad_case_metric": args.bad_case_metric,
        "keep_if_below": args.keep_if_below,
        "rubbing_image_folder": args.rubbing_image_folder,
        "zitou_path": args.zitou_path,
        "num_proc": int(args.num_proc),
    }
    ensure_dir(args.output_dir)
    with open(os.path.join(args.output_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    num_proc = max(1, int(args.num_proc))
    if num_proc > 1:
        try:
            mp.set_start_method("spawn")
        except RuntimeError:
            pass
        mp.spawn(_run_worker, args=(num_proc, args), nprocs=num_proc, join=True)
    else:
        _run_worker(0, 1, args)

    print(f"[DONE] 可视化已输出到: {args.output_dir}")


if __name__ == "__main__":
    main()
