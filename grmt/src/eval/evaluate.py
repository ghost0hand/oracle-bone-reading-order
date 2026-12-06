"""The single evaluation entry point.

Loads a checkpoint (or takes a model), runs batched inference on the frozen test
split, decodes chains, and returns the paper metrics. Predictions are dumped to
one jsonl per run so that any downstream table can be recomputed from them.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import torch
from tqdm import tqdm

from src.utils import metrics as M
from src.utils.decode import reconstruct_chains_from_logits


class _ForwardWrapper(torch.nn.Module):
    def __init__(self, model, top_k: int):
        super().__init__()
        self.model = model
        self.top_k = int(top_k)

    def forward(self, x_bbox, x_cls, batch_idx):
        return self.model(x_bbox, x_cls, batch_idx, topk=self.top_k)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    eval_cfg: dict,
    dump_path: Optional[str] = None,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Run inference and return pooled metrics.

    Args:
        model: trained model (set to eval here).
        loader: iterable of PyG batches, batch_size=1.
        device: torch device.
        eval_cfg: dict with keys ``top_k``, ``min_nodes_for_eval``,
            ``decode_mode``, ``beam_width``, ``beam_max_candidates``,
            ``head_ptr_weight``.
        dump_path: optional jsonl path for per-page predictions.

    Returns:
        dict with sentence/link/head/coverage/prefix/ADE metrics.
    """
    model.eval()
    forward = _ForwardWrapper(model, top_k=eval_cfg.get("top_k", 15))
    min_nodes = int(eval_cfg.get("min_nodes_for_eval", 2))
    decode_mode = eval_cfg.get("decode_mode", "greedy")
    beam_width = int(eval_cfg.get("beam_width", 8))
    beam_max_candidates = int(eval_cfg.get("beam_max_candidates", 8))
    head_ptr_weight = float(eval_cfg.get("head_ptr_weight", 0.0))

    totals = {
        "samples": 0,
        "gt_chains": 0,
        "pred_chains": 0,
        "correct_chains": 0,
        "valid": 0.0,
        "link_f1": 0.0,
        "head_f1": 0.0,
        "coverage": 0.0,
        "prefix": 0.0,
        "head_p": 0.0,
        "head_r": 0.0,
        "ade_abs": 0.0,
        "ade_nodes": 0,
    }
    buckets: Dict[int, Dict[str, float]] = {}

    dump_file = open(dump_path, "w", encoding="utf-8") if dump_path else None
    try:
        for step, batch in enumerate(tqdm(loader, total=max_batches or len(loader), desc="eval", leave=False)):
            if max_batches is not None and step >= int(max_batches):
                break
            batch = batch.to(device)
            head_logits, link_logits, mask = forward(
                batch.img_bboxs, batch.class_label_seq, batch.batch
            )

            h_logits = head_logits[0]
            l_logits = link_logits[0]
            m_mask = mask[0].bool()
            valid_nodes = int(m_mask.sum().item())
            if valid_nodes < min_nodes:
                continue

            gt_edges = {tuple(e) for e in batch.link_edges.cpu().tolist()}
            gt_heads = set(batch.head_ids.cpu().tolist())

            aux = getattr(model, "last_aux", None) or {}
            head_ptr_logits = _first(aux.get("head_ptr_logits"))
            prev_link_logits = _first(aux.get("prev_link_logits"))
            group_compat = _first(aux.get("group_compat"))
            tail_logits = _first(aux.get("tail_logits"))

            pred_chains, pred_edges = reconstruct_chains_from_logits(
                h_logits,
                l_logits,
                batch.img_bboxs,
                m_mask,
                eval_cfg.get("top_k", 15),
                head_ptr_logits=head_ptr_logits,
                head_ptr_weight=head_ptr_weight,
                group_compat=group_compat,
                prev_link_logits=prev_link_logits,
                tail_logits=tail_logits,
                decode_mode=decode_mode,
                beam_width=beam_width,
                beam_max_candidates=beam_max_candidates,
            )
            pred_edges = {tuple(e) for e in pred_edges}
            pred_heads = {chain[0] for chain in pred_chains}

            coverage, prefix, chain_stats = M.chain_coverage_and_prefix(
                gt_edges, pred_edges, valid_nodes
            )
            head_p, head_r, head_f1 = M.head_prf(pred_heads, gt_heads)
            valid, _ = M.check_chain_validity(pred_edges, pred_heads, valid_nodes)
            ade_abs, ade_n = M.ade_stats(gt_edges, pred_edges, valid_nodes)
            ade = ade_abs / max(ade_n, 1)

            totals["samples"] += 1
            totals["link_f1"] += M.link_f1(pred_edges, gt_edges)
            totals["head_f1"] += head_f1
            totals["gt_chains"] += chain_stats["gt_count"]
            totals["pred_chains"] += chain_stats["pred_count"]
            totals["correct_chains"] += chain_stats["correct_count"]
            totals["valid"] += float(valid)
            totals["coverage"] += coverage
            totals["prefix"] += prefix
            totals["head_p"] += head_p
            totals["head_r"] += head_r
            totals["ade_abs"] += ade_abs
            totals["ade_nodes"] += ade_n

            b = buckets.setdefault(
                _bin_of(valid_nodes),
                {"n": 0, "chains": 0, "gt": 0, "pred": 0, "cov": 0.0, "ade": 0.0},
            )
            b["n"] += 1
            b["chains"] += chain_stats["correct_count"]
            b["gt"] += chain_stats["gt_count"]
            b["pred"] += chain_stats["pred_count"]
            b["cov"] += coverage
            b["ade"] += ade

            if dump_file is not None:
                dump_file.write(
                    json.dumps(
                        {
                            "gt_chains": [sorted(c) for c in _chains(gt_edges, valid_nodes)],
                            "pred_chains": pred_chains,
                            "gt_edges": sorted(gt_edges),
                            "pred_edges": sorted(pred_edges),
                            "valid_nodes": valid_nodes,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if dump_file is not None:
            dump_file.close()

    n = max(totals["samples"], 1)
    s_p, s_r, s_f1 = M.sentence_prf(
        totals["correct_chains"], totals["pred_chains"], totals["gt_chains"]
    )
    result = {
        "total_samples": totals["samples"],
        "sentence_precision": s_p,
        "sentence_recall": s_r,
        "sentence_f1": s_f1,
        # link/head F1 are averaged over pages (macro), S-F1 is pooled over chains.
        "link_f1": totals["link_f1"] / n,
        "head_precision": totals["head_p"] / n,
        "head_recall": totals["head_r"] / n,
        "head_f1": totals["head_f1"] / n,
        "coverage": totals["coverage"] / n,
        "prefix_ratio": totals["prefix"] / n,
        "ade": totals["ade_abs"] / max(totals["ade_nodes"], 1),
        "valid_chain_rate": totals["valid"] / n,
        "gt_sentence_count": totals["gt_chains"],
        "pred_sentence_count": totals["pred_chains"],
        "correct_sentence_count": totals["correct_chains"],
    }
    result["buckets"] = {
        BIN_LABELS[k]: {
            "N": v["n"],
            "sentence_f1": M.sentence_prf(v["chains"], v["pred"], v["gt"])[2],
            "coverage": v["cov"] / max(v["n"], 1),
            "ade": v["ade"] / max(v["n"], 1),
        }
        for k, v in sorted(buckets.items())
    }
    return result


BIN_LABELS = ("0-5", "6-10", "11+")


def _bin_of(num_nodes: int) -> int:
    """Length bin id: 0 = [0,5], 1 = [6,10], 2 = [11, inf)."""
    if num_nodes <= 5:
        return 0
    if num_nodes <= 10:
        return 1
    return 2


def _first(x):
    """Take the batch-0 slice of an auxiliary tensor, if present."""
    if x is None:
        return None
    return x[0] if x.dim() == 3 else x


def _chains(edges, num_nodes):
    return M.edges_to_chains(edges, num_nodes)


def load_checkpoint(model: torch.nn.Module, path: str, device: torch.device) -> None:
    """Load a plain state dict into ``model``."""
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)


def save_metrics(result: Dict[str, float], path: Path) -> None:
    """Write the metric dict (minus per-bucket detail duplication) as json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
