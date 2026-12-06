"""Evaluation metrics for multi-chain reading-order prediction.

The definitions here are the ones used in the paper; ``src/eval/evaluate.py``
is a thin loop on top of them.

Chains are built from a predicted edge set (a functional graph with in-degree
<= 1). A page's prediction is a *forest*: several chains, each with a head.

- ``sentence_*``: pooled chain-level precision/recall/F1 (exact chain match).
- ``link_f1``: edge-level F1 over next-node edges.
- ``head_*``: chain-head set precision/recall/F1.
- ``coverage``: fraction of GT nodes covered by matched predicted chains
  (chains matched by maximum block overlap, Hungarian assignment).
- ``prefix_ratio``: fraction of GT nodes on the correct *prefix* of a matched chain.
- ``ade``: mean absolute displacement error of node positions within chains.
"""
from __future__ import annotations

from typing import Dict, Iterable, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

Edge = Tuple[int, int]


def edges_to_chains(edge_set: Iterable[Edge], num_nodes: int) -> list[list[int]]:
    """Convert a functional-graph edge set into a list of node chains."""
    next_of = [-1] * num_nodes
    in_deg = [0] * num_nodes

    for u, v in edge_set:
        if 0 <= u < num_nodes and 0 <= v < num_nodes:
            # If multi-out appears in invalid predictions, keep the first edge.
            if next_of[u] == -1:
                next_of[u] = v
                in_deg[v] += 1

    heads = [i for i in range(num_nodes) if in_deg[i] == 0]
    if not heads:
        heads = list(range(num_nodes))

    chains: list[list[int]] = []
    visited_global: Set[int] = set()

    for h in heads:
        if h in visited_global:
            continue
        cur = h
        chain: list[int] = []
        visited_local: Set[int] = set()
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


def longest_prefix(gt_chain: Sequence[int], pred_chain: Sequence[int]) -> int:
    """Length of the shared prefix of two chains."""
    k = 0
    for g, p in zip(gt_chain, pred_chain):
        if g == p:
            k += 1
        else:
            break
    return k


def common_blocks_cover(gt_chain: Sequence[int], pred_chain: Sequence[int]) -> int:
    """Number of GT nodes covered by order-preserving contiguous blocks (len >= 2)."""
    if len(gt_chain) == 1 or len(pred_chain) == 1:
        return 1 if set(gt_chain) & set(pred_chain) else 0

    pc_index = {v: i for i, v in enumerate(pred_chain)}
    n = len(gt_chain)
    total_cover = 0
    i = 0
    while i < n:
        if gt_chain[i] not in pc_index:
            i += 1
            continue

        j = i
        pc_pos = pc_index[gt_chain[i]]
        while (
            j < n
            and gt_chain[j] in pc_index
            and pc_index[gt_chain[j]] == pc_pos + (j - i)
        ):
            j += 1

        block_len = j - i
        if block_len > 1:  # at least two nodes count as a contiguous block
            total_cover += block_len
            i = j
        else:
            i += 1

    return total_cover


def block_overlap_with_fallback(gt_chain: Sequence[int], pred_chain: Sequence[int]) -> int:
    """Block cover, falling back to plain node overlap when no block matches."""
    overlap = common_blocks_cover(gt_chain, pred_chain)
    if overlap == 0:
        return len(set(gt_chain) & set(pred_chain))
    return overlap


def match_chains_by_overlap_hungarian(
    gt_chains: Sequence[Sequence[int]], pred_chains: Sequence[Sequence[int]]
) -> list[Tuple[int, int, int]]:
    """Maximum-overlap one-to-one matching between GT and predicted chains."""
    n_gt, n_pred = len(gt_chains), len(pred_chains)
    n_max = max(n_gt, n_pred)
    if n_max == 0:
        return []

    weight = np.zeros((n_max, n_max))
    for gi, gc in enumerate(gt_chains):
        for pi, pc in enumerate(pred_chains):
            weight[gi, pi] = block_overlap_with_fallback(gc, pc)

    row_ind, col_ind = linear_sum_assignment(-weight)
    pairs = []
    for gi, pi in zip(row_ind, col_ind):
        if gi < n_gt and pi < n_pred and weight[gi, pi] > 0:
            pairs.append((gi, pi, int(weight[gi, pi])))
    return pairs


def chain_coverage_and_prefix(
    gt_edges: Iterable[Edge], pred_edges: Iterable[Edge], num_nodes: int
) -> Tuple[float, float, Dict[str, int]]:
    """Node coverage, prefix ratio, and chain counts (GT/pred/exact-match)."""
    gt_chains = edges_to_chains(gt_edges, num_nodes)
    pred_chains = edges_to_chains(pred_edges, num_nodes)
    pairs = match_chains_by_overlap_hungarian(gt_chains, pred_chains)

    total_nodes = sum(len(c) for c in gt_chains)
    if total_nodes <= 0:
        return 0.0, 0.0, {"gt_count": len(gt_chains), "pred_count": len(pred_chains), "correct_count": 0}

    covered_nodes = 0
    prefix_nodes = 0
    correct_sentence_count = 0
    for gi, pi, covered_node in pairs:
        gc, pc = gt_chains[gi], pred_chains[pi]
        covered_nodes += covered_node
        prefix_nodes += longest_prefix(gc, pc)
        if gc == pc:
            correct_sentence_count += 1

    return (
        covered_nodes / total_nodes,
        prefix_nodes / total_nodes,
        {
            "gt_count": len(gt_chains),
            "pred_count": len(pred_chains),
            "correct_count": correct_sentence_count,
        },
    )


def chain_positions(edge_set: Iterable[Edge], num_nodes: int) -> Dict[int, int]:
    """Map node id -> position inside its chain."""
    pos: Dict[int, int] = {}
    for chain in edges_to_chains(edge_set, num_nodes):
        for idx, node in enumerate(chain):
            pos[node] = idx
    return pos


def ade_stats(gt_edges: Iterable[Edge], pred_edges: Iterable[Edge], num_nodes: int) -> Tuple[float, int]:
    """Sum of absolute position errors and the node count it is normalised by."""
    if num_nodes <= 0:
        return 0.0, 0
    gt_pos = chain_positions(gt_edges, num_nodes)
    pred_pos = chain_positions(pred_edges, num_nodes)
    total_abs_error = 0.0
    for node in range(num_nodes):
        total_abs_error += abs(gt_pos.get(node, 0) - pred_pos.get(node, 0))
    return float(total_abs_error), int(num_nodes)


def head_prf(pred_heads: Set[int], gt_heads: Set[int]) -> Tuple[float, float, float]:
    """Precision / recall / F1 of the predicted chain-head set."""
    tp = len(pred_heads & gt_heads)
    precision = tp / len(pred_heads) if pred_heads else 0.0
    recall = tp / len(gt_heads) if gt_heads else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def link_f1(pred_edges: Set[Edge], gt_edges: Set[Edge]) -> float:
    """Edge-level F1 over predicted next-node edges."""
    tp = len(pred_edges & gt_edges)
    fp = len(pred_edges - gt_edges)
    fn = len(gt_edges - pred_edges)
    return (2 * tp) / (2 * tp + fp + fn + 1e-6)


def check_chain_validity(
    pred_edges: Iterable[Edge], pred_head_ids: Iterable[int], num_nodes: int
) -> Tuple[bool, str]:
    """Check that the prediction is a valid forest (functional graph, no cycles)."""
    if num_nodes <= 0:
        return False, "empty_graph"

    next_of = [-1] * num_nodes
    in_deg = [0] * num_nodes

    for u, v in pred_edges:
        if u < 0 or v < 0 or u >= num_nodes or v >= num_nodes:
            return False, "index_error"
        if next_of[u] != -1:
            return False, "multi_out"
        next_of[u] = v
        in_deg[v] += 1
        if in_deg[v] > 1:
            return False, "multi_in"

    heads_from_edges = {i for i in range(num_nodes) if in_deg[i] == 0}
    if len(heads_from_edges) == 0:
        return False, "no_head"

    if len(pred_head_ids) > 0 and set(pred_head_ids) != heads_from_edges:
        return False, "head_set_mismatch"

    expected_edges = num_nodes - len(heads_from_edges)
    if len(pred_edges) != expected_edges:
        return False, "wrong_edge_count_forest"

    state = [0] * num_nodes  # 0=unvisited, 1=visiting, 2=done

    def has_cycle(start: int) -> bool:
        cur = start
        path = []
        while cur != -1:
            if state[cur] == 1:
                return True
            if state[cur] == 2:
                break
            state[cur] = 1
            path.append(cur)
            cur = next_of[cur]
        for node in path:
            state[node] = 2
        return False

    for node in range(num_nodes):
        if state[node] == 0 and has_cycle(node):
            return False, "cycle"

    covered = set()
    for h in heads_from_edges:
        cur = h
        while cur != -1 and cur not in covered:
            covered.add(cur)
            cur = next_of[cur]

    if len(covered) != num_nodes:
        return False, "disconnected"

    return True, "valid"


def sentence_prf(
    correct: int, num_pred: int, num_gt: int
) -> Tuple[float, float, float]:
    """Pooled chain-level precision / recall / F1."""
    precision = correct / (num_pred + 1e-6)
    recall = correct / (num_gt + 1e-6)
    f1 = (2 * precision * recall) / (precision + recall + 1e-6)
    return float(precision), float(recall), float(f1)
