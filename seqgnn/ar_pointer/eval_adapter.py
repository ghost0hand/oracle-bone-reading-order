from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn


class ARPointerEvalAdapter(nn.Module):
    """
    Adapt AR pointer outputs into head/link logits for eval.py.
    """

    def __init__(self, ar_model: nn.Module, logit_high: float = 5.0, logit_low: float = -5.0):
        super().__init__()
        self.ar_model = ar_model
        self.logit_high = float(logit_high)
        self.logit_low = float(logit_low)
        self.last_aux = None

    @staticmethod
    def _split_by_batch(batch_idx: torch.Tensor, batch_size: int) -> List[torch.Tensor]:
        indices = []
        for b in range(batch_size):
            indices.append(torch.nonzero(batch_idx == b, as_tuple=False).squeeze(-1))
        return indices

    @staticmethod
    def _edges_to_next_of(edges: List[Tuple[int, int]], num_nodes: int) -> List[int]:
        eos = num_nodes
        next_of = [eos] * num_nodes
        for u, v in edges:
            if 0 <= u < num_nodes and 0 <= v < num_nodes:
                next_of[u] = v
        return next_of

    def _build_logits_for_graph(self, heads: List[int], edges: List[Tuple[int, int]], num_nodes: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        head_logits = torch.full((num_nodes, 1), self.logit_low, device=device)
        if heads:
            head_idx = torch.tensor(heads, dtype=torch.long, device=device)
            head_logits[head_idx] = self.logit_high

        link_logits = torch.full((num_nodes, num_nodes + 1), self.logit_low, device=device)
        next_of = self._edges_to_next_of(edges, num_nodes)
        for u, v in enumerate(next_of):
            link_logits[u, v] = self.logit_high

        return head_logits, link_logits

    def forward(self, x_bbox: torch.Tensor, x_cls: torch.Tensor, batch_idx: torch.Tensor, *args, **kwargs):
        if batch_idx.numel() == 0:
            return (
                torch.zeros((0, 0, 1), device=x_bbox.device),
                torch.zeros((0, 0, 1), device=x_bbox.device),
                torch.zeros((0, 0), dtype=torch.bool, device=x_bbox.device),
            )

        batch_size = int(batch_idx.max().item()) + 1
        indices = self._split_by_batch(batch_idx, batch_size)
        max_n = max(int(idx.numel()) for idx in indices) if indices else 0

        head_batch = []
        link_batch = []
        mask_batch = []

        for idx in indices:
            bbox = x_bbox[idx]
            cls = x_cls[idx]
            num_nodes = int(bbox.shape[0])

            if num_nodes == 0:
                head_logits = torch.zeros((0, 1), device=x_bbox.device)
                link_logits = torch.zeros((0, 1), device=x_bbox.device)
            else:
                with torch.no_grad():
                    out = self.ar_model.decode_greedy(bbox, cls)
                head_list = sorted(list(out.heads))
                edge_list = sorted(list(out.edges))
                head_logits, link_logits = self._build_logits_for_graph(
                    head_list,
                    edge_list,
                    num_nodes,
                    device=x_bbox.device,
                )

            head_full = torch.full((max_n, 1), self.logit_low, device=x_bbox.device)
            link_full = torch.full((max_n, max_n + 1), self.logit_low, device=x_bbox.device)
            if num_nodes > 0:
                head_full[:num_nodes] = head_logits
                link_full[:num_nodes, : num_nodes + 1] = link_logits

            head_logits = head_full
            link_logits = link_full

            mask = torch.zeros((max_n,), dtype=torch.bool, device=x_bbox.device)
            if num_nodes > 0:
                mask[:num_nodes] = True

            head_batch.append(head_logits)
            link_batch.append(link_logits)
            mask_batch.append(mask)

        head_logits = torch.stack(head_batch, dim=0)
        link_logits = torch.stack(link_batch, dim=0)
        mask = torch.stack(mask_batch, dim=0)

        return head_logits, link_logits, mask