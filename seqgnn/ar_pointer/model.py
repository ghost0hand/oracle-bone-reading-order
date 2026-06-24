from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch


@dataclass
class DecodeResult:
    chains: List[List[int]]
    edges: Set[Tuple[int, int]]
    heads: Set[int]


class ARPointerForestModel(nn.Module):
    """
    Autoregressive pointer decoder for forest-chain prediction.

    It predicts a sequence of actions over {node indices, EOS_CHAIN}:
    - choose a node: append node to current chain and mark visited
    - choose EOS_CHAIN: close current chain
    """

    def __init__(
        self,
        num_classes: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        half = d_model // 2

        self.label_emb = nn.Embedding(num_classes + 1, half)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, half),
            nn.GELU(),
            nn.Linear(half, half),
        )
        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=max(1, num_layers))

        self.query_proj = nn.Linear(d_model, d_model)
        self.eos_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        self.max_decode_steps = 2048
        self.step_pos_emb = nn.Embedding(self.max_decode_steps, d_model)
        self.bos_token = nn.Parameter(torch.randn(d_model) * 0.02)
        self.eos_token = nn.Parameter(torch.randn(d_model) * 0.02)

    def encode_graph(self, bbox: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        emb_cls = self.label_emb(cls)
        emb_bbox = self.bbox_emb(bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x = x.unsqueeze(0)
        feat = self.encoder(x)
        return feat.squeeze(0)

    def encode_batch(
        self,
        bbox_all: torch.Tensor,
        cls_all: torch.Tensor,
        batch_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb_cls = self.label_emb(cls_all)
        emb_bbox = self.bbox_emb(bbox_all * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        feat_dense = self.encoder(x_dense, src_key_padding_mask=~mask)
        feat_dense = feat_dense.masked_fill(~mask.unsqueeze(-1), 0.0)
        return feat_dense, mask

    @staticmethod
    def _extract_gt_chains(
        num_nodes: int,
        head_ids: torch.Tensor,
        link_edges: torch.Tensor,
    ) -> List[List[int]]:
        next_of = [-1] * num_nodes
        in_deg = [0] * num_nodes

        if link_edges.numel() > 0:
            for u, v in link_edges.tolist():
                if 0 <= u < num_nodes and 0 <= v < num_nodes:
                    next_of[u] = v
                    in_deg[v] += 1

        heads = [int(h) for h in head_ids.tolist() if 0 <= int(h) < num_nodes]
        if not heads:
            heads = [i for i in range(num_nodes) if in_deg[i] == 0]

        chains: List[List[int]] = []
        visited = [False] * num_nodes

        for h in sorted(set(heads)):
            if visited[h]:
                continue
            cur = h
            chain: List[int] = []
            local_seen = set()
            while 0 <= cur < num_nodes and cur not in local_seen and not visited[cur]:
                local_seen.add(cur)
                visited[cur] = True
                chain.append(cur)
                cur = next_of[cur]
            if chain:
                chains.append(chain)

        for i in range(num_nodes):
            if not visited[i]:
                chains.append([i])

        chains.sort(key=lambda c: c[0])
        return chains

    @staticmethod
    def _build_target_actions(chains: Sequence[Sequence[int]], num_nodes: int, device: torch.device) -> torch.Tensor:
        eos = num_nodes
        actions: List[int] = []
        for ch in chains:
            for u in ch:
                actions.append(int(u))
            actions.append(eos)
        if not actions:
            actions = [eos]
        return torch.tensor(actions, dtype=torch.long, device=device)

    @staticmethod
    def _build_valid_action_mask(remaining: torch.Tensor, in_chain: bool) -> torch.Tensor:
        # remaining: [N] bool
        n = remaining.shape[0]
        valid = torch.zeros(n + 1, device=remaining.device, dtype=torch.bool)
        valid[:n] = remaining
        if in_chain:
            valid[n] = True
        return valid

    def _action_logits(self, hidden: torch.Tensor, node_feat: torch.Tensor) -> torch.Tensor:
        query = self.query_proj(hidden)
        node_scores = torch.matmul(node_feat, query)
        eos_score = self.eos_head(hidden).squeeze(-1)
        return torch.cat([node_scores, eos_score.view(1)], dim=0)

    @staticmethod
    def _build_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)

    def _embed_action_tokens(
        self,
        memory: torch.Tensor,
        token_ids: torch.Tensor,
        eos_index: int,
    ) -> torch.Tensor:
        # memory: [B, N, D], token_ids: [B, T]
        bsz, _, d_model = memory.shape
        _, t = token_ids.shape
        token_ids = token_ids.clamp(min=0, max=eos_index)

        emb = memory.new_zeros((bsz, t, d_model))
        is_eos = token_ids == eos_index
        is_node = ~is_eos

        if bool(is_node.any()):
            b_idx, t_idx = torch.nonzero(is_node, as_tuple=True)
            n_idx = token_ids[b_idx, t_idx]
            emb[b_idx, t_idx] = memory[b_idx, n_idx]
        if bool(is_eos.any()):
            emb[is_eos] = self.eos_token

        pos = torch.arange(t, device=memory.device).clamp(max=self.max_decode_steps - 1)
        emb = emb + self.step_pos_emb(pos).unsqueeze(0)
        return emb

    def _pointer_logits_from_hidden(self, hidden: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        # hidden: [B, T, D], memory: [B, N, D]
        query = self.query_proj(hidden)
        node_scores = torch.einsum("btd,bnd->btn", query, memory)
        eos_scores = self.eos_head(hidden).squeeze(-1)
        return torch.cat([node_scores, eos_scores.unsqueeze(-1)], dim=-1)

    def _build_valid_masks_from_teacher_actions(
        self,
        dense_mask: torch.Tensor,
        action_pad: torch.Tensor,
        action_active: torch.Tensor,
    ) -> torch.Tensor:
        bsz, max_n = dense_mask.shape
        _, max_t = action_pad.shape
        device = dense_mask.device

        remaining = dense_mask.clone()
        in_chain = torch.zeros((bsz,), dtype=torch.bool, device=device)
        valid_masks = torch.zeros((bsz, max_t, max_n + 1), dtype=torch.bool, device=device)

        for t in range(max_t):
            active = action_active[:, t]
            cur_valid = torch.zeros((bsz, max_n + 1), dtype=torch.bool, device=device)
            cur_valid[:, :max_n] = remaining
            cur_valid[:, max_n] = in_chain
            valid_masks[:, t] = cur_valid & active.unsqueeze(-1)

            if not bool(active.any()):
                continue

            a = action_pad[:, t]
            is_eos = (a == max_n) & active
            is_node = (a < max_n) & active
            if bool(is_node.any()):
                b_idx = torch.nonzero(is_node, as_tuple=False).squeeze(-1)
                n_idx = a[b_idx]
                remaining[b_idx, n_idx] = False
            in_chain = torch.where(is_eos, torch.zeros_like(in_chain), in_chain)
            in_chain = torch.where(is_node, torch.ones_like(in_chain), in_chain)

        return valid_masks

    def teacher_forcing_loss(
        self,
        bbox: torch.Tensor,
        cls: torch.Tensor,
        head_ids: torch.Tensor,
        link_edges: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = int(bbox.shape[0])
        if num_nodes == 0:
            return bbox.sum() * 0.0

        node_feat = self.encode_graph(bbox, cls)
        return self.teacher_forcing_loss_from_node_feat(node_feat, head_ids, link_edges)

    def teacher_forcing_loss_from_node_feat(
        self,
        node_feat: torch.Tensor,
        head_ids: torch.Tensor,
        link_edges: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = int(node_feat.shape[0])
        if num_nodes == 0:
            return node_feat.sum() * 0.0
        feat_dense = node_feat.unsqueeze(0)
        dense_mask = torch.ones((1, num_nodes), device=node_feat.device, dtype=torch.bool)
        return self.teacher_forcing_loss_batched(
            feat_dense,
            dense_mask,
            [head_ids],
            [link_edges],
        )

    def teacher_forcing_loss_batched(
        self,
        feat_dense: torch.Tensor,
        dense_mask: torch.Tensor,
        head_ids_list: List[torch.Tensor],
        link_edges_list: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Parallel teacher-forcing over a batch of graphs.
        Each graph keeps its own action sequence, while decoding is vectorized
        per time-step across graphs.
        """
        bsz, max_n, d_model = feat_dense.shape
        device = feat_dense.device

        valid_lens = dense_mask.sum(dim=1).long()
        target_actions: List[torch.Tensor] = []
        max_t = 0

        for b in range(bsz):
            n = int(valid_lens[b].item())
            if n <= 0:
                t = torch.zeros((0,), dtype=torch.long, device=device)
            else:
                chains = self._extract_gt_chains(n, head_ids_list[b], link_edges_list[b])
                t = self._build_target_actions(chains, n, device)
            target_actions.append(t)
            max_t = max(max_t, int(t.numel()))

        if max_t == 0:
            return feat_dense.sum() * 0.0

        action_pad = torch.zeros((bsz, max_t), dtype=torch.long, device=device)
        action_active = torch.zeros((bsz, max_t), dtype=torch.bool, device=device)
        for b, t in enumerate(target_actions):
            if t.numel() > 0:
                n_local = int(valid_lens[b].item())
                t_global = t.clone()
                t_global[t_global == n_local] = max_n
                action_pad[b, : t.numel()] = t_global
                action_active[b, : t.numel()] = True

        bos_col = torch.full((bsz, 1), fill_value=max_n, dtype=torch.long, device=device)
        if max_t > 1:
            prev_actions = action_pad[:, :-1]
            dec_in_ids = torch.cat([bos_col, prev_actions], dim=1)
        else:
            dec_in_ids = bos_col

        dec_in = self._embed_action_tokens(feat_dense, dec_in_ids, eos_index=max_n)
        causal_mask = self._build_causal_mask(dec_in.shape[1], device=device)

        dec_out = self.decoder(
            tgt=dec_in,
            memory=feat_dense,
            tgt_mask=causal_mask,
            memory_key_padding_mask=~dense_mask,
            tgt_key_padding_mask=~action_active,
        )

        logits = self._pointer_logits_from_hidden(dec_out, feat_dense)
        valid_masks = self._build_valid_masks_from_teacher_actions(dense_mask, action_pad, action_active)
        very_neg = torch.finfo(logits.dtype).min
        logits = logits.masked_fill(~valid_masks, very_neg)

        loss_all = F.cross_entropy(
            logits.reshape(-1, max_n + 1),
            action_pad.reshape(-1),
            reduction="none",
        ).view(bsz, max_t)

        active_f = action_active.float()
        total = (loss_all * active_f).sum()
        denom = active_f.sum().clamp(min=1.0)
        return total / denom

    def decode_greedy(self, bbox: torch.Tensor, cls: torch.Tensor, max_steps_factor: int = 3) -> DecodeResult:
        num_nodes = int(bbox.shape[0])
        if num_nodes == 0:
            return DecodeResult(chains=[], edges=set(), heads=set())

        node_feat = self.encode_graph(bbox, cls)
        remaining = torch.ones(num_nodes, device=bbox.device, dtype=torch.bool)
        in_chain = False
        eos_index = num_nodes
        action_hist: List[int] = []

        chains: List[List[int]] = []
        cur_chain: List[int] = []

        max_steps = max(3, max_steps_factor * num_nodes)
        for _ in range(max_steps):
            if not remaining.any() and not in_chain:
                break

            if action_hist:
                prev_actions = torch.tensor(action_hist, device=node_feat.device, dtype=torch.long).unsqueeze(0)
                dec_in_ids = torch.cat(
                    [torch.full((1, 1), eos_index, device=node_feat.device, dtype=torch.long), prev_actions],
                    dim=1,
                )
            else:
                dec_in_ids = torch.full((1, 1), eos_index, device=node_feat.device, dtype=torch.long)

            dec_in = self._embed_action_tokens(node_feat.unsqueeze(0), dec_in_ids, eos_index=eos_index)
            causal_mask = self._build_causal_mask(dec_in.shape[1], device=node_feat.device)
            dec_out = self.decoder(
                tgt=dec_in,
                memory=node_feat.unsqueeze(0),
                tgt_mask=causal_mask,
            )
            hidden = dec_out[:, -1:, :]
            logits = self._pointer_logits_from_hidden(hidden, node_feat.unsqueeze(0))[0, 0]

            valid_mask = self._build_valid_action_mask(remaining, in_chain)
            very_neg = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(~valid_mask, very_neg)

            action = int(torch.argmax(logits).item())
            action_hist.append(action)
            if action == eos_index:
                if cur_chain:
                    chains.append(cur_chain)
                    cur_chain = []
                in_chain = False
                continue

            if action < 0 or action >= num_nodes or not bool(remaining[action]):
                # Safety fallback for pathological states.
                action = int(torch.where(remaining)[0][0].item())

            cur_chain.append(action)
            remaining[action] = False
            in_chain = True

            if not remaining.any():
                if cur_chain:
                    chains.append(cur_chain)
                    cur_chain = []
                in_chain = False

        if cur_chain:
            chains.append(cur_chain)

        # Any residue node becomes singleton chain.
        for idx in torch.where(remaining)[0].tolist():
            chains.append([int(idx)])

        chains = [c for c in chains if len(c) > 0]
        heads = {c[0] for c in chains}
        edges: Set[Tuple[int, int]] = set()
        for c in chains:
            for i in range(len(c) - 1):
                edges.add((c[i], c[i + 1]))

        return DecodeResult(chains=chains, edges=edges, heads=heads)
