import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, GINConv, SAGEConv, TransformerConv
from torch_geometric.utils import to_dense_batch


def pairwise_geometry(cxcywh: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = cxcywh.unbind(-1)
    dx = cx.unsqueeze(2) - cx.unsqueeze(1)
    dy = cy.unsqueeze(2) - cy.unsqueeze(1)

    dist = torch.sqrt(dx ** 2 + dy ** 2)
    dist = dist / (dist.mean(dim=(1, 2), keepdim=True) + 1e-6)

    dw = torch.log(w.unsqueeze(2) / w.unsqueeze(1))
    dh = torch.log(h.unsqueeze(2) / h.unsqueeze(1))
    angle = torch.atan2(dy, dx) / torch.pi

    geom = torch.stack([dist, angle, dw, dh], dim=-1)
    valid = mask.unsqueeze(1) & mask.unsqueeze(2)
    return geom.masked_fill(~valid.unsqueeze(-1), 0)


def pairwise_geometry_rich(cxcywh: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = cxcywh.unbind(-1)
    w = w.clamp(min=1e-4)
    h = h.clamp(min=1e-4)

    xi1 = cx - w / 2.0
    yi1 = cy - h / 2.0
    xi2 = cx + w / 2.0
    yi2 = cy + h / 2.0

    dx = cx.unsqueeze(2) - cx.unsqueeze(1)
    dy = cy.unsqueeze(2) - cy.unsqueeze(1)
    dist = torch.sqrt(dx ** 2 + dy ** 2)

    base_scale = (w.mean(dim=1, keepdim=True) + h.mean(dim=1, keepdim=True)).unsqueeze(-1)
    dist = dist / (base_scale + 1e-6)

    angle = torch.atan2(dy, dx) / torch.pi
    dw = torch.log((w.unsqueeze(2) + 1e-6) / (w.unsqueeze(1) + 1e-6))
    dh = torch.log((h.unsqueeze(2) + 1e-6) / (h.unsqueeze(1) + 1e-6))

    inter_w = (torch.minimum(xi2.unsqueeze(2), xi2.unsqueeze(1)) - torch.maximum(xi1.unsqueeze(2), xi1.unsqueeze(1))).clamp(min=0)
    inter_h = (torch.minimum(yi2.unsqueeze(2), yi2.unsqueeze(1)) - torch.maximum(yi1.unsqueeze(2), yi1.unsqueeze(1))).clamp(min=0)
    inter = inter_w * inter_h

    area_i = (w * h).unsqueeze(2)
    area_j = (w * h).unsqueeze(1)
    union = (area_i + area_j - inter).clamp(min=1e-6)
    iou = inter / union

    row_overlap = inter_h / torch.minimum(h.unsqueeze(2), h.unsqueeze(1)).clamp(min=1e-6)
    col_overlap = inter_w / torch.minimum(w.unsqueeze(2), w.unsqueeze(1)).clamp(min=1e-6)
    area_log_ratio = torch.log((area_i + 1e-6) / (area_j + 1e-6))

    geom = torch.stack(
        [
            dist,
            angle,
            dx / (w.unsqueeze(1) + 1e-6),
            dy / (h.unsqueeze(1) + 1e-6),
            dw,
            dh,
            iou,
            row_overlap,
            col_overlap,
            area_log_ratio,
        ],
        dim=-1,
    )

    valid = mask.unsqueeze(1) & mask.unsqueeze(2)
    return geom.masked_fill(~valid.unsqueeze(-1), 0)

import torch

def pairwise_geometry_layout(cxcywh: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    轻量级 pairwise 几何特征

    输入:
        cxcywh: (B, N, 4)  -> (cx, cy, w, h)
        mask:   (B, N)

    输出:
        geom: (B, N, N, 8)
    """

    cx, cy, w, h = cxcywh.unbind(-1)
    w = w.clamp(min=1e-4)
    h = h.clamp(min=1e-4)

    # corners
    xi1 = cx - w / 2.0
    yi1 = cy - h / 2.0
    xi2 = cx + w / 2.0
    yi2 = cy + h / 2.0

    # pairwise deltas
    dx = cx.unsqueeze(2) - cx.unsqueeze(1)
    dy = cy.unsqueeze(2) - cy.unsqueeze(1)

    # 局部尺度归一化
    norm_w = (w.unsqueeze(2) + w.unsqueeze(1)) / 2.0
    norm_h = (h.unsqueeze(2) + h.unsqueeze(1)) / 2.0

    dx_norm = dx / (norm_w + 1e-6)
    dy_norm = dy / (norm_h + 1e-6)

    # overlap
    inter_w = (
        torch.minimum(xi2.unsqueeze(2), xi2.unsqueeze(1)) -
        torch.maximum(xi1.unsqueeze(2), xi1.unsqueeze(1))
    ).clamp(min=0)

    inter_h = (
        torch.minimum(yi2.unsqueeze(2), yi2.unsqueeze(1)) -
        torch.maximum(yi1.unsqueeze(2), yi1.unsqueeze(1))
    ).clamp(min=0)

    horizontal_overlap = inter_w / torch.minimum(
        w.unsqueeze(2), w.unsqueeze(1)
    ).clamp(min=1e-6)

    vertical_overlap = inter_h / torch.minimum(
        h.unsqueeze(2), h.unsqueeze(1)
    ).clamp(min=1e-6)

    # same line soft score（比 hard flag 更稳）
    same_line_score = torch.exp(- (dy_norm ** 2))

    # order flags
    left_of = (dx < 0).float()
    above = (dy < 0).float()

    # 弱面积比（bounded，更稳定）
    area_i = w * h
    area_j = area_i.unsqueeze(1)
    area_i = area_i.unsqueeze(2)

    area_ratio = (area_i - area_j) / (area_i + area_j + 1e-6)

    geom = torch.stack(
        [
            dx_norm,
            dy_norm,
            same_line_score,
            vertical_overlap,
            horizontal_overlap,
            left_of,
            above,
            area_ratio,
        ],
        dim=-1,
    )

    valid = mask.unsqueeze(1) & mask.unsqueeze(2)
    return geom.masked_fill(~valid.unsqueeze(-1), 0.0)


def build_topk_neighbor_mask(
    bbox_dense: torch.Tensor,
    bbox_mask: torch.Tensor,
    topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, n, _ = bbox_dense.shape
    device = bbox_dense.device

    cx, cy, _, _ = bbox_dense.unbind(-1)
    dx = cx.unsqueeze(2) - cx.unsqueeze(1)
    dy = cy.unsqueeze(2) - cy.unsqueeze(1)
    dist = torch.sqrt(dx ** 2 + dy ** 2)

    eye = torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0)
    invalid_pair = (~bbox_mask).unsqueeze(1) | (~bbox_mask).unsqueeze(2)
    dist = dist.masked_fill(invalid_pair, float("inf"))

    padding = ~bbox_mask
    if padding.any():
        dist = dist.masked_fill(padding.unsqueeze(2), float("inf"))
        dist = dist.masked_fill(padding.unsqueeze(2) & eye, 0.0)

    k = min(topk, n)
    _, topk_idx = dist.topk(k, dim=-1, largest=False)

    neighbor_mask = torch.zeros_like(dist, dtype=torch.bool)
    neighbor_mask.scatter_(-1, topk_idx, True)

    neighbor_mask = neighbor_mask & bbox_mask.unsqueeze(1) & bbox_mask.unsqueeze(2)
    neighbor_mask = neighbor_mask | eye

    if padding.any():
        causal_prefix = torch.tril(
            torch.ones((n, n), device=device, dtype=torch.bool)
        ).unsqueeze(0)
        neighbor_mask = torch.where(
            padding.unsqueeze(2),
            causal_prefix,
            neighbor_mask,
        )

    return neighbor_mask, dist


def build_adaptive_neighbor_mask(
    bbox_dense: torch.Tensor,
    bbox_mask: torch.Tensor,
    base_topk: int,
    min_topk: int = 8,
    max_topk: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, n, _ = bbox_dense.shape
    device = bbox_dense.device

    cx, cy, _, _ = bbox_dense.unbind(-1)
    dx = cx.unsqueeze(2) - cx.unsqueeze(1)
    dy = cy.unsqueeze(2) - cy.unsqueeze(1)
    dist = torch.sqrt(dx ** 2 + dy ** 2)

    eye = torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0)
    invalid_pair = (~bbox_mask).unsqueeze(1) | (~bbox_mask).unsqueeze(2)
    dist = dist.masked_fill(invalid_pair, float("inf"))

    dist = dist.masked_fill(eye, float("inf"))

    neighbor_mask = torch.zeros_like(dist, dtype=torch.bool)
    adaptive_ks = torch.zeros((bsz,), dtype=torch.long, device=device)

    for b in range(bsz):
        valid_len = int(bbox_mask[b].sum().item())
        if valid_len <= 1:
            adaptive_ks[b] = 0
            continue

        dynamic_k = int(round(base_topk + math.sqrt(valid_len)))
        dynamic_k = max(min_topk, dynamic_k)
        dynamic_k = min(max_topk, dynamic_k)
        dynamic_k = min(dynamic_k, valid_len - 1)
        adaptive_ks[b] = dynamic_k

        cur_dist = dist[b, :valid_len, :valid_len]
        _, topk_idx = cur_dist.topk(dynamic_k, dim=-1, largest=False)
        cur_mask = torch.zeros((valid_len, valid_len), dtype=torch.bool, device=device)
        cur_mask.scatter_(1, topk_idx, True)
        neighbor_mask[b, :valid_len, :valid_len] = cur_mask

    neighbor_mask = neighbor_mask & bbox_mask.unsqueeze(1) & bbox_mask.unsqueeze(2)
    neighbor_mask = neighbor_mask | eye
    return neighbor_mask, dist, adaptive_ks


def build_flat_edge_index(neighbor_mask: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    bsz, n, _ = neighbor_mask.shape
    edge_indices = []
    for b in range(bsz):
        src, tgt = (neighbor_mask[b] & mask[b].unsqueeze(1)).nonzero(as_tuple=True)
        edge_indices.append(torch.stack([src, tgt], dim=0))
    return torch.cat([e + i * n for i, e in enumerate(edge_indices)], dim=1)


def build_flat_edge_attr(geom: torch.Tensor, edge_index: torch.Tensor, n: int) -> torch.Tensor:
    bsz = geom.shape[0]
    geom_flat = geom.reshape(bsz * n * n, geom.shape[-1])
    flat_src = edge_index[0]
    flat_tgt = edge_index[1]
    graph_id = flat_src // n
    src_local = flat_src % n
    tgt_local = flat_tgt % n
    geom_idx = graph_id * (n * n) + src_local * n + tgt_local
    return geom_flat[geom_idx]


def masked_sinkhorn(
    logits: torch.Tensor,
    row_mask: torch.Tensor,
    n_iters: int = 5,
    temperature: torch.Tensor | float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    if isinstance(temperature, torch.Tensor):
        temp = temperature.clamp(min=eps)
    else:
        temp = torch.tensor(max(float(temperature), eps), device=logits.device, dtype=logits.dtype)

    probs = torch.exp(torch.clamp(logits / temp, min=-30.0, max=30.0))
    probs = probs * row_mask.unsqueeze(-1).float()

    bsz, _, n_cols = probs.shape
    valid_rows = row_mask.sum(dim=1, keepdim=True).float().clamp(min=1.0)
    target_col_sum = valid_rows / float(max(n_cols, 1))

    for _ in range(max(n_iters, 1)):
        row_sum = probs.sum(dim=-1, keepdim=True).clamp(min=eps)
        probs = probs / row_sum
        probs = probs * row_mask.unsqueeze(-1).float()

        col_sum = probs.sum(dim=1, keepdim=True).clamp(min=eps)
        probs = probs / col_sum
        probs = probs * target_col_sum.unsqueeze(-1)
        probs = probs * row_mask.unsqueeze(-1).float()

    row_sum = probs.sum(dim=-1, keepdim=True).clamp(min=eps)
    probs = probs / row_sum
    probs = probs * row_mask.unsqueeze(-1).float()
    return probs


def apply_module_on_valid_tokens(
    module: nn.Module,
    x_dense: torch.Tensor,
    mask: torch.Tensor,
    out_dim: int | None = None,
) -> torch.Tensor:
    bsz, n, _ = x_dense.shape
    flat_x = x_dense.reshape(bsz * n, x_dense.shape[-1])
    flat_mask = mask.reshape(bsz * n)

    valid_x = flat_x[flat_mask]
    if valid_x.shape[0] == 0:
        if out_dim is None:
            out_dim = x_dense.shape[-1]
        return x_dense.new_zeros((bsz, n, out_dim))

    valid_out = module(valid_x)
    out_dim = valid_out.shape[-1]
    flat_out = valid_out.new_zeros((bsz * n, out_dim))
    flat_out[flat_mask] = valid_out
    return flat_out.view(bsz, n, out_dim)


def apply_module_on_valid_pairs(
    module: nn.Module,
    x_pair: torch.Tensor,
    pair_mask: torch.Tensor,
    out_dim: int | None = None,
) -> torch.Tensor:
    bsz, n, m, _ = x_pair.shape
    flat_x = x_pair.reshape(bsz * n * m, x_pair.shape[-1])
    flat_mask = pair_mask.reshape(bsz * n * m)

    valid_x = flat_x[flat_mask]
    if valid_x.shape[0] == 0:
        if out_dim is None:
            out_dim = x_pair.shape[-1]
        return x_pair.new_zeros((bsz, n, m, out_dim))

    valid_out = module(valid_x)
    out_dim = valid_out.shape[-1]
    flat_out = valid_out.new_zeros((bsz * n * m, out_dim))
    flat_out[flat_mask] = valid_out
    return flat_out.view(bsz, n, m, out_dim)


class OBIMDGraphModelV1(nn.Module):
    def __init__(self, num_classes, d_model=256, nhead=4, num_layers=2, dim_feedforward=512):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2)
        )

        self.feature_proj = nn.Linear(d_model, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

    def forward(self, x_bbox, x_cls, batch_idx):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox)
        x = torch.cat([emb_cls, emb_bbox], dim=-1)
        x = self.feature_proj(x)

        x_dense, mask = to_dense_batch(x, batch_idx)
        bsz, _, d_model = x_dense.shape

        padding_mask = ~mask
        feat = self.transformer(x_dense, src_key_padding_mask=padding_mask)

        head_logits = self.head_classifier(feat)

        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, float("-1e9"))

        return head_logits, link_logits, mask


class OBIMDGraphModelV2(nn.Module):
    def __init__(self, num_classes, d_model=256, nhead=4, num_layers=2, dim_feedforward=512):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2)
        )

        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=15):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)

        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        padding_mask = ~mask

        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)
        bsz, n, _ = neighbor_mask.shape
        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )

        geom = pairwise_geometry(bbox_dense, bbox_mask)
        geom_bias = self.geom_mlp(geom).squeeze(-1)

        feat = self.transformer(x_dense, src_key_padding_mask=padding_mask)

        geom_weight = geom_bias.softmax(dim=-1)
        geom_msg = torch.matmul(geom_weight, feat)
        feat = feat + geom_msg

        bsz, _, d_model = feat.shape
        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)

        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None, neighbor_mask=None):
        bsz, len_q, _ = query.size()
        _, len_k, _ = key.size()

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = q.view(bsz, len_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, len_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, len_k, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1))
        attn_scores /= math.sqrt(self.head_dim)

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float("-inf"))
        if neighbor_mask is not None:
            attn_scores = attn_scores.masked_fill(neighbor_mask.unsqueeze(1) == 0, float("-inf"))

        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = torch.nan_to_num(attn_probs, nan=0.0, posinf=0.0, neginf=0.0)
        attn_probs = self.dropout(attn_probs)

        context = torch.matmul(attn_probs, v)
        context = context.transpose(1, 2).contiguous()
        context = context.view(bsz, len_q, self.d_model)

        output = self.out_proj(context)
        if mask is not None:
            output = output.masked_fill(~mask.unsqueeze(-1), 0.0)
        return output


class TransformerAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_ff=2048, dropout=0.1):
        super().__init__()

        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask=None, neighbor_mask=None):
        attn_out = self.self_attn(x, x, x, mask, neighbor_mask)
        x = self.norm1(x + attn_out)

        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


class MultiLayerAttention(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, dim_ff=2048, dropout=0.1):
        super().__init__()

        self.layers = nn.ModuleList(
            [
                TransformerAttentionLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_ff=dim_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None, neighbor_mask=None):
        for layer in self.layers:
            x = layer(x, mask, neighbor_mask)
        return self.final_norm(x)


class SetAwareFeatureFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        half_dim = d_model // 2

        self.cls_proj = nn.Linear(half_dim, d_model)
        self.bbox_proj = nn.Linear(half_dim, d_model)
        self.token_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        self.global_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.gate = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )

        self.graph_gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )

        self.diffusion_steps = 1
        self.diffusion_alpha = nn.Parameter(torch.tensor(2.0))
        self.diffusion_tau = nn.Parameter(torch.tensor(2.0))
        self.graph_residual_scale = nn.Parameter(torch.tensor(-4.0))

        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, emb_cls_dense, emb_bbox_dense, mask, neighbor_mask, pair_dist):
        cls_token = apply_module_on_valid_tokens(self.cls_proj, emb_cls_dense, mask, out_dim=self.cls_proj.out_features)
        bbox_token = apply_module_on_valid_tokens(self.bbox_proj, emb_bbox_dense, mask, out_dim=self.bbox_proj.out_features)
        local_mix = apply_module_on_valid_tokens(
            self.token_proj,
            torch.cat([emb_cls_dense, emb_bbox_dense], dim=-1),
            mask,
            out_dim=cls_token.shape[-1],
        )

        bsz, n, _ = local_mix.shape
        device = local_mix.device
        eye = torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0)

        valid_pair = neighbor_mask & mask.unsqueeze(1) & mask.unsqueeze(2)
        safe_dist = torch.nan_to_num(pair_dist, nan=1e4, posinf=1e4, neginf=0.0)
        safe_dist = safe_dist.masked_fill(~valid_pair, 1e4)
        safe_dist = safe_dist.masked_fill(eye, 0.0)

        tau = F.softplus(self.diffusion_tau) + 1e-4
        edge_weight = torch.exp(-safe_dist / tau) * valid_pair.float()
        edge_weight = edge_weight + eye.float() * mask.unsqueeze(-1).float()

        trans = edge_weight / edge_weight.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        alpha = torch.sigmoid(self.diffusion_alpha)
        graph_feat = local_mix
        for _ in range(self.diffusion_steps):
            graph_msg = torch.matmul(trans, graph_feat)
            graph_feat = alpha * local_mix + (1.0 - alpha) * graph_msg
            graph_feat = graph_feat.masked_fill(~mask.unsqueeze(-1), 0.0)

        graph_blend = apply_module_on_valid_tokens(
            self.graph_gate,
            torch.cat([local_mix, graph_feat], dim=-1),
            mask,
            out_dim=local_mix.shape[-1],
        )
        graph_mix = graph_blend * graph_feat + (1.0 - graph_blend) * local_mix
        graph_mix = local_mix + torch.sigmoid(self.graph_residual_scale) * (graph_mix - local_mix)

        mask_f = mask.unsqueeze(-1).float()
        pooled_mean = (graph_mix * mask_f).sum(dim=1) / (mask_f.sum(dim=1) + 1e-6)
        pooled_max = graph_mix.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)
        global_ctx = self.global_proj(0.5 * (pooled_mean + pooled_max)).unsqueeze(1)
        global_ctx = global_ctx.expand_as(graph_mix)

        gate = apply_module_on_valid_tokens(
            self.gate,
            torch.cat([cls_token, bbox_token, global_ctx], dim=-1),
            mask,
            out_dim=cls_token.shape[-1],
        )
        fused = gate * cls_token + (1.0 - gate) * bbox_token
        fused = self.out_norm(fused + graph_mix + global_ctx)
        fused = fused.masked_fill(~mask.unsqueeze(-1), 0.0)
        return fused


class OBIMDGraphModelV3(nn.Module):
    def __init__(self, num_classes, d_model=256, nhead=4, num_layers=2, dim_feedforward=512):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2)
        )

        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        self.multi_layer_attention = MultiLayerAttention(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=nhead,
            dim_ff=dim_feedforward,
        )

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=10):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)

        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)
        bsz, n, _ = neighbor_mask.shape

        geom = pairwise_geometry(bbox_dense, bbox_mask)
        geom_bias = self.geom_mlp(geom).squeeze(-1)

        feat = self.multi_layer_attention(x_dense, mask=mask, neighbor_mask=neighbor_mask)
        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )

        geom_gate = geom_bias.sigmoid()

        bsz, _, d_model = feat.shape
        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)

        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits[:, :, :-1] *= geom_gate

        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class OBIMDGraphModelGCN(nn.Module):
    def __init__(self, num_classes, d_model=256, num_layers=2, dim_feedforward=512):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2)
        )
        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        self.convs = nn.ModuleList([GCNConv(d_model, d_model) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=10):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)
        bsz, n, d_model = x_dense.shape

        edge_indices = []
        for b in range(bsz):
            src, tgt = (neighbor_mask[b] & mask[b].unsqueeze(1)).nonzero(as_tuple=True)
            edge_indices.append(torch.stack([src, tgt], dim=0))
        edge_index = torch.cat([e + i * n for i, e in enumerate(edge_indices)], dim=1)
        x_flat = x_dense.reshape(bsz * n, d_model)

        for conv, norm in zip(self.convs, self.norms):
            x_flat = conv(x_flat, edge_index)
            x_flat = F.relu(x_flat)
            x_flat = norm(x_flat)
        feat = x_flat.reshape(bsz, n, d_model)

        geom = pairwise_geometry(bbox_dense, bbox_mask)
        geom_bias = self.geom_mlp(geom).squeeze(-1)
        geom_gate = geom_bias.sigmoid()

        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits[:, :, :-1] *= geom_gate

        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class OBIMDGraphModelGAT(nn.Module):
    def __init__(self, num_classes, d_model=256, num_layers=3, num_heads=4):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        self.convs = nn.ModuleList(
            [
                GATConv(d_model, d_model // num_heads, heads=num_heads, concat=True)
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=10):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)

        bsz, n, d_model = x_dense.shape
        x_flat = x_dense.reshape(bsz * n, d_model)

        edge_indices = []
        for b in range(bsz):
            src, tgt = (neighbor_mask[b] & mask[b].unsqueeze(1)).nonzero(as_tuple=True)
            edge_indices.append(torch.stack([src, tgt], dim=0))
        edge_index = torch.cat([e + i * n for i, e in enumerate(edge_indices)], dim=1)

        for conv, norm in zip(self.convs, self.norms):
            x_flat = conv(x_flat, edge_index)
            x_flat = F.relu(x_flat)
            x_flat = norm(x_flat)

        feat = x_flat.reshape(bsz, n, d_model)

        geom = pairwise_geometry(bbox_dense, bbox_mask)
        geom_gate = self.geom_mlp(geom).squeeze(-1).sigmoid()

        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits[:, :, :-1] *= geom_gate

        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class OBIMDGraphModelMLP(nn.Module):
    def __init__(self, num_classes, d_model=256, num_layers=4):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        layers = []
        for _ in range(num_layers):
            layers.append(
                nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.ReLU(),
                    nn.LayerNorm(d_model),
                    nn.Dropout(0.1),
                )
            )
        self.blocks = nn.ModuleList(layers)

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=10):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)

        feat = x_dense
        for block in self.blocks:
            feat = feat + block(feat)

        geom = pairwise_geometry(bbox_dense, bbox_mask)
        geom_gate = self.geom_mlp(geom).squeeze(-1).sigmoid()

        bsz, n, d_model = feat.shape
        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits[:, :, :-1] *= geom_gate

        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class OBIMDGraphModelDeepSet(nn.Module):
    def __init__(self, num_classes, d_model=256, num_layers=3):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        self.phi = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.ReLU(),
                    nn.LayerNorm(d_model),
                )
                for _ in range(num_layers)
            ]
        )

        self.rho = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        self.fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.LayerNorm(d_model),
        )

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=10):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)

        feat = x_dense
        for block in self.phi:
            feat = feat + block(feat)

        mask_f = mask.unsqueeze(-1).float()
        pooled = (feat * mask_f).sum(dim=1) / (mask_f.sum(dim=1) + 1e-6)
        pooled = self.rho(pooled)
        pooled_expand = pooled.unsqueeze(1).expand_as(feat)
        feat = self.fuse(torch.cat([feat, pooled_expand], dim=-1))

        geom = pairwise_geometry(bbox_dense, bbox_mask)
        geom_gate = self.geom_mlp(geom).squeeze(-1).sigmoid()

        bsz, n, d_model = feat.shape
        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits[:, :, :-1] *= geom_gate

        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class OBIMDGraphModelSAGE(nn.Module):
    def __init__(self, num_classes, d_model=256, num_layers=4):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        self.convs = nn.ModuleList([SAGEConv(d_model, d_model) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=10):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)

        bsz, n, d_model = x_dense.shape
        x_flat = x_dense.reshape(bsz * n, d_model)

        edge_indices = []
        for b in range(bsz):
            src, tgt = (neighbor_mask[b] & mask[b].unsqueeze(1)).nonzero(as_tuple=True)
            edge_indices.append(torch.stack([src, tgt], dim=0))
        edge_index = torch.cat([e + i * n for i, e in enumerate(edge_indices)], dim=1)

        for conv, norm in zip(self.convs, self.norms):
            x_flat = conv(x_flat, edge_index)
            x_flat = F.relu(x_flat)
            x_flat = norm(x_flat)

        feat = x_flat.reshape(bsz, n, d_model)

        geom = pairwise_geometry(bbox_dense, bbox_mask)
        geom_gate = self.geom_mlp(geom).squeeze(-1).sigmoid()

        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits[:, :, :-1] *= geom_gate

        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class OBIMDGraphModelGIN(nn.Module):
    def __init__(self, num_classes, d_model=256, num_layers=4):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        self.convs = nn.ModuleList(
            [
                GINConv(
                    nn.Sequential(
                        nn.Linear(d_model, d_model),
                        nn.ReLU(),
                        nn.Linear(d_model, d_model),
                    )
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=10):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)

        bsz, n, d_model = x_dense.shape
        x_flat = x_dense.reshape(bsz * n, d_model)

        edge_indices = []
        for b in range(bsz):
            src, tgt = (neighbor_mask[b] & mask[b].unsqueeze(1)).nonzero(as_tuple=True)
            edge_indices.append(torch.stack([src, tgt], dim=0))
        edge_index = torch.cat([e + i * n for i, e in enumerate(edge_indices)], dim=1)

        for conv, norm in zip(self.convs, self.norms):
            x_flat = conv(x_flat, edge_index)
            x_flat = F.relu(x_flat)
            x_flat = norm(x_flat)

        feat = x_flat.reshape(bsz, n, d_model)

        geom = pairwise_geometry(bbox_dense, bbox_mask)
        geom_gate = self.geom_mlp(geom).squeeze(-1).sigmoid()

        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits[:, :, :-1] *= geom_gate

        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class OBIMDGraphModelGATv2(nn.Module):
    def __init__(self, num_classes, d_model=256, num_layers=4, num_heads=4):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        self.convs = nn.ModuleList(
            [
                GATv2Conv(d_model, d_model // num_heads, heads=num_heads, concat=True)
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=10):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)

        bsz, n, d_model = x_dense.shape
        x_flat = x_dense.reshape(bsz * n, d_model)
        edge_index = build_flat_edge_index(neighbor_mask, mask)

        for conv, norm in zip(self.convs, self.norms):
            x_flat = conv(x_flat, edge_index)
            x_flat = F.relu(x_flat)
            x_flat = norm(x_flat)

        feat = x_flat.reshape(bsz, n, d_model)

        geom = pairwise_geometry(bbox_dense, bbox_mask)
        geom_gate = self.geom_mlp(geom).squeeze(-1).sigmoid()

        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits[:, :, :-1] *= geom_gate

        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class OBIMDGraphModelEdgeTransformer(nn.Module):
    def __init__(self, num_classes, d_model=256, num_layers=4, num_heads=4):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        self.convs = nn.ModuleList(
            [
                TransformerConv(
                    d_model,
                    d_model // num_heads,
                    heads=num_heads,
                    concat=True,
                    edge_dim=4,
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=10):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)
        geom = pairwise_geometry(bbox_dense, bbox_mask)

        bsz, n, d_model = x_dense.shape
        x_flat = x_dense.reshape(bsz * n, d_model)
        edge_index = build_flat_edge_index(neighbor_mask, mask)
        edge_attr = build_flat_edge_attr(geom, edge_index, n)

        for conv, norm in zip(self.convs, self.norms):
            x_flat = conv(x_flat, edge_index, edge_attr)
            x_flat = F.relu(x_flat)
            x_flat = norm(x_flat)

        feat = x_flat.reshape(bsz, n, d_model)
        geom_gate = self.geom_mlp(geom).squeeze(-1).sigmoid()

        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits[:, :, :-1] *= geom_gate

        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class OBIMDGraphModelGPSLite(nn.Module):
    def __init__(self, num_classes, d_model=256, num_layers=4, nhead=4, dim_feedforward=512):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.bbox_emb = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.bbox_scale = nn.Parameter(torch.tensor(10.0))
        self.feature_proj = nn.Linear(d_model, d_model)

        self.local_convs = nn.ModuleList(
            [
                GINConv(
                    nn.Sequential(
                        nn.Linear(d_model, d_model),
                        nn.ReLU(),
                        nn.Linear(d_model, d_model),
                    )
                )
                for _ in range(num_layers)
            ]
        )
        self.global_attn = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_bbox, x_cls, batch_idx, topk=10):
        emb_cls = self.label_emb(x_cls)
        emb_bbox = self.bbox_emb(x_bbox * self.bbox_scale)
        x = self.feature_proj(torch.cat([emb_cls, emb_bbox], dim=-1))

        x_dense, mask = to_dense_batch(x, batch_idx)
        bbox_dense, bbox_mask = to_dense_batch(x_bbox, batch_idx)
        neighbor_mask, _ = build_topk_neighbor_mask(bbox_dense, bbox_mask, topk)
        geom = pairwise_geometry(bbox_dense, bbox_mask)

        bsz, n, d_model = x_dense.shape
        edge_index = build_flat_edge_index(neighbor_mask, mask)

        feat = x_dense
        for local_conv, global_attn, norm in zip(self.local_convs, self.global_attn, self.norms):
            feat_local = feat.reshape(bsz * n, d_model)
            feat_local = local_conv(feat_local, edge_index)
            feat_local = F.relu(feat_local).reshape(bsz, n, d_model)

            feat_global = global_attn(feat, src_key_padding_mask=~mask)
            feat = norm(feat + feat_local + feat_global)

        geom_gate = self.geom_mlp(geom).squeeze(-1).sigmoid()

        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)
        link_logits[:, :, :-1] *= geom_gate

        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        mask_target = mask.unsqueeze(1)
        eos_mask = torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)
        full_target_mask = torch.cat([mask_target, eos_mask], dim=2)
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        head_logits = self.head_classifier(feat)
        return head_logits, link_logits, mask


class OBIMDGraphModelV4(nn.Module):
    """Lightweight V4: geometry-driven modular cascade backbone."""

    def __init__(
        self,
        num_classes,
        d_model=256,
        nhead=8,
        local_layers=4,
        dim_feedforward=512,
        num_root_slots=32,
        use_set_fusion: bool = True,
        use_graph_message: bool = True,
        use_local_encoder: bool = True,
        use_root_compat: bool = True,
        use_geom_bias: bool = True,
        use_adj_rescore: bool = True,
        use_head_block: bool = True,
    ):
        super().__init__()

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)
        self.geom_node_encoder = nn.Sequential(
            nn.Linear(8, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.use_set_fusion = use_set_fusion
        self.use_graph_message = use_graph_message
        self.use_local_encoder = use_local_encoder
        self.use_root_compat = use_root_compat
        self.use_geom_bias = use_geom_bias
        self.use_adj_rescore = use_adj_rescore
        self.use_head_block = use_head_block
        
        if use_set_fusion:
            self.set_fusion = SetAwareFeatureFusion(d_model)
        else:    
            self.label_proj = nn.Linear(d_model // 2, d_model)
            self.geom_proj = nn.Linear(d_model // 2, d_model)
            self.cascade_gate = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.Sigmoid(),
            )

        num_layers = local_layers
        self.encoder = MultiLayerAttention(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=nhead,
            dim_ff=dim_feedforward,
            dropout=0.1,
        )

        self.link_geom_bias = nn.Linear(8, 1)

        self.root_proj = nn.Linear(d_model, d_model)
        self.root_proto = nn.Parameter(torch.randn(num_root_slots, d_model) * 0.02)

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.link_query = nn.Linear(d_model, d_model)
        self.link_key = nn.Linear(d_model, d_model)
        self.eos_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        self.head_block_scale = nn.Parameter(torch.tensor(0.2))

        self.adj_dim = max(32, d_model // 4)
        self.adj_q = nn.Linear(d_model, self.adj_dim)
        self.adj_k = nn.Linear(d_model, self.adj_dim)

        self.head_ptr_dim = max(32, d_model // 4)
        self.head_ptr_q = nn.Linear(d_model, self.head_ptr_dim)
        self.head_ptr_k = nn.Linear(d_model, self.head_ptr_dim)
        self.head_ptr_geom = nn.Linear(8, 1)
        self.head_ptr_head_bias_scale = nn.Parameter(torch.tensor(0.1))

        self.last_aux = {}

    def forward(self, x_bbox, x_cls, batch_idx, topk=12):
        emb_cls = self.label_emb(x_cls)
        emb_cls_dense, mask = to_dense_batch(emb_cls, batch_idx)
        bbox_dense, _ = to_dense_batch(x_bbox, batch_idx)

        pair_valid = mask.unsqueeze(2) & mask.unsqueeze(1)
        neighbor_mask = pair_valid

        cx, cy, _, _ = bbox_dense.unbind(-1)
        dx = cx.unsqueeze(2) - cx.unsqueeze(1)
        dy = cy.unsqueeze(2) - cy.unsqueeze(1)
        pair_dist = torch.sqrt(dx ** 2 + dy ** 2)
        pair_dist = pair_dist.masked_fill(~pair_valid, float("inf"))

        valid_len = mask.sum(dim=1).long()
        effective_topk = (valid_len - 1).clamp(min=0)

        geom = pairwise_geometry_layout(bbox_dense, mask)
        neighbor_valid = neighbor_mask & pair_valid

        denom = neighbor_valid.sum(dim=-1, keepdim=True).clamp(min=1).float()
        geom_node = (geom * neighbor_valid.unsqueeze(-1).float()).sum(dim=2) / denom

        cls_feat = emb_cls_dense
        geom_feat = self.geom_node_encoder(geom_node)
        if self.use_set_fusion:
            feat = self.set_fusion(cls_feat, geom_feat, mask, neighbor_mask, pair_dist)
        else:
            cls_token = self.label_proj(cls_feat)
            geom_token = self.geom_proj(geom_feat)
            cascade = self.cascade_gate(torch.cat([cls_token, geom_token], dim=-1))
            feat = cascade * cls_token + (1.0 - cascade) * geom_token
            feat = feat.masked_fill(~mask.unsqueeze(-1), 0.0)

        pair_dist = torch.nan_to_num(pair_dist, nan=1e4, posinf=1e4, neginf=0.0)
        trans = torch.exp(-pair_dist) * neighbor_valid.float()
        trans = trans / trans.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        if self.use_graph_message:
            graph_msg = torch.matmul(trans, feat)
            feat = feat + 0.05 * graph_msg

        feat = feat.masked_fill(~mask.unsqueeze(-1), 0.0)
        
        if self.use_local_encoder:
            feat = self.encoder(feat, mask=mask, neighbor_mask=neighbor_mask)
        feat = torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

        root_query = F.normalize(self.root_proj(feat), dim=-1)
        root_proto = F.normalize(self.root_proto, dim=-1)
        root_logits = torch.matmul(root_query, root_proto.transpose(0, 1))
        root_logits = root_logits.masked_fill(~mask.unsqueeze(-1), -1e9)
        root_probs = torch.softmax(root_logits, dim=-1)
        root_probs = torch.nan_to_num(root_probs, nan=0.0, posinf=0.0, neginf=0.0)
        root_probs = root_probs * mask.unsqueeze(-1).float()

        bsz, n, d_model = feat.shape
        eos_expand = self.eos_embedding.expand(bsz, 1, d_model)
        feat_with_eos = torch.cat([feat, eos_expand], dim=1)

        q = self.link_query(feat)
        k = self.link_key(feat_with_eos)
        link_logits = torch.matmul(q, k.transpose(1, 2)) / (d_model ** 0.5)

        geom_bias = self.link_geom_bias(geom).squeeze(-1)
        adj_q = self.adj_q(feat)
        adj_k = self.adj_k(feat)
        adj_logits = torch.matmul(adj_q, adj_k.transpose(1, 2)) / (self.adj_dim ** 0.5)
        adj_logits = adj_logits + geom_bias
        adj_logits = torch.nan_to_num(adj_logits, nan=0.0, posinf=0.0, neginf=0.0)
        adj_logits = adj_logits.masked_fill(~pair_valid, -1e9)

        link_nodes = link_logits[:, :, :-1]

        head_logits = self.head_classifier(feat)
        head_prob = torch.sigmoid(head_logits.squeeze(-1))
        head_block = head_prob.unsqueeze(1)

        head_ptr_q = self.head_ptr_q(feat)
        head_ptr_k = self.head_ptr_k(feat)
        head_ptr_logits = torch.matmul(head_ptr_q, head_ptr_k.transpose(1, 2)) / (self.head_ptr_dim ** 0.5)
        head_ptr_logits = head_ptr_logits + self.head_ptr_geom(geom).squeeze(-1)
        head_ptr_logits = head_ptr_logits + self.head_ptr_head_bias_scale * head_prob.unsqueeze(1)
        head_ptr_logits = torch.nan_to_num(head_ptr_logits, nan=0.0, posinf=0.0, neginf=0.0)
        head_ptr_logits = head_ptr_logits.masked_fill(~pair_valid, -1e9)

        root_compat = torch.matmul(root_probs, root_probs.transpose(1, 2)).clamp(min=1e-6)
        if self.use_root_compat:
            link_nodes = link_nodes + torch.log(root_compat)
        if self.use_geom_bias:
            link_nodes = link_nodes + geom_bias
        if self.use_adj_rescore:
            link_nodes = link_nodes + 0.2 * torch.tanh(adj_logits)
        if self.use_head_block:
            link_nodes = link_nodes - self.head_block_scale * head_block

        link_logits[:, :, :-1] = link_nodes
        link_logits = torch.nan_to_num(link_logits, nan=-1e9, posinf=1e4, neginf=-1e9)

        neighbor_mask = torch.cat(
            [neighbor_mask, torch.ones(bsz, n, 1, dtype=torch.bool, device=neighbor_mask.device)],
            dim=-1,
        )
        link_logits = link_logits.masked_fill(~neighbor_mask, -1e9)

        full_target_mask = torch.cat(
            [mask.unsqueeze(1), torch.ones((bsz, 1, 1), device=mask.device, dtype=torch.bool)],
            dim=2,
        )
        link_logits = link_logits.masked_fill(~full_target_mask, -1e9)

        self.last_aux = {
            "root_logits": root_logits,
            "adj_logits": adj_logits,
            "head_ptr_logits": head_ptr_logits,
            "adaptive_topk": effective_topk.detach(),
        }
        return head_logits, link_logits, mask


class RootSlotAttentionBlock(nn.Module):
    def __init__(self, d_model: int, num_slots: int, iters: int = 3, dropout: float = 0.1):
        super().__init__()
        self.iters = max(int(iters), 1)
        self.num_slots = int(num_slots)
        self.scale = d_model ** -0.5

        self.root_slots = nn.Parameter(torch.randn(1, num_slots, d_model) * 0.02)

        self.slot_q = nn.Linear(d_model, d_model)
        self.node_k = nn.Linear(d_model, d_model)
        self.node_v = nn.Linear(d_model, d_model)

        self.node_q = nn.Linear(d_model, d_model)
        self.slot_k = nn.Linear(d_model, d_model)
        self.slot_v = nn.Linear(d_model, d_model)

        self.slot_norm = nn.LayerNorm(d_model)
        self.node_norm = nn.LayerNorm(d_model)
        self.slot_ffn_norm = nn.LayerNorm(d_model)
        self.node_ffn_norm = nn.LayerNorm(d_model)

        self.slot_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.node_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.gumbel_tau_slot = 1.0

    def forward(self, node_feat: torch.Tensor, mask: torch.Tensor):
        bsz = node_feat.shape[0]
        slots = self.root_slots.expand(bsz, -1, -1)
        node_to_slot_logits = None

        for _ in range(self.iters):
            slot_q = self.slot_q(self.slot_norm(slots))
            node_norm = apply_module_on_valid_tokens(self.node_norm, node_feat, mask, out_dim=node_feat.shape[-1])
            node_k = apply_module_on_valid_tokens(self.node_k, node_norm, mask, out_dim=node_feat.shape[-1])
            node_v = apply_module_on_valid_tokens(self.node_v, node_feat, mask, out_dim=node_feat.shape[-1])

            node_to_slot_logits = torch.matmul(slot_q, node_k.transpose(1, 2)) * self.scale
            node_to_slot_logits = node_to_slot_logits.masked_fill(~mask.unsqueeze(1), -1e9)
            node_to_slot_attn = torch.softmax(node_to_slot_logits, dim=-1)
            node_to_slot_attn = torch.nan_to_num(node_to_slot_attn, nan=0.0, posinf=0.0, neginf=0.0)

            slot_update = torch.matmul(node_to_slot_attn, node_v)
            slots = slots + slot_update
            slots = slots + self.slot_ffn(self.slot_ffn_norm(slots))

            node_norm = apply_module_on_valid_tokens(self.node_norm, node_feat, mask, out_dim=node_feat.shape[-1])
            node_q = apply_module_on_valid_tokens(self.node_q, node_norm, mask, out_dim=node_feat.shape[-1])
            slot_k = self.slot_k(self.slot_norm(slots))
            slot_v = self.slot_v(slots)

            slot_to_node_logits = torch.matmul(node_q, slot_k.transpose(1, 2)) * self.scale
            if self.training:
                slot_to_node_attn = F.gumbel_softmax(
                    slot_to_node_logits,
                    tau=self.gumbel_tau_slot,
                    hard=True,
                    dim=-1,
                )
            else:
                slot_to_node_attn = F.one_hot(
                    slot_to_node_logits.argmax(dim=-1),
                    num_classes=self.num_slots,
                ).to(slot_to_node_logits.dtype)

            node_update = torch.matmul(slot_to_node_attn, slot_v)
            node_feat = node_feat + node_update
            node_ffn_in = apply_module_on_valid_tokens(self.node_ffn_norm, node_feat, mask, out_dim=node_feat.shape[-1])
            node_ffn_out = apply_module_on_valid_tokens(self.node_ffn, node_ffn_in, mask, out_dim=node_feat.shape[-1])
            node_feat = node_feat + node_ffn_out
            node_feat = node_feat.masked_fill(~mask.unsqueeze(-1), 0.0)

        if node_to_slot_logits is None:
            node_to_slot_logits = node_feat.new_zeros((bsz, self.num_slots, node_feat.shape[1]))

        root_logits = node_to_slot_logits.transpose(1, 2)
        root_logits = root_logits.masked_fill(~mask.unsqueeze(-1), -1e9)
        return node_feat, slots, root_logits


class FeedForwardMoE(nn.Module):
    """Token-level Top-K MoE for Transformer FFN blocks."""

    def __init__(
        self,
        d_model: int,
        dim_ff: int,
        num_experts: int,
        topk: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.dim_ff = int(dim_ff)
        self.num_experts = max(1, int(num_experts))
        self.topk = max(1, min(int(topk), self.num_experts))

        self.router = nn.Linear(self.d_model, self.num_experts)
        self.router.bias.data.fill_(0.0)
        self.router.weight.data.fill_(0.0)
        
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.d_model, self.dim_ff),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.dim_ff, self.d_model),
                    nn.Dropout(dropout),
                )
                for _ in range(self.num_experts)
            ]
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        bsz, n, _ = x.shape
        flat_x = x.reshape(bsz * n, self.d_model)
        flat_mask = mask.reshape(bsz * n)
        valid_x = flat_x[flat_mask]

        if valid_x.shape[0] == 0:
            out = x.new_zeros((bsz, n, self.d_model))
            aux = {
                "moe_aux_loss": x.sum() * 0.0,
                "moe_selected_idx": torch.zeros((bsz, 1), dtype=torch.long, device=x.device),
            }
            return out, aux

        router_logits = self.router(valid_x)
        router_probs = torch.softmax(router_logits, dim=-1)

        top_w, top_idx = torch.topk(router_probs, k=self.topk, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        token_expert_w = torch.zeros_like(router_probs)
        token_expert_w.scatter_(1, top_idx, top_w)

        out_valid = valid_x.new_zeros(valid_x.shape)
        for e, expert in enumerate(self.experts):
            w = token_expert_w[:, e]
            active = w > 0
            if not active.any():
                continue
            y = expert(valid_x[active])
            out_valid[active] += y * w[active].unsqueeze(-1)

        flat_out = flat_x.new_zeros((bsz * n, self.d_model))
        flat_out[flat_mask] = out_valid
        out = flat_out.view(bsz, n, self.d_model)

        importance = router_probs.mean(dim=0)
        load = (token_expert_w > 0).float().mean(dim=0)
        target = torch.full_like(importance, 1.0 / float(self.num_experts))
        loss_balance = F.mse_loss(importance, target) + F.mse_loss(load, target)
        loss_z = torch.mean(torch.logsumexp(router_logits, dim=-1) ** 2)
        moe_aux_loss = loss_balance + 1e-3 * loss_z

        sample_ids = (
            torch.arange(bsz, device=x.device).unsqueeze(1).expand(bsz, n).reshape(-1)[flat_mask]
        )
        sample_prob_sum = torch.zeros((bsz, self.num_experts), device=x.device)
        sample_prob_sum.index_add_(0, sample_ids, router_probs)
        sample_count = torch.zeros((bsz,), device=x.device)
        sample_count.index_add_(0, sample_ids, torch.ones_like(sample_ids, dtype=sample_count.dtype))
        sample_prob = sample_prob_sum / sample_count.unsqueeze(-1).clamp(min=1.0)
        sample_top = torch.topk(sample_prob, k=self.topk, dim=-1).indices

        aux = {
            "moe_aux_loss": moe_aux_loss,
            "moe_selected_idx": sample_top,
        }
        return out, aux


    
# class GeometryAwareTransformerLayer(nn.Module):
#     def __init__(
#         self,
#         d_model: int,
#         num_heads: int,
#         geom_dim: int,
#         dim_ff: int = 512,
#         dropout: float = 0.1,
#         use_official_attention_process: bool = False,
#     ):
#         super().__init__()
#         if d_model % num_heads != 0:
#             raise ValueError("d_model must be divisible by num_heads")
#         self.dropout = dropout
#         self.d_model = d_model
#         self.num_heads = num_heads
#         self.head_dim = d_model // num_heads
#         self.scale = self.head_dim ** -0.5
#         self.use_official_attention_process = use_official_attention_process

#         self.q_proj = nn.Linear(d_model, d_model)
#         self.k_proj = nn.Linear(d_model, d_model)
#         self.v_proj = nn.Linear(d_model, d_model)
#         self.out_proj = nn.Linear(d_model, d_model)

#         self.geom_proj = nn.Sequential(
#             nn.Linear(geom_dim, d_model),
#             nn.GELU(),
#             nn.Linear(d_model, d_model),
#         )
        
#         self.geom_weight_bias = nn.Sequential(
#             nn.Linear(self.head_dim, self.head_dim),
#             nn.GELU(),
#             nn.Linear(self.head_dim, 1),
#         )

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.ffn = nn.Sequential(
#             nn.Linear(d_model, dim_ff),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(dim_ff, d_model),
#             nn.Dropout(dropout),
#         )
        
#         # delta_v branch
#         self.geom_to_delta_v = nn.Linear(self.head_dim, self.head_dim)
#         nn.init.zeros_(self.geom_to_delta_v.weight)


#     def forward(self, x, mask, geom, neighbor_mask=None):
#         bsz, n, _ = x.shape
#         x_src = x
#         x = self.norm1(x)
        
#         pair_valid = mask.unsqueeze(1) & mask.unsqueeze(2)
#         if neighbor_mask is not None:
#             pair_valid = pair_valid & neighbor_mask

#         q = self.q_proj(x).view(bsz, n, self.num_heads, self.head_dim).transpose(1, 2)
#         k = self.k_proj(x).view(bsz, n, self.num_heads, self.head_dim).transpose(1, 2)
#         v = self.v_proj(x).view(bsz, n, self.num_heads, self.head_dim).transpose(1, 2)

#         geom_proj_out = apply_module_on_valid_pairs(self.geom_proj, geom, pair_valid, out_dim=self.d_model)
#         geom_emb = geom_proj_out.view(bsz, n, n, self.num_heads, self.head_dim)
#         geom_emb = geom_emb.permute(0, 3, 1, 2, 4)

#         qk = torch.matmul(q, k.transpose(-2, -1)) * self.scale
#         geom_term = (q.unsqueeze(3) * geom_emb)
#         geom_bias = self.geom_weight_bias(geom_term).squeeze(-1)
                
#         if self.use_official_attention_process:
#             # Use PyTorch official SDP attention kernel for better memory efficiency.
#             attn_bias = geom_bias.masked_fill(~pair_valid.unsqueeze(1), -1e9)
#             context = F.scaled_dot_product_attention(
#                 q,
#                 k,
#                 v,
#                 attn_mask=attn_bias,
#                 dropout_p=self.dropout,
#             )
#         else:
#             attn_scores = qk + geom_bias
#             attn_scores = attn_scores.masked_fill(~pair_valid.unsqueeze(1), -1e9)

#             attn_probs = torch.softmax(attn_scores, dim=-1)
#             attn_probs = torch.nan_to_num(attn_probs, nan=0.0, posinf=0.0, neginf=0.0)

#             context = torch.matmul(attn_probs, v)

#         context = context.transpose(1, 2).contiguous().view(bsz, n, self.d_model)
#         x = x_src + self.out_proj(context)
        
#         x_src = x
#         x = self.norm2(x)
#         ffn_out = apply_module_on_valid_tokens(self.ffn, x, mask, out_dim=self.d_model)
#         x = x_src + ffn_out
#         x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        
#         return x

class GeometryAwareTransformerLayer(nn.Module):
    """
    Optimized geometry-aware attention:
    1. Geometry influences scores through relation-aware key offsets.
    2. Geometry also influences values through a delta-v branch.
    3. Empty attention rows are handled safely for both custom and SDPA paths.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        geom_dim: int,
        dim_ff: int = 512,
        dropout: float = 0.1,
        use_official_attention_process: bool = False,
        moe_num_experts: int = 1,
        moe_topk: int = 2,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.dropout = dropout
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_official_attention_process = use_official_attention_process

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.geom_proj = nn.Sequential(
            nn.Linear(geom_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.geom_to_rel_k = nn.Linear(self.head_dim, self.head_dim)
        self.geom_to_delta_v = nn.Linear(self.head_dim, self.head_dim)
        nn.init.zeros_(self.geom_to_delta_v.weight)
        nn.init.zeros_(self.geom_to_delta_v.bias)

        self.geom_alpha = nn.Parameter(torch.tensor(1.0))
        self.geom_beta = nn.Parameter(torch.tensor(1.0))

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.moe_num_experts = max(1, int(moe_num_experts))
        self.moe_topk = max(1, int(moe_topk))
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        self.ffn_moe = None
        if self.moe_num_experts > 1:
            self.ffn_moe = FeedForwardMoE(
                d_model=d_model,
                dim_ff=dim_ff,
                num_experts=self.moe_num_experts,
                topk=self.moe_topk,
                dropout=dropout,
            )
        self.last_aux = {}

    def _reshape_heads(self, x):
        bsz, num_tokens, _ = x.shape
        return x.view(bsz, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, mask, geom, neighbor_mask=None):
        bsz, num_tokens, _ = x.shape
        residual = x
        x = self.norm1(x)

        pair_valid = mask.unsqueeze(1) & mask.unsqueeze(2)
        if neighbor_mask is not None:
            pair_valid = pair_valid & neighbor_mask

        row_has_valid_key = pair_valid.any(dim=-1)
        safe_pair_valid = pair_valid.clone()
        if num_tokens > 0:
            diag = torch.eye(num_tokens, device=x.device, dtype=torch.bool).unsqueeze(0)
            safe_pair_valid = torch.where(
                row_has_valid_key.unsqueeze(-1),
                safe_pair_valid,
                diag,
            )

        q = self._reshape_heads(self.q_proj(x))
        k = self._reshape_heads(self.k_proj(x))
        v = self._reshape_heads(self.v_proj(x))

        geom_proj_out = apply_module_on_valid_pairs(
            self.geom_proj,
            geom,
            pair_valid,
            out_dim=self.d_model,
        )
        rel = geom_proj_out.view(
            bsz,
            num_tokens,
            num_tokens,
            self.num_heads,
            self.head_dim,
        ).permute(0, 3, 1, 2, 4)

        rel_k = self.geom_to_rel_k(rel)
        rel_v = self.geom_to_delta_v(rel)

        geom_bias = (q.unsqueeze(3) * rel_k).sum(dim=-1) * self.scale
        pair_valid_heads = pair_valid.unsqueeze(1)
        safe_pair_valid_heads = safe_pair_valid.unsqueeze(1)
        query_valid = row_has_valid_key[:, None, :, None]

        if self.use_official_attention_process:
            neg_large = torch.finfo(q.dtype).min
            attn_bias = self.geom_alpha * geom_bias
            attn_bias = attn_bias.masked_fill(~safe_pair_valid_heads, neg_large)

            context = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias,
                dropout_p=self.dropout if self.training else 0.0,
            )

            qk = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn_scores = qk + self.geom_alpha * geom_bias
            attn_scores = attn_scores.masked_fill(~safe_pair_valid_heads, neg_large)

            attn_probs = torch.softmax(attn_scores, dim=-1)
            attn_probs = attn_probs.masked_fill(~pair_valid_heads, 0.0)
            attn_probs = attn_probs / attn_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            if self.training and self.dropout > 0.0:
                attn_probs = F.dropout(attn_probs, p=self.dropout)

            delta_context = (attn_probs.unsqueeze(-1) * (self.geom_beta * rel_v)).sum(dim=3)
            context = context + delta_context
            context = context.masked_fill(~query_valid, 0.0)
        else:
            qk = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn_scores = qk + self.geom_alpha * geom_bias

            neg_large = torch.finfo(attn_scores.dtype).min
            attn_scores = attn_scores.masked_fill(~safe_pair_valid_heads, neg_large)

            attn_probs = torch.softmax(attn_scores, dim=-1)
            attn_probs = attn_probs.masked_fill(~pair_valid_heads, 0.0)
            attn_probs = attn_probs / attn_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)

            context = torch.matmul(attn_probs, v)
            context = context + (attn_probs.unsqueeze(-1) * (self.geom_beta * rel_v)).sum(dim=3)
            context = context.masked_fill(~query_valid, 0.0)

        context = context.transpose(1, 2).contiguous().view(bsz, num_tokens, self.d_model)
        x = residual + self.out_proj(context)

        residual = x
        x = self.norm2(x)
        self.last_aux = {}
        if self.ffn_moe is not None:
            ffn_out, moe_aux = self.ffn_moe(x, mask)
            if isinstance(moe_aux, dict):
                self.last_aux = moe_aux
        else:
            ffn_out = apply_module_on_valid_tokens(self.ffn, x, mask, out_dim=self.d_model)
        x = residual + ffn_out
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        return x



class GeometryAwareTransformer(nn.Module):
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        geom_dim: int,
        dim_ff: int = 512,
        dropout: float = 0.1,
        use_official_attention_process: bool = True,
        moe_num_experts: int = 1,
        moe_topk: int = 2,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                GeometryAwareTransformerLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    geom_dim=geom_dim,
                    dim_ff=dim_ff,
                    dropout=dropout,
                    use_official_attention_process=use_official_attention_process,
                    moe_num_experts=moe_num_experts,
                    moe_topk=moe_topk,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.last_aux = {}

    def forward(self, x, mask, geom, neighbor_mask=None):
        moe_aux_losses = []
        selected_idx = []
        for layer in self.layers:
            x = layer(x, mask=mask, geom=geom, neighbor_mask=neighbor_mask)
            if isinstance(getattr(layer, "last_aux", None), dict):
                layer_aux = layer.last_aux
                loss_i = layer_aux.get("moe_aux_loss")
                if isinstance(loss_i, torch.Tensor):
                    moe_aux_losses.append(loss_i)
                sel_i = layer_aux.get("moe_selected_idx")
                if isinstance(sel_i, torch.Tensor):
                    selected_idx.append(sel_i)
                    
        x = apply_module_on_valid_tokens(self.final_norm, x, mask, out_dim=x.shape[-1])
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

        if moe_aux_losses:
            aux_loss = torch.stack(moe_aux_losses).mean()
        else:
            aux_loss = x.sum() * 0.0
        self.last_aux = {"moe_aux_loss": aux_loss}
        if isinstance(selected_idx, list):
            self.last_aux["moe_selected_idx"] = selected_idx
        return x


class V5TransformerAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask=None, neighbor_mask=None):
        attn_out = self.self_attn(x, x, x, mask, neighbor_mask)
        x = self.norm1(x + attn_out)
        if mask is not None:
            ffn_out = apply_module_on_valid_tokens(self.ffn, x, mask, out_dim=x.shape[-1])
        else:
            ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        return x


class V5MultiLayerAttention(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, dim_ff=2048, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                V5TransformerAttentionLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_ff=dim_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None, neighbor_mask=None):
        for layer in self.layers:
            x = layer(x, mask, neighbor_mask)
        if mask is not None:
            x = apply_module_on_valid_tokens(self.final_norm, x, mask, out_dim=x.shape[-1])
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
            return x
        return self.final_norm(x)







MODEL_NAME_CHOICES = (
    "base",
    "v2",
    "v3",
    "v4",
    "v5",
    "gcn",
    "gat",
    "mlp",
    "deepset",
    "sage",
    "gin",
    "gatv2",
    "edge_tf",
    "gps_lite",
)