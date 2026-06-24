import torch
from torch import Tensor
import torch.nn as nn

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

def apply_module_on_valid_tokens(
    module: nn.Module,
    x_dense: torch.Tensor,
    mask: torch.Tensor
) -> torch.Tensor:
    bsz, n, _ = x_dense.shape
    flat_x = x_dense.reshape(bsz * n, x_dense.shape[-1])
    flat_mask = mask.reshape(bsz * n)

    valid_x = flat_x[flat_mask]


    valid_out = module(valid_x)
    out_dim = valid_out.shape[-1]
    flat_out = valid_out.new_zeros((bsz * n, out_dim))
    flat_out[flat_mask] = valid_out
    return flat_out.view(bsz, n, out_dim)

def apply_module_on_valid_pairs(
    module: nn.Module,
    x_pair: torch.Tensor,
    pair_mask: torch.Tensor,
) -> torch.Tensor:
    bsz, n, m, _ = x_pair.shape
    flat_x = x_pair.reshape(bsz * n * m, x_pair.shape[-1])
    flat_mask = pair_mask.reshape(bsz * n * m)

    valid_x = flat_x[flat_mask]
    valid_out = module(valid_x)
    out_dim = valid_out.shape[-1]
    
    flat_out = valid_out.new_zeros((bsz * n * m, out_dim))
    flat_out[flat_mask] = valid_out
    return flat_out.view(bsz, n, m, out_dim)