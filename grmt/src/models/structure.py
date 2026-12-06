"""Geometry structure module: the stacked geometry-aware transformer blocks.

This is the structure module used by GRMT (``structure_extra_module="geom"``).
"""
from __future__ import annotations

import torch.nn as nn

from .attention import GeometryAwareTransformer


class GeometryStructureModule(nn.Module):
    """A stack of geometry-aware transformer layers with token-wise MoE FFNs."""

    def __init__(self, **kwargs):
        super().__init__()
        num_layers = int(kwargs.get("num_layers", 1))
        d_model = int(kwargs["d_model"])
        num_heads = int(kwargs.get("num_heads", kwargs.get("nhead", 8)))
        geom_dim = int(kwargs.get("geom_dim", 8))
        dim_ff = int(kwargs.get("dim_ff", 512))
        dropout = float(kwargs.get("dropout", 0.1))
        moe_num_experts = int(kwargs.get("moe_num_experts", 1))
        moe_topk = int(kwargs.get("moe_topk", 2))

        self.module = GeometryAwareTransformer(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            geom_dim=geom_dim,
            dim_ff=dim_ff,
            dropout=dropout,
            moe_num_experts=moe_num_experts,
            moe_topk=moe_topk,
        )
        self.last_aux = {}

    def forward(self, x, mask, geom, neighbor_mask=None):
        out = self.module(x, mask=mask, geom=geom, neighbor_mask=neighbor_mask)
        self.last_aux = getattr(self.module, "last_aux", {})
        return out


def build_structure_extra_module(module_name: str, **kwargs) -> nn.Module:
    """Build the structure module by name. Only ``geom`` is released."""
    name = (module_name or "geom").lower()
    if name != "geom":
        raise ValueError(
            f"Unsupported structure module {module_name!r}; the release ships the "
            "geometry-aware module ('geom') only."
        )
    return GeometryStructureModule(**kwargs)
