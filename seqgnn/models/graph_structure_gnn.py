import importlib
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import (
    GATv2Conv, 
    TransformerConv,
    FiLMConv,
    GINEConv,
    GMMConv,
    GPSConv,
    HEATConv,
    NNConv,
    PNAConv,
    RGATConv,
    SplineConv,
)


from .geometry_aware_transformer import GeometryAwareTransformer, apply_module_on_valid_tokens


STRUCTURE_EXTRA_MODULE_CHOICES = (
    "geom",
    "gatv2",
    "gine",
    "ecconv",
    "nnconv",
    "pna",
    "spline",
    "gmm",
    "film",
    "rgat",
    "heat",
    "gps",
    "transformer",
)


def _make_mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


def _safe_edge_index_call(conv, graph_batch: Batch, use_edge_type: bool = False):
    edge_attr = getattr(graph_batch, "edge_attr", None)
    edge_type = getattr(graph_batch, "edge_type", None) if use_edge_type else None

    call_variants = []
    if edge_attr is not None:
        call_variants.extend(
            [
                ((graph_batch.x, graph_batch.edge_index, edge_attr), {}),
                ((graph_batch.x, graph_batch.edge_index), {}),
            ]
        )
    else:
        call_variants.append(((graph_batch.x, graph_batch.edge_index), {}))

    if edge_type is not None:
        if edge_attr is not None:
            call_variants[:0] = [
                ((graph_batch.x, graph_batch.edge_index, edge_type, edge_attr), {}),
                ((graph_batch.x, graph_batch.edge_index, edge_type), {}),
                ((graph_batch.x, graph_batch.edge_index), {}),
            ]
        else:
            call_variants[:0] = [
                ((graph_batch.x, graph_batch.edge_index, edge_type), {}),
                ((graph_batch.x, graph_batch.edge_index), {}),
            ]

    last_error = None
    for args, kwargs in call_variants:
        try:
            return conv(*args, **kwargs)
        except TypeError as err:
            last_error = err
    if last_error is not None:
        raise last_error
    return conv(graph_batch.x, graph_batch.edge_index)


def _edge_type_from_geom(geom: torch.Tensor) -> torch.Tensor:
    if geom.shape[-1] < 8:
        return geom.new_zeros(geom.shape[:-1], dtype=torch.long)

    dx = geom[..., 0]
    dy = geom[..., 1]
    same_line = geom[..., 2]
    vertical_overlap = geom[..., 3]
    horizontal_overlap = geom[..., 4]
    left_of = geom[..., 5]
    above = geom[..., 6]
    area_ratio = geom[..., 7].abs()

    edge_type = torch.zeros_like(dx, dtype=torch.long)
    edge_type = torch.where(left_of > 0.5, torch.ones_like(edge_type), edge_type)
    edge_type = torch.where((left_of <= 0.5) & (above > 0.5), torch.full_like(edge_type, 2), edge_type)
    edge_type = torch.where(
        (horizontal_overlap > 0.4) & (vertical_overlap > 0.4),
        torch.full_like(edge_type, 3),
        edge_type,
    )
    edge_type = torch.where((same_line > 0.5) & (edge_type == 0), torch.full_like(edge_type, 4), edge_type)
    edge_type = torch.where((area_ratio < 0.15) & (edge_type == 0), torch.full_like(edge_type, 5), edge_type)
    edge_type = torch.where((dx.abs() + dy.abs()) < 1e-6, torch.full_like(edge_type, 6), edge_type)
    return edge_type


def _edge_weight_from_geom(geom: torch.Tensor) -> torch.Tensor:
    if geom.shape[-1] < 1:
        return geom.new_ones(geom.shape[:-1])
    dist = geom[..., 0].abs()
    return (1.0 / (1.0 + dist)).clamp(min=0.0, max=1.0)


class GeometryTransformerStructureModule(nn.Module):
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


class GraphConvStructureModule(nn.Module):
    def __init__(self, conv_name: str, **kwargs):
        super().__init__()
        self.conv_name = conv_name.lower()
        self.num_layers = int(kwargs.get("num_layers", 1))
        self.d_model = int(kwargs["d_model"])
        self.num_heads = int(kwargs.get("num_heads", kwargs.get("nhead", 8)))
        self.geom_dim = int(kwargs.get("geom_dim", 8))
        self.dim_ff = int(kwargs.get("dim_ff", 512))
        self.dropout = float(kwargs.get("dropout", 0.1))
        self.num_relations = int(kwargs.get("num_relations", 8))
        self.pna_degrees = kwargs.get("pna_degrees")

        if self.pna_degrees is None and self.conv_name == "pna":
            self.pna_degrees = torch.ones(16, dtype=torch.long)

        self.convs = nn.ModuleList([self._build_conv() for _ in range(self.num_layers)])
        self.norm1 = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(self.num_layers)])
        self.norm2 = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(self.num_layers)])
        self.ffn = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.d_model, self.dim_ff),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.dim_ff, self.d_model),
                    nn.Dropout(self.dropout),
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)

    def _build_edge_mlp(self, edge_dim: int, out_dim: Optional[int] = None) -> nn.Module:
        if out_dim is None:
            out_dim = self.d_model
        hidden_dim = int(max(self.d_model, edge_dim))
        return _make_mlp(edge_dim, hidden_dim, int(out_dim), dropout=self.dropout)

    def _build_graph_module(self, conv_name: str):
        if conv_name == "gatv2":
            return GATv2Conv(
                self.d_model,
                self.d_model,
                heads=1,
                concat=False,
                dropout=self.dropout,
                add_self_loops=False,
                edge_dim=self.geom_dim,
            )
        if conv_name in ("gine", "ecconv"):
            if GINEConv is None:
                raise ImportError("GINEConv is not available in this torch_geometric build")
            mlp = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
            try:
                return GINEConv(mlp, edge_dim=self.geom_dim)
            except TypeError:
                return GINEConv(mlp, train_eps=True)
        if conv_name == "nnconv":
            if NNConv is None:
                raise ImportError("NNConv is not available in this torch_geometric build")
            edge_nn = self._build_edge_mlp(self.geom_dim, out_dim=self.d_model * self.d_model)
            return NNConv(self.d_model, self.d_model, edge_nn, aggr="mean")
        if conv_name == "pna":
            if PNAConv is None:
                raise ImportError("PNAConv is not available in this torch_geometric build")
            deg = self.pna_degrees
            if not isinstance(deg, torch.Tensor):
                deg = torch.tensor(deg, dtype=torch.long)
            return PNAConv(
                self.d_model,
                self.d_model,
                aggregators=["mean", "min", "max", "std"],
                scalers=["identity", "amplification", "attenuation"],
                deg=deg,
                edge_dim=self.geom_dim,
                towers=1,
                pre_layers=1,
                post_layers=1,
                divide_input=False,
            )
        if conv_name == "spline":
            if SplineConv is None:
                raise ImportError("SplineConv is not available in this torch_geometric build")
            return SplineConv(self.d_model, self.d_model, dim=max(2, min(3, self.geom_dim)), kernel_size=3)
        if conv_name == "gmm":
            if GMMConv is None:
                raise ImportError("GMMConv is not available in this torch_geometric build")
            return GMMConv(self.d_model, self.d_model, dim=max(2, min(3, self.geom_dim)), kernel_size=3)
        if conv_name == "film":
            if FiLMConv is None:
                raise ImportError("FiLMConv is not available in this torch_geometric build")
            try:
                return FiLMConv(self.d_model, self.d_model, edge_dim=self.geom_dim)
            except TypeError:
                return FiLMConv(self.d_model, self.d_model)
        if conv_name == "rgat":
            if RGATConv is None:
                raise ImportError("RGATConv is not available in this torch_geometric build")
            return RGATConv(
                self.d_model,
                self.d_model,
                heads=1,
                num_relations=self.num_relations,
                concat=False,
                dropout=self.dropout,
                edge_dim=self.geom_dim,
            )
        if conv_name == "heat":
            if HEATConv is None:
                raise ImportError("HEATConv is not available in this torch_geometric build")
            try:
                return HEATConv(
                    in_channels=self.d_model,
                    out_channels=self.d_model,
                    edge_dim=self.geom_dim,
                    num_node_types=1,
                    num_edge_types=self.num_relations,
                    edge_type_emb_dim=self.d_model,
                    edge_attr_emb_dim=self.d_model,
                    heads=1,
                    concat=False,
                    dropout=self.dropout,
                )
            except TypeError:
                return HEATConv(self.d_model, self.d_model)
        if conv_name == "gps":
            if GPSConv is None:
                raise ImportError("GPSConv is not available in this torch_geometric build")
            local_mlp = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
            try:
                local_conv = GINEConv(local_mlp, edge_dim=self.geom_dim) if GINEConv is not None else GATv2Conv(
                    self.d_model,
                    self.d_model,
                    heads=1,
                    concat=False,
                    dropout=self.dropout,
                    add_self_loops=False,
                    edge_dim=self.geom_dim,
                )
            except TypeError:
                local_conv = GATv2Conv(
                    self.d_model,
                    self.d_model,
                    heads=1,
                    concat=False,
                    dropout=self.dropout,
                    add_self_loops=False,
                    edge_dim=self.geom_dim,
                )
            try:
                return GPSConv(self.d_model, conv=local_conv, heads=self.num_heads, dropout=self.dropout)
            except TypeError:
                return GPSConv(self.d_model, conv=local_conv)
        if conv_name == "transformer":
            return TransformerConv(
                self.d_model,
                self.d_model,
                heads=1,
                concat=False,
                dropout=self.dropout,
                edge_dim=self.geom_dim,
                beta=False,
            )
        raise ValueError(f"Unsupported graph conv module: {conv_name}")

    def _build_conv(self):
        return self._build_graph_module(self.conv_name)

    def _build_graph_batch(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        geom: torch.Tensor,
        pair_valid: torch.Tensor,
    ) -> Tuple[Optional[Batch], List[Tuple[int, torch.Tensor]]]:
        data_list: List[Data] = []
        node_meta: List[Tuple[int, torch.Tensor]] = []

        bsz = x.shape[0]
        for b in range(bsz):
            node_idx = torch.nonzero(mask[b], as_tuple=False).flatten()
            if node_idx.numel() == 0:
                continue

            node_feat = x[b, node_idx]
            sub_pair = pair_valid[b][node_idx][:, node_idx]
            n_local = int(node_feat.shape[0])
            eye = torch.eye(n_local, device=x.device, dtype=torch.bool)
            sub_pair = sub_pair & ~eye

            edge_ij = torch.nonzero(sub_pair, as_tuple=False)
            edge_index = edge_ij.t().contiguous()
            edge_geom = geom[b][node_idx][:, node_idx][sub_pair]
            data_list.append(
                Data(
                    x=node_feat,
                    edge_index=edge_index,
                    edge_attr=edge_geom,
                    edge_type=_edge_type_from_geom(edge_geom)
                )
            )
            node_meta.append((b, node_idx))

        if not data_list:
            return None, node_meta
        return Batch.from_data_list(data_list), node_meta

    def _run_conv(self, conv, graph_batch: Batch):
        if self.conv_name in ("gatv2", "transformer", "nnconv", "gine", "ecconv", "film", "pna"):
            return _safe_edge_index_call(conv, graph_batch)
        if self.conv_name in ("rgat", "heat"):
            return _safe_edge_index_call(conv, graph_batch, use_edge_type=True)
        if self.conv_name in ("spline", "gmm"):
            edge_attr = graph_batch.edge_attr
            if edge_attr is not None and edge_attr.shape[-1] > 3:
                graph_batch.edge_attr = edge_attr[..., :3]
            return _safe_edge_index_call(conv, graph_batch)
        if self.conv_name == "gps":
            batch = getattr(graph_batch, "batch", None)
            edge_attr = getattr(graph_batch, "edge_attr", None)
            if batch is not None:
                try:
                    return conv(graph_batch.x, graph_batch.edge_index, batch=batch, edge_attr=edge_attr)
                except TypeError:
                    try:
                        return conv(graph_batch.x, graph_batch.edge_index, batch=batch)
                    except TypeError:
                        return conv(graph_batch.x, graph_batch.edge_index)
            return conv(graph_batch.x, graph_batch.edge_index)
        return _safe_edge_index_call(conv, graph_batch)

    def _scatter_back(
        self,
        x_nodes: torch.Tensor,
        node_meta: List[Tuple[int, torch.Tensor]],
        graph_batch: Batch,
        out: torch.Tensor,
    ) -> torch.Tensor:
        dense_out = out.new_zeros(out.shape)
        ptr = graph_batch.ptr
        for i, (b, node_idx) in enumerate(node_meta):
            start = int(ptr[i].item())
            end = int(ptr[i + 1].item())
            dense_out[b, node_idx] = x_nodes[start:end]
        return dense_out

    def forward(self, x, mask, geom, neighbor_mask=None, pre_norm=True):
        pair_valid = mask.unsqueeze(1) & mask.unsqueeze(2)
        if neighbor_mask is not None:
            pair_valid = pair_valid & neighbor_mask

        out = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        graph_batch, node_meta = self._build_graph_batch(out, mask, geom, pair_valid)
        
        # use pre norm and residual connection around each graph conv layer
        if pre_norm:
            for i, conv in enumerate(self.convs):
                if graph_batch is None:
                    break

                # ---- Pre-Norm for Conv ----
                x_in = graph_batch.x
                x_norm = self.norm1[i](x_in)
                graph_batch.x = x_norm
                msg = self._run_conv(conv, graph_batch)
                x_mid = x_in + msg

                # ---- Pre-Norm for FFN ----
                x_norm2 = self.norm2[i](x_mid)
                x_ffn = self.ffn[i](x_norm2)
                graph_batch.x = x_mid + x_ffn
        else:
            for i, conv in enumerate(self.convs):    
                if graph_batch is None:
                    break
                msg = self._run_conv(conv, graph_batch)
                x_in = graph_batch.x
                x_mid = self.norm1[i](x_in + msg)
                x_ffn = self.ffn[i](x_mid)
                graph_batch.x = self.norm2[i](x_mid + x_ffn)
            
        out = self._scatter_back(graph_batch.x, node_meta, graph_batch, out)
        out = apply_module_on_valid_tokens(self.final_norm, out, mask)
        out = out.masked_fill(~mask.unsqueeze(-1), 0.0)
        return out


def build_structure_extra_module(module_name: str, **kwargs):
    name = (module_name or "geom").lower()

    if name in (
        "geom"
    ):
        return GeometryTransformerStructureModule(**kwargs)
    if name in (
        "gatv2",
        "gine",
        "ecconv",
        "nnconv",
        "pna",
        "spline",
        "gmm",
        "film",
        "rgat",
        "heat",
        "gps",
        "transformer",
    ):
        return GraphConvStructureModule(conv_name=name, **kwargs)

    choices = ", ".join(STRUCTURE_EXTRA_MODULE_CHOICES)
    raise ValueError(f"Unsupported structure_extra_module: {module_name}. Choices: {choices}")