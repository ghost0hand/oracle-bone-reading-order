from .backbones import (
    OBIMDGraphModelEdgeTransformer,
    MODEL_NAME_CHOICES,
    OBIMDGraphModelDeepSet,
    OBIMDGraphModelGAT,
    OBIMDGraphModelGATv2,
    OBIMDGraphModelGCN,
    OBIMDGraphModelGIN,
    OBIMDGraphModelGPSLite,
    OBIMDGraphModelMLP,
    OBIMDGraphModelSAGE,
    OBIMDGraphModelV1,
    OBIMDGraphModelV2,
    OBIMDGraphModelV3,
    OBIMDGraphModelV4,
)

from .grme_former import OBIMDGraphModelV5
from .graph_structure_gnn import STRUCTURE_EXTRA_MODULE_CHOICES


def build_model_by_name(
    model_name: str,
    num_classes: int,
    v5_use_root_slot: bool = True,
    v5_use_geom_attn: bool = True,
    v5_use_prev_link: bool = True,
    v5_use_head_group: bool = True,
    v5_use_slot_link_bias: bool = True,
    v5_moe_num_experts: int = 1,
    v5_num_root_slots: int = 32,
    v5_structure_extra_module: str = "geom",
):
    name = model_name.lower()
    if name == "base":
        return OBIMDGraphModelV1(num_classes=num_classes, num_layers=8, nhead=16)
    if name == "v2":
        return OBIMDGraphModelV2(num_classes=num_classes, num_layers=8, nhead=16)
    if name == "v3":
        return OBIMDGraphModelV3(num_classes=num_classes, num_layers=8, nhead=16)
    if name == "v4":
        return OBIMDGraphModelV4(
            num_classes=num_classes,
            d_model=256,
            nhead=16,
            local_layers=8,
            dim_feedforward=512,
            num_root_slots=48,
        )
    if name == "v5":
        return OBIMDGraphModelV5(
            num_classes=num_classes,
            d_model=256,
            nhead=16,
            local_layers=8,
            dim_feedforward=512,
            num_root_slots=v5_num_root_slots,
            use_root_slot=v5_use_root_slot,
            use_geom_attn=v5_use_geom_attn,
            use_prev_link=v5_use_prev_link,
            use_head_group=v5_use_head_group,
            use_slot_link_bias=v5_use_slot_link_bias,
            moe_num_experts=v5_moe_num_experts,
            structure_extra_module=v5_structure_extra_module,
        )
        
    if name == "gcn":
        return OBIMDGraphModelGCN(num_classes=num_classes, num_layers=16)
    if name == "gat":
        return OBIMDGraphModelGAT(num_classes=num_classes, num_layers=16)
    if name == "mlp":
        return OBIMDGraphModelMLP(num_classes=num_classes, num_layers=16)
    if name == "deepset":
        return OBIMDGraphModelDeepSet(num_classes=num_classes, num_layers=16)
    if name == "sage":
        return OBIMDGraphModelSAGE(num_classes=num_classes, num_layers=16)
    if name == "gin":
        return OBIMDGraphModelGIN(num_classes=num_classes, num_layers=16)
    if name == "gatv2":
        return OBIMDGraphModelGATv2(num_classes=num_classes, num_layers=16, num_heads=16)
    if name == "edge_tf":
        return OBIMDGraphModelEdgeTransformer(num_classes=num_classes, num_layers=8, num_heads=16)
    if name == "gps_lite":
        return OBIMDGraphModelGPSLite(num_classes=num_classes, num_layers=8, nhead=16)
    raise ValueError(f"Unsupported model_name: {model_name}")


__all__ = [
    "MODEL_NAME_CHOICES",
    "OBIMDGraphModelV1",
    "OBIMDGraphModelV2",
    "OBIMDGraphModelV3",
    "OBIMDGraphModelV4",
    "OBIMDGraphModelV5",
    "OBIMDGraphModelGCN",
    "OBIMDGraphModelGAT",
    "OBIMDGraphModelGATv2",
    "OBIMDGraphModelMLP",
    "OBIMDGraphModelDeepSet",
    "OBIMDGraphModelSAGE",
    "OBIMDGraphModelGIN",
    "OBIMDGraphModelEdgeTransformer",
    "OBIMDGraphModelGPSLite",
    "STRUCTURE_EXTRA_MODULE_CHOICES",
    "build_model_by_name",
] 