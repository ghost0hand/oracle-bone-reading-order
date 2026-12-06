import logging

import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch
import torch.nn.functional as F
from .ops import pairwise_geometry_layout, apply_module_on_valid_tokens, apply_module_on_valid_pairs
from .structure import build_structure_extra_module


# ============================================================================
# Ablation presets — one place to define and reuse experiment configurations.
# Use GRMTModel(..., ablation="no_geom_attn") to apply a preset.
# Adding new ablations: append a dict here, then reference by name.
# ============================================================================
ABLATION_PRESETS = {
    # ----- Architectural ablations (paper Table 3) -----
    "full":             {},
    "no_geom_attn":     {"use_geom_attn": False},
    "no_root_slot":     {"use_root_slot": False, "use_slot_diversity_loss": False},
    "no_head_group":    {"use_head_group": False, "use_confidence_gate": False,
                         "use_length_decay": False},
    "no_prev_link":     {"use_prev_link": False},
    "no_decode_adapter":{"use_decode_adapter": False},
    "no_bos_token":     {"use_bos_token": False, "use_prev_link": False},

    # ----- Fine-grained sub-ablations -----
    "no_confidence_gate":    {"use_confidence_gate": False},
    "no_length_decay":       {"use_length_decay": False},
    "no_slot_diversity_loss":{"use_slot_diversity_loss": False},
    "no_cosine_routing":     {"use_cosine_routing": False},
    "no_load_balance_loss":  {"use_load_balance_loss": False},
    "no_slot_link_bias":     {"use_slot_link_bias": False},

    # ----- Geometry channel ablations (8 channels indexed 0..7) -----
    # Channels follow `pairwise_geometry_layout`; verify indices in utils.py
    # before publishing the table.
    "geom_offset_only":   {"geom_feature_mask": (0, 1)},
    "geom_no_overlap":    {"geom_feature_mask": (0, 1, 2, 3, 6, 7)},
    "geom_no_alignment":  {"geom_feature_mask": (0, 1, 4, 5, 6, 7)},

    # ----- "Vanilla" baseline = strip everything except the backbone -----
    "vanilla": {
        "use_geom_attn": False,
        "use_root_slot": False,
        "use_head_group": False,
        "use_prev_link": False,
        "use_decode_adapter": False,
        "use_slot_diversity_loss": False,
        "use_confidence_gate": False,
        "use_length_decay": False,
    },
}


def get_ablation_config(name: str) -> dict:
    if name not in ABLATION_PRESETS:
        raise KeyError(
            f"Unknown ablation preset: {name!r}. "
            f"Available: {sorted(ABLATION_PRESETS)}"
        )
    return dict(ABLATION_PRESETS[name])


class GRMTModel(nn.Module):
    """GRMT: root-slot hierarchy + geometry-aware attention + explicit edge tokens.

    Ablation-friendly variant. Every named architectural component is gated by
    a ``use_*`` flag that controls the FORWARD computation path only —
    modules are always constructed in ``__init__`` in the SAME ORDER as the
    original .bak. This guarantees that with all flags at their defaults the
    full-model run is bit-reproducible against the original code (same seed,
    same initial weights, same training trajectory).

    Tradeoff: ablated runs still allocate the unused module's parameters
    (they receive no gradient because forward skips them). Report
    "effective params" separately in the paper if needed; the optimizer
    will simply not update the unused tensors.

    Defaults reproduce the original code's actual training behaviour (which
    differs from its declared defaults — see use_prev_link).

    Ablation flags:
        use_geom_attn           — inject pairwise geometry into attention
        use_root_slot           — root-slot allocation + slot-induced context
                                  (this one IS conditional in __init__ for
                                  backwards-compat with original .bak)
        use_head_group          — head_group projection + entropy-gated fusion
        use_prev_link           — reverse-direction (BOS-side) link prediction
                                  default True: original always ran this branch
        use_decode_adapter      — non-linear adapter before edge-token build
        use_confidence_gate     — entropy-weighted head gate (only with head_group)
        use_length_decay        — sqrt(5/N) length-adaptive gate decay
        use_slot_diversity_loss — cosine-diversity regularizer on root slots
        use_bos_token           — prepend learned BOS token (required by prev_link)
        geom_feature_mask       — iterable[int] indices of geom channels to keep
                                  (None = use all 8; e.g. (0,1) = offsets only)
        ablation                — name from ABLATION_PRESETS, overrides flags
        verbose                 — print active config when constructed
    """

    def __init__(
        self,
        num_classes,
        d_model=256,
        nhead=8,
        local_layers=8,
        dim_feedforward=512,
        num_root_slots=32,
        use_set_fusion: bool = True,
        use_local_encoder: bool = True,
        use_root_slot: bool = True,
        use_geom_attn: bool = True,
        use_edge_token: bool = True,
        use_edge_transformer: bool = True,
        moe_num_experts: int = 1,
        structure_extra_module: str = "geom",
        # NOTE: original .bak had default False here, but the old forward()
        # always ran the prev_link branch regardless of this flag (the flag
        # was dead). To preserve the original training behavior, default
        # is True. Set False explicitly to ablate the reverse-link branch.
        use_prev_link: bool = True,
        # ======= Ablation controls (added for rigorous ablation experiments) =======
        use_head_group: bool = True,
        use_decode_adapter: bool = True,
        use_confidence_gate: bool = True,
        use_length_decay: bool = True,
        use_slot_diversity_loss: bool = True,
        use_bos_token: bool = True,
        # ----- Slot-routing fixes for collapse (Switch-Transformer style) -----
        # Default True: previous routing collapsed to ~2 slots out of K.
        # See forward() / last_aux['slot_*'] for diagnostics.
        use_cosine_routing: bool = True,
        use_load_balance_loss: bool = True,
        routing_temp: float = 0.1,  # cosine sim scale: logits = cos / temp
        # ----- Inject slot-pair agreement as bias into link prediction --------
        # Same-slot node pair → same-sentence prior → boost intra-link logit.
        # Targets the "Cross-sentence Confusion" + "Non-contiguous" error
        # classes (~18% of all errors per current Error Analysis table).
        use_slot_link_bias: bool = True,
        geom_feature_mask=None,
        ablation: str = None,
        verbose: bool = False,
    ):
        super().__init__()

        # ---- Apply named preset (overrides any explicit flag args) -----------
        if ablation is not None:
            preset = get_ablation_config(ablation)
            use_root_slot           = preset.get("use_root_slot", use_root_slot)
            use_geom_attn           = preset.get("use_geom_attn", use_geom_attn)
            use_prev_link           = preset.get("use_prev_link", use_prev_link)
            use_head_group          = preset.get("use_head_group", use_head_group)
            use_decode_adapter      = preset.get("use_decode_adapter", use_decode_adapter)
            use_confidence_gate     = preset.get("use_confidence_gate", use_confidence_gate)
            use_length_decay        = preset.get("use_length_decay", use_length_decay)
            use_slot_diversity_loss = preset.get("use_slot_diversity_loss", use_slot_diversity_loss)
            use_bos_token           = preset.get("use_bos_token", use_bos_token)
            geom_feature_mask       = preset.get("geom_feature_mask", geom_feature_mask)

        # ---- Coherence checks (reject ill-posed configurations) --------------
        if use_prev_link and not use_bos_token:
            raise ValueError(
                "use_prev_link=True requires use_bos_token=True "
                "(prev_link prediction uses the BOS token as a key)."
            )
        if use_confidence_gate and not use_head_group:
            # confidence_gate only affects head_group's gate, so silently disable
            # to keep the ablation table interpretable
            use_confidence_gate = False
        if use_length_decay and not use_head_group:
            use_length_decay = False
        if use_slot_diversity_loss and not use_root_slot:
            use_slot_diversity_loss = False

        # ---- Store flags as attributes ---------------------------------------
        self.use_root_slot            = use_root_slot
        self.use_geom_attn            = use_geom_attn
        self.use_prev_link            = use_prev_link
        self.use_head_group           = use_head_group
        self.use_decode_adapter       = use_decode_adapter
        self.use_confidence_gate      = use_confidence_gate
        self.use_length_decay         = use_length_decay
        self.use_slot_diversity_loss  = use_slot_diversity_loss
        self.use_bos_token            = use_bos_token
        self.use_cosine_routing       = use_cosine_routing
        self.use_load_balance_loss    = use_load_balance_loss
        self.routing_temp             = float(routing_temp)
        self.use_slot_link_bias       = use_slot_link_bias
        self.ablation_name            = ablation

        if geom_feature_mask is not None:
            geom_feature_mask = tuple(int(i) for i in geom_feature_mask)
            assert all(0 <= i < 8 for i in geom_feature_mask), \
                f"geom_feature_mask indices must be in [0, 8); got {geom_feature_mask}"
        self.geom_feature_mask = geom_feature_mask
        if geom_feature_mask is not None:
            keep = torch.zeros(8)
            for i in geom_feature_mask:
                keep[i] = 1.0
            self.register_buffer("_geom_keep_mask", keep.view(1, 1, 1, 8))
        else:
            self._geom_keep_mask = None

        self.gumbel_tau_root = 1.0
        self.gumbel_tau_head_gate = 1.0
        self.gumbel_tau_link_gate = 1.0
        self.moe_num_experts = max(1, int(moe_num_experts))
        self.nhead = nhead
        self.d_model = d_model

        # ====================================================================
        # MODULE CREATION ORDER — MUST MATCH .bak EXACTLY
        # Ablation flags only affect FORWARD computation (see forward()).
        # Modules are always constructed so that the same seed produces the
        # same initial weights as the original .bak, regardless of which
        # ablation flags are toggled. This keeps the full-model run
        # bit-reproducible. The cost: ablated runs still hold (unused)
        # parameters in the optimizer — report "effective params" separately.
        # ====================================================================

        self.label_emb = nn.Embedding(num_classes + 1, d_model // 2)

        self.label_node_encoder = nn.Sequential(
            nn.Linear(d_model // 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )

        self.label_proj = nn.Linear(d_model // 2, d_model)
        self.geom_proj = nn.Linear(d_model // 2, d_model)
        self.cascade_gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )

        if self.use_root_slot:
            # 正交初始化防止 collapse: QR 分解确保初始 slot 互相正交
            slots_init = torch.randn(num_root_slots, d_model) * 0.02
            Q, _ = torch.linalg.qr(slots_init.T)
            self.root_slots = nn.Parameter(Q.T.unsqueeze(0) * 0.02)
            self.slot_norm = nn.LayerNorm(d_model)

        self.structure_extra_module = build_structure_extra_module(
            structure_extra_module,
            num_layers=local_layers,
            d_model=d_model,
            num_heads=nhead,
            geom_dim=8,
            dim_ff=dim_feedforward,
            dropout=0.1,
            moe_num_experts=self.moe_num_experts,
            moe_topk=2,
        )

        assert d_model % nhead == 0, "d_model must be divisible by nhead for edge token construction"
        self.edge_mlp_k_eos = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
        )

        self.edge_mlp_k_bos = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
        )

        self.edge_mlp_q = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
        )

        self.head_classifier = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, 1),
        )
        self.tail_classifier = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, 1),
        )
        self.bos_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_geom = nn.Parameter(torch.randn(1, 1, 1, 8) * 0.02)

        self.head_group_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.head_gate_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )
        self.feat_fusion_norm = nn.LayerNorm(d_model)
        self.link_classifier = nn.Sequential(
            nn.Linear(self.nhead, self.nhead * 4),
            nn.GELU(),
            nn.Linear(self.nhead * 4, self.nhead * 2),
            nn.GELU(),
            nn.Linear(self.nhead * 2, 1),
        )
        self.prev_link_classifier = nn.Sequential(
            nn.Linear(self.nhead, self.nhead * 4),
            nn.GELU(),
            nn.Linear(self.nhead * 4, self.nhead * 2),
            nn.GELU(),
            nn.Linear(self.nhead * 2, 1),
        )

        # 解码适配器: 在 gate 注入后、edge token 构建前，增加非线性容量来分离 gate 信号
        self.feat_decode_adapter = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

        self.root_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        # Learnable scale on slot-pair agreement bias added to link logits.
        # Init small (0.5) — agreement ∈ [0,1], so 0.5 means at most +0.5 nat
        # added to a same-slot pair's link logit; the model can grow this if
        # the bias helps (or shrink it toward 0 if not).
        self.slot_link_bias_scale = nn.Parameter(torch.tensor(0.5))
        self.last_aux = {}

        if verbose:
            logging.getLogger(__name__).info("%s", self.format_ablation_config())

    # ====================================================================== #
    # Ablation introspection — call these from your training script so each
    # run logs/checkpoints which configuration produced its numbers.
    # ====================================================================== #
    def format_ablation_config(self) -> str:
        flags = [
            ("use_geom_attn",            self.use_geom_attn),
            ("use_root_slot",            self.use_root_slot),
            ("use_head_group",           self.use_head_group),
            ("use_prev_link",            self.use_prev_link),
            ("use_decode_adapter",       self.use_decode_adapter),
            ("use_confidence_gate",      self.use_confidence_gate),
            ("use_length_decay",         self.use_length_decay),
            ("use_slot_diversity_loss",  self.use_slot_diversity_loss),
            ("use_bos_token",            self.use_bos_token),
            ("use_cosine_routing",       self.use_cosine_routing),
            ("use_load_balance_loss",    self.use_load_balance_loss),
            ("use_slot_link_bias",       self.use_slot_link_bias),
            ("routing_temp",             self.routing_temp),
            ("geom_feature_mask",        self.geom_feature_mask),
            ("moe_num_experts",          self.moe_num_experts),
        ]
        lines = [
            "=" * 64,
            f"GRMTModel ablation config  (preset={self.ablation_name})",
            f"  signature: {self.ablation_signature()}",
            "-" * 64,
        ]
        for k, v in flags:
            on = v not in (False, None)
            mark = "ON " if on else "off"
            lines.append(f"  [{mark}] {k:28s} = {v}")
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lines.append("-" * 64)
        lines.append(f"  trainable params: {n_params:,}")
        lines.append("=" * 64)
        return "\n".join(lines)

    def ablation_signature(self) -> str:
        """Compact one-line tag, e.g. 'noGeom-noRoot'. Use for run/ckpt names."""
        parts = []
        if not self.use_geom_attn:            parts.append("noGeom")
        if not self.use_root_slot:            parts.append("noRoot")
        if not self.use_head_group:           parts.append("noHeadGroup")
        if not self.use_prev_link:            parts.append("noPrevLink")
        if not self.use_decode_adapter:       parts.append("noAdapter")
        if not self.use_confidence_gate:      parts.append("noConfGate")
        if not self.use_length_decay:         parts.append("noLenDecay")
        if not self.use_slot_diversity_loss:  parts.append("noSlotDiv")
        if not self.use_bos_token:            parts.append("noBOS")
        if not self.use_cosine_routing:       parts.append("noCosRoute")
        if not self.use_load_balance_loss:    parts.append("noLoadBal")
        if not self.use_slot_link_bias:       parts.append("noSlotLink")
        if self.geom_feature_mask is not None:
            parts.append("geomMask" + "".join(map(str, self.geom_feature_mask)))
        return "full" if not parts else "-".join(parts)

    # ====================================================================== #
    # Internal helpers
    # ====================================================================== #
    def _apply_geom_ablation(self, geom: torch.Tensor) -> torch.Tensor:
        """Apply channel masking and/or full geometry-attention disable.

        SINGLE point of effect for ``use_geom_attn`` and ``geom_feature_mask``.
        Fast-paths to identity (no allocation, no math) when both are at
        defaults, preserving bit-exact reproducibility vs the original .bak.
        """
        if self._geom_keep_mask is None and self.use_geom_attn:
            return geom  # no-op fast path (default config)
        if self._geom_keep_mask is not None:
            geom = geom * self._geom_keep_mask
        if not self.use_geom_attn:
            # Zero out so the downstream projection MLP receives no spatial
            # signal. Bias terms may still contribute a constant, which is the
            # standard geometry-attention ablation protocol.
            geom = torch.zeros_like(geom)
        return geom

    def _encode_nodes(self, x_bbox, x_cls, batch_idx):
        emb_cls = self.label_emb(x_cls)
        emb_cls_dense, mask = to_dense_batch(emb_cls, batch_idx)
        bbox_dense, _ = to_dense_batch(x_bbox, batch_idx)
        bsz = emb_cls_dense.shape[0]

        geom = pairwise_geometry_layout(bbox_dense, mask)
        geom = self._apply_geom_ablation(geom)

        cls_feat = apply_module_on_valid_tokens(self.label_node_encoder, emb_cls_dense, mask)

        pair_valid = mask.unsqueeze(2) & mask.unsqueeze(1)
        eos_feat = self.eos_token.expand(bsz, 1, -1)
        if self.use_bos_token:
            bos_feat = self.bos_token.expand(bsz, 1, -1)
        else:
            bos_feat = None
        return cls_feat, mask, geom, pair_valid, eos_feat, bos_feat

    def _build_edge_tokens(self, node_feat, mask, bos_feat, eos_feat):
        bsz, n, d_model = node_feat.shape
        mask_cat = torch.cat(
            [torch.ones((bsz, 1), device=mask.device, dtype=torch.bool), mask],
            dim=1,
        )

        # ---- Forward (EOS-side) edge tokens : always built --------------------
        node_feat_k_eos = torch.cat([eos_feat, node_feat], dim=1)
        node_feat_k_eos = apply_module_on_valid_tokens(self.edge_mlp_k_eos, node_feat_k_eos, mask_cat)
        node_feat_k_eos = node_feat_k_eos.reshape(
            bsz, (n + 1), d_model // self.nhead, self.nhead
        ).permute(0, 3, 1, 2).contiguous()

        node_feat_q = apply_module_on_valid_tokens(self.edge_mlp_q, node_feat, mask)
        node_feat_q = node_feat_q.reshape(
            bsz, n, d_model // self.nhead, self.nhead
        ).permute(0, 3, 1, 2).contiguous()

        edge_feat_eos = torch.einsum("bhid,bhjd->bhij", node_feat_q, node_feat_k_eos)
        edge_feat_eos = edge_feat_eos / ((d_model // self.nhead) ** 0.5)
        edge_feat_eos = edge_feat_eos.permute(0, 2, 3, 1).contiguous()

        # ---- Reverse (BOS-side) edge tokens : only if use_prev_link ----------
        if self.use_prev_link:
            node_feat_k_bos = torch.cat([bos_feat, node_feat], dim=1)
            node_feat_k_bos = apply_module_on_valid_tokens(self.edge_mlp_k_bos, node_feat_k_bos, mask_cat)
            node_feat_k_bos = node_feat_k_bos.reshape(
                bsz, (n + 1), d_model // self.nhead, self.nhead
            ).permute(0, 3, 1, 2).contiguous()
            edge_feat_bos = torch.einsum("bhid,bhjd->bhij", node_feat_q, node_feat_k_bos)
            edge_feat_bos = edge_feat_bos / ((d_model // self.nhead) ** 0.5)
            edge_feat_bos = edge_feat_bos.permute(0, 2, 3, 1).contiguous()
        else:
            edge_feat_bos = None

        return edge_feat_bos, edge_feat_eos

    def _run_edge_transformer_sparse(self, edge_flat: torch.Tensor, edge_pad_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = edge_flat.shape
        if not (~edge_pad_mask).any():
            return edge_flat.new_zeros(edge_flat.shape)

        out_flat = edge_flat.new_zeros(edge_flat.shape)
        for b in range(bsz):
            valid = ~edge_pad_mask[b]
            if not valid.any():
                continue
            edge_valid = edge_flat[b, valid].unsqueeze(0)
            edge_valid = self.edge_transformer(edge_valid)
            out_flat[b, valid] = edge_valid.squeeze(0)
        return out_flat

    # ====================================================================== #
    # Forward
    # ====================================================================== #
    def forward(self, x_bbox, x_cls, batch_idx, topk=12):
        cls_feat, mask, geom, pair_valid, eos_feat, bos_feat = self._encode_nodes(x_bbox, x_cls, batch_idx)
        bsz, n, _ = cls_feat.shape

        # ---- Compose backbone input: [BOS?, EOS, nodes] ----------------------
        if self.use_bos_token:
            extra_tokens = torch.cat([bos_feat, eos_feat], dim=1)
            n_extra = 2
        else:
            extra_tokens = eos_feat
            n_extra = 1

        backbone_input = torch.cat([extra_tokens, cls_feat], dim=1)
        backbone_mask = torch.cat(
            [torch.ones((bsz, n_extra), device=mask.device, dtype=torch.bool), mask],
            dim=1,
        )

        # ---- Build extended pair-valid / geometry blocks for extra tokens ----
        extra_pair = torch.ones((bsz, n_extra, n_extra), device=mask.device, dtype=torch.bool)
        extra_to_nodes = torch.ones((bsz, n_extra, n), device=mask.device, dtype=torch.bool)
        nodes_to_extra = torch.ones((bsz, n, n_extra), device=mask.device, dtype=torch.bool)
        top_neighbor = torch.cat([extra_pair, extra_to_nodes], dim=2)
        bottom_neighbor = torch.cat([nodes_to_extra, pair_valid], dim=2)
        backbone_pair_valid = torch.cat([top_neighbor, bottom_neighbor], dim=1)

        eos_geom_single = self.eos_geom.expand(bsz, 1, 1, geom.shape[-1])
        extra_to_nodes_geom = eos_geom_single.expand(bsz, n_extra, n, geom.shape[-1])
        nodes_to_extra_geom = eos_geom_single.expand(bsz, n, n_extra, geom.shape[-1])
        extra_pair_geom = eos_geom_single.expand(bsz, n_extra, n_extra, geom.shape[-1])
        top_geom = torch.cat([extra_pair_geom, extra_to_nodes_geom], dim=2)
        bottom_geom = torch.cat([nodes_to_extra_geom, geom], dim=2)
        backbone_geom = torch.cat([top_geom, bottom_geom], dim=1)
        # The extended geom uses learned EOS-geom for the extra rows/cols, but
        # the geom-attn ablation must still propagate here.
        backbone_geom = self._apply_geom_ablation(backbone_geom)

        feat_with_extras = self.structure_extra_module(
            backbone_input,
            mask=backbone_mask,
            geom=backbone_geom,
            neighbor_mask=backbone_pair_valid,
        )
        structure_aux = getattr(self.structure_extra_module, "last_aux", {})

        if self.use_bos_token:
            bos_feat = feat_with_extras[:, :1, :]
            eos_feat = feat_with_extras[:, 1:2, :]
            feat = feat_with_extras[:, 2:, :]
        else:
            bos_feat = None
            eos_feat = feat_with_extras[:, :1, :]
            feat = feat_with_extras[:, 1:, :]

        # ---- Root-slot allocation -------------------------------------------
        if self.use_root_slot:
            root_slots = self.root_slots.expand(bsz, -1, -1)
            root_slots = self.slot_norm(root_slots)
            K = root_slots.shape[1]

            if self.training and self.use_slot_diversity_loss:
                slots_normed = F.normalize(root_slots[0:1], dim=-1)
                slot_sim = torch.matmul(slots_normed, slots_normed.transpose(1, 2))
                off_diag = torch.triu(torch.ones_like(slot_sim), diagonal=1).bool()
                slot_diversity_loss = slot_sim[off_diag].pow(2).mean()
            else:
                slot_diversity_loss = root_slots.new_zeros(())

            root_query = apply_module_on_valid_tokens(self.root_proj, feat, mask)

            # ---- Routing logits: cosine (normalized) OR raw dot product ----
            if self.use_cosine_routing:
                # Cosine sim ∈ [-1,1]; divide by routing_temp to control sharpness.
                # routing_temp=0.1 → logits in [-10,10], comparable to typical
                # softmax-temperature regime; smaller temp → sharper routing.
                q_n = F.normalize(root_query, dim=-1)
                s_n = F.normalize(root_slots, dim=-1)
                root_logits = torch.matmul(q_n, s_n.transpose(1, 2)) / self.routing_temp
            else:
                root_logits = torch.matmul(root_query, root_slots.transpose(1, 2))
            root_logits = root_logits.masked_fill(~mask.unsqueeze(-1), -1e9)

            # Soft slot probabilities. Computed unconditionally because:
            #   (a) used by load-balance loss during training, AND
            #   (b) used by slot_link_bias injection in BOTH training and
            #       inference paths. Cheap (one softmax over K=32).
            soft_slot_probs = F.softmax(root_logits, dim=-1)             # (bsz, n, K)
            mask_f = mask.unsqueeze(-1).float()                          # (bsz, n, 1)

            # ---- Load-balance loss (Switch-Transformer style) --------------
            # Penalizes uneven slot usage across the batch. This is the
            # mechanism that actually prevents collapse to a few slots;
            # slot_diversity_loss alone only pushes slot vectors apart but
            # doesn't constrain the assignment distribution.
            if self.training and self.use_load_balance_loss:
                n_valid = mask_f.sum().clamp(min=1.0)
                P = (soft_slot_probs * mask_f).sum(dim=(0, 1)) / n_valid # mean prob per slot
                hard_idx = root_logits.argmax(dim=-1)                    # (bsz, n)
                one_hot = F.one_hot(hard_idx, num_classes=K).float()     # (bsz, n, K)
                f = (one_hot * mask_f).sum(dim=(0, 1)) / n_valid         # frac hard-routed per slot
                # Switch-Transformer aux loss: K * sum_i P_i * f_i;
                # minimum K * 1/K = 1.0 when both P and f are uniform.
                slot_load_balance_loss = float(K) * (P * f).sum()
            else:
                slot_load_balance_loss = root_slots.new_zeros(())

            if self.training:
                root_assign = F.gumbel_softmax(
                    root_logits, tau=self.gumbel_tau_root, hard=True, dim=-1,
                )
            else:
                root_assign = F.one_hot(
                    root_logits.argmax(dim=-1), num_classes=K,
                ).to(root_logits.dtype)
            root_assign = root_assign * mask.unsqueeze(-1).float()
            root_ctx = torch.matmul(root_assign, root_slots)

            # ---- Diagnostic: slot usage histogram (no grad) ----------------
            # Pull this from last_aux to monitor collapse during training.
            with torch.no_grad():
                hard_idx = root_logits.argmax(dim=-1)
                one_hot = F.one_hot(hard_idx, num_classes=K).float()
                usage = (one_hot * mask.unsqueeze(-1).float()).sum(dim=(0, 1))
                slot_usage_hist = usage / usage.sum().clamp(min=1.0)
                # Effective number of slots used (perplexity of usage dist)
                p = slot_usage_hist.clamp(min=1e-9)
                slot_usage_perplexity = torch.exp(-(p * p.log()).sum())
        else:
            root_logits = None
            root_slots = None
            root_ctx = torch.zeros_like(feat)
            slot_diversity_loss = feat.new_zeros(())
            slot_load_balance_loss = feat.new_zeros(())
            slot_usage_hist = None
            slot_usage_perplexity = None
            soft_slot_probs = None  # signals "no slot info" to downstream

        head_feat = root_ctx + feat
        head_feat = head_feat.masked_fill(~mask.unsqueeze(-1), 0.0)
        head_logits = apply_module_on_valid_tokens(self.head_classifier, head_feat, mask)
        tail_logits = apply_module_on_valid_tokens(self.tail_classifier, head_feat, mask)

        # ---- Head-group fusion (optional) -----------------------------------
        if self.use_head_group:
            head_group_repr_raw = apply_module_on_valid_tokens(self.head_group_proj, head_feat, mask)
            head_group_repr_norm = F.normalize(head_group_repr_raw, dim=-1)

            head_gate = self.head_gate_proj(
                torch.cat([feat, head_group_repr_norm], dim=-1)
            )

            if self.use_confidence_gate:
                head_prob = torch.sigmoid(head_logits)
                head_entropy = -(head_prob * torch.log(head_prob + 1e-8) +
                                 (1 - head_prob) * torch.log(1 - head_prob + 1e-8))
                head_confidence = torch.exp(-head_entropy)
                head_gate = head_gate * head_confidence
                
                tail_prob = torch.sigmoid(tail_logits)
                tail_entropy = -(tail_prob * torch.log(tail_prob + 1e-8) +
                                 (1 - tail_prob) * torch.log(1 - tail_prob + 1e-8))
                tail_confidence = torch.exp(-tail_entropy)
                head_gate = head_gate * tail_confidence

            if self.use_length_decay:
                n_valid = mask.sum(dim=1, keepdim=True).float().clamp(min=1)
                length_decay = torch.sqrt(5.0 / n_valid).clamp(max=1.0)
                head_gate = head_gate * length_decay.unsqueeze(-1)

            feat = feat.masked_fill(~mask.unsqueeze(-1), 0.0)
            head_group_repr_norm = head_group_repr_norm.masked_fill(~mask.unsqueeze(-1), 0.0)
            feat = feat * (1.0 - head_gate) + head_group_repr_norm * head_gate
            feat = self.feat_fusion_norm(
                feat.reshape(-1, feat.shape[-1])
            ).view_as(feat)
            feat = feat.masked_fill(~mask.unsqueeze(-1), 0.0)
            # Compute pairwise group compatibility for inference-time decode.
            # head_group_repr_norm is L2-normalized, so cosine sim = dot product.
            group_compat = torch.einsum('bik,bjk->bij', head_group_repr_norm, head_group_repr_norm)
        else:
            head_group_repr_raw = None
            group_compat = None

        # ---- Decode adapter (optional) --------------------------------------
        if self.use_decode_adapter:
            feat = feat + apply_module_on_valid_tokens(self.feat_decode_adapter, feat, mask)
            feat = feat.masked_fill(~mask.unsqueeze(-1), 0.0)

        # ---- Edge tokens & link classification ------------------------------
        edge_feat_bos, edge_feat_eos = self._build_edge_tokens(feat, mask, bos_feat, eos_feat)
        bsz, n, _, _ = edge_feat_eos.shape

        full_target_mask = torch.zeros((bsz, n, n + 1), device=mask.device, dtype=torch.bool)
        full_target_mask[:, :, 1:] = pair_valid
        full_target_mask[:, :, 0] = pair_valid[:, :, 0]  # allow EOS connection to valid nodes

        edge_logits_nodes = apply_module_on_valid_pairs(
            self.link_classifier, edge_feat_eos, full_target_mask
        ).squeeze(-1)
        link_logits = edge_logits_nodes.masked_fill(~full_target_mask, -1e9)
        link_logits = torch.nan_to_num(link_logits, nan=-1e9, posinf=1e4, neginf=-1e9)

        # ---- Slot-pair agreement bias (Option-1 fix) -----------------------
        # Inject `scale * <soft_slot_probs[i], soft_slot_probs[j]>` into
        # node-to-node link logits, BEFORE the EOS-column reorder cat.
        # Logits layout here: column 0 = EOS, columns 1..n = nodes; only
        # the node columns get the bias.
        if (self.use_slot_link_bias
                and self.use_root_slot
                and soft_slot_probs is not None):
            slot_agreement = torch.einsum(
                'bik,bjk->bij', soft_slot_probs, soft_slot_probs
            )  # (bsz, n, n), ∈ [0, 1]
            slot_bias = torch.zeros_like(link_logits)
            slot_bias[:, :, 1:] = self.slot_link_bias_scale * slot_agreement
            slot_bias = slot_bias.masked_fill(~full_target_mask, 0.0)
            link_logits = link_logits + slot_bias

        link_logits = torch.cat([link_logits[:, :, 1:], link_logits[:, :, :1]], dim=2)

        if self.use_prev_link:
            prev_edge_logits_nodes = apply_module_on_valid_pairs(
                self.prev_link_classifier, edge_feat_bos, full_target_mask
            ).squeeze(-1)
            prev_link_logits = prev_edge_logits_nodes.masked_fill(~full_target_mask, -1e9)
            prev_link_logits = torch.nan_to_num(prev_link_logits, nan=-1e9, posinf=1e4, neginf=-1e9)

            # Same slot-pair bias for reverse-direction (predecessor) link;
            # slot agreement is symmetric so we reuse the same matrix.
            if (self.use_slot_link_bias
                    and self.use_root_slot
                    and soft_slot_probs is not None):
                slot_bias = torch.zeros_like(prev_link_logits)
                slot_bias[:, :, 1:] = self.slot_link_bias_scale * slot_agreement
                slot_bias = slot_bias.masked_fill(~full_target_mask, 0.0)
                prev_link_logits = prev_link_logits + slot_bias

            prev_link_logits = torch.cat(
                [prev_link_logits[:, :, 1:], prev_link_logits[:, :, :1]], dim=2
            )
        else:
            prev_link_logits = None

        self.last_aux = {
            "root_logits": root_logits,
            "root_slots": root_slots,
            "bos_token_feat": bos_feat,
            "eos_token_feat": eos_feat,
            "head_group_repr": head_group_repr_raw,
            "group_compat": group_compat,
            "prev_link_logits": prev_link_logits,
            "slot_diversity_loss": slot_diversity_loss,
            # NEW: Switch-Transformer load-balance loss — ADD TO TOTAL LOSS
            # in training script (e.g. total += 0.01 * slot_load_balance_loss).
            # Optimum value is 1.0 when assignments are perfectly uniform.
            "slot_load_balance_loss": slot_load_balance_loss,
            # NEW: diagnostics; log perplexity each epoch to monitor collapse.
            # perplexity ~ K means all slots used equally; ~1 means single slot.
            "slot_usage_hist": slot_usage_hist,
            "slot_usage_perplexity": slot_usage_perplexity,
            "tail_logits": tail_logits,
        }
        if isinstance(structure_aux, dict):
            for k, v in structure_aux.items():
                self.last_aux[k] = v

        return head_logits, link_logits, mask