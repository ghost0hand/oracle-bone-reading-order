from typing import Optional
from torch import nn
import torch
import torch.nn.functional as F
from .feedforward import FeedForwardMoE
from .ops import apply_module_on_valid_pairs, apply_module_on_valid_tokens



class GeometryAwareTransformerLayer(nn.Module):
    """
    Plain transformer block with optional scalar edge bias.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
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

    def forward(self, x, mask, geom_bias=None, geom_rel_v=None):
        bsz, num_tokens, _ = x.shape
        residual = x
        x = self.norm1(x)

        pair_valid = mask.unsqueeze(1) & mask.unsqueeze(2)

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

        pair_valid_heads = pair_valid.unsqueeze(1)
        safe_pair_valid_heads = safe_pair_valid.unsqueeze(1)
        
        # q shape [B, H, N, DIM]
        # geom_bias [B, H, N, N]
        qk = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_scores = qk
        
        if isinstance(geom_bias, torch.Tensor):
            attn_scores = attn_scores + geom_bias

        neg_large = torch.finfo(attn_scores.dtype).min
        attn_scores = attn_scores.masked_fill(~safe_pair_valid_heads, neg_large)

        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = attn_probs.masked_fill(~pair_valid_heads, 0.0)
        if self.training and self.dropout > 0.0:
            attn_probs = F.dropout(attn_probs, p=self.dropout)

        context = torch.matmul(attn_probs, v)
        if isinstance(geom_rel_v, torch.Tensor):
            # geom_rel_v: [B, N, N, head_dim]
            if geom_rel_v.dim() != 4 or geom_rel_v.shape[0] != bsz or geom_rel_v.shape[1] != num_tokens or geom_rel_v.shape[2] != num_tokens:
                raise ValueError("geom_rel_v must have shape [B, N, N, head_dim]")
            # aggregate per-edge rel_v with attention probs: result [B, H, N, head_dim]
            # geom_rel_v shape [B, N, N, head_dim], attn_probs shape [B, H, N, N]
            delta_context = torch.einsum('b h n m, b n m d -> b h n d', attn_probs, geom_rel_v)
            context = context + delta_context
        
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
            ffn_out = apply_module_on_valid_tokens(self.ffn, x, mask)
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
        geom_hidden_dim: int = 128,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        self.geom_bias_proj = nn.Sequential(
            nn.Linear(geom_dim, geom_hidden_dim),
            nn.GELU(),
            nn.Linear(geom_hidden_dim, num_layers * num_heads),
        )
        self.geom_value_edge_proj = nn.Sequential(
            nn.Linear(geom_dim, geom_hidden_dim),
            nn.GELU(),
            nn.Linear(geom_hidden_dim, geom_hidden_dim),
            nn.GELU(),
        )
        self.geom_value_score_proj = nn.Linear(geom_hidden_dim, 1)
        # project per-edge hidden to per-head delta-v (shared across heads to save memory)
        self.head_dim = d_model // num_heads
        self.geom_rel_v_proj = nn.Linear(geom_hidden_dim, self.head_dim)
        self.layers = nn.ModuleList(
            [
                GeometryAwareTransformerLayer(
                    d_model=d_model,
                    num_heads=num_heads,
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

        if geom.dim() != 4:
            raise ValueError("geom must have shape [B, N, N, G]")
        pair_mask = mask.unsqueeze(1) & mask.unsqueeze(2)
        geom_bias = apply_module_on_valid_pairs(
            self.geom_bias_proj,
            geom,
            pair_mask,
        )

        geom_value_edge = apply_module_on_valid_pairs(
            self.geom_value_edge_proj,
            geom,
            pair_mask,
        )
        # per-edge rel_v projected to head_dim (shared across heads)
        geom_rel_v = self.geom_rel_v_proj(geom_value_edge)
        geom_rel_v = geom_rel_v.masked_fill(~pair_mask.unsqueeze(-1), 0.0)
        
        geom_bias = geom_bias.view(geom_bias.size(0), geom_bias.size(1), geom_bias.size(2), self.num_layers, self.num_heads)
        for layer_idx, layer in enumerate(self.layers):
            x = layer(
                x,
                mask=mask,
                geom_bias=geom_bias[:,:,:,layer_idx].permute(0, 3, 1, 2),
                geom_rel_v=geom_rel_v,
            )
            if isinstance(getattr(layer, "last_aux", None), dict):
                layer_aux = layer.last_aux
                loss_i = layer_aux.get("moe_aux_loss")
                if isinstance(loss_i, torch.Tensor):
                    moe_aux_losses.append(loss_i)
                sel_i = layer_aux.get("moe_selected_idx")
                if isinstance(sel_i, torch.Tensor):
                    selected_idx.append(sel_i)
                    
        x = apply_module_on_valid_tokens(self.final_norm, x, mask)
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

        if moe_aux_losses:
            aux_loss = torch.stack(moe_aux_losses).mean()
        else:
            aux_loss = x.sum() * 0.0
        self.last_aux = {"moe_aux_loss": aux_loss}
        if isinstance(selected_idx, list):
            self.last_aux["moe_selected_idx"] = selected_idx
        return x