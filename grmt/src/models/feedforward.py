"""Token-level Top-K mixture-of-experts feed-forward layer."""
from __future__ import annotations

import torch
import torch.nn as nn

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

