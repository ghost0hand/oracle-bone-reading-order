from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)

    loss = -alpha_t * (1.0 - p_t).pow(gamma) * torch.log(p_t + 1e-8)
    return loss.mean()


def build_same_root_targets(
    mask: torch.Tensor,
    batch_data,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz_local, max_n = mask.shape
    same_root = torch.zeros((bsz_local, max_n, max_n), device=device, dtype=torch.float32)
    root_index = torch.full((bsz_local, max_n), -1, device=device, dtype=torch.long)

    ptr = batch_data.ptr
    batch_of_node = batch_data.batch
    link_edges = batch_data.link_edges

    for b in range(bsz_local):
        start = int(ptr[b].item())
        end = int(ptr[b + 1].item())
        n = end - start
        if n <= 0:
            continue

        next_of = [-1] * n
        in_deg = [0] * n

        if link_edges.numel() > 0:
            u_global = link_edges[:, 0]
            v_global = link_edges[:, 1]
            edge_mask = batch_of_node[u_global] == b
            u_local = (u_global[edge_mask] - start).tolist()
            v_local = (v_global[edge_mask] - start).tolist()
            for u, v in zip(u_local, v_local):
                if 0 <= u < n and 0 <= v < n:
                    next_of[u] = v
                    in_deg[v] += 1

        roots = [-1] * n
        heads = [i for i in range(n) if in_deg[i] == 0]
        if not heads:
            heads = list(range(n))

        for h in heads:
            cur = h
            visited = set()
            while cur != -1 and cur not in visited and roots[cur] == -1:
                visited.add(cur)
                roots[cur] = h
                cur = next_of[cur]

        for i in range(n):
            if roots[i] == -1:
                roots[i] = i

        roots_t = torch.tensor(roots, device=device)
        sr = (roots_t.unsqueeze(1) == roots_t.unsqueeze(0)).float()
        same_root[b, :n, :n] = sr
        root_index[b, :n] = roots_t

    valid_pair = mask.unsqueeze(2) & mask.unsqueeze(1)
    valid_pair = valid_pair & (~torch.eye(mask.shape[1], device=device, dtype=torch.bool).unsqueeze(0))
    return same_root, valid_pair, root_index


# def compute_head_link_loss(
#     pred_head: torch.Tensor,
#     pred_link: torch.Tensor,
#     mask: torch.Tensor,
#     batch_data,
#     head_loss_weight: float = 10,
#     consistency_weight: float = 0.5,
#     model_aux: Optional[Dict[str, torch.Tensor]] = None,
#     head_group_weight: float = 0.05,
#     head_group_temperature: float = 0.2,
#     head_group_max_pairs: int = 4096,
#     root_pair_weight: float = 0.0,
#     adj_matrix_weight: float = 0.0,
#     head_pointer_weight: float = 0.0,
#     root_pair_max_pairs: int = 4096,
#     adj_matrix_max_pairs: int = 4096,
#     moe_route_weight: float = 1.0,
#     prev_link_weight: float = 1.0,
#     slot_diversity_weight: float = 0.01,
#     slot_load_balance_weight: float = 0.01,
# ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#     device = pred_head.device

#     # Guard: some batches can be effectively empty after filtering/padding.
#     if mask.numel() == 0 or not mask.any():
#         zero = pred_head.sum() * 0.0
#         return zero, zero, zero

#     bsz, max_n, _ = pred_link.shape
#     target_link_map = torch.full(
#         (bsz, max_n),
#         fill_value=max_n,
#         dtype=torch.long,
#         device=device,
#     )

#     ptr = batch_data.ptr[:-1]
#     target_head_map = torch.zeros((bsz, max_n), device=device)
#     if batch_data.head_ids.numel() > 0:
#         head_batch_idx = batch_data.batch[batch_data.head_ids]
#         head_local_idx = batch_data.head_ids - ptr[head_batch_idx]
#         target_head_map[head_batch_idx, head_local_idx] = 0.90

#     target_head_global = torch.zeros(batch_data.num_nodes, device=device)
#     target_head_global[batch_data.head_ids] = 0.90

#     tail_ids = None
#     if batch_data.link_edges.numel() > 0:
#         out_deg = torch.zeros(batch_data.num_nodes, device=device, dtype=torch.long)
#         out_deg.index_add_(0, batch_data.link_edges[:, 0], torch.ones_like(batch_data.link_edges[:, 0]))
#         tail_ids = torch.nonzero(out_deg == 0, as_tuple=False).squeeze(-1)
#     else:
#         tail_ids = torch.arange(batch_data.num_nodes, device=device)

#     if tail_ids.numel() > 0:
#         target_head_global[tail_ids] = 0.90
#     u_global, v_global = batch_data.link_edges[:, 0], batch_data.link_edges[:, 1]
#     batch_indices = batch_data.batch[u_global]
#     start_indices = ptr[batch_indices]

#     u_local = u_global - start_indices
#     v_local = v_global - start_indices

#     target_link_map[batch_indices, u_local] = v_local
#     target_link_map[~mask] = -1

#     target_prev_map = torch.full(
#         (bsz, max_n),
#         fill_value=max_n,
#         dtype=torch.long,
#         device=device,
#     )
#     target_prev_map[batch_indices, v_local] = u_local
#     target_prev_map[~mask] = -1

#     # Some backbones mask candidate links by TopK geometry. If a gold link target
#     # is masked out (logit ~= -1e9), cross-entropy explodes to an unrealistic scale.
#     # Ignore these unreachable targets for stable optimization.
#     eos_index = max_n
#     valid_rows = target_link_map >= 0
#     non_eos_rows = valid_rows & (target_link_map != eos_index)
#     if non_eos_rows.any():
#         gold_logits = pred_link[non_eos_rows, target_link_map[non_eos_rows]]
#         unreachable = gold_logits < -1e8
#         if unreachable.any():
#             row_idx, col_idx = non_eos_rows.nonzero(as_tuple=True)
#             target_link_map[row_idx[unreachable], col_idx[unreachable]] = -1

#     pred_prev_link = None
#     if model_aux is not None:
#         pred_prev_link = model_aux.get("prev_link_logits")
#     if isinstance(pred_prev_link, torch.Tensor) and pred_prev_link.shape[:2] == (bsz, max_n):
#         bos_index = max_n
#         valid_prev_rows = target_prev_map >= 0
#         non_bos_prev_rows = valid_prev_rows & (target_prev_map != bos_index)
#         if non_bos_prev_rows.any():
#             gold_prev_logits = pred_prev_link[non_bos_prev_rows, target_prev_map[non_bos_prev_rows]]
#             unreachable_prev = gold_prev_logits < -1e8
#             if unreachable_prev.any():
#                 row_idx, col_idx = non_bos_prev_rows.nonzero(as_tuple=True)
#                 target_prev_map[row_idx[unreachable_prev], col_idx[unreachable_prev]] = -1

#     loss_moe_route = pred_head.sum() * 0.0
#     if model_aux is not None:
#         moe_aux_loss = model_aux.get("moe_aux_loss")
        
#         if moe_route_weight > 0.0 and isinstance(moe_aux_loss, torch.Tensor):
#             loss_moe_route = loss_moe_route + moe_aux_loss
        
#     loss_slot_diversity = pred_head.sum() * 0.0
#     if model_aux is not None:
#         slot_div = model_aux.get("slot_diversity_loss")
#         if slot_diversity_weight > 0.0 and isinstance(slot_div, torch.Tensor):
#             loss_slot_diversity = loss_slot_diversity + slot_div

#     loss_slot_load_balance = pred_head.sum() * 0.0
#     if model_aux is not None:
#         slot_lb = model_aux.get("slot_load_balance_loss")
#         if slot_load_balance_weight > 0.0 and isinstance(slot_lb, torch.Tensor):
#             loss_slot_load_balance = loss_slot_load_balance + slot_lb
        

#     pred_head_flat = pred_head[mask].view(-1)
#     if pred_head_flat.numel() == 0:
#         zero = pred_head.sum() * 0.0
#         return zero, zero, zero
#     loss_head = focal_bce_with_logits(pred_head_flat, target_head_global)

#     pred_link_perm = pred_link.permute(0, 2, 1)
    
#     loss_link = F.cross_entropy(pred_link_perm, target_link_map, ignore_index=-1)

#     loss_prev_link = pred_head.sum() * 0.0
#     if isinstance(pred_prev_link, torch.Tensor) and pred_prev_link.shape[:2] == (bsz, max_n):
#         pred_prev_perm = pred_prev_link.permute(0, 2, 1)
#         loss_prev_link = F.cross_entropy(pred_prev_perm, target_prev_map, ignore_index=-1)

#     # Mask-aware consistency: only valid source/target nodes contribute.
#     link_nodes_logits = pred_link[:, :, :-1]
#     valid_src = mask.unsqueeze(-1)
#     valid_tgt = mask.unsqueeze(1)

#     link_nodes_logits = link_nodes_logits.masked_fill(~valid_tgt, -1e9)
#     incoming_prob = link_nodes_logits.softmax(dim=-1)
#     incoming_prob = incoming_prob * valid_src.float()

#     incoming_score = incoming_prob.sum(dim=1)
#     incoming_score = incoming_score * mask.float()

#     incoming_max = incoming_score.masked_fill(~mask, -1e9).max(dim=1, keepdim=True)[0]
#     incoming_max = torch.where(incoming_max < -1e8, torch.ones_like(incoming_max), incoming_max)
#     incoming_norm = incoming_score / (incoming_max + 1e-6)

#     head_prob = torch.sigmoid(pred_head.squeeze(-1))
#     loss_consistency = F.mse_loss(head_prob[mask], incoming_norm[mask])

#     same_root = None
#     valid_pair = None
#     root_index = None
#     if (root_pair_weight > 0.0 or adj_matrix_weight > 0.0 or head_group_weight > 0.0) and model_aux is not None:
#         same_root, valid_pair, root_index = build_same_root_targets(mask, batch_data, device)

#     loss_head_group = pred_head.sum() * 0.0
#     if head_group_weight > 0.0 and model_aux is not None and "head_group_repr" in model_aux and same_root is not None:
#         head_group_repr = model_aux["head_group_repr"]
#         if head_group_repr is not None and head_group_repr.dim() == 3 and valid_pair is not None and valid_pair.any():
#             head_group_repr = F.normalize(head_group_repr, dim=-1)
#             group_sim = torch.matmul(head_group_repr, head_group_repr.transpose(1, 2)) / max(head_group_temperature, 1e-6)
#             valid_idx = valid_pair.nonzero(as_tuple=False)
#             if valid_idx.shape[0] > head_group_max_pairs > 0:
#                 select = torch.randperm(valid_idx.shape[0], device=device)[:head_group_max_pairs]
#                 valid_idx = valid_idx[select]
#             b_idx, i_idx, j_idx = valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]
#             loss_head_group = F.binary_cross_entropy_with_logits(
#                 group_sim[b_idx, i_idx, j_idx],
#                 same_root[b_idx, i_idx, j_idx],
#             )

#     loss_root_pair = pred_head.sum() * 0.0
#     if root_pair_weight > 0.0 and model_aux is not None and "root_logits" in model_aux and same_root is not None:
#         root_logits = model_aux["root_logits"]
#         if root_logits is not None and root_logits.dim() == 3 and valid_pair is not None and valid_pair.any():
#             root_probs = torch.softmax(root_logits, dim=-1)
#             root_probs = torch.nan_to_num(root_probs, nan=0.0, posinf=0.0, neginf=0.0)
#             root_sim = torch.matmul(root_probs, root_probs.transpose(1, 2)).clamp(1e-6, 1.0 - 1e-6)
#             valid_idx = valid_pair.nonzero(as_tuple=False)
#             if valid_idx.shape[0] > root_pair_max_pairs > 0:
#                 select = torch.randperm(valid_idx.shape[0], device=device)[:root_pair_max_pairs]
#                 valid_idx = valid_idx[select]
#             b_idx, i_idx, j_idx = valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]
#             loss_root_pair = F.binary_cross_entropy(
#                 root_sim[b_idx, i_idx, j_idx],
#                 same_root[b_idx, i_idx, j_idx],
#             )

#     loss_adj_matrix = pred_head.sum() * 0.0
#     if adj_matrix_weight > 0.0 and model_aux is not None and "adj_logits" in model_aux and same_root is not None:
#         adj_logits = model_aux["adj_logits"]
#         if adj_logits is not None and adj_logits.dim() == 3 and valid_pair is not None and valid_pair.any():
#             valid_idx = valid_pair.nonzero(as_tuple=False)
#             if valid_idx.shape[0] > adj_matrix_max_pairs > 0:
#                 select = torch.randperm(valid_idx.shape[0], device=device)[:adj_matrix_max_pairs]
#                 valid_idx = valid_idx[select]
#             b_idx, i_idx, j_idx = valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]
#             loss_adj_matrix = F.binary_cross_entropy_with_logits(
#                 adj_logits[b_idx, i_idx, j_idx],
#                 same_root[b_idx, i_idx, j_idx],
#             )

#     loss_head_pointer = pred_head.sum() * 0.0
#     if head_pointer_weight > 0.0 and model_aux is not None and "head_ptr_logits" in model_aux and root_index is not None:
#         head_ptr_logits = model_aux["head_ptr_logits"]
#         if head_ptr_logits is not None and head_ptr_logits.dim() == 3:
#             ptr_logits_perm = head_ptr_logits.permute(0, 2, 1)
#             loss_head_pointer = F.cross_entropy(
#                 ptr_logits_perm,
#                 root_index,
#                 ignore_index=-1,
#             )

#     total_loss = (
#         loss_head * head_loss_weight
#         + loss_link
#         + consistency_weight * loss_consistency
#         + head_group_weight * loss_head_group
#         + root_pair_weight * loss_root_pair
#         + adj_matrix_weight * loss_adj_matrix
#         + head_pointer_weight * loss_head_pointer
#         + moe_route_weight * loss_moe_route
#         + prev_link_weight * loss_prev_link
#         + slot_diversity_weight * loss_slot_diversity
#         + slot_load_balance_weight * loss_slot_load_balance
#     )
#     total_loss = torch.nan_to_num(total_loss, nan=0.0, posinf=1e4, neginf=0.0)
#     loss_head = torch.nan_to_num(loss_head, nan=0.0, posinf=1e4, neginf=0.0)
#     loss_link = torch.nan_to_num(loss_link + prev_link_weight * loss_prev_link, nan=0.0, posinf=1e4, neginf=0.0)
#     return total_loss, loss_head, loss_link

def compute_head_link_loss(
    pred_head: torch.Tensor,
    pred_link: torch.Tensor,
    mask: torch.Tensor,
    batch_data,
    pred_tail: Optional[torch.Tensor] = None,        # NEW: tail logits, (B, N, 1)
    head_loss_weight: float = 3.0,                   # CHANGED: was 10 (too heavy + label was wrong)
    tail_loss_weight: float = 3.0,                   # NEW
    consistency_weight: float = 0.5,
    tail_consistency_weight: float = 0.5,            # NEW
    model_aux: Optional[Dict[str, torch.Tensor]] = None,
    head_group_weight: float = 0.05,
    head_group_temperature: float = 0.2,
    head_group_max_pairs: int = 4096,
    root_pair_weight: float = 0.0,
    adj_matrix_weight: float = 0.0,
    head_pointer_weight: float = 0.0,
    root_pair_max_pairs: int = 4096,
    adj_matrix_max_pairs: int = 4096,
    moe_route_weight: float = 1.0,
    prev_link_weight: float = 1.0,
    slot_diversity_weight: float = 0.01,
    slot_load_balance_weight: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Head / tail / link loss for OBI reading-order recovery.

    Returns: (total_loss, loss_head, loss_link, loss_tail)
             loss_link absorbs prev_link contribution (unchanged behaviour).

    NOTE — caller change required: this function now returns FOUR values.
    Update your training loop:
        total_loss, loss_head, loss_link, loss_tail = compute_head_link_loss(...)
    """
    device = pred_head.device

    if mask.numel() == 0 or not mask.any():
        zero = pred_head.sum() * 0.0
        return zero, zero, zero, zero

    bsz, max_n, _ = pred_link.shape
    ptr = batch_data.ptr[:-1]

    # ============================================================
    # Head and Tail labels — NOW SEPARATE
    # ============================================================
    # Clean head target: ONLY chain starts.
    target_head_global = torch.zeros(batch_data.num_nodes, device=device)
    if batch_data.head_ids.numel() > 0:
        target_head_global[batch_data.head_ids] = 0.90

    # Tail = node with out-degree 0 in the GT link graph.
    if batch_data.link_edges.numel() > 0:
        out_deg = torch.zeros(batch_data.num_nodes, device=device, dtype=torch.long)
        out_deg.index_add_(
            0,
            batch_data.link_edges[:, 0],
            torch.ones_like(batch_data.link_edges[:, 0]),
        )
        tail_ids = torch.nonzero(out_deg == 0, as_tuple=False).squeeze(-1)
    else:
        # No links → every node is a singleton chain (head ∧ tail).
        tail_ids = torch.arange(batch_data.num_nodes, device=device)

    # Clean tail target: ONLY chain ends. DO NOT write into target_head.
    target_tail_global = torch.zeros(batch_data.num_nodes, device=device)
    if tail_ids.numel() > 0:
        target_tail_global[tail_ids] = 0.90

    # ============================================================
    # Link / prev-link targets (unchanged from original)
    # ============================================================
    target_link_map = torch.full(
        (bsz, max_n), fill_value=max_n, dtype=torch.long, device=device
    )
    target_prev_map = torch.full(
        (bsz, max_n), fill_value=max_n, dtype=torch.long, device=device
    )

    u_global, v_global = batch_data.link_edges[:, 0], batch_data.link_edges[:, 1]
    batch_indices = batch_data.batch[u_global]
    start_indices = ptr[batch_indices]
    u_local = u_global - start_indices
    v_local = v_global - start_indices

    target_link_map[batch_indices, u_local] = v_local
    target_link_map[~mask] = -1
    target_prev_map[batch_indices, v_local] = u_local
    target_prev_map[~mask] = -1

    # Mask out unreachable gold link targets (logit ≈ -1e9) to stabilize CE.
    eos_index = max_n
    valid_rows = target_link_map >= 0
    non_eos_rows = valid_rows & (target_link_map != eos_index)
    if non_eos_rows.any():
        gold_logits = pred_link[non_eos_rows, target_link_map[non_eos_rows]]
        unreachable = gold_logits < -1e8
        if unreachable.any():
            row_idx, col_idx = non_eos_rows.nonzero(as_tuple=True)
            target_link_map[row_idx[unreachable], col_idx[unreachable]] = -1

    pred_prev_link = None
    if model_aux is not None:
        pred_prev_link = model_aux.get("prev_link_logits")
    if isinstance(pred_prev_link, torch.Tensor) and pred_prev_link.shape[:2] == (bsz, max_n):
        bos_index = max_n
        valid_prev_rows = target_prev_map >= 0
        non_bos_prev_rows = valid_prev_rows & (target_prev_map != bos_index)
        if non_bos_prev_rows.any():
            gold_prev_logits = pred_prev_link[non_bos_prev_rows, target_prev_map[non_bos_prev_rows]]
            unreachable_prev = gold_prev_logits < -1e8
            if unreachable_prev.any():
                row_idx, col_idx = non_bos_prev_rows.nonzero(as_tuple=True)
                target_prev_map[row_idx[unreachable_prev], col_idx[unreachable_prev]] = -1

    # ============================================================
    # Auxiliary losses passed through last_aux (unchanged)
    # ============================================================
    loss_moe_route = pred_head.sum() * 0.0
    loss_slot_diversity = pred_head.sum() * 0.0
    loss_slot_load_balance = pred_head.sum() * 0.0
    if model_aux is not None:
        moe_aux_loss = model_aux.get("moe_aux_loss")
        if moe_route_weight > 0.0 and isinstance(moe_aux_loss, torch.Tensor):
            loss_moe_route = loss_moe_route + moe_aux_loss
        slot_div = model_aux.get("slot_diversity_loss")
        if slot_diversity_weight > 0.0 and isinstance(slot_div, torch.Tensor):
            loss_slot_diversity = loss_slot_diversity + slot_div
        slot_lb = model_aux.get("slot_load_balance_loss")
        if slot_load_balance_weight > 0.0 and isinstance(slot_lb, torch.Tensor):
            loss_slot_load_balance = loss_slot_load_balance + slot_lb

    # ============================================================
    # Head loss (clean: no tail contamination)
    # ============================================================
    pred_head_flat = pred_head[mask].view(-1)
    if pred_head_flat.numel() == 0:
        zero = pred_head.sum() * 0.0
        return zero, zero, zero, zero
    loss_head = focal_bce_with_logits(pred_head_flat, target_head_global)

    # ============================================================
    # Tail loss — accepts pred_tail OR model_aux["tail_logits"]
    # ============================================================
    tail_logits_eff: Optional[torch.Tensor] = None
    if isinstance(pred_tail, torch.Tensor):
        tail_logits_eff = pred_tail
    elif model_aux is not None and isinstance(model_aux.get("tail_logits"), torch.Tensor):
        tail_logits_eff = model_aux["tail_logits"]

    loss_tail = pred_head.sum() * 0.0
    if tail_logits_eff is not None and tail_logits_eff.shape[:2] == (bsz, max_n):
        pred_tail_flat = tail_logits_eff[mask].view(-1)
        if pred_tail_flat.numel() > 0:
            loss_tail = focal_bce_with_logits(pred_tail_flat, target_tail_global)

    # ============================================================
    # Link losses (forward + reverse)
    # ============================================================
    pred_link_perm = pred_link.permute(0, 2, 1)
    loss_link = F.cross_entropy(pred_link_perm, target_link_map, ignore_index=-1)

    loss_prev_link = pred_head.sum() * 0.0
    if isinstance(pred_prev_link, torch.Tensor) and pred_prev_link.shape[:2] == (bsz, max_n):
        pred_prev_perm = pred_prev_link.permute(0, 2, 1)
        loss_prev_link = F.cross_entropy(pred_prev_perm, target_prev_map, ignore_index=-1)

    # ============================================================
    # Head consistency — DIRECTION FIXED
    # Heads have LOW incoming → head_prob ≈ (1 - incoming_norm)
    # ============================================================
    link_nodes_logits = pred_link[:, :, :-1]   # exclude EOS column
    valid_src = mask.unsqueeze(-1)
    valid_tgt = mask.unsqueeze(1)

    link_nodes_logits_masked = link_nodes_logits.masked_fill(~valid_tgt, -1e9)
    incoming_prob = link_nodes_logits_masked.softmax(dim=-1)
    incoming_prob = incoming_prob * valid_src.float()

    incoming_score = incoming_prob.sum(dim=1) * mask.float()
    incoming_max = incoming_score.masked_fill(~mask, -1e9).max(dim=1, keepdim=True)[0]
    incoming_max = torch.where(
        incoming_max < -1e8, torch.ones_like(incoming_max), incoming_max
    )
    incoming_norm = incoming_score / (incoming_max + 1e-6)

    head_prob = torch.sigmoid(pred_head.squeeze(-1))
    loss_consistency = F.mse_loss(head_prob[mask], 1.0 - incoming_norm[mask])

    # ============================================================
    # Tail consistency (NEW)
    # Tails have HIGH P(link → EOS) → tail_prob ≈ link_softmax[:, :, EOS]
    # ============================================================
    loss_consistency_tail = pred_head.sum() * 0.0
    if tail_logits_eff is not None:
        link_softmax_all = pred_link.softmax(dim=-1)
        p_eos_per_node = link_softmax_all[:, :, -1]               # (B, N)
        tail_prob = torch.sigmoid(tail_logits_eff.squeeze(-1))    # (B, N)
        loss_consistency_tail = F.mse_loss(
            tail_prob[mask], p_eos_per_node[mask].detach()
        )
        # NOTE: .detach() on link side prevents tail head from leaking
        # gradient into link prediction; consistency should regularize
        # tail toward link's belief, not the other way around.

    # ============================================================
    # Same-root auxiliary losses (unchanged)
    # ============================================================
    same_root = None
    valid_pair = None
    root_index = None
    if (root_pair_weight > 0.0 or adj_matrix_weight > 0.0 or head_group_weight > 0.0) \
       and model_aux is not None:
        same_root, valid_pair, root_index = build_same_root_targets(mask, batch_data, device)

    loss_head_group = pred_head.sum() * 0.0
    if head_group_weight > 0.0 and model_aux is not None \
       and "head_group_repr" in model_aux and same_root is not None:
        head_group_repr = model_aux["head_group_repr"]
        if head_group_repr is not None and head_group_repr.dim() == 3 \
           and valid_pair is not None and valid_pair.any():
            head_group_repr = F.normalize(head_group_repr, dim=-1)
            group_sim = torch.matmul(head_group_repr, head_group_repr.transpose(1, 2)) \
                        / max(head_group_temperature, 1e-6)
            valid_idx = valid_pair.nonzero(as_tuple=False)
            if valid_idx.shape[0] > head_group_max_pairs > 0:
                select = torch.randperm(valid_idx.shape[0], device=device)[:head_group_max_pairs]
                valid_idx = valid_idx[select]
            b_idx, i_idx, j_idx = valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]
            loss_head_group = F.binary_cross_entropy_with_logits(
                group_sim[b_idx, i_idx, j_idx],
                same_root[b_idx, i_idx, j_idx],
            )

    loss_root_pair = pred_head.sum() * 0.0
    if root_pair_weight > 0.0 and model_aux is not None \
       and "root_logits" in model_aux and same_root is not None:
        root_logits = model_aux["root_logits"]
        if root_logits is not None and root_logits.dim() == 3 \
           and valid_pair is not None and valid_pair.any():
            root_probs = torch.softmax(root_logits, dim=-1)
            root_probs = torch.nan_to_num(root_probs, nan=0.0, posinf=0.0, neginf=0.0)
            root_sim = torch.matmul(root_probs, root_probs.transpose(1, 2)) \
                       .clamp(1e-6, 1.0 - 1e-6)
            valid_idx = valid_pair.nonzero(as_tuple=False)
            if valid_idx.shape[0] > root_pair_max_pairs > 0:
                select = torch.randperm(valid_idx.shape[0], device=device)[:root_pair_max_pairs]
                valid_idx = valid_idx[select]
            b_idx, i_idx, j_idx = valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]
            loss_root_pair = F.binary_cross_entropy(
                root_sim[b_idx, i_idx, j_idx],
                same_root[b_idx, i_idx, j_idx],
            )

    loss_adj_matrix = pred_head.sum() * 0.0
    if adj_matrix_weight > 0.0 and model_aux is not None \
       and "adj_logits" in model_aux and same_root is not None:
        adj_logits = model_aux["adj_logits"]
        if adj_logits is not None and adj_logits.dim() == 3 \
           and valid_pair is not None and valid_pair.any():
            valid_idx = valid_pair.nonzero(as_tuple=False)
            if valid_idx.shape[0] > adj_matrix_max_pairs > 0:
                select = torch.randperm(valid_idx.shape[0], device=device)[:adj_matrix_max_pairs]
                valid_idx = valid_idx[select]
            b_idx, i_idx, j_idx = valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]
            loss_adj_matrix = F.binary_cross_entropy_with_logits(
                adj_logits[b_idx, i_idx, j_idx],
                same_root[b_idx, i_idx, j_idx],
            )

    loss_head_pointer = pred_head.sum() * 0.0
    if head_pointer_weight > 0.0 and model_aux is not None \
       and "head_ptr_logits" in model_aux and root_index is not None:
        head_ptr_logits = model_aux["head_ptr_logits"]
        if head_ptr_logits is not None and head_ptr_logits.dim() == 3:
            ptr_logits_perm = head_ptr_logits.permute(0, 2, 1)
            loss_head_pointer = F.cross_entropy(
                ptr_logits_perm,
                root_index,
                ignore_index=-1,
            )

    # ============================================================
    # Total
    # ============================================================
    total_loss = (
        loss_head * head_loss_weight
        + loss_tail * tail_loss_weight
        + loss_link
        + consistency_weight * loss_consistency
        + tail_consistency_weight * loss_consistency_tail
        + head_group_weight * loss_head_group
        + root_pair_weight * loss_root_pair
        + adj_matrix_weight * loss_adj_matrix
        + head_pointer_weight * loss_head_pointer
        + moe_route_weight * loss_moe_route
        + prev_link_weight * loss_prev_link
        + slot_diversity_weight * loss_slot_diversity
        + slot_load_balance_weight * loss_slot_load_balance
    )
    total_loss = torch.nan_to_num(total_loss, nan=0.0, posinf=1e4, neginf=0.0)
    loss_head = torch.nan_to_num(loss_head, nan=0.0, posinf=1e4, neginf=0.0)
    loss_tail = torch.nan_to_num(loss_tail, nan=0.0, posinf=1e4, neginf=0.0)
    loss_link = torch.nan_to_num(
        loss_link + prev_link_weight * loss_prev_link,
        nan=0.0, posinf=1e4, neginf=0.0,
    )
    return total_loss, loss_head + loss_tail, loss_link