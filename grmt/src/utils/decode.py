import os

import torch
import torch.nn.functional as F

class UnionFind:
    """
    并查集，用于高效检测环路和连接性
    """
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        if self.parent[i] != i:
            self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_i] = root_j
            return True
        return False

    def connected(self, i, j):
        return self.find(i) == self.find(j)


def build_edge_score(
    head_logits,
    link_logits,
    bboxes,       # 新增: (N, 4) or similar
    valid_len,
    topk=0,       # 新增: 限制空间邻居数量
    beta=0.1,
    gamma=0.5,    # 正数 = 惩罚 incoming to head（head 不应有 predecessor）
    head_ptr_logits=None,
    head_ptr_weight=0.0,
    group_pair_logits=None,
    group_compat=None,
    group_weight=0.15,
    prev_link_logits=None,
    prev_consistency_weight=0.5,
    tail_logits=None,
    tail_weight=0.3,
):
    """
    计算边分数矩阵 (N, N+1)
    增加空间 Top-K 约束
    """
    # 截取有效长度
    scores = link_logits[:valid_len, :valid_len+1].clone()
    h_scores = torch.sigmoid(head_logits[:valid_len]).squeeze(-1)
    
    # --- 新增：空间距离 Top-K 掩码计算 ---
    if valid_len > 1 and topk > 0:
        # 1. 截取有效 bbox (valid_len, 4)
        cur_bboxes = bboxes[:valid_len]
        
        # 2. 计算中心点 (valid_len, 2)
        # 假设 bbox 格式为 [x1, y1, x2, y2]
        centers = cur_bboxes[:, :2]
        
        # 3. 计算两两欧氏距离 (valid_len, valid_len)
        dists = torch.cdist(centers, centers, p=2)
        
        # 4. 排除自身 (将对角线距离设为无穷大，避免 topk 选中自己)
        eye_mask = torch.eye(valid_len, device=dists.device, dtype=torch.bool)
        dists.masked_fill_(eye_mask, float('inf'))
        
        # 5. 获取 Top-K 索引 (取距离最小的 k 个)
        # k 不能超过实际存在的其他节点数
        real_k = min(topk, valid_len - 1)
        _, topk_indices = torch.topk(dists, k=real_k, dim=1, largest=False)
        
        # 6. 构建空间掩码 (valid_len, valid_len)
        spatial_mask = torch.zeros((valid_len, valid_len), device=scores.device, dtype=torch.bool)
        spatial_mask.scatter_(1, topk_indices, True)
    else:
        # 如果只有一个节点或 topk=0，则不允许连接其他任何实节点
        spatial_mask = torch.zeros((valid_len, valid_len), device=scores.device, dtype=torch.bool)

    # -----------------------------------

    # Self-loop penalty:严厉惩罚回指
    for i in range(valid_len):
        scores[i, i] -= beta * 10.0

    # Head prior: PENALIZE edges INTO head nodes
    # (heads should have no predecessors — they are chain starts)
    if gamma != 0.0:
        scores[:, :valid_len] -= gamma * h_scores.unsqueeze(0)

    # 3. Group compatibility prior: prefer edges inside the same predicted group.
    if group_weight > 0.0:
        group_bias = None
        if group_compat is not None:
            group_bias = group_compat[:valid_len, :valid_len]
        elif group_pair_logits is not None:
            group_bias = torch.sigmoid(group_pair_logits[:valid_len, :valid_len])

        if group_bias is not None:
            group_bias = torch.nan_to_num(group_bias, nan=0.0, posinf=0.0, neginf=0.0)
            group_bias = group_bias.clamp(min=1e-6, max=1.0)
            scores[:, :valid_len] += group_weight * torch.log(group_bias)

    # 4. Doubly-linked prior from prev branch:
    #    edge u->v should agree with prev(v)=u, i.e. prev_logits[v, u].
    if prev_link_logits is not None and prev_consistency_weight > 0.0:
        prev_scores = prev_link_logits[:valid_len, :valid_len + 1]
        scores[:, :valid_len] += prev_consistency_weight * prev_scores[:, :valid_len].transpose(0, 1)
        bos_prob = torch.sigmoid(prev_scores[:, valid_len]).clamp(min=0.0, max=1.0)
        scores[:, :valid_len] -= prev_consistency_weight * bos_prob.unsqueeze(0)

    # --- 新增：应用空间掩码 ---
    # 将不在 Top-K 范围内的边分数设为负无穷
    # 注意：scores 的形状是 (N, N+1)，最后一列是 EOS
    # 我们只 mask 前 N 列 (即节点之间的连接)，EOS 永远保留作为候选
    scores_nodes = scores[:, :valid_len]
    scores_nodes.masked_fill_(~spatial_mask, -float('inf'))
    scores[:, :valid_len] = scores_nodes
    # -----------------------

    # EOS 偏置
    scores[:, valid_len] += beta * 0.1

    # 5. Tail prior: DUAL action on tail nodes.
    #    (1) BOOST EOS for high-tail nodes (tails want to terminate).
    #    (2) PENALIZE non-EOS targets from high-tail nodes
    #        (tails should NOT point to other real nodes).
    if tail_logits is not None and tail_weight > 0.0:
        t_scores = torch.sigmoid(tail_logits[:valid_len]).squeeze(-1)
        # Boost: tail nodes want to go to EOS
        scores[:, valid_len] += tail_weight * t_scores
        # Penalty: tail nodes should NOT point to other nodes
        for i in range(valid_len):
            scores[i, :valid_len] -= tail_weight * 0.5 * t_scores[i]

    # Optional inference-time fusion: head-pointer grouping consistency.
    if head_ptr_logits is not None and head_ptr_weight > 0.0:
        ptr = head_ptr_logits[:valid_len, :valid_len]
        ptr_prob = torch.softmax(ptr, dim=-1)
        ptr_prob = torch.nan_to_num(ptr_prob, nan=0.0, posinf=0.0, neginf=0.0)
        compat = torch.matmul(ptr_prob, ptr_prob.transpose(0, 1)).clamp(min=1e-6)
        scores[:, :valid_len] += head_ptr_weight * torch.log(compat)
    
    return scores


def _segments_cross(p1, p2, q1, q2, eps=1e-9):
    """Return True if two open segments intersect (excluding shared endpoints)."""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def _would_cross_existing(next_of, u, v, centers, eos_idx):
    """Check whether candidate edge u->v crosses any already selected real edge."""
    if centers is None or v == eos_idx:
        return False

    p1 = centers[u]
    p2 = centers[v]
    for a, b in enumerate(next_of):
        if b == -1 or b == eos_idx:
            continue
        # Shared endpoints are allowed; only reject strict crossing.
        if len({u, v, a, b}) < 4:
            continue
        q1 = centers[a]
        q2 = centers[b]
        if _segments_cross(p1, p2, q1, q2):
            return True
    return False


def solve_chains_global_greedy(edge_scores, valid_len, centers=None, enforce_non_crossing=False):
    """
    使用全局贪心 + 并查集求解 (逻辑保持不变)
    注意：由于非 Top-K 的边分数被设为 -inf，它们会在排序时排在最后，
    实际上等同于被过滤掉了。
    """
    EOS = valid_len
    
    candidates = []
    scores_np = edge_scores.detach().cpu().numpy()
    
    for u in range(valid_len):
        for v in range(valid_len + 1): # include EOS
            score = scores_np[u, v]
            # 优化：如果是负无穷（被 mask 掉的非 topk），直接跳过，减少排序压力
            if score < -1e9: 
                continue
            candidates.append((score, u, v))
            
    # 全局排序
    candidates.sort(key=lambda x: x[0], reverse=True)
    
    next_of = [-1] * valid_len
    has_incoming = [False] * valid_len
    uf = UnionFind(valid_len)
    
    nodes_with_outgoing = 0
    
    for score, u, v in candidates:
        if nodes_with_outgoing == valid_len:
            break
            
        if next_of[u] != -1:
            continue
            
        if v == EOS:
            next_of[u] = EOS
            nodes_with_outgoing += 1
        else:
            if has_incoming[v]:
                continue
            if uf.connected(u, v):
                continue
            if enforce_non_crossing and _would_cross_existing(next_of, u, v, centers, EOS):
                continue
            
            next_of[u] = v
            has_incoming[v] = True
            uf.union(u, v)
            nodes_with_outgoing += 1
            
    for u in range(valid_len):
        if next_of[u] == -1:
            next_of[u] = EOS
            
    return next_of


def _would_create_cycle(next_of, u, v):
    """Check whether adding u->v creates a directed cycle in partial successors."""
    cur = v
    visited = set()
    n = len(next_of)
    while cur != -1 and cur not in visited:
        # Stop traversal on EOS/out-of-range sentinel values.
        if cur < 0 or cur >= n:
            break
        if cur == u:
            return True
        visited.add(cur)
        cur = next_of[cur]
    return False


def _build_prev_from_next(next_of, valid_len, eos_idx):
    """Build predecessor map from successor map. BOS is represented by EOS sentinel."""
    prev_of = [eos_idx] * valid_len
    for u in range(valid_len):
        v = next_of[u]
        if 0 <= v < valid_len:
            prev_of[v] = u
    return prev_of


def refine_chains_with_boundary_backward(
    next_of,
    link_logits,
    prev_link_logits,
    valid_len,
    max_iters=2,
    min_gain=0.1,
    bos_bias=0.25,
    eos_bias=0.25,
    centers=None,
    enforce_non_crossing=False,
):
    """
    Two-stage refinement after forward decode:
    1) backward pass (tail->head tendency) uses prev logits to revise predecessor choices,
       including cutting edges to BOS when boundary evidence is strong;
    2) forward pass uses EOS boundary evidence to trim over-extended tails.
    """
    if prev_link_logits is None or valid_len <= 0:
        return next_of

    EOS = valid_len
    out = list(next_of)

    link = link_logits[:valid_len, : valid_len + 1].detach().cpu()
    prev = prev_link_logits[:valid_len, : valid_len + 1].detach().cpu()

    def _total_energy(cur_out):
        energy = 0.0
        for u in range(valid_len):
            v = cur_out[u]
            if 0 <= v < valid_len:
                energy += float(link[u, v].item()) + float(prev[v, u].item())
            else:
                energy += float(link[u, EOS].item())
        return energy

    cur_energy = _total_energy(out)

    for _ in range(max(1, int(max_iters))):
        changed = False
        prev_of = _build_prev_from_next(out, valid_len, EOS)

        # Instability score: larger means current predecessor assignment is less reliable.
        instability = torch.zeros((valid_len,), dtype=link.dtype)
        for v in range(valid_len):
            cur_u = prev_of[v]

            sym_row = link[:valid_len, v] + prev[v, :valid_len]
            sym_row[v] = -1e9
            best_sym = float(torch.max(sym_row).item())

            if 0 <= cur_u < valid_len:
                cur_sym = float((link[cur_u, v] + prev[v, cur_u]).item())
            else:
                cur_sym = -1e9

            bos_margin = float(prev[v, EOS].item()) - float(torch.max(link[:valid_len, v]).item())
            instability[v] = max(0.0, best_sym - cur_sym) + max(0.0, bos_margin)

        # Backward order by instability instead of EOS-only ranking.
        for v in torch.argsort(instability, descending=True).tolist():
            cur_u = prev_of[v]
            # Option A: BOS-cut is accepted only if it increases total energy.
            if 0 <= cur_u < valid_len:
                cand_out = list(out)
                cand_out[cur_u] = EOS
                cand_energy = _total_energy(cand_out)
                delta_e = cand_energy - cur_energy
                if delta_e > float(min_gain):
                    out = cand_out
                    cur_energy = cand_energy
                    prev_of[v] = EOS
                    cur_u = EOS
                    changed = True

            # Option B: rewiring by symmetric score.
            row = (link[:valid_len, v] + prev[v, :valid_len]).clone()
            row[v] = -1e9
            cand_u = int(torch.argmax(row).item())
            if cand_u != cur_u:
                # Candidate predecessor must be free on successor side.
                if out[cand_u] == EOS and not _would_create_cycle(out, cand_u, v):
                    if enforce_non_crossing and _would_cross_existing(out, cand_u, v, centers, EOS):
                        pass
                    else:
                        cand_out = list(out)
                        if 0 <= cur_u < valid_len:
                            cand_out[cur_u] = EOS
                        cand_out[cand_u] = v

                        cand_energy = _total_energy(cand_out)
                        delta_e = cand_energy - cur_energy
                        if delta_e > float(min_gain):
                            out = cand_out
                            cur_energy = cand_energy
                            prev_of[v] = cand_u
                            changed = True

        # Forward boundary trim by margin (difference), no additive bias.
        for u in range(valid_len):
            cur_v = out[u]
            if 0 <= cur_v < valid_len:
                cand_out = list(out)
                cand_out[u] = EOS
                cand_energy = _total_energy(cand_out)
                delta_e = cand_energy - cur_energy
                if delta_e > float(min_gain):
                    out = cand_out
                    cur_energy = cand_energy
                    changed = True

        if not changed:
            break

    return out


def solve_chains_beam_search(
    edge_scores,
    valid_len,
    head_probs=None,       # NEW: (N,) sigmoid(head_logits), 决定节点扩展优先级
    beam_width=8,
    beam_max_candidates=32,
    centers=None,
    enforce_non_crossing=False,
):
    """
    Beam-search decoding under forest constraints:
    - each node has exactly one outgoing (or EOS)
    - each real node has <=1 incoming
    - no cycle among real nodes

    Nodes are expanded in descending head-probability order so that
    likely chain-starts "claim" their successors first, preventing
    mid-chain nodes from being incorrectly promoted to heads.
    """
    EOS = valid_len

    if valid_len <= 0:
        return []

    if beam_width <= 1:
        return solve_chains_global_greedy(
            edge_scores,
            valid_len,
            centers=centers,
            enforce_non_crossing=enforce_non_crossing,
        )

    scores_np = edge_scores.detach().cpu().numpy()

    # Pre-sort candidates per source node.
    cands_per_u = []
    for u in range(valid_len):
        row = []
        for v in range(valid_len + 1):
            s = float(scores_np[u, v])
            if s < -1e9:
                continue
            row.append((s, v))
        row.sort(key=lambda x: x[0], reverse=True)
        if beam_max_candidates is not None and beam_max_candidates > 0:
            row = row[:beam_max_candidates]
        cands_per_u.append(row)

    # Pre-compute expansion order by head probability (descending).
    # Nodes most likely to be chain starts get expanded first, so they
    # "claim" their successors before being claimed by someone else.
    if head_probs is not None:
        hp = head_probs[:valid_len].detach().cpu()
        expansion_order = torch.argsort(hp, descending=True).tolist()
    else:
        expansion_order = list(range(valid_len))

    # state = (total_score, next_of_list, has_incoming_list, assigned_count)
    init_next = [-1] * valid_len
    init_in = [False] * valid_len
    beam = [(0.0, init_next, init_in, 0)]

    for _ in range(valid_len):
        expanded = []
        for total_score, next_of, has_incoming, assigned in beam:
            if assigned >= valid_len:
                expanded.append((total_score, next_of, has_incoming, assigned))
                continue

            # Expand next unassigned node in head-priority order.
            u = -1
            for idx in expansion_order:
                if next_of[idx] == -1:
                    u = idx
                    break
            if u == -1:
                expanded.append((total_score, next_of, has_incoming, valid_len))
                continue

            local_added = 0
            for s, v in cands_per_u[u]:
                if v == EOS:
                    new_next = next_of.copy()
                    new_next[u] = EOS
                    expanded.append((total_score + s, new_next, has_incoming.copy(), assigned + 1))
                    local_added += 1
                    continue

                if has_incoming[v]:
                    continue
                if _would_create_cycle(next_of, u, v):
                    continue
                if enforce_non_crossing and _would_cross_existing(next_of, u, v, centers, EOS):
                    continue

                new_next = next_of.copy()
                new_in = has_incoming.copy()
                new_next[u] = v
                new_in[v] = True
                expanded.append((total_score + s, new_next, new_in, assigned + 1))
                local_added += 1

            # Fallback: if no valid expansion, force EOS.
            if local_added == 0:
                new_next = next_of.copy()
                new_next[u] = EOS
                expanded.append((total_score + float(scores_np[u, EOS]), new_next, has_incoming.copy(), assigned + 1))

        expanded.sort(key=lambda x: x[0], reverse=True)
        beam = expanded[:beam_width] if len(expanded) > beam_width else expanded

    if not beam:
        return solve_chains_global_greedy(
            edge_scores,
            valid_len,
            centers=centers,
            enforce_non_crossing=enforce_non_crossing,
        )

    best_next = beam[0][1]
    # Fill any residual unassigned slots with EOS.
    for u in range(valid_len):
        if best_next[u] == -1:
            best_next[u] = EOS
    return best_next


def solve_single_chain_greedy(edge_scores, head_logits, valid_len):
    """
    Build exactly one chain by greedy expansion from the most likely head.
    This matches the task assumption (single chain per sample) and avoids
    multi-head/disconnected outputs on long sequences.
    """
    EOS = valid_len
    if valid_len <= 0:
        return []
    if valid_len == 1:
        return [EOS]

    next_of = [EOS] * valid_len

    h_scores = torch.sigmoid(head_logits[:valid_len]).squeeze(-1)
    head = int(torch.argmax(h_scores).item())

    unvisited = set(range(valid_len))
    unvisited.remove(head)
    curr = head

    while unvisited:
        cand = torch.tensor(sorted(unvisited), dtype=torch.long, device=edge_scores.device)
        cand_scores = edge_scores[curr, cand]
        best_idx = int(torch.argmax(cand_scores).item())
        nxt = int(cand[best_idx].item())
        next_of[curr] = nxt
        unvisited.remove(nxt)
        curr = nxt

    next_of[curr] = EOS
    return next_of


def build_chains_from_successors(next_of, valid_len):
    """
    重建链 (保持不变)
    """
    EOS = valid_len
    in_degree = [0] * valid_len
    for u in range(valid_len):
        v = next_of[u]
        if v != EOS:
            in_degree[v] += 1
            
    chains = []
    pred_edges = set()
    visited = [False] * valid_len
    
    for head in range(valid_len):
        if in_degree[head] == 0:
            current_chain = []
            curr = head
            while curr != EOS:
                visited[curr] = True
                current_chain.append(curr)
                nxt = next_of[curr]
                if nxt != EOS:
                    pred_edges.add((curr, nxt))
                curr = nxt
            if current_chain:
                chains.append(current_chain)
                
    for i in range(valid_len):
        if not visited[i]:
            chains.append([i])
            
    return chains, pred_edges


def reconstruct_chains_from_logits(
    head_logits,
    link_logits,
    bboxes, 
    mask,
    topk=5,
    beta=0.5, # 
    gamma=2.0, # gamma > 0 = 惩罚 incoming to head（head 不应有 predecessor）
    force_single_chain=False,
    head_ptr_logits=None,
    head_ptr_weight=0.0,
    group_pair_logits=None,
    group_compat=None,
    group_weight=2.0,
    prev_link_logits=None,
    tail_logits=None,
    tail_weight=2.0,  # 正数 = 启用 tail prior
    decode_mode="greedy",
    beam_width=8,
    beam_max_candidates=32,
    enforce_non_crossing=True,
    use_boundary_correction=True,
    boundary_max_iters=4,
    boundary_min_gain=0.1, # 边界修正的最小能量增益，避免过度修正，value越大越倾向于修正
    boundary_bos_bias=0.25,
    boundary_eos_bias=0.25,
):
    """
    主入口函数
    """
    # NOTE: 不再对 length>=10 做硬切换关闭 head/tail/group prior。
    # head/tail classifier 在长序列上正是最需要它们的地方。
    # 长度自适应：序列越长，prior 惩罚力度越大（线性 0→100 节点，100 为顶端）。

    # --- ablation switches (eval-only; default keeps the original behaviour) ---
    # GRMT_NON_CROSSING=0            -> disable the non-crossing constraint
    # GRMT_BOUNDARY_CORRECTION=0     -> skip the backward boundary refinement
    if os.environ.get("GRMT_NON_CROSSING", "1") == "0":
        enforce_non_crossing = False
    if os.environ.get("GRMT_BOUNDARY_CORRECTION", "1") == "0":
        use_boundary_correction = False

    valid_len = mask.sum().item()
    if valid_len == 0:
        return [], set()
    
    # Length-adaptive scaling: priors scale linearly with sequence length.
    # Short sequences rely more on raw link logits; long sequences need
    # stronger head/tail/group priors to prevent mid-chain promotion.
    length_ratio = (min(1.0, valid_len / 100.0)) * 3
    gamma = gamma * length_ratio
    tail_weight = tail_weight * length_ratio
    if group_weight > 0:
        group_weight = group_weight * length_ratio
    
    # 1. 计算分数 (带 Top-K 空间约束)
    edge_scores = build_edge_score(
        head_logits,
        link_logits,
        bboxes,
        valid_len,
        topk=topk,
        beta=beta,
        gamma=gamma,
        head_ptr_logits=head_ptr_logits,
        head_ptr_weight=head_ptr_weight,
        group_pair_logits=group_pair_logits,
        group_compat=group_compat,
        group_weight=group_weight,
        tail_logits=tail_logits,
        tail_weight=tail_weight,
    )

    # Pre-compute head probabilities for head-ordered expansion in beam search.
    head_probs = torch.sigmoid(head_logits[:valid_len]).squeeze(-1)

    # 2. Decode with task constraint: one chain per sample.
    centers = bboxes[:valid_len, :2].detach().cpu().numpy() if enforce_non_crossing else None
    if force_single_chain:
        next_of = solve_single_chain_greedy(edge_scores, head_logits, valid_len)
    else:
        if decode_mode == "beam":
            next_of = solve_chains_beam_search(
                edge_scores,
                valid_len,
                head_probs=head_probs,
                beam_width=beam_width,
                beam_max_candidates=beam_max_candidates,
                centers=centers,
                enforce_non_crossing=enforce_non_crossing,
            )
        else:
            next_of = solve_chains_global_greedy(
                edge_scores,
                valid_len,
                centers=centers,
                enforce_non_crossing=enforce_non_crossing,
            )

    # 2.5 Backward correction with BOS/EOS boundary signals.
    # Keep beam search as stage-1 decoder and only refine links post-hoc.
    if use_boundary_correction and prev_link_logits is not None:
        next_of = refine_chains_with_boundary_backward(
            next_of,
            link_logits=link_logits,
            prev_link_logits=prev_link_logits,
            valid_len=valid_len,
            max_iters=boundary_max_iters,
            min_gain=boundary_min_gain,
            bos_bias=boundary_bos_bias,
            eos_bias=boundary_eos_bias,
            centers=centers,
            enforce_non_crossing=enforce_non_crossing,
        )

    # 3. 格式化输出
    chains, pred_edges = build_chains_from_successors(
        next_of, valid_len
    )

    return chains, pred_edges