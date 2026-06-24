import torch

def build_edge_score(
    head_logits,
    link_logits,
    valid_len,
    beta=0.5,
    gamma=0.8
):
    """
    gamma：head 先验强度
    """
    scores = link_logits[:valid_len, :valid_len+1].clone()
    h_scores = torch.sigmoid(head_logits[:valid_len]).squeeze(-1)

    for i in range(valid_len):
        for j in range(valid_len):
            # 时间单调先验
            if j <= i:
                scores[i, j] -= beta * 10.0
            else:
                scores[i, j] += beta * (1.0 / (j - i))

            # head 先验：越像 head，越不应该被指向
            scores[i, j] -= gamma * h_scores[j]

    # EOS 偏置
    scores[:, valid_len] += beta * 0.1
    return scores


def will_form_cycle(next_of, src, dst, EOS):
    """
    判断 src -> dst 是否会形成环
    """
    curr = dst
    while curr != EOS and curr != -1:
        if curr == src:
            return True
        curr = next_of[curr]
    return False


def assign_successors(edge_scores, valid_len):
    """
    为每个节点选择一个 successor
    保证：
    - 单入度
    - 无环
    """
    EOS = valid_len
    next_of = [-1] * valid_len
    used_as_next = set()

    confidence = edge_scores.max(dim=1).values
    order = torch.argsort(confidence, descending=True).tolist()

    for i in order:
        candidates = torch.argsort(edge_scores[i], descending=True).tolist()

        for j in candidates:
            if j != EOS:
                if j in used_as_next:
                    continue
                if will_form_cycle(next_of, i, j, EOS):
                    continue

            next_of[i] = j
            if j != EOS:
                used_as_next.add(j)
            break

    # 兜底：仍未分配的节点直接 EOS
    for i in range(valid_len):
        if next_of[i] == -1:
            next_of[i] = EOS

    return next_of


def build_chains_from_successors(next_of, valid_len):
    EOS = valid_len

    # 1. 计算入度
    in_deg = [0] * valid_len
    for u in range(valid_len):
        v = next_of[u]
        if v != EOS:
            in_deg[v] += 1

    chains = []
    edges = set()
    visited = [False] * valid_len

    # 2. 从真正的链头开始
    for head in range(valid_len):
        if in_deg[head] != 0:
            continue

        chain = []
        curr = head

        while curr != EOS and not visited[curr]:
            visited[curr] = True
            chain.append(curr)

            nxt = next_of[curr]
            if nxt != EOS:
                edges.add((curr, nxt))

            curr = nxt

        if chain:
            chains.append(chain)

    # 3. 处理孤立环 / 无链头节点
    for i in range(valid_len):
        if visited[i]:
            continue

        chain = []
        curr = i
        while curr != EOS and not visited[curr]:
            visited[curr] = True
            chain.append(curr)
            curr = next_of[curr]

        if chain:
            chains.append(chain)

    return chains, edges


def reconstruct_chains_from_logits_dtw(
    head_logits,
    link_logits,
    mask,
    beta=0.5,
    gamma=0.8
):
    """
    DTW / DP 风格的全局 chain 重建
    """
    valid_len = mask.sum().item()

    edge_scores = build_edge_score(
        head_logits,
        link_logits,
        valid_len,
        beta=beta,
        gamma=gamma
    )

    next_of = assign_successors(edge_scores, valid_len)

    chains, pred_edges = build_chains_from_successors(
        next_of, valid_len
    )

    return chains, pred_edges


