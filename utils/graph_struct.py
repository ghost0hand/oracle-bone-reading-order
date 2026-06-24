import torch

class UnionFind:
    """
    并查集，用于高效检测环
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
    valid_len,
    beta=0.5,
    gamma=0.8
):
    """
    计算边分数矩阵 (N, N+1)
    最后一列为指向 EOS 的分数
    """
    # 截取有效长度
    scores = link_logits[:valid_len, :valid_len+1].clone()
    h_scores = torch.sigmoid(head_logits[:valid_len]).squeeze(-1)

    # 利用矩阵操作代替双重循环，提高效率 (可选，为了清晰保留原逻辑结构)
    # 此处逻辑保持你原有的设计：加入先验
    for i in range(valid_len):
        for j in range(valid_len):
            # 1. 时间单调先验 (Time Monotonicity)
            if j <= i:
                scores[i, j] -= beta * 10.0  # 严厉惩罚回指
            else:
                scores[i, j] += beta * (1.0 / (j - i)) # 奖励指向较近的未来节点

            # 2. Head 先验 (Head Penalty)
            # 如果 j 看起来很像 head，那么 i->j 的分数应该变低
            # 这样 j 就更可能保留为没有入度的状态（即成为真正的 head）
            scores[i, j] -= gamma * h_scores[j]

    # EOS 偏置
    scores[:, valid_len] += beta * 0.1
    return scores


def solve_chains_global_greedy(edge_scores, valid_len):
    """
    使用全局贪心 + 并查集求解无环、单入度、单出度的链
    """
    EOS = valid_len
    
    # 1. 构建所有候选边
    # candidate edges: list of (score, u, v)
    candidates = []
    
    # 转为 numpy 或 list 处理速度通常够快，且方便操作
    scores_np = edge_scores.detach().cpu().numpy()
    
    for u in range(valid_len):
        for v in range(valid_len + 1): # include EOS
            score = scores_np[u, v]
            candidates.append((score, u, v))
            
    # 2. 全局排序：优先考虑置信度最高的边
    candidates.sort(key=lambda x: x[0], reverse=True)
    
    # 3. 贪心选择
    next_of = [-1] * valid_len      # u 的后继
    has_incoming = [False] * valid_len # v 是否已有入度
    uf = UnionFind(valid_len)       # 用于检测环
    
    nodes_with_outgoing = 0
    
    for score, u, v in candidates:
        # 如果所有节点都安排好了，提前退出（优化）
        if nodes_with_outgoing == valid_len:
            break
            
        # 约束1：源节点 u 只能有一个后继
        if next_of[u] != -1:
            continue
            
        if v == EOS:
            # 指向 EOS 总是合法的（不会成环，EOS不占加入度配额）
            next_of[u] = EOS
            nodes_with_outgoing += 1
        else:
            # 指向具体节点 v
            
            # 约束2：目标节点 v 只能有一个前驱
            if has_incoming[v]:
                continue
                
            # 约束3：不能成环 (u 和 v 已经在同一个连通块中)
            if uf.connected(u, v):
                continue
            
            # 采纳这条边
            next_of[u] = v
            has_incoming[v] = True
            uf.union(u, v)
            nodes_with_outgoing += 1
            
    # 兜底：理论上上面的逻辑会覆盖所有 u，因为指向 EOS 总是备选
    # 但为了安全，检查是否有未分配的 u
    for u in range(valid_len):
        if next_of[u] == -1:
            next_of[u] = EOS
            
    return next_of


def build_chains_from_successors(next_of, valid_len):
    """
    根据 next_of 数组重建链
    """
    EOS = valid_len
    
    # 计算入度以寻找 Head
    in_degree = [0] * valid_len
    for u in range(valid_len):
        v = next_of[u]
        if v != EOS:
            in_degree[v] += 1
            
    chains = []
    pred_edges = set()
    visited = [False] * valid_len
    
    # 1. 从入度为 0 的节点（Head）开始遍历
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
                
    # 2. 理论上全局贪心+并查集保证了不会有孤立的环
    # 但如果有漏网之鱼（代码逻辑极其鲁棒时的兜底），将其作为单节点链处理
    for i in range(valid_len):
        if not visited[i]:
            chains.append([i])
            # 这种情况下通常意味着 i 指向了 EOS，或者 i 处于某种异常状态
            
    return chains, pred_edges


def reconstruct_chains_from_logits(
    head_logits,
    link_logits,
    mask,
    beta=0.5,
    gamma=0.8
):
    """
    主入口函数
    """
    valid_len = mask.sum().item()
    if valid_len == 0:
        return [], set()

    # 1. 计算分数
    edge_scores = build_edge_score(
        head_logits,
        link_logits,
        valid_len,
        beta=beta,
        gamma=gamma
    )

    # 2. 全局贪心求解最优拓扑
    next_of = solve_chains_global_greedy(edge_scores, valid_len)

    # 3. 格式化输出
    chains, pred_edges = build_chains_from_successors(
        next_of, valid_len
    )

    return chains, pred_edges


