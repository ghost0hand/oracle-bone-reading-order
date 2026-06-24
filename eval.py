import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
from torch_geometric.utils import to_dense_batch
from tqdm.auto import tqdm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from utils.graph_struct_dist import reconstruct_chains_from_logits
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score, adjusted_rand_score

def compute_head_prf(pred_head_ids, gt_head_ids):
    tp = len(pred_head_ids & gt_head_ids)
    fp = len(pred_head_ids - gt_head_ids)
    fn = len(gt_head_ids - pred_head_ids)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = (2 * tp) / (2 * tp + fp + fn + 1e-6)
    return precision, recall, f1


def safe_corrcoef(x, y):
    if len(x) < 2 or len(y) < 2:
        return 0.0
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def count_trainable_parameters(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_ar_eval_model(checkpoint_path: str, device: torch.device):
    from seqgnn.ar_pointer import ARPointerForestModel, ARPointerEvalAdapter

    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    num_classes = int(ckpt.get("label_vocab_size", cfg.get("num_classes", 0)))

    model = ARPointerForestModel(
        num_classes=num_classes,
        d_model=int(cfg.get("d_model", 256)),
        nhead=int(cfg.get("nhead", 8)),
        num_layers=int(cfg.get("num_layers", 4)),
        dim_feedforward=int(cfg.get("dim_feedforward", 512)),
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return ARPointerEvalAdapter(model)


class _EvalForwardWrapper(torch.nn.Module):
    def __init__(self, model, top_k: int):
        super().__init__()
        self.model = model
        self.top_k = int(top_k)

    def forward(self, x_bbox, x_cls, batch_idx):
        try:
            return self.model(x_bbox, x_cls, batch_idx, topk=self.top_k)
        except TypeError:
            return self.model(x_bbox, x_cls, batch_idx)


def estimate_sample_flops(wrapper, batch):
    x_bbox = batch.img_bboxs
    x_cls = batch.class_label_seq
    batch_idx = batch.batch

    try:
        from fvcore.nn import FlopCountAnalysis

        flop_analyzer = FlopCountAnalysis(wrapper, (x_bbox, x_cls, batch_idx))
        flop_analyzer.unsupported_ops_warnings(False)
        flop_analyzer.uncalled_modules_warnings(False)
        flop_analyzer.tracer_warnings("none")
        flops = float(flop_analyzer.total())
        if math.isfinite(flops) and flops > 0.0:
            return flops
    except Exception:
        pass

    try:
        from thop import profile

        flops, _ = profile(
            wrapper,
            inputs=(x_bbox, x_cls, batch_idx),
            verbose=False,
        )
        flops = float(flops)
        if math.isfinite(flops) and flops > 0.0:
            return flops
    except Exception:
        pass

    return None

def evaluate_and_visualize(
        model,
        loader,
        encoder,
        device,
        output_folder: str = None,
        show_plot: bool = True):

    model.eval()
    total_samples = 0

    metrics = {
        "head_precision": [],
        "head_recall": [],
        "head_f1": [],
        "link_f1": [],
        "sentence_acc": []
    }

    with torch.no_grad():
        for i, batch in tqdm(enumerate(loader), total=len(loader)):
            batch = batch.to(device)

            # ===== Forward =====
            x_bbox = batch.img_bboxs
            x_cls  = batch.class_label_seq
            batch_idx = batch.batch

            head_logits, link_logits, mask = model(
                x_bbox, x_cls, batch_idx
            )
            model_aux = getattr(model, "last_aux", None)

            # ===== batch_size = 1 assumption =====
            h_logits = head_logits[0]
            l_logits = link_logits[0]
            m_mask   = mask[0].bool()

            valid_nodes = m_mask.sum().item()
            if valid_nodes == 0:
                continue

            # ===== Ground Truth =====
            gt_head_ids = set(batch.head_ids.cpu().tolist())

            gt_edges = set()
            if batch.link_edges.numel() > 0:
                for u, v in batch.link_edges.cpu().tolist():
                    gt_edges.add((u, v))

            # ===== Predictions =====
            pred_chains, pred_edges = reconstruct_chains_from_logits(
                h_logits,
                l_logits,
                x_bbox,
                m_mask,
                15,
                prev_link_logits=(model_aux.get("prev_link_logits")[0] if isinstance(model_aux, dict) and isinstance(model_aux.get("prev_link_logits"), torch.Tensor) and model_aux.get("prev_link_logits").dim() == 3 else None),
            )

            pred_head_ids = set(chain[0] for chain in pred_chains)

            # ===== Head Precision / Recall / F1 =====
            head_precision, head_recall, head_f1 = compute_head_prf(pred_head_ids, gt_head_ids)
            metrics["head_precision"].append(head_precision)
            metrics["head_recall"].append(head_recall)
            metrics["head_f1"].append(head_f1)

            # ===== Link F1 =====
            tp = len(pred_edges & gt_edges)
            fp = len(pred_edges - gt_edges)
            fn = len(gt_edges - pred_edges)

            link_f1 = (2 * tp) / (2 * tp + fp + fn + 1e-6)
            metrics["link_f1"].append(link_f1)

            # ===== Sentence Exact Match =====
            is_head_perfect = (pred_head_ids == gt_head_ids)
            is_link_perfect = (pred_edges == gt_edges)

            metrics["sentence_acc"].append(
                1.0 if (is_head_perfect and is_link_perfect) else 0.0
            )

            # ===== Visualization (UNCHANGED) =====
            if show_plot:
                print(f"Sample {i}:")
                print(f"  Pred Heads: {pred_head_ids}")
                print(f"  GT   Heads: {gt_head_ids}")
                print(f"  Pred Edges: {len(pred_edges)}")
                print(f"  GT   Edges: {len(gt_edges)}")

                visualize_single_sample(
                    batch,
                    pred_edges,
                    pred_head_ids,
                    encoder,
                    i,
                    output_folder,
                    title=f"Sample {i} "
                          f"(Exact: {is_head_perfect and is_link_perfect})"
                )

            total_samples += 1

    # ===== Summary =====
    print("=" * 40)
    print(f"Evaluated {total_samples} samples")
    print(f"Sentence Exact Match: {np.mean(metrics['sentence_acc']) * 100:.2f}%")
    print(f"Head Precision:       {np.mean(metrics['head_precision']) * 100:.2f}%")
    print(f"Head Recall:          {np.mean(metrics['head_recall']) * 100:.2f}%")
    print(f"Head F1:              {np.mean(metrics['head_f1']) * 100:.2f}%")
    print(f"Link F1:              {np.mean(metrics['link_f1']) * 100:.2f}%")
    print("=" * 40)


def count_crossing_edges_fast(x_bbox, link_edges):
    pts = x_bbox[:, :2]
    e = link_edges
    p1 = pts[e[:, 0]]
    p2 = pts[e[:, 1]]

    xmin = np.minimum(p1[:, 0], p2[:, 0])
    xmax = np.maximum(p1[:, 0], p2[:, 0])
    ymin = np.minimum(p1[:, 1], p2[:, 1])
    ymax = np.maximum(p1[:, 1], p2[:, 1])

    def orient(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - \
               (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])

    M = len(e)
    count = 0

    for i in range(M):
        # AABB 快速过滤
        mask = (
            (xmax[i] >= xmin) & (xmin[i] <= xmax) &
            (ymax[i] >= ymin) & (ymin[i] <= ymax)
        )

        # 去掉自己 & 共享端点
        mask[i] = False
        mask &= (e[:, 0] != e[i, 0]) & (e[:, 0] != e[i, 1]) & \
                (e[:, 1] != e[i, 0]) & (e[:, 1] != e[i, 1])

        if not np.any(mask):
            continue

        p3 = p1[mask]
        p4 = p2[mask]

        o1 = orient(p1[i], p2[i], p3)
        o2 = orient(p1[i], p2[i], p4)
        o3 = orient(p3, p4, p1[i])
        o4 = orient(p3, p4, p2[i])

        count += np.sum((o1 * o2 < 0) & (o3 * o4 < 0))

    return count // 2

def evaluate_and_visualize_point(
        model,
        loader,
        encoder,
        device,
        bucket_size: int = 5,
        output_folder: str = None,
        show_plot: bool = True,
):
    import torch
    import numpy as np
    from collections import defaultdict
    from tqdm import tqdm

    model.eval()

    # ===============================
    # bucket_metrics[bucket_id] = {
    #   "count": int,
    #   "head_f1": [],
    #   "link_f1": [],
    #   "sentence_acc": []
    # }
    # ===============================
    bucket_metrics = defaultdict(lambda: {
        "count": 0,
        "head_f1": [],
        "link_f1": [],
        "sentence_acc": []
    })

    overall_metrics = {
        "head_f1": [],
        "link_f1": [],
        "sentence_acc": []
    }

    total_samples = 0

    with torch.no_grad():
        for i, batch in tqdm(enumerate(loader), total=len(loader)):
            batch = batch.to(device)

            # ===== Forward =====
            x_bbox = batch.img_bboxs
            x_cls  = batch.class_label_seq
            batch_idx = batch.batch

            count = count_crossing_edges_fast(x_bbox.detach().cpu().numpy(), batch.link_edges.detach().cpu().numpy())
            if count / len(x_bbox) > 0.1:
                continue

            head_logits, link_logits, mask = model(
                x_bbox, x_cls, batch_idx
            )
            model_aux = getattr(model, "last_aux", None)

            # ===== batch_size = 1 assumption =====
            h_logits = head_logits[0]
            l_logits = link_logits[0]
            m_mask   = mask[0].bool()

            valid_nodes = int(m_mask.sum().item())
            if valid_nodes == 0:
                continue

            # ===== bucket id =====
            bucket_id = valid_nodes // bucket_size
            bucket = bucket_metrics[bucket_id]

            # ===== Ground Truth =====
            gt_head_ids = set(batch.head_ids.cpu().tolist())

            gt_edges = set()
            if batch.link_edges.numel() > 0:
                for u, v in batch.link_edges.cpu().tolist():
                    gt_edges.add((u, v))

            # ===== Predictions =====
            pred_chains, pred_edges = reconstruct_chains_from_logits(
                h_logits,
                l_logits,
                x_bbox,
                m_mask,
                13,
                prev_link_logits=(model_aux.get("prev_link_logits")[0] if isinstance(model_aux, dict) and isinstance(model_aux.get("prev_link_logits"), torch.Tensor) and model_aux.get("prev_link_logits").dim() == 3 else None),
            )
            pred_head_ids = set(chain[0] for chain in pred_chains)

            # ===== Head F1 =====
            tp = len(pred_head_ids & gt_head_ids)
            fp = len(pred_head_ids - gt_head_ids)
            fn = len(gt_head_ids - pred_head_ids)
            head_f1 = (2 * tp) / (2 * tp + fp + fn + 1e-6)

            # ===== Link F1 =====
            tp = len(pred_edges & gt_edges)
            fp = len(pred_edges - gt_edges)
            fn = len(gt_edges - pred_edges)
            link_f1 = (2 * tp) / (2 * tp + fp + fn + 1e-6)

            # ===== Sentence Exact Match =====
            sentence_acc = 1.0 if (
                pred_head_ids == gt_head_ids and
                pred_edges == gt_edges
            ) else 0.0

            # ===== record =====
            bucket["count"] += 1
            bucket["head_f1"].append(head_f1)
            bucket["link_f1"].append(link_f1)
            bucket["sentence_acc"].append(sentence_acc)

            overall_metrics["head_f1"].append(head_f1)
            overall_metrics["link_f1"].append(link_f1)
            overall_metrics["sentence_acc"].append(sentence_acc)

            # ===== Visualization =====
            if show_plot:
                print(f"Sample {i} | Nodes: {valid_nodes}")
                print(f"  Pred Heads: {pred_head_ids}")
                print(f"  GT   Heads: {gt_head_ids}")
                print(f"  Pred Edges: {len(pred_edges)}")
                print(f"  GT   Edges: {len(gt_edges)}")

                visualize_single_sample(
                    batch,
                    pred_edges,
                    pred_head_ids,
                    encoder,
                    i,
                    output_folder,
                    title=f"Sample {i} "
                          f"(Nodes={valid_nodes}, Exact={sentence_acc == 1.0})"
                )

            total_samples += 1

    # ===============================
    # Summary
    # ===============================
    print("\n" + "=" * 60)
    print(f"Overall Evaluation ({total_samples} samples)")
    print(f"Sentence Exact Match: {np.mean(overall_metrics['sentence_acc']) * 100:.2f}%")
    print(f"Head F1:              {np.mean(overall_metrics['head_f1']) * 100:.2f}%")
    print(f"Link F1:              {np.mean(overall_metrics['link_f1']) * 100:.2f}%")
    print("=" * 60)

    # ===============================
    # Bucket-wise report
    # ===============================
    print("\nBucket-wise Performance (by #nodes)")
    print("-" * 60)

    for bucket_id in sorted(bucket_metrics.keys()):
        bucket = bucket_metrics[bucket_id]
        if bucket["count"] == 0:
            continue

        low = bucket_id * bucket_size
        high = low + bucket_size - 1

        print(f"[Nodes {low:2d} ~ {high:2d}]  Samples: {bucket['count']:4d}")
        print(f"  Sentence Exact: {np.mean(bucket['sentence_acc']) * 100:6.2f}%")
        print(f"  Head F1:        {np.mean(bucket['head_f1']) * 100:6.2f}%")
        print(f"  Link F1:        {np.mean(bucket['link_f1']) * 100:6.2f}%")
        print("-" * 60)


def visualize_single_sample(batch, pred_edges, pred_heads, encoder, i, output_folder, title="Prediction"):
    """
    绘制单张图的预测结果
    绿色箭头：预测正确 (TP)
    红色箭头：预测错误 (FP)
    蓝色虚线箭头：漏掉的真实边 (FN)
    """
    # 数据准备
    bboxs = batch.img_bboxs.cpu().numpy() # [N, 4]
    bboxs = bboxs * 50
    labels = batch.class_label_seq.cpu().numpy()
    
    # GT Edges 用于对比
    gt_edges = set()
    if batch.link_edges.shape[0] > 0:
        for u, v in batch.link_edges.cpu().numpy():
            gt_edges.add((u, v))
    gt_heads = set(batch.head_ids.cpu().numpy().tolist())


    fig, ax = plt.subplots(figsize=(10, 10))
    
    # 1. 绘制节点
    valid_indices = range(len(bboxs)) # batch_size=1, 所有节点都是当前图的
    
    min_x, max_x, min_y, max_y = 1e9, -1e9, 1e9, -1e9
    
    for idx in valid_indices:
        cx, cy, w, h = bboxs[idx]
        cls_id = labels[idx]
        
        x = cx - w/2
        y = cy - h/2
        
        # 更新视图范围
        min_x, max_x = min(min_x, x), max(max_x, x + w)
        min_y, max_y = min(min_y, y), max(max_y, y + h)

        
            
        # 样式：如果是预测的 Head，框变粗/变色
        is_pred_head = idx in pred_heads

        edge_color = 'purple' if is_pred_head else 'gray'
        linewidth = 3 if is_pred_head else 1
        
        rect = patches.Rectangle((x, y), w, h, linewidth=linewidth, edgecolor=edge_color, facecolor='none')
        ax.add_patch(rect)

        if idx in gt_heads:
            x_, w_ = x + w * 0.1, w - w * 0.2
            y_, h_ = y + h * 0.1, h - h * 0.2
            rect = patches.Rectangle((x_, y_), w_, h_, linewidth=2, edgecolor="green", facecolor='none')
            ax.add_patch(rect)

        # 文字
        txt = encoder.idx_to_class.get(cls_id, str(cls_id))
        ax.text(x, y-5, f"{idx}:{txt}", fontsize=9, color='black', fontweight='bold' if is_pred_head else 'normal')
        
        if is_pred_head:
            ax.text(x, y-20, "HEAD", fontsize=8, color='purple', fontweight='bold')

    # 2. 绘制预测边 (TP 和 FP)
    for u, v in pred_edges:
        start = bboxs[u]
        end = bboxs[v]
        
        is_correct = (u, v) in gt_edges
        color = 'green' if is_correct else 'red' # 绿：对，红：错
        style = '-' # 实线
        alpha = 0.8
        
        # 绘制箭头
        arrow = patches.FancyArrowPatch(
            (start[0], start[1]), (end[0], end[1]),
            arrowstyle='->,head_width=0.3,head_length=0.5',
            mutation_scale=20,
            color=color, linewidth=2, linestyle=style, alpha=alpha
        )
        ax.add_patch(arrow)

    # 3. 绘制漏掉的边 (FN)
    for u, v in gt_edges:
        if (u, v) not in pred_edges:
            start = bboxs[u]
            end = bboxs[v]
            
            arrow = patches.FancyArrowPatch(
                (start[0], start[1]), (end[0], end[1]),
                arrowstyle='->',
                mutation_scale=15,
                color='blue', linewidth=1, linestyle='--', alpha=0.5 # 蓝色虚线
            )
            ax.add_patch(arrow)

    # 设置范围
    pad = 50
    if min_x != 1e9:
        ax.set_xlim(min_x - pad, max_x + pad)
        ax.set_ylim(max_y + pad, min_y - pad) # y轴反转
    
    ax.set_title(title)

    legend_elements = [
        Line2D([0], [0], color='green', lw=2, label='TP: pred correct edges'),
        Line2D([0], [0], color='red', lw=2, label='FP: pred error edges'),
        Line2D([0], [0], color='blue', lw=1, linestyle='--', label='FN: miss real edges'),
        Patch(edgecolor='purple', facecolor='none', linewidth=3, label='Predicted Head'),
        Patch(edgecolor='gray', facecolor='none', linewidth=1, label='Normal Node'),
        Patch(edgecolor='green', facecolor='none', linewidth=1, label='Real Head'),
    ]

    ax.legend(
        handles=legend_elements,
        loc='upper right',
        fontsize=9,
        frameon=True
    )

    ax.set_aspect('equal')
    plt.tight_layout()
    if output_folder is not None:
        plt.savefig(f"{output_folder}/{i}.png")
    plt.close(fig)
    return


def evaluate_and_visualize_full(
        model,
        loader,
        encoder,
        device,
        bucket_size: int = 5,
        output_folder: str = None,
        show_plot: bool = True,
        top_k: int = 15,
        head_ptr_weight: float = 0.2,
        filter_crossing_ratio: float = -1.0,
        min_nodes_for_eval: int = 2,
        decode_mode: str = "greedy",
        beam_width: int = 8,
        beam_max_candidates: int = 32,
        profile_flops_samples: int = 32,
        debug_other_limit: int = 0,
        head_loss_switch: bool = True,
):
    import torch
    import numpy as np
    from collections import defaultdict, Counter
    from tqdm import tqdm

    model.eval()
    forward_wrapper = _EvalForwardWrapper(model, top_k=top_k)
    parameter_number = count_trainable_parameters(model)
    flops_samples_target = max(int(profile_flops_samples), 0)
    flops_values = []
    flops_warned = False
    debug_other_remaining = [int(debug_other_limit)]
    current_sample_id = -1

    def safe_mean(values):
        if len(values) == 0:
            return 0.0
        return float(np.mean(values))

    # ============================================================
    # Helpers
    # ============================================================

    def check_chain_validity(pred_edges, pred_head_ids, num_nodes):
        if num_nodes <= 0:
            return False, "empty_graph"

        next_of = [-1] * num_nodes
        in_deg = [0] * num_nodes

        for u, v in pred_edges:
            if u < 0 or v < 0 or u >= num_nodes or v >= num_nodes:
                return False, "index_error"
            if next_of[u] != -1:
                return False, "multi_out"
            next_of[u] = v
            in_deg[v] += 1
            if in_deg[v] > 1:
                return False, "multi_in"

        heads_from_edges = {i for i in range(num_nodes) if in_deg[i] == 0}
        if len(heads_from_edges) == 0:
            return False, "no_head"

        if len(pred_head_ids) > 0 and set(pred_head_ids) != heads_from_edges:
            return False, "head_set_mismatch"

        expected_edges = num_nodes - len(heads_from_edges)
        if len(pred_edges) != expected_edges:
            return False, "wrong_edge_count_forest"

        # DFS cycle check for functional graph (out-degree <= 1).
        state = [0] * num_nodes  # 0=unvisited, 1=visiting, 2=done

        def has_cycle(start):
            cur = start
            path = []
            while cur != -1:
                if state[cur] == 1:
                    return True
                if state[cur] == 2:
                    break
                state[cur] = 1
                path.append(cur)
                cur = next_of[cur]
            for node in path:
                state[node] = 2
            return False

        for node in range(num_nodes):
            if state[node] == 0 and has_cycle(node):
                return False, "cycle"

        # Coverage: all nodes should belong to some chain starting from a head.
        covered = set()
        for h in heads_from_edges:
            cur = h
            while cur != -1 and cur not in covered:
                covered.add(cur)
                cur = next_of[cur]

        if len(covered) != num_nodes:
            return False, "disconnected"

        return True, "valid"

    def longest_prefix(gt_chain, pred_chain):
        k = 0
        for g, p in zip(gt_chain, pred_chain):
            if g == p:
                k += 1
            else:
                break
        return k

    def build_gt_root_index(gt_edges, num_nodes):
        next_of = [-1] * num_nodes
        in_deg = [0] * num_nodes
        for u, v in gt_edges:
            if 0 <= u < num_nodes and 0 <= v < num_nodes:
                next_of[u] = v
                in_deg[v] += 1

        roots = [-1] * num_nodes
        heads = [i for i in range(num_nodes) if in_deg[i] == 0]
        if not heads:
            heads = list(range(num_nodes))

        for h in heads:
            cur = h
            visited = set()
            while cur != -1 and cur not in visited and roots[cur] == -1:
                visited.add(cur)
                roots[cur] = h
                cur = next_of[cur]

        for i in range(num_nodes):
            if roots[i] == -1:
                roots[i] = i
        return roots

    def edges_to_chains(edge_set, num_nodes):
        next_of = [-1] * num_nodes
        in_deg = [0] * num_nodes

        for u, v in edge_set:
            if 0 <= u < num_nodes and 0 <= v < num_nodes:
                # If multi-out appears in invalid predictions, keep the first edge.
                if next_of[u] == -1:
                    next_of[u] = v
                    in_deg[v] += 1

        heads = [i for i in range(num_nodes) if in_deg[i] == 0]
        if not heads:
            heads = list(range(num_nodes))

        chains = []
        visited_global = set()

        for h in heads:
            if h in visited_global:
                continue
            cur = h
            chain = []
            visited_local = set()
            while cur != -1 and cur not in visited_local:
                visited_local.add(cur)
                visited_global.add(cur)
                chain.append(cur)
                cur = next_of[cur]
            if chain:
                chains.append(chain)

        for i in range(num_nodes):
            if i not in visited_global:
                chains.append([i])

        return chains
    
    
    def common_blocks_cover(gc, pc):
        if len(gc) == 1 or len(pc) == 1:
            if set(gc) & set(pc):
                return 1
            return 0

        pc_index = {v: i for i, v in enumerate(pc)}
        n = len(gc)
        
        total_cover = 0
        
        i = 0
        while i < n:
            if gc[i] not in pc_index:
                i += 1
                continue
            
            j = i
            pc_pos = pc_index[gc[i]]
            
            # 向后扩展连续匹配
            while (j < n and 
                gc[j] in pc_index and
                pc_index[gc[j]] == pc_pos + (j - i)):
                j += 1
            
            block_len = j - i
            
            if block_len > 1:   # 至少两个才算连续块
                total_cover += block_len
                i = j
            else:
                i += 1
        
        return total_cover

    def node_overlap_count(gc, pc):
        return len(set(gc) & set(pc))

    def block_overlap_with_fallback(gc, pc):
        overlap = common_blocks_cover(gc, pc)
        if overlap == 0:
            return node_overlap_count(gc, pc)
        return overlap


    def match_chains_by_overlap_hungarian(gt_chains, pred_chains):
        n_gt = len(gt_chains)
        n_pred = len(pred_chains)
        n_max = max(n_gt, n_pred)
        
        # 构建权重矩阵（n_max × n_max）
        weight_matrix = np.zeros((n_max, n_max))
        
        for gi, gc in enumerate(gt_chains):
            for pi, pc in enumerate(pred_chains):
                overlap = block_overlap_with_fallback(gc, pc)
                weight_matrix[gi, pi] = overlap
        
        # 匈牙利算法找最大权重匹配（需要取负因为linear_sum_assignment默认最小化）
        row_ind, col_ind = linear_sum_assignment(-weight_matrix)
        
        # 只保留有效的匹配（overlap > 0）
        pairs = []
        for gi, pi in zip(row_ind, col_ind):
            if gi < n_gt and pi < n_pred:
                overlap = weight_matrix[gi, pi]
                if overlap > 0:
                    pairs.append((gi, pi, int(overlap)))
        
        return pairs


    def multi_chain_coverage_and_prefix(gt_edges, pred_edges, num_nodes):
        gt_chains = edges_to_chains(gt_edges, num_nodes)
        pred_chains = edges_to_chains(pred_edges, num_nodes)
        pairs = match_chains_by_overlap_hungarian(gt_chains, pred_chains)

        total_nodes = sum(len(c) for c in gt_chains)
        if total_nodes <= 0:
            sentence_stats = {
                "gt_count": len(gt_chains),
                "pred_count": len(pred_chains),
                "correct_count": 0,
                "sample_exact": 0,
            }
            return 0.0, 0.0, sentence_stats

        covered_nodes = 0
        prefix_nodes = 0
        correct_sentence_count = 0

        for gi, pi, covered_node in pairs:
            gc = gt_chains[gi]
            pc = pred_chains[pi]
            covered_nodes += covered_node
            prefix_nodes += longest_prefix(gc, pc)
            if gc == pc:
                correct_sentence_count += 1

        coverage = covered_nodes / total_nodes
        prefix_ratio = prefix_nodes / total_nodes
        sentence_stats = {
            "gt_count": len(gt_chains),
            "pred_count": len(pred_chains),
            "correct_count": correct_sentence_count,
            "sample_exact": int(
                len(gt_chains) == len(pred_chains) and
                correct_sentence_count == len(gt_chains)
            ),
        }
        return float(coverage), float(prefix_ratio), sentence_stats

    def chain_positions(edge_set, num_nodes):
        chains = edges_to_chains(edge_set, num_nodes)
        pos = {}
        for chain in chains:
            for idx, node in enumerate(chain):
                pos[node] = idx
        return pos

    def compute_ade_stats(gt_edges, pred_edges, num_nodes):
        if num_nodes <= 0:
            return 0.0, 0
        gt_pos = chain_positions(gt_edges, num_nodes)
        pred_pos = chain_positions(pred_edges, num_nodes)
        total_abs_error = 0.0
        for node in range(num_nodes):
            p_i = gt_pos.get(node, 0)
            q_i = pred_pos.get(node, 0)
            total_abs_error += abs(p_i - q_i)
        return float(total_abs_error), int(num_nodes)

    def chains_to_labels(edge_set, num_nodes):
        chains = edges_to_chains(edge_set, num_nodes)
        labels = np.full((num_nodes,), -1, dtype=np.int32)
        cid = 0
        for chain in chains:
            for node in chain:
                if 0 <= node < num_nodes:
                    labels[node] = cid
            cid += 1

        # Safety fallback: assign singleton labels for any uncovered nodes.
        for node in range(num_nodes):
            if labels[node] < 0:
                labels[node] = cid
                cid += 1
        return labels

    def compute_sentence_cluster_metrics(gt_edges, pred_edges, num_nodes):
        if num_nodes <= 1:
            return 1.0, 1.0, 1.0, 1.0

        gt_labels = chains_to_labels(gt_edges, num_nodes)
        pred_labels = chains_to_labels(pred_edges, num_nodes)

        ami = adjusted_mutual_info_score(gt_labels, pred_labels)
        nmi = normalized_mutual_info_score(gt_labels, pred_labels)
        ari = adjusted_rand_score(gt_labels, pred_labels)

        # Purity: for each predicted cluster, count the dominant GT class.
        pred_to_gt_count = {}
        for g, p in zip(gt_labels.tolist(), pred_labels.tolist()):
            if p not in pred_to_gt_count:
                pred_to_gt_count[p] = {}
            pred_to_gt_count[p][g] = pred_to_gt_count[p].get(g, 0) + 1

        dominant_sum = 0
        for counts in pred_to_gt_count.values():
            dominant_sum += max(counts.values())
        purity = dominant_sum / max(num_nodes, 1)

        return float(ami), float(nmi), float(ari), float(purity)

    def build_overlap_matrix_by_blocks(gt_chains, pred_chains):
        n_gt = len(gt_chains)
        n_pred = len(pred_chains)
        if n_gt == 0 or n_pred == 0:
            return np.zeros((n_gt, n_pred))

        weight_matrix = np.zeros((n_gt, n_pred))
        for gi, gc in enumerate(gt_chains):
            for pi, pc in enumerate(pred_chains):
                weight_matrix[gi, pi] = block_overlap_with_fallback(gc, pc)
        return weight_matrix

    def is_subsequence(subseq, seq):
        if len(subseq) == 0:
            return False
        seq_iter = iter(seq)
        for item in subseq:
            for candidate in seq_iter:
                if candidate == item:
                    break
            else:
                return False
        return True

    def is_proper_prefix(prefix, seq):
        return len(prefix) < len(seq) and seq[:len(prefix)] == prefix

    def is_proper_suffix(suffix, seq):
        return len(suffix) < len(seq) and seq[-len(suffix):] == suffix

    def is_strict_internal_contiguous_subchain(gt_chain, pred_chain):
        if len(pred_chain) == 0 or len(gt_chain) <= 2:
            return False
        pred_len = len(pred_chain)
        if pred_len >= len(gt_chain):
            return False
        for start in range(1, len(gt_chain) - pred_len):
            block = gt_chain[start:start + pred_len]
            if block == pred_chain:
                return True
        return False

    def is_proper_subsequence(subseq, seq):
        return len(subseq) < len(seq) and is_subsequence(subseq, seq)

    def is_contiguous_block_permutation(gt_chain, pred_chain):
        if len(pred_chain) < 2 or len(gt_chain) < 2 or len(pred_chain) > len(gt_chain):
            return False

        pred_set = set(pred_chain)
        pred_len = len(pred_chain)
        for start in range(len(gt_chain) - pred_len + 1):
            block = gt_chain[start:start + pred_len]
            if set(block) == pred_set and pred_chain != block:
                return True
        return False

    def classify_sentence_error_type(gt_chain, pred_chain, gt_labels):
        if gt_chain and pred_chain == gt_chain:
            return "correct"

        pred_labels = [gt_labels[node] for node in pred_chain if 0 <= node < len(gt_labels)]

        if gt_chain and len(pred_chain) > len(gt_chain):
            ordered = bool(is_subsequence(gt_chain, pred_chain))
            same_label_only = bool(len(set(pred_labels)) <= 1)
            if ordered and same_label_only:
                return "overlong_ordered"
            return "overlong_mixed"

        same_label_only = bool(len(set(pred_labels)) <= 1)

        flags = {
            "order_inversion": bool(gt_chain and is_contiguous_block_permutation(gt_chain, pred_chain)),
            "cross_sentence_confusion": bool(not same_label_only),
            "premature_termination": bool(gt_chain and is_proper_prefix(pred_chain, gt_chain)),
            "start_later": bool(gt_chain and is_proper_suffix(pred_chain, gt_chain)),
            "subset": bool(gt_chain and is_strict_internal_contiguous_subchain(gt_chain, pred_chain)),
            "in_sentence_noncontiguous": bool(
                gt_chain and same_label_only and is_proper_subsequence(pred_chain, gt_chain) and
                not is_proper_prefix(pred_chain, gt_chain) and
                not is_proper_suffix(pred_chain, gt_chain) and
                not is_strict_internal_contiguous_subchain(gt_chain, pred_chain)
            ),
        }

        active_flags = [name for name, enabled in flags.items() if enabled]
        if len(active_flags) > 1:
            raise ValueError(
                "Sentence error types are not mutually exclusive: "
                f"{active_flags} | gt_chain={gt_chain} | pred_chain={pred_chain}"
            )

        if len(active_flags) == 1:
            return active_flags[0]

        return "cross_sentence_confusion"

    def analyze_sentence_error_types(gt_edges, pred_edges, num_nodes):
        gt_chains = edges_to_chains(gt_edges, num_nodes)
        pred_chains = edges_to_chains(pred_edges, num_nodes)
        gt_labels = chains_to_labels(gt_edges, num_nodes)
        error_counter = Counter()
        wrong_pred_sentence_count = 0

        if len(gt_chains) > 0:
            overlap_matrix = build_overlap_matrix_by_blocks(gt_chains, pred_chains)
            for pi, pred_chain in enumerate(pred_chains):
                gi = int(np.argmax(overlap_matrix[:, pi]))
                gt_chain = gt_chains[gi]
                if gt_chain == pred_chain:
                    continue

                wrong_pred_sentence_count += 1
                error_type = classify_sentence_error_type(gt_chain, pred_chain, gt_labels)
                if error_type != "correct":
                    error_counter[error_type] += 1
                if error_type == "other" and debug_other_remaining[0] > 0:
                    debug_other_remaining[0] -= 1
                    overlap_score = float(overlap_matrix[gi, pi])
                    print(
                        "[DEBUG][other] "
                        f"sample={current_sample_id} "
                        f"gt_idx={gi} pred_idx={pi} "
                        f"overlap={overlap_score} "
                        f"gt_len={len(gt_chain)} pred_len={len(pred_chain)} "
                        f"gt_chain={gt_chain} pred_chain={pred_chain}"
                    )
        else:
            for pred_chain in pred_chains:
                wrong_pred_sentence_count += 1
                error_type = classify_sentence_error_type([], pred_chain, gt_labels)
                if error_type != "correct":
                    error_counter[error_type] += 1
                if error_type == "other" and debug_other_remaining[0] > 0:
                    debug_other_remaining[0] -= 1
                    print(
                        "[DEBUG][other] "
                        f"sample={current_sample_id} "
                        f"gt_idx=-1 pred_idx=-1 "
                        f"overlap=0 "
                        f"gt_len=0 pred_len={len(pred_chain)} "
                        f"gt_chain=[] pred_chain={pred_chain}"
                    )

        return {
            "wrong_pred_sentence_count": int(wrong_pred_sentence_count),
            "pred_sentence_count": int(len(pred_chains)),
            "gt_sentence_count": int(len(gt_chains)),
            "error_counter": error_counter,
        }

    # ============================================================
    # Metrics Containers
    # ============================================================

    bucket_metrics = defaultdict(lambda: {
        "count": 0,
        "sentence_acc": [],
        "valid_chain": [],
        "head_precision": [],
        "head_recall": [],
        "head_f1": [],
        "link_f1": [],
        "sentence_ami": [],
        "sentence_nmi": [],
        "sentence_ari": [],
        "sentence_purity": [],
        "coverage": [],
        "prefix_ratio": [],
        "head_pointer_acc": [],
        "ade": [],
    })

    overall = {
        "sentence_acc": [],
        "valid_chain": [],
        "head_precision": [],
        "head_recall": [],
        "head_f1": [],
        "link_f1": [],
        "sentence_ami": [],
        "sentence_nmi": [],
        "sentence_ari": [],
        "sentence_purity": [],
        "coverage": [],
        "prefix_ratio": [],
        "head_pointer_acc": [],
        "ade": [],
        "model_head_precision": [],
        "model_head_recall": [],
        "model_head_f1": [],
    }

    error_counter = Counter()
    sentence_error_counter = Counter()
    total_samples = 0
    overall_ade_abs_sum = 0.0
    overall_ade_char_count = 0
    total_gt_sentence_count = 0
    total_pred_sentence_count = 0
    total_correct_sentence_count = 0
    total_wrong_pred_sentence_count = 0
    per_sample_records = []

    # ============================================================
    # Evaluation Loop
    # ============================================================

    with torch.no_grad():
        for i, batch in tqdm(enumerate(loader), total=len(loader)):
            batch = batch.to(device)
            current_sample_id = int(i)

            # ---------- optional filtering ----------
            if filter_crossing_ratio is not None and filter_crossing_ratio >= 0.0:
                count = count_crossing_edges_fast(
                    batch.img_bboxs.detach().cpu().numpy(),
                    batch.link_edges.detach().cpu().numpy()
                )
                if len(batch.img_bboxs) > 0 and (count / len(batch.img_bboxs)) > filter_crossing_ratio:
                    continue

            # ---------- forward ----------
            try:
                head_logits, link_logits, mask = model(
                    batch.img_bboxs,
                    batch.class_label_seq,
                    batch.batch,
                    topk=top_k
                )
            except TypeError:
                # Backward compatibility for models whose forward has no `topk` kwarg.
                head_logits, link_logits, mask = model(
                    batch.img_bboxs,
                    batch.class_label_seq,
                    batch.batch,
                )

            # batch size = 1
            h_logits = head_logits[0]
            l_logits = link_logits[0]
            m_mask   = mask[0].bool()
            
            h_pred = h_logits.sigmoid() > 0.5
            # to set
            model_h_pred = set(idx for idx in range(h_pred.size(0)) if h_pred[idx].item())

            valid_nodes = int(m_mask.sum().item())
            if valid_nodes < min_nodes_for_eval:
                continue

            if len(flops_values) < flops_samples_target:
                flops = estimate_sample_flops(forward_wrapper, batch)
                if flops is not None:
                    flops_values.append(float(flops))
                elif not flops_warned:
                    print("[WARN] FLOPS profiling unavailable for current environment/model; continue without FLOPS for this run.")
                    flops_warned = True

            bucket_id = valid_nodes // bucket_size
            bucket = bucket_metrics[bucket_id]

            # ---------- GT ----------
            gt_head_ids = set(batch.head_ids.cpu().tolist())
            gt_edges = set(tuple(e) for e in batch.link_edges.cpu().tolist())

            # ---------- Prediction ----------
            model_aux = getattr(model, "last_aux", None)
            head_ptr_logits = None
            prev_link_logits = None
            if isinstance(model_aux, dict):
                head_ptr_logits = model_aux.get("head_ptr_logits")
                if head_ptr_logits is not None and head_ptr_logits.dim() == 3:
                    head_ptr_logits = head_ptr_logits[0]
                prev_link_logits = model_aux.get("prev_link_logits")
                if prev_link_logits is not None and prev_link_logits.dim() == 3:
                    prev_link_logits = prev_link_logits[0]
                else:
                    prev_link_logits = None

            group_compat = model_aux.get("group_compat") if isinstance(model_aux, dict) else None
            if group_compat is not None and group_compat.dim() == 3:
                group_compat = group_compat[0]
            tail_logits = model_aux.get("tail_logits") if isinstance(model_aux, dict) else None
            if tail_logits is not None and tail_logits.dim() == 3:
                tail_logits = tail_logits[0]

            pred_chains, pred_edges = reconstruct_chains_from_logits(
                h_logits, l_logits,
                batch.img_bboxs,
                m_mask,
                top_k,
                head_ptr_logits=head_ptr_logits,
                head_ptr_weight=head_ptr_weight,
                group_compat=group_compat,
                prev_link_logits=prev_link_logits,
                tail_logits=tail_logits,
                decode_mode=decode_mode,
                beam_width=beam_width,
                beam_max_candidates=beam_max_candidates,
                gamma=2 if head_loss_switch else 0,
                tail_weight=2 if head_loss_switch else 0,
                group_weight=2 if head_loss_switch else 0
            )

            pred_head_ids = set(chain[0] for chain in pred_chains)
            pred_edges = set(pred_edges)

            # ---------- Head Precision / Recall / F1 ----------
            head_precision, head_recall, head_f1 = compute_head_prf(pred_head_ids, gt_head_ids)
            
            # ---------- 模型直接预测的head节点 precision / recall / f1 ----------
            model_pred_head_precision, model_pred_head_recall, model_pred_head_f1 = compute_head_prf(model_h_pred, gt_head_ids)

            # ---------- Link F1 ----------
            tp = len(pred_edges & gt_edges)
            fp = len(pred_edges - gt_edges)
            fn = len(gt_edges - pred_edges)
            link_f1 = (2 * tp) / (2 * tp + fp + fn + 1e-6)

            # ---------- Validity ----------
            valid, reason = check_chain_validity(
                pred_edges,
                pred_head_ids,
                valid_nodes
            )

            # ---------- Coverage / Prefix (multi-chain aware) ----------
            coverage, prefix_ratio, sentence_stats = multi_chain_coverage_and_prefix(
                gt_edges, pred_edges, valid_nodes
            )
            sentence_acc = float(sentence_stats["sample_exact"])
            total_gt_sentence_count += int(sentence_stats["gt_count"])
            total_pred_sentence_count += int(sentence_stats["pred_count"])
            total_correct_sentence_count += int(sentence_stats["correct_count"])

            sentence_error_stats = analyze_sentence_error_types(gt_edges, pred_edges, valid_nodes)
            total_wrong_pred_sentence_count += int(sentence_error_stats["wrong_pred_sentence_count"])
            sentence_error_counter.update(sentence_error_stats["error_counter"])

            # ---------- Sentence Clustering Metrics (per-sample) ----------
            sentence_ami, sentence_nmi, sentence_ari, sentence_purity = compute_sentence_cluster_metrics(
                gt_edges, pred_edges, valid_nodes
            )

            # ---------- Head Pointer Acc ----------
            head_pointer_acc = 0.0
            if head_ptr_logits is not None:
                ptr_logits = head_ptr_logits[:valid_nodes, :valid_nodes]
                pred_root = torch.argmax(ptr_logits, dim=-1).detach().cpu().tolist()
                gt_root = build_gt_root_index(gt_edges, valid_nodes)
                if len(gt_root) > 0:
                    correct = sum(int(p == g) for p, g in zip(pred_root, gt_root))
                    head_pointer_acc = correct / len(gt_root)

            # ---------- ADE ----------
            ade_abs_sum, ade_char_count = compute_ade_stats(gt_edges, pred_edges, valid_nodes)
            ade = ade_abs_sum / max(ade_char_count, 1)

            # ---------- record ----------
            bucket["count"] += 1
            bucket["sentence_acc"].append(sentence_acc)
            bucket["valid_chain"].append(float(valid))
            bucket["head_precision"].append(head_precision)
            bucket["head_recall"].append(head_recall)
            bucket["head_f1"].append(head_f1)
            bucket["link_f1"].append(link_f1)
            bucket["sentence_ami"].append(sentence_ami)
            bucket["sentence_nmi"].append(sentence_nmi)
            bucket["sentence_ari"].append(sentence_ari)
            bucket["sentence_purity"].append(sentence_purity)
            bucket["coverage"].append(coverage)
            bucket["prefix_ratio"].append(prefix_ratio)
            bucket["head_pointer_acc"].append(head_pointer_acc)
            bucket["ade"].append(ade)

            overall["sentence_acc"].append(sentence_acc)
            overall["valid_chain"].append(float(valid))
            overall["head_precision"].append(head_precision)
            overall["head_recall"].append(head_recall)
            overall["head_f1"].append(head_f1)
            overall["link_f1"].append(link_f1)
            overall["sentence_ami"].append(sentence_ami)
            overall["sentence_nmi"].append(sentence_nmi)
            overall["sentence_ari"].append(sentence_ari)
            overall["sentence_purity"].append(sentence_purity)
            overall["coverage"].append(coverage)
            overall["prefix_ratio"].append(prefix_ratio)
            overall["head_pointer_acc"].append(head_pointer_acc)
            overall["ade"].append(ade)
            
            overall["model_head_precision"].append(model_pred_head_precision)
            overall["model_head_recall"].append(model_pred_head_recall)
            overall["model_head_f1"].append(model_pred_head_f1)

            overall_ade_abs_sum += ade_abs_sum
            overall_ade_char_count += ade_char_count

            # per-sample record for later 4-bin exact stats
            per_sample_records.append({
                "nodes": valid_nodes,
                "gt_sent": int(sentence_stats.get("gt_count", 0)),
                "pred_sent": int(sentence_stats.get("pred_count", 0)),
                "correct_sent": int(sentence_stats.get("correct_count", 0)),
                "coverage": float(coverage),
                "head_p": float(head_precision),
                "head_r": float(head_recall),
                "prefix": float(prefix_ratio),
                "ade": float(ade),
                "model_head_f1": float(model_pred_head_f1),
            })

            if not valid:
                error_counter[reason] += 1

            # ---------- Visualization ----------
            if show_plot:
                visualize_single_sample(
                    batch,
                    pred_edges,
                    pred_head_ids,
                    encoder,
                    i,
                    output_folder,
                    title=f"Sample {i} | Nodes={valid_nodes} | Valid={valid}"
                )

            total_samples += 1

    # ============================================================
    # Summary
    # ============================================================

    dataset_ade = 0.0
    if overall_ade_char_count > 0:
        dataset_ade = float(overall_ade_abs_sum / overall_ade_char_count)

    sentence_precision = total_correct_sentence_count / (total_pred_sentence_count + 1e-6)
    sentence_recall = total_correct_sentence_count / (total_gt_sentence_count + 1e-6)
    sentence_f1 = (2 * sentence_precision * sentence_recall) / (sentence_precision + sentence_recall + 1e-6)
    sentence_error_total = int(total_wrong_pred_sentence_count)
    sentence_error_types = {
        "order_inversion": int(sentence_error_counter.get("order_inversion", 0)),
        "cross_sentence_confusion": int(sentence_error_counter.get("cross_sentence_confusion", 0)),
        "premature_termination": int(sentence_error_counter.get("premature_termination", 0)),
        "start_later": int(sentence_error_counter.get("start_later", 0)),
        "subset": int(sentence_error_counter.get("subset", 0)),
        "in_sentence_noncontiguous": int(sentence_error_counter.get("in_sentence_noncontiguous", 0)),
        "overlong_ordered": int(sentence_error_counter.get("overlong_ordered", 0)),
        "overlong_mixed": int(sentence_error_counter.get("overlong_mixed", 0)),
        "other": int(sentence_error_counter.get("other", 0)),
    }
    sentence_error_type_ratios = {
        key: (value / (sentence_error_total + 1e-6))
        for key, value in sentence_error_types.items()
    }

    summary = {
        "total_samples": int(total_samples),
        "sentence_precision": float(sentence_precision),
        "sentence_recall": float(sentence_recall),
        "sentence_f1": float(sentence_f1),
        "gt_sentence_count": int(total_gt_sentence_count),
        "pred_sentence_count": int(total_pred_sentence_count),
        "correct_sentence_count": int(total_correct_sentence_count),
        "valid_chain_rate": safe_mean(overall["valid_chain"]),
        "Valid Forest Rate": safe_mean(overall["valid_chain"]),
        "head_precision": safe_mean(overall["head_precision"]),
        "head_recall": safe_mean(overall["head_recall"]),
        "head_f1": safe_mean(overall["head_f1"]),
        "link_f1": safe_mean(overall["link_f1"]),
        "sentence_ami": safe_mean(overall["sentence_ami"]),
        "sentence_nmi": safe_mean(overall["sentence_nmi"]),
        "sentence_ari": safe_mean(overall["sentence_ari"]),
        "sentence_purity": safe_mean(overall["sentence_purity"]),
        "coverage": safe_mean(overall["coverage"]),
        "prefix_ratio": safe_mean(overall["prefix_ratio"]),
        "head_pointer_acc": safe_mean(overall["head_pointer_acc"]),
        "head_precision_exact_corr": safe_corrcoef(overall["head_precision"], overall["sentence_acc"]),
        "head_recall_exact_corr": safe_corrcoef(overall["head_recall"], overall["sentence_acc"]),
        "ade": dataset_ade,
        "model_head_precision": safe_mean(overall["model_head_precision"]),
        "model_head_recall": safe_mean(overall["model_head_recall"]),
        "model_head_f1": safe_mean(overall["model_head_f1"]),
        "wrong_pred_sentence_count": int(sentence_error_total),
        "error_type_breakdown": {
            "counts": sentence_error_types,
            "ratios_over_wrong_pred_sentences": sentence_error_type_ratios,
        },
        "parameter_number": int(parameter_number),
        "flops": safe_mean(flops_values),
        "flops_samples": int(len(flops_values)),
        "error_breakdown": dict(error_counter),
    }

    print("\n" + "=" * 70)
    print(f"Overall ({total_samples} samples)")
    print(
        f"Sentence P/R/F1:      {summary['sentence_precision'] * 100:.2f}% / "
        f"{summary['sentence_recall'] * 100:.2f}% / "
        f"{summary['sentence_f1'] * 100:.2f}%"
    )
    print(
        f"Sentence Count (GT/Pred/Correct): "
        f"{summary['gt_sentence_count']} / "
        f"{summary['pred_sentence_count']} / "
        f"{summary['correct_sentence_count']}"
    )
    print(f"Valid Forest Rate:     {summary['Valid Forest Rate'] * 100:.2f}%")
    print(f"Head Precision:       {summary['head_precision'] * 100:.2f}%")
    print(f"Head Recall:          {summary['head_recall'] * 100:.2f}%")
    print(f"Head F1:              {summary['head_f1'] * 100:.2f}%")
    print(f"Link F1:              {summary['link_f1'] * 100:.2f}%")
    print(f"Sentence AMI:         {summary['sentence_ami']:.4f}")
    print(f"Sentence NMI:         {summary['sentence_nmi']:.4f}")
    print(f"Sentence ARI:         {summary['sentence_ari']:.4f}")
    print(f"Sentence Purity:      {summary['sentence_purity']:.4f}")
    print(f"Coverage:             {summary['coverage'] * 100:.2f}%")
    print(f"Prefix Ratio:         {summary['prefix_ratio'] * 100:.2f}%")
    print(f"Head Pointer Acc:     {summary['head_pointer_acc'] * 100:.2f}%")
    print(f"Corr(Head Precision, Exact): {summary['head_precision_exact_corr']:+.4f}")
    print(f"Corr(Head Recall, Exact):    {summary['head_recall_exact_corr']:+.4f}")
    print(f"ADE (avg |p_i-q_i|):  {summary['ade']:.4f}")
    print(f"Model Pred Head Precision: {summary['model_head_precision'] * 100:.2f}%")
    print(f"Model Pred Head Recall:    {summary['model_head_recall'] * 100:.2f}%")
    print(f"Model Pred Head F1:        {summary['model_head_f1'] * 100:.2f}%")
    print(f"Wrong Pred Sentences:     {summary['wrong_pred_sentence_count']}")
    print("Sentence Error Types:")
    for key in ["order_inversion", "cross_sentence_confusion", "premature_termination", "start_later", "subset", "in_sentence_noncontiguous", "overlong_ordered", "overlong_mixed", "other"]:
        count = sentence_error_types.get(key, 0)
        ratio = sentence_error_type_ratios.get(key, 0.0)
        print(f"  {key:25s}: {count:5d}  ({ratio * 100:.2f}%)")
    print(f"Parameter Number:     {summary['parameter_number']}")
    print(f"FLOPS (avg/sample):   {summary['flops']:.2f}  (n={summary['flops_samples']})")
    print("=" * 70)

    print("\nError Breakdown:")
    for k, v in error_counter.most_common():
        print(f"  {k:25s}: {v}")
    print("\nBucket-wise Performance:")
    # Recompute bucket-wise sentence precision/recall/f1 and other metrics using per-sample records
    for bid in sorted(bucket_metrics.keys()):
        b = bucket_metrics[bid]
        if b["count"] == 0:
            continue
        low = bid * bucket_size
        high = low + bucket_size - 1

        # aggregate sentence counts from per_sample_records for exact precision/recall
        gt_total = 0
        pred_total = 0
        corr_total = 0
        model_head_f1_list = []
        for rec in per_sample_records:
            rec_bid = rec.get("nodes", 0) // bucket_size if bucket_size and bucket_size>0 else 0
            if rec_bid != bid:
                continue
            gt_total += rec.get("gt_sent", 0)
            pred_total += rec.get("pred_sent", 0)
            corr_total += rec.get("correct_sent", 0)
            if "model_head_f1" in rec:
                model_head_f1_list.append(rec.get("model_head_f1", 0.0))

        sent_p = corr_total / (pred_total + 1e-6)
        sent_r = corr_total / (gt_total + 1e-6)
        sent_f = (2 * sent_p * sent_r) / (sent_p + sent_r + 1e-6)

        coverage = float(np.mean(b['coverage']) if b.get('coverage') else 0.0)
        head_p = float(np.mean(b['head_precision']) if b.get('head_precision') else 0.0)
        head_r = float(np.mean(b['head_recall']) if b.get('head_recall') else 0.0)
        prefix = float(np.mean(b['prefix_ratio']) if b.get('prefix_ratio') else 0.0)
        ade_v = float(np.mean(b['ade']) if b.get('ade') else 0.0)
        model_head_f1 = float(np.mean(model_head_f1_list) if model_head_f1_list else 0.0)

        print(f"[Nodes {low:2d}-{high:2d}]  N={b['count']:4d} | "
              f"Sentence P/R/F1: {sent_p*100:5.1f}/{sent_r*100:5.1f}/{sent_f*100:5.1f} | "
              f"Coverage: {coverage*100:5.1f}% | "
              f"Head P/R: {head_p*100:5.1f}/{head_r*100:5.1f} | "
              f"Prefix: {prefix*100:5.1f}% | "
              f"ADE: {ade_v:5.3f} | ModelHeadF1: {model_head_f1*100:5.1f}")

    # ============================================================
    # Fixed 4 bins report (user requested): [0-5], [6-10], [11-20], [21+]
    # ============================================================
    from collections import defaultdict
    bin_defs = [ (0,5), (6,10), (11, 10**9) ]
    four_bins = defaultdict(lambda: {
        "count": 0,
        "gt_sent": 0,
        "pred_sent": 0,
        "correct_sent": 0,
        "coverage": [],
        "head_p": [],
        "head_r": [],
        "prefix": [],
        "ade": [],
        "model_head_f1": [],
    })

    # also track which small buckets contributed to each four-bin and the actual node counts
    for rec in per_sample_records:
        n = rec["nodes"]
        b_id = n // bucket_size if bucket_size and bucket_size > 0 else 0
        for lo, hi in bin_defs:
            if lo <= n <= hi:
                key = f"{lo}-{hi if hi<10**9 else 'infty'}"
                fb = four_bins[key]
                fb["count"] += 1
                fb["gt_sent"] += rec.get("gt_sent", 0)
                fb["pred_sent"] += rec.get("pred_sent", 0)
                fb["correct_sent"] += rec.get("correct_sent", 0)
                fb["coverage"].append(rec.get("coverage", 0.0))
                fb["head_p"].append(rec.get("head_p", 0.0))
                fb["head_r"].append(rec.get("head_r", 0.0))
                fb["prefix"].append(rec.get("prefix", 0.0))
                fb["ade"].append(rec.get("ade", 0.0))
                fb["model_head_f1"].append(rec.get("model_head_f1", 0.0))
                fb.setdefault("nodes_list", []).append(n)
                fb.setdefault("source_bucket_ids", set()).add(int(b_id))
                break

    # Print the four-bin lines in the requested format
    print("\nFixed 4-bin Performance:")
    evals_dir = output_folder or "evals"
    import os, json, datetime
    os.makedirs(evals_dir, exist_ok=True)
    run_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_summary = {"bins": {}, "summary": summary}

    for (lo, hi) in bin_defs:
        key = f"{lo}-{hi if hi<10**9 else 'infty'}"
        fb = four_bins.get(key, None)
        if fb is None or fb["count"] == 0:
            line = f"N= 0 | Sentence P/R/F1: 0/0/0 | Coverage: 0 | P= 0 | R= 0 | Prefix= 0 | ADE=0 |  Model Pred Head F1: 0 |"
            print(line)
            run_summary["bins"][key] = {
                "N": 0
            }
            continue

        N = fb["count"]
        gt = fb.get("gt_sent", 0)
        pred = fb.get("pred_sent", 0)
        corr = fb.get("correct_sent", 0)
        sent_p = corr / (pred + 1e-6)
        sent_r = corr / (gt + 1e-6)
        sent_f = (2 * sent_p * sent_r) / (sent_p + sent_r + 1e-6)
        coverage = float(np.mean(fb["coverage"]) if fb["coverage"] else 0.0)
        head_p = float(np.mean(fb["head_p"]) if fb["head_p"] else 0.0)
        head_r = float(np.mean(fb["head_r"]) if fb["head_r"] else 0.0)
        prefix = float(np.mean(fb["prefix"]) if fb["prefix"] else 0.0)
        ade_v = float(np.mean(fb["ade"]) if fb["ade"] else 0.0)
        model_head_f1 = float(np.mean(fb["model_head_f1"]) if fb["model_head_f1"] else 0.0)
        # actual observed node-range and source small-buckets
        nodes_list = fb.get("nodes_list", [])
        min_n = int(min(nodes_list)) if nodes_list else lo
        max_n = int(max(nodes_list)) if nodes_list else hi if hi < 10**9 else (min_n)
        source_bucket_ids = sorted(list(fb.get("source_bucket_ids", [])))
        source_buckets = [f"{bid*bucket_size}-{bid*bucket_size + bucket_size - 1}" for bid in source_bucket_ids] if bucket_size and bucket_size>0 else []
        line = (
            f"Range: {min_n}-{max_n} | N= {N} | Sentence P/R/F1: {sent_p*100:.2f}/{sent_r*100:.2f}/{sent_f*100:.2f} | "
            f"Coverage: {coverage*100:.2f} | P= {head_p*100:.2f} | R= {head_r*100:.2f} | "
            f"Prefix= {prefix*100:.2f} | ADE={ade_v:.3f} |  Model Pred Head F1: {model_head_f1*100:.2f} |"
        )
        print(line)
        run_summary["bins"][key] = {
            "N": N,
            "sentence_p": sent_p,
            "sentence_r": sent_r,
            "sentence_f": sent_f,
            "coverage": coverage,
            "head_p": head_p,
            "head_r": head_r,
            "prefix": prefix,
            "ade": ade_v,
            "model_head_f1": model_head_f1,
            "observed_node_range": [min_n, max_n],
            "source_buckets": source_buckets,
        }

    # Save per-run JSON and human-readable text
    run_json = os.path.join(evals_dir, f"eval_run_{run_ts}.json")
    run_txt = os.path.join(evals_dir, f"eval_run_{run_ts}.txt")
    with open(run_json, "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)
    with open(run_txt, "w", encoding="utf-8") as f:
        f.write("Fixed 4-bin Performance\n")
        for k, v in run_summary["bins"].items():
            f.write(f"{k}: {v}\n")

    # Maintain best summary (by sentence_f1)
    best_json = os.path.join(evals_dir, "best_summary.json")
    best_txt = os.path.join(evals_dir, "best_summary.txt")
    best_saved = None
    if os.path.exists(best_json):
        try:
            with open(best_json, "r", encoding="utf-8") as f:
                best_saved = json.load(f)
        except Exception:
            best_saved = None

    current_score = summary.get("sentence_f1", 0.0)
    best_score = best_saved.get("summary", {}).get("sentence_f1", -1.0) if isinstance(best_saved, dict) else -1.0
    if current_score >= best_score:
        # overwrite best
        with open(best_json, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "bins": run_summary.get("bins", {})}, f, indent=2)
        with open(best_txt, "w", encoding="utf-8") as f:
            f.write(f"Best eval at {run_ts}\n")
            for k, v in run_summary["bins"].items():
                f.write(f"{k}: {v}\n")

    return summary


if __name__ == "__main__":
    from modelv3 import OBIMDGraphModel
    from utils.dataset import getLoader
    data_path = "/workspace/pc_pred/data/data.json"
    dataloader, encoder = getLoader(
        json_path=data_path, 
        batch_size=1, 
        shuffle=False, 
        num_workers=1, 
        mode="test", 
        seed=42)
    
    model = OBIMDGraphModel(num_classes=len(encoder.class_to_idx), num_layers=8, nhead=16)
    model.load_state_dict(torch.load("checkpoint_update_3/model_100.pth"))
    model.eval()
    print("loaded")


    # --- 运行代码 ---
    device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
    import os
    output_folder = "output7"
    os.makedirs(output_folder, exist_ok=True)
    model.to(device)
    evaluate_and_visualize_full(model, dataloader, encoder, device, 5, output_folder, show_plot=False)