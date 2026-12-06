import json
import torch
import numpy as np
import math
from typing import List, Dict, Any, Optional
from torch.utils.data import Sampler
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
import random

from .seed import worker_init_fn

# 1. 自定义 Data 类
# 必须继承 PyG 的 Data 类并重写 __inc__
# 这样 DataLoader 在 batching 时才知道如何偏移索引
class OracleData(Data):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __inc__(self, key, value, *args, **kwargs):
        # 告诉 PyG，当合并 batch 时，这些字段里面的值是节点索引，
        # 需要加上之前图的节点总数 (self.num_nodes)
        if key == 'head_ids':
            return self.num_nodes
        if key == 'link_edges':
            return self.num_nodes
        # 默认行为
        return super().__inc__(key, value, *args, **kwargs)

# 2. 简单的标签编码器 (你可以根据实际情况替换为更复杂的 vocab)
class LabelEncoder:
    def __init__(self):
        self.class_to_idx = {"<UNK>": 0}
        self.idx_to_class = {0: "<UNK>"}
        self.count = 1
    
    def get_unk(self):
        return self.class_to_idx["<UNK>"]

    def encode(self, label: str, allow_new: bool = True):
        if label is None:
            return self.get_unk()
        if label not in self.class_to_idx:
            if not allow_new:
                return self.get_unk()
            self.class_to_idx[label] = self.count
            self.idx_to_class[self.count] = label
            self.count += 1
        return self.class_to_idx[label]


def _count_valid_nodes(item: Dict[str, Any]) -> int:
    groups = item.get("RecordUtilSentenceGroupVoList", [])
    total = 0
    for group in groups:
        chars = group.get("RecordUtilOracleCharVoList", [])
        valid_chars = [
            c for c in chars if c.get("SeatFont", 0) == 0 or c.get("Label") is not None
        ]
        total += len(valid_chars)
    return int(total)


class NodeBudgetBatchSampler(Sampler[List[int]]):
    """Build batches by node-count budget while keeping sample-level randomness."""

    def __init__(
        self,
        node_counts: List[int],
        max_nodes_per_batch: int,
        max_samples_per_batch: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_oversize_samples: bool = False,
    ):
        if max_nodes_per_batch <= 0:
            raise ValueError("max_nodes_per_batch must be > 0")

        self.node_counts = [int(max(0, n)) for n in node_counts]
        self.max_nodes_per_batch = int(max_nodes_per_batch)
        self.max_samples_per_batch = (
            int(max_samples_per_batch) if max_samples_per_batch is not None else None
        )
        if self.max_samples_per_batch is not None and self.max_samples_per_batch <= 0:
            raise ValueError("max_samples_per_batch must be > 0 when provided")

        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        self.drop_oversize_samples = bool(drop_oversize_samples)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        indices = list(range(len(self.node_counts)))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(indices)

        batch: List[int] = []
        batch_nodes = 0

        for idx in indices:
            n_nodes = self.node_counts[idx]

            if n_nodes > self.max_nodes_per_batch:
                if self.drop_oversize_samples:
                    continue
                if batch:
                    yield batch
                    batch = []
                    batch_nodes = 0
                yield [idx]
                continue

            would_exceed_nodes = batch_nodes + n_nodes > self.max_nodes_per_batch
            would_exceed_samples = (
                self.max_samples_per_batch is not None
                and len(batch) >= self.max_samples_per_batch
            )

            if batch and (would_exceed_nodes or would_exceed_samples):
                yield batch
                batch = []
                batch_nodes = 0

            batch.append(idx)
            batch_nodes += n_nodes

        if batch:
            yield batch

    def __len__(self):
        # Conservative estimate; exact value depends on shuffle order.
        if not self.node_counts:
            return 0

        approx = 0
        cur_nodes = 0
        cur_samples = 0
        for n_nodes in self.node_counts:
            if n_nodes > self.max_nodes_per_batch:
                if not self.drop_oversize_samples:
                    approx += 1
                continue

            exceed_nodes = cur_nodes + n_nodes > self.max_nodes_per_batch
            exceed_samples = (
                self.max_samples_per_batch is not None
                and cur_samples >= self.max_samples_per_batch
            )
            if cur_samples > 0 and (exceed_nodes or exceed_samples):
                approx += 1
                cur_nodes = 0
                cur_samples = 0

            cur_nodes += n_nodes
            cur_samples += 1

        if cur_samples > 0:
            approx += 1
        return approx

# 3. 数据集类
class OBIMDGraphDataset(Dataset):
    def __init__(self, json_data: List[Dict], train = False, label_encoder: LabelEncoder = None, transform=None, pre_transform=None):
        """
        Args:
            json_data: 加载好的 json list 数据
            label_encoder: 这是一个用于将字符串标签转换为 ID 的类
        """
        super().__init__(None, transform, pre_transform)
        self.raw_data = json_data
        self.train = train
        
        if label_encoder is None:
            self.label_encoder = LabelEncoder()
            # 预先构建 vocab, 确保训练集和测试集使用同一套标签 ID
            for img_data in self.raw_data:
                groups = img_data.get("RecordUtilSentenceGroupVoList", [])
                for group in groups:
                    chars = group.get("RecordUtilOracleCharVoList", [])
                    for char in chars:
                        if char.get("SeatFont", 0) != 0 and char.get("Label") is not None:
                            # 占位符 如果有标签 则加入到 vocab 种
                            self.label_encoder.encode(char.get("Label"), allow_new=True)
                        else:
                            self.label_encoder.encode(char.get("Label"), allow_new=True)
        else:
            self.label_encoder = label_encoder

    def _augment_boxes(self, img_bboxs: torch.Tensor) -> torch.Tensor:
        if img_bboxs.numel() == 0:
            return img_bboxs

        out = img_bboxs.clone()

        # Random rotation around sample center.
        angle_deg = random.uniform(-30.0, 30.0)
        theta = math.radians(angle_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        cx = out[:, 0]
        cy = out[:, 1]
        center_x = cx.mean()
        center_y = cy.mean()

        dx = cx - center_x
        dy = cy - center_y
        out[:, 0] = center_x + cos_t * dx - sin_t * dy
        out[:, 1] = center_y + sin_t * dx + cos_t * dy

        # Random horizontal flip within current sample range.
        if random.random() < 0.5:
            out[:, 0] = 1.0 - out[:, 0]

        return out

    def len(self):
        return len(self.raw_data)

    def get(self, idx):
        item = self.raw_data[idx]
        filename = item["Facsimile"].split('/')[-1]  # 获取文件名部分
        
        # --- 1. 收集所有有效节点 (Nodes) ---
        all_nodes = [] # 存储 (char_obj, original_group_index)
        
        groups = item.get("RecordUtilSentenceGroupVoList", [])
        
        # 临时存储每个 Group 解析后的节点列表，用于构建关系
        group_nodes_indices = [] 
        
        current_node_idx = 0
        
        for group in groups:
            # 用于分组的字符，不需要指向任何节点，里面的每一个字符自己当成一个字符即可
            if group["GroupCategory"].startswith("OracleSequence"):
                seq_chars = group.get("RecordUtilOracleCharVoList", [])
                valid_chars = [c for c in seq_chars if c.get("SeatFont", 0) == 0 or c.get("Label") is not None]
                valid_chars = [[char] for char in valid_chars]
            else:
                # 获取该组内的字符
                chars = group.get("RecordUtilOracleCharVoList", [])
                # 过滤 SeatFont != 0 (占位符) and Label is None (无标签) 的字符
                valid_chars = [c for c in chars if c.get("SeatFont", 0) == 0 or c.get("Label") is not None]
                valid_chars = [valid_chars]
            valid_chars_group = valid_chars
            
            for valid_chars in valid_chars_group:
                # 根据 OrderNumber 排序
                valid_chars.sort(key=lambda x: x.get("OrderNumber", 0))
                
                # 记录该组对应的全局节点索引范围
                if len(valid_chars) > 0:
                    indices = list(range(current_node_idx, current_node_idx + len(valid_chars)))
                    group_nodes_indices.append(indices)
                    
                    for char in valid_chars:
                        all_nodes.append(char)
                    
                    current_node_idx += len(valid_chars)

        num_nodes = len(all_nodes)
        
        # 如果图片没有有效节点，返回空图或跳过 (这里返回空图结构防止报错)
        if num_nodes == 0:
            return OracleData(
                num_nodes=0,
                img_bboxs=torch.zeros((0, 4), dtype=torch.float),
                img_bboxs_noaug=torch.zeros((0, 4), dtype=torch.float),
                img_bboxs_noaug_px=torch.zeros((0, 4), dtype=torch.float),
                class_label_seq=torch.zeros((0), dtype=torch.long),
                head_ids=torch.zeros((0), dtype=torch.long),
                link_edges=torch.zeros((0, 2), dtype=torch.long)
            )

        # --- 2. 构建特征 (Features) ---
        # img_bboxs: [S, 4] (cx, cy, w, h)
        # class_label_seq: [S]
        
        bboxes = []
        bboxes_noaug_px = []
        labels = []
        mean_w = []
        mean_h = []
        mean_h_noaug = []

        min_x = []
        min_y = []
        min_x_noaug = []
        min_y_noaug = []

        for char in all_nodes:
            # 解析坐标 "x,y,w,h" (x,y 是左上角)
            pos_str = char.get("Position", "0,0,0,0")
            x0, y0, w0, h0 = map(float, pos_str.split(','))

            # Keep un-augmented bbox in pixel space for debug visualization.
            cx0 = x0 + w0 / 2.0
            cy0 = y0 + h0 / 2.0
            bboxes_noaug_px.append([cx0, cy0, w0, h0])
            mean_h_noaug.append(h0)
            min_x_noaug.append(x0)
            min_y_noaug.append(y0)

            x, y, w, h = x0, y0, w0, h0
            
            # 转换为中心点坐标 cx, cy, w, h
            # 随机偏移几个像素质
            if self.train:
                x = x + random.randint(0, 5)
                y = y + random.randint(0, 5)
                w = w + random.randint(0, 5)
                h = h + random.randint(0, 5)

            cx = x + w / 2.0
            cy = y + h / 2.0
            bboxes.append([cx, cy, w, h])
            mean_w.append(w)
            mean_h.append(h)
            min_x.append(x)
            min_y.append(y)
            
            # 解析标签
            lbl_str = char.get("Label")
            # Keep vocab fixed at loader construction time; unseen labels fallback to UNK.
            lb = self.label_encoder.encode(lbl_str, allow_new=False)
            if self.train:
                lb = lb if random.randint(0, 10) > 2 else self.label_encoder.get_unk()
            labels.append(lb)
            
        img_bboxs = torch.tensor(bboxes, dtype=torch.float)
        img_bboxs_noaug_px = torch.tensor(bboxes_noaug_px, dtype=torch.float)
        mean_w = (sum(mean_w) / len(mean_w))
        mean_h = (sum(mean_h) / len(mean_h))
        mean_h_noaug = (sum(mean_h_noaug) / len(mean_h_noaug))
        # scale = max(mean_w, mean_h)
        img_bboxs[:, 0] = (img_bboxs[:, 0] - min(min_x)) / mean_h
        img_bboxs[:, 1] = (img_bboxs[:, 1] - min(min_y)) / mean_h
        img_bboxs[:, 2] = img_bboxs[:, 2] / mean_h
        img_bboxs[:, 3] = img_bboxs[:, 3] / mean_h

        img_bboxs_noaug = img_bboxs_noaug_px.clone()
        img_bboxs_noaug[:, 0] = (img_bboxs_noaug[:, 0] - min(min_x_noaug)) / mean_h_noaug
        img_bboxs_noaug[:, 1] = (img_bboxs_noaug[:, 1] - min(min_y_noaug)) / mean_h_noaug
        img_bboxs_noaug[:, 2] = img_bboxs_noaug[:, 2] / mean_h_noaug
        img_bboxs_noaug[:, 3] = img_bboxs_noaug[:, 3] / mean_h_noaug

        if self.train:
            img_bboxs = self._augment_boxes(img_bboxs)

        class_label_seq = torch.tensor(labels, dtype=torch.long)
        
        # --- 3. 构建标签 (Labels) ---
        # head_ids: 每个子链表的头节点索引
        # link_edges: 有向图的边 [u, v] 表示 u -> v
        
        head_ids_list = []
        link_edges_list = []
        
        for indices in group_nodes_indices:
            # indices 是该组在全局 all_nodes 中的索引列表，且已经按 OrderNumber 排好序
            if not indices:
                continue
                
            # 第一个是 Head
            head_ids_list.append(indices[0])
            
            # 构建链表关系: 0->1, 1->2, ...
            for i in range(len(indices) - 1):
                u = indices[i]
                v = indices[i+1]
                link_edges_list.append([u, v])
            
            # 注意：最后一个节点指向 End。
            # 在 PyG Batch 中通常只存储存在的边。
            # 你的需求中提到了 [-1, -1] 或 [k, -1]。
            # 建议的做法是：只存储有效的 [u, v] 边。
            # 如果模型需要预测 End，可以视为没有出边的节点即为 End，或者添加自环。
            # 这里为了 Batch 索引偏移的安全，我们只存储有效的 Point-to-Point 边。
            # 这里的 link_edges 相当于你描述中的 link_ids 的有效部分。
        
        head_ids = torch.tensor(head_ids_list, dtype=torch.long)
        
        if len(link_edges_list) > 0:
            link_edges = torch.tensor(link_edges_list, dtype=torch.long)
        else:
            link_edges = torch.zeros((0, 2), dtype=torch.long)
        

        if num_nodes > 1:
            # --- 1. 生成随机 permutation ---
            perm = torch.randperm(num_nodes)
            
            # --- 2. 构建 old_idx -> new_idx 的映射 ---
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(num_nodes, device=perm.device)
            
            # --- 3. 打散节点特征 ---
            img_bboxs = img_bboxs[perm]
            img_bboxs_noaug = img_bboxs_noaug[perm]
            img_bboxs_noaug_px = img_bboxs_noaug_px[perm]
            class_label_seq = class_label_seq[perm]
            
            # --- 4. 更新 head_ids ---
            head_ids = inv_perm[head_ids]
            
            # --- 5. 更新 link_edges ---
            if link_edges.numel() > 0:
                link_edges = inv_perm[link_edges]

        # --- 4. 封装成 PyG Data ---
        data = OracleData(
            x=img_bboxs, # PyG 习惯用 x 表示节点特征，这里作为 bbox
            
            # Input Infos
            img_bboxs=img_bboxs,       # [S, 4]
            img_bboxs_noaug=img_bboxs_noaug,  # [S, 4], normalized no-augmentation bbox
            img_bboxs_noaug_px=img_bboxs_noaug_px,  # [S, 4], pixel-space no-augmentation bbox
            class_label_seq=class_label_seq, # [S]
            
            # Labels
            head_ids=head_ids,         # [Num_Heads]
            link_edges=link_edges,     # [Num_Edges, 2] -> 此处完全替代你描述的 link_ids，更符合图神经网络格式
            
            # Meta
            num_nodes=num_nodes,
            
            # file name
            filename=filename
        )
        
        return data

def load_split(json_path: str, split_path: str):
    """Load a frozen split and map page ids to row indices.

    The split file is ``{"train": [page_id, ...], "test": [page_id, ...]}`` where
    ``page_id`` is the stable ``Rubbing`` field of each page. Ids are used instead
    of row indices so that re-sorting the raw json cannot silently change the split.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)

    test_key = "test" if "test" in split else "val"
    id_to_index = {item["Rubbing"]: i for i, item in enumerate(data_list)}
    missing = [pid for pid in split["train"] + split[test_key] if pid not in id_to_index]
    if missing:
        raise KeyError(f"{len(missing)} split ids not found in {json_path}, e.g. {missing[:3]}")

    return (
        data_list,
        [id_to_index[pid] for pid in split["train"]],
        [id_to_index[pid] for pid in split[test_key]],
    )


def getLoader(json_path: str,
              batch_size: int,
              shuffle: bool,
              num_workers: int,
              mode: str,
              seed: int,
              split_path: Optional[str] = None,
              test_size: float = 0.1,
              resplit_train_size: Optional[float] = None,
              max_nodes_per_batch: Optional[int] = 700,
              drop_oversize_samples: bool = False):
    if split_path is None:
        raise ValueError(
            "split_path is required: splits are frozen files under datas/splits/ "
            "(see scripts/make_split.py), never re-drawn at runtime"
        )

    # 1. 读取数据与冻结划分
    data_list, train_idx, test_idx = load_split(json_path, split_path)

    train_json = [data_list[int(i)] for i in train_idx]
    test_json = [data_list[int(i)] for i in test_idx]
    train_node_counts = [_count_valid_nodes(item) for item in train_json]
    test_node_counts = [_count_valid_nodes(item) for item in test_json]

    if resplit_train_size is not None and 0 < resplit_train_size < 1.0:
        # Train on a smaller subset of the frozen training split (used only for
        # reduced-budget runs; the test split stays untouched).
        sub_train_idx, _ = train_test_split(
            np.arange(len(train_json)),
            test_size=1 - resplit_train_size,
            random_state=seed,
            shuffle=True,
        )
        train_json = [train_json[int(i)] for i in sub_train_idx]
        train_node_counts = [train_node_counts[int(i)] for i in sub_train_idx]

    train_dataset = OBIMDGraphDataset(train_json, train=True, label_encoder=None)
    
    encoder = train_dataset.label_encoder
    if mode == "train":
        split_data = train_dataset
        split_node_counts = train_node_counts
        shuffle_flag = shuffle if shuffle is not None else True
    elif mode == "test":
        
        test_dataset = OBIMDGraphDataset(test_json, train=False, label_encoder=encoder)
        
        split_data = test_dataset
        split_node_counts = test_node_counts
        shuffle_flag = shuffle if shuffle is not None else False
    else:
        raise ValueError(f"Unknown mode: {mode}")


    # 3. 实例化 DataLoader
    # PyG 的 DataLoader 会自动处理 Batch 合并，并调用 OracleData.__inc__ 处理索引偏移
    if max_nodes_per_batch is not None and int(max_nodes_per_batch) > 0:
        dynamic_sampler = NodeBudgetBatchSampler(
            node_counts=split_node_counts,
            max_nodes_per_batch=int(max_nodes_per_batch),
            max_samples_per_batch=int(batch_size),
            shuffle=shuffle_flag,
            seed=seed,
            drop_oversize_samples=drop_oversize_samples,
        )
        loader = DataLoader(
            split_data,
            batch_sampler=dynamic_sampler,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=worker_init_fn,
        )
    else:
        loader = DataLoader(
            split_data,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=worker_init_fn,
        )
    
    return loader, encoder
