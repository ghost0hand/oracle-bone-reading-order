from dataclasses import dataclass
import torch
from .dataset import OracleData
import random
import torch

@dataclass
class SentenceBlock:
    x: torch.Tensor              # [n, 4] 归一化 bbox (cx, cy, w, h)
    labels: torch.Tensor         # [n]
    head_ids: torch.Tensor       # [1]
    link_edges: torch.Tensor     # [m, 2]
    num_nodes: int
    width: float                 # block bbox 宽
    height: float                # block bbox 高


import random

class GapSampler:
    def __init__(
        self,
        vertical_gap_range=(0.5, 1.5),
        horizontal_gap_range=(0.5, 1.5)
    ):
        self.vmin, self.vmax = vertical_gap_range
        self.hmin, self.hmax = horizontal_gap_range

    def sample_vertical_gap(self):
        return random.uniform(self.vmin, self.vmax)

    def sample_horizontal_gap(self):
        return random.uniform(self.hmin, self.hmax)


class SentenceBank:
    def __init__(self):
        self.blocks = []

    def build_from_dataset(self, dataset):
        """
        dataset: OBIMDGraphDataset
        """
        for item in dataset.raw_data:
            groups = item.get("RecordUtilSentenceGroupVoList", [])
            for group in groups:
                chars = [
                    c for c in group.get("RecordUtilOracleCharVoList", [])
                    if c.get("SeatFont", 0) == 0
                ]

                # 丢弃单字句
                if len(chars) <= 1:
                    continue

                block = self._build_block(chars, dataset)
                if block is not None:
                    self.blocks.append(block)

    def _build_block(self, chars, dataset):
        # 排序
        chars = sorted(chars, key=lambda x: x.get("OrderNumber", 0))

        bboxes = []
        labels = []

        min_x, min_y = 1e9, 1e9
        max_x, max_y = -1e9, -1e9

        mean_h = []

        for char in chars:
            x, y, w, h = map(float, char.get("Position", "0,0,0,0").split(','))
            cx = x + w / 2
            cy = y + h / 2

            bboxes.append([cx, cy, w, h])
            labels.append(dataset.label_encoder.encode(char.get("Label")))

            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x + w)
            max_y = max(max_y, y + h)

            mean_h.append(h)

        mean_h = sum(mean_h) / len(mean_h)

        x = torch.tensor(bboxes, dtype=torch.float)
        x[:, 0] = (x[:, 0] - min_x) / mean_h
        x[:, 1] = (x[:, 1] - min_y) / mean_h
        x[:, 2] = x[:, 2] / mean_h
        x[:, 3] = x[:, 3] / mean_h

        labels = torch.tensor(labels, dtype=torch.long)

        # head & link
        head_ids = torch.tensor([0], dtype=torch.long)
        link_edges = torch.tensor(
            [[i, i + 1] for i in range(len(chars) - 1)],
            dtype=torch.long
        )

        return SentenceBlock(
            x=x,
            labels=labels,
            head_ids=head_ids,
            link_edges=link_edges,
            num_nodes=len(chars),
            width=(max_x - min_x) / mean_h,
            height=(max_y - min_y) / mean_h
        )


class LayoutConcatAugmentor:
    def __init__(
        self,
        sentence_bank: SentenceBank,
        gap_sampler: GapSampler,
        max_blocks: int = 5,
        direction: str = "vertical"  # "vertical" or "horizontal"
    ):
        self.bank = sentence_bank
        self.gap_sampler = gap_sampler
        self.max_blocks = max_blocks
        self.direction = direction

    def concat_once(self):
        assert len(self.bank.blocks) > 0, "SentenceBank is empty"

        num_blocks = random.randint(2, self.max_blocks)
        blocks = random.sample(self.bank.blocks, num_blocks)

        all_x = []
        all_labels = []
        all_heads = []
        all_edges = []

        cursor_x, cursor_y = 0.0, 0.0
        node_offset = 0

        for blk in blocks:
            x = blk.x.clone()

            # 平移
            x[:, 0] += cursor_x
            x[:, 1] += cursor_y

            all_x.append(x)
            all_labels.append(blk.labels)

            all_heads.append(blk.head_ids + node_offset)
            all_edges.append(blk.link_edges + node_offset)

            node_offset += blk.num_nodes

            # 更新 cursor
            if self.direction == "vertical":
                cursor_y += blk.height + self.gap_sampler.sample_vertical_gap()
            else:
                cursor_x += blk.width + self.gap_sampler.sample_horizontal_gap()

        return OracleData(
            x=torch.cat(all_x, dim=0),
            img_bboxs=torch.cat(all_x, dim=0),
            class_label_seq=torch.cat(all_labels, dim=0),
            head_ids=torch.cat(all_heads, dim=0),
            link_edges=torch.cat(all_edges, dim=0),
            num_nodes=node_offset
        )
