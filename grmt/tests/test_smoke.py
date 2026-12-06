"""Smoke test: forward + loss + decode on a synthetic batch (seconds, CPU)."""
from __future__ import annotations

import torch
from torch_geometric.data import Batch

from src.models.grmt import GRMTModel
from src.models.losses import compute_head_link_loss
from src.utils.dataset import OracleData
from src.utils.decode import reconstruct_chains_from_logits


def _toy_page(num_nodes: int = 8, num_classes: int = 20) -> OracleData:
    data = OracleData()
    data.num_nodes = num_nodes
    data.img_bboxs = torch.rand(num_nodes, 4)
    data.class_label_seq = torch.randint(0, num_classes, (num_nodes,))
    data.head_ids = torch.tensor([0])
    data.link_edges = torch.tensor([[i, i + 1] for i in range(num_nodes - 1)], dtype=torch.long).t()
    return data


def test_forward_loss_backward():
    torch.manual_seed(0)
    batch = Batch.from_data_list([_toy_page()])
    model = GRMTModel(
        num_classes=20, d_model=64, nhead=4, local_layers=2,
        dim_feedforward=64, num_root_slots=4,
    )
    head_logits, link_logits, mask = model(
        batch.img_bboxs, batch.class_label_seq, batch.batch, topk=3
    )
    loss, loss_head, loss_link = compute_head_link_loss(
        head_logits, link_logits, mask, batch,
        model_aux=getattr(model, "last_aux", None),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert loss_head.item() >= 0 and loss_link.item() >= 0
    assert head_logits.shape == (1, batch.img_bboxs.shape[0], 1)
    assert link_logits.shape[0] == 1


def test_decode_returns_forest():
    torch.manual_seed(0)
    batch = Batch.from_data_list([_toy_page()])
    model = GRMTModel(
        num_classes=20, d_model=64, nhead=4, local_layers=2,
        dim_feedforward=64, num_root_slots=4,
    )
    model.eval()
    with torch.no_grad():
        head_logits, link_logits, mask = model(
            batch.img_bboxs, batch.class_label_seq, batch.batch, topk=3
        )
    chains, edges = reconstruct_chains_from_logits(
        head_logits[0], link_logits[0], batch.img_bboxs, mask[0].bool(),
        3, decode_mode="greedy",
    )
    assert len(chains) >= 1
    assert all(len(c) >= 1 for c in chains)
    assert all(0 <= u < 8 and 0 <= v < 8 for u, v in edges)
