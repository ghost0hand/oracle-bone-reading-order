from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.optim as optim
from tqdm.auto import tqdm

from utils.dataset import getLoader

try:
    from eval import evaluate_and_visualize_full
except ImportError:
    evaluate_and_visualize_full = None

try:
    from .model import ARPointerForestModel
except ImportError:
    from seqgnn.ar_pointer.model import ARPointerForestModel


@dataclass
class ARTrainConfig:
    data_path: str = "data.json"
    output_dir: str = "experiments/ar_pointer"
    device: str = "cuda:0"
    seed: int = 42
    batch_size: int = 8
    num_workers: int = 8
    test_size: float = 0.1
    epochs: int = 200
    lr: float = 2e-4
    weight_decay: float = 1e-4
    eval_every: int = 5
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 16
    dim_feedforward: int = 512
    amp: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _safe_f1(pred: Set[int] | Set[Tuple[int, int]], gt: Set[int] | Set[Tuple[int, int]]) -> float:
    tp = len(pred & gt)
    fp = len(pred - gt)
    fn = len(gt - pred)
    return (2.0 * tp) / (2.0 * tp + fp + fn + 1e-6)


def _extract_graph_from_batch(batch, graph_idx: int):
    start = int(batch.ptr[graph_idx].item())
    end = int(batch.ptr[graph_idx + 1].item())

    bbox = batch.img_bboxs[start:end]
    cls = batch.class_label_seq[start:end]

    head_ids = batch.head_ids
    if head_ids.numel() > 0:
        keep_head = (head_ids >= start) & (head_ids < end)
        head_ids = head_ids[keep_head] - start
    else:
        head_ids = torch.zeros((0,), dtype=torch.long, device=batch.img_bboxs.device)

    link_edges = batch.link_edges
    if link_edges.numel() > 0:
        u = link_edges[:, 0]
        keep_edge = (u >= start) & (u < end)
        link_edges = link_edges[keep_edge] - start
    else:
        link_edges = torch.zeros((0, 2), dtype=torch.long, device=batch.img_bboxs.device)

    return bbox, cls, head_ids, link_edges


def _evaluate(
    model: ARPointerForestModel,
    loader,
    device: torch.device,
    output_dir: str,
) -> Dict[str, float]:
    if evaluate_and_visualize_full is None:
        raise ImportError("eval.evaluate_and_visualize_full is required for AR evaluation")

    from .eval_adapter import ARPointerEvalAdapter

    model.eval()
    eval_model = ARPointerEvalAdapter(model).to(device)
    evals_dir = os.path.join(output_dir, "evals")
    summary = evaluate_and_visualize_full(
        eval_model,
        loader,
        encoder=None,
        device=device,
        output_folder=evals_dir,
        show_plot=False,
    )
    return {
        "sentence_f1": float(summary.get("sentence_f1", 0.0)),
        "head_f1": float(summary.get("head_f1", 0.0)),
        "link_f1": float(summary.get("link_f1", 0.0)),
    }


def train_ar_pointer(cfg: ARTrainConfig) -> None:
    os.makedirs(cfg.output_dir, exist_ok=True)
    set_seed(cfg.seed)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if "cuda" in cfg.device and not torch.cuda.is_available():
        print("[WARN] CUDA unavailable; fallback to CPU.")
        cfg.device = "cpu"
    device = torch.device(cfg.device)

    train_loader, encoder = getLoader(
        json_path=cfg.data_path,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        mode="train",
        seed=cfg.seed,
        test_size=cfg.test_size,
    )
    eval_loader, _ = getLoader(
        json_path=cfg.data_path,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.num_workers,
        mode="test",
        seed=cfg.seed,
        test_size=cfg.test_size,
    )

    model = ARPointerForestModel(
        num_classes=len(encoder.class_to_idx),
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp and device.type == "cuda")

    best_score = -1.0
    best_path = os.path.join(cfg.output_dir, "best_ar_pointer.pt")
    train_log = os.path.join(cfg.output_dir, "train_log.jsonl")
    eval_log = os.path.join(cfg.output_dir, "eval_log.jsonl")

    with open(os.path.join(cfg.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    for path in [train_log, eval_log]:
        if os.path.exists(path):
            os.remove(path)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        steps = 0

        pbar = tqdm(train_loader, total=len(train_loader), desc=f"Epoch {epoch}", ncols=0)

        pbar.set_description(f"Epoch {epoch}")

        for batch in pbar:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg.amp and device.type == "cuda"):
                feat_dense, dense_mask = model.encode_batch(batch.img_bboxs, batch.class_label_seq, batch.batch)

                head_ids_list: List[torch.Tensor] = []
                link_edges_list: List[torch.Tensor] = []
                for g in range(int(batch.num_graphs)):
                    n = int(dense_mask[g].sum().item())
                    if n <= 0:
                        head_ids_list.append(torch.zeros((0,), dtype=torch.long, device=device))
                        link_edges_list.append(torch.zeros((0, 2), dtype=torch.long, device=device))
                        continue

                    _, _, head_ids, link_edges = _extract_graph_from_batch(batch, g)
                    head_ids_list.append(head_ids)
                    link_edges_list.append(link_edges)

                loss_all = model.teacher_forcing_loss_batched(
                    feat_dense,
                    dense_mask,
                    head_ids_list,
                    link_edges_list,
                )

            if not torch.isfinite(loss_all):
                pbar.set_postfix(loss="non-finite(skip)")
                continue

            scaler.scale(loss_all).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running += float(loss_all.detach().item())
            steps += 1
            pbar.set_postfix(loss=f"{running / max(steps, 1):.4f}")

        train_item = {
            "epoch": epoch,
            "loss": running / max(steps, 1),
        }
        with open(train_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(train_item, ensure_ascii=False) + "\n")

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            metrics = _evaluate(model, eval_loader, device, cfg.output_dir)
            eval_item = {"epoch": epoch, **metrics}
            with open(eval_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(eval_item, ensure_ascii=False) + "\n")

            print(
                f"[Eval {epoch}] "
                f"SentenceF1={metrics['sentence_f1']*100:.2f}% | "
                f"HeadF1={metrics['head_f1']*100:.2f}% | "
                f"LinkF1={metrics['link_f1']*100:.2f}%"
            )

            if metrics["sentence_f1"] > best_score:
                best_score = metrics["sentence_f1"]
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": asdict(cfg),
                        "epoch": epoch,
                        "metrics": metrics,
                        "label_vocab_size": len(encoder.class_to_idx),
                    },
                    best_path,
                )
                print(f"[Checkpoint] saved to {best_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train autoregressive pointer forest model")
    parser.add_argument("--data-path", type=str, default="data.json")
    parser.add_argument("--output-dir", type=str, default="experiments/ar_pointer")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--amp", dest="amp", action="store_true", help="Enable mixed precision training")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable mixed precision training")
    parser.set_defaults(amp=True)

    args = parser.parse_args()

    cfg = ARTrainConfig(
        data_path=args.data_path,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        test_size=args.test_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        eval_every=args.eval_every,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        amp=args.amp,
    )
    train_ar_pointer(cfg)
