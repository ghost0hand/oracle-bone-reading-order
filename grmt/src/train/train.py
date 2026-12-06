"""Training entry point.

    python -m src.train.train --config configs/obimd/grmt.yaml --seed 42

Every run writes ``runs/<ts>_<dataset>_<model>_seed<seed>/`` with the config
snapshot, environment dump, ``stdout.log``, ``metrics.jsonl`` (per eval), the
checkpoints, and the beam-decoded predictions of the best checkpoint.
"""
from __future__ import annotations

import argparse
import time
from typing import Dict

import torch
from tqdm import tqdm

from src.eval.evaluate import evaluate_model, load_checkpoint, save_metrics
from src.models.grmt import GRMTModel
from src.models.losses import compute_head_link_loss
from src.utils.dataset import getLoader
from src.utils.io import append_jsonl, dump_env, dump_yaml, load_yaml, make_run_dir, resolve
from src.utils.logging import get_logger
from src.utils.seed import set_seed


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train_cfg: dict,
) -> Dict[str, float]:
    """Run one training epoch and return mean total/head/link losses."""
    model.train()

    running_total = 0.0
    running_head = 0.0
    running_link = 0.0

    top_k = int(train_cfg.get("top_k", 10))
    max_batches = train_cfg.get("max_batches")
    for step, batch in enumerate(tqdm(loader, total=max_batches or len(loader), desc="train", leave=False)):
        if max_batches is not None and step >= int(max_batches):
            break
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)

        head_logits, link_logits, mask = model(
            batch.img_bboxs, batch.class_label_seq, batch.batch, topk=top_k
        )

        loss, loss_head, loss_link = compute_head_link_loss(
            head_logits,
            link_logits,
            mask,
            batch,
            consistency_weight=float(train_cfg.get("consistency_weight", 0.5)),
            model_aux=getattr(model, "last_aux", None),
            adj_matrix_weight=float(train_cfg.get("adj_matrix_weight", 0.0)),
            head_pointer_weight=float(train_cfg.get("head_pointer_weight", 0.0)),
            adj_matrix_max_pairs=int(train_cfg.get("adj_matrix_max_pairs", 4096)),
            head_loss_weight=float(train_cfg.get("head_loss_weight", 1.0)),
            tail_loss_weight=float(train_cfg.get("head_loss_weight", 1.0)),
            moe_route_weight=float(train_cfg.get("moe_route_weight", 0.0)),
            prev_link_weight=float(train_cfg.get("prev_link_weight", 1.0)),
            head_group_weight=float(train_cfg.get("head_group_weight", 0.05)),
            slot_diversity_weight=float(train_cfg.get("slot_diversity_weight", 0.01)),
            slot_load_balance_weight=float(train_cfg.get("slot_load_balance_weight", 0.01)),
        )
        loss.backward()
        optimizer.step()

        running_total += float(loss.detach())
        running_head += float(loss_head.detach())
        running_link += float(loss_link.detach())

    n = max(len(loader), 1)
    return {
        "loss_total": running_total / n,
        "loss_head": running_head / n,
        "loss_link": running_link / n,
    }


def build_model(cfg: dict, num_classes: int) -> torch.nn.Module:
    m = cfg["model"]
    return GRMTModel(
        num_classes=num_classes,
        d_model=int(m.get("d_model", 256)),
        nhead=int(m.get("nhead", 16)),
        local_layers=int(m.get("local_layers", 8)),
        dim_feedforward=int(m.get("dim_feedforward", 512)),
        num_root_slots=int(m.get("num_root_slots", 32)),
        use_root_slot=bool(m.get("use_root_slot", True)),
        use_geom_attn=bool(m.get("use_geom_attn", True)),
        use_prev_link=bool(m.get("use_prev_link", True)),
        use_head_group=bool(m.get("use_head_group", True)),
        use_slot_link_bias=bool(m.get("use_slot_link_bias", True)),
        moe_num_experts=int(m.get("moe_num_experts", 1)),
        structure_extra_module=str(m.get("structure_extra_module", "geom")),
    )


def build_loaders(cfg: dict, seed: int):
    d, t = cfg["data"], cfg["train"]
    common = dict(
        json_path=str(resolve(d["raw"])),
        split_path=str(resolve(d["split"])),
        num_workers=int(d.get("num_workers", 8)),
        seed=seed,
        test_size=float(d.get("test_size", 0.1)),
        resplit_train_size=t.get("resplit_train_size"),
    )
    train_loader, encoder = getLoader(
        batch_size=int(t["batch_size"]), shuffle=True, mode="train", **common
    )
    test_loader, _ = getLoader(
        batch_size=1, shuffle=False, mode="test", **common
    )
    return train_loader, test_loader, encoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="override cfg.train.seed")
    ap.add_argument("--device", default=None, help="override cfg.train.device")
    ap.add_argument("--epochs", type=int, default=None, help="override cfg.train.epochs")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, tiny loader, no eval")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    seed = args.seed if args.seed is not None else int(cfg["train"]["seed"])
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.device is not None:
        cfg["train"]["device"] = args.device

    set_seed(seed, deterministic=bool(cfg["train"].get("deterministic", True)))

    name_cfg = {"data": cfg["data"], "model": cfg["model"]}
    if args.smoke:
        name_cfg = {"data": cfg["data"], "model": dict(cfg["model"], name=f"{cfg['model']['name']}_smoke")}
    run_dir = make_run_dir(name_cfg, seed)
    log = get_logger(run_dir)
    log.info("run dir: %s", run_dir)
    log.info("config: %s | seed: %d", args.config, seed)

    dump_yaml(cfg, run_dir / "config.yaml")
    dump_env(run_dir, {"config": args.config, "seed": seed})

    device = torch.device(cfg["train"].get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    log.info("device: %s", device)

    train_loader, test_loader, encoder = build_loaders(cfg, seed)
    log.info("train batches: %d | test pages: %d | classes: %d",
             len(train_loader), len(test_loader), len(encoder.class_to_idx))

    model = build_model(cfg, num_classes=len(encoder.class_to_idx)).to(device)
    log.info("parameters: %d", sum(p.numel() for p in model.parameters()))

    tcfg = cfg["train"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
    )
    scheduler = None
    if tcfg.get("use_lr_scheduler", True):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(tcfg.get("scheduler_factor", 0.5)),
            patience=int(tcfg.get("scheduler_patience", 2)),
            min_lr=float(tcfg.get("min_lr", 1e-6)),
        )

    metrics_path = run_dir / "metrics.jsonl"
    eval_cfg = dict(cfg["eval"])
    eval_cfg.update(cfg["eval"].get("during_training", {}))
    eval_cfg.pop("during_training", None)
    eval_cfg.pop("final", None)

    if args.smoke:
        tcfg["max_batches"] = int(cfg["eval"].get("smoke_batches", 4))
        tcfg["epochs"] = 1
        tcfg["eval_every"] = 1
        eval_cfg["max_batches"] = int(cfg["eval"].get("smoke_batches", 4))

    best_value = float("-inf")
    best_epoch = -1
    stale = 0
    select_metric = tcfg.get("select_metric", "link_f1")

    for epoch in range(1, int(tcfg["epochs"]) + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, tcfg)
        log.info(
            "[epoch %03d] loss %.4f (head %.4f, link %.4f) | %.1fs",
            epoch, train_metrics["loss_total"], train_metrics["loss_head"],
            train_metrics["loss_link"], time.time() - t0,
        )

        if epoch % int(tcfg.get("eval_every", 20)) == 0 or epoch == int(tcfg["epochs"]):
            ckpt_path = run_dir / "ckpt" / f"model_{epoch}.pth"
            torch.save(model.state_dict(), ckpt_path)

            eval_metrics = evaluate_model(
                model, test_loader, device, eval_cfg,
                dump_path=str(run_dir / "predictions" / f"pred_ep{epoch}.jsonl"),
            )
            record = {"epoch": epoch, "checkpoint": ckpt_path.name, **train_metrics, **eval_metrics}
            append_jsonl(metrics_path, record)
            log.info(
                "[eval %03d] S-F1 %.2f | L-F1 %.2f | Cov %.2f | ADE %.3f",
                epoch,
                eval_metrics["sentence_f1"] * 100,
                eval_metrics["link_f1"] * 100,
                eval_metrics["coverage"] * 100,
                eval_metrics["ade"],
            )

            current = float(eval_metrics.get(select_metric, eval_metrics["sentence_f1"]))
            if scheduler is not None:
                scheduler.step(current)
            if current > best_value + 1e-8:
                best_value, best_epoch, stale = current, epoch, 0
            else:
                stale += 1
                if stale >= int(tcfg.get("early_stop_patience", 5)):
                    log.info("early stop at epoch %d (%s=%.4f)", epoch, select_metric, best_value)
                    break

            model.train()

    if best_epoch > 0:
        best_ckpt = run_dir / "ckpt" / f"model_{best_epoch}.pth"
        load_checkpoint(model, str(best_ckpt), device)
        final_cfg = dict(cfg["eval"])
        final_cfg.update(final_cfg.get("final", {}))
        for key in ("final", "during_training"):
            final_cfg.pop(key, None)
        if args.smoke:
            final_cfg["max_batches"] = int(cfg["eval"].get("smoke_batches", 4))
        result = evaluate_model(
            model, test_loader, device, final_cfg,
            dump_path=str(run_dir / "predictions" / "pred_best.jsonl"),
        )
        result["best_epoch"] = best_epoch
        result["select_metric"] = select_metric
        save_metrics(result, run_dir / "metrics.json")
        log.info(
            "[final] best epoch %d | S-F1 %.2f | L-F1 %.2f | Cov %.2f | Prefix %.2f | ADE %.3f",
            best_epoch, result["sentence_f1"] * 100, result["link_f1"] * 100,
            result["coverage"] * 100, result["prefix_ratio"] * 100, result["ade"],
        )

    log.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
