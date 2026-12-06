"""Evaluate a trained GRMT checkpoint on the frozen test split.

    python -m src.eval.evaluate \
        --config configs/obimd/grmt.yaml \
        --checkpoint runs/<run>/ckpt/model_180.pth \
        --dump runs/<run>/predictions/pred.jsonl
"""
from __future__ import annotations

import argparse
import json

import torch

from src.eval.evaluate import evaluate_model, load_checkpoint
from src.train.train import build_loaders, build_model
from src.utils.io import dump_env, dump_yaml, load_yaml, make_run_dir
from src.utils.logging import get_logger
from src.utils.seed import set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dump", default=None, help="jsonl path for per-page predictions")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    seed = args.seed if args.seed is not None else int(cfg["train"]["seed"])
    set_seed(seed)

    cfg_name = {"data": cfg["data"], "model": dict(cfg["model"], name=f"{cfg['model']['name']}_eval")}
    run_dir = make_run_dir(cfg_name, seed)
    log = get_logger(run_dir, name="eval")
    dump_yaml(cfg, run_dir / "config.yaml")
    dump_env(run_dir, {"checkpoint": args.checkpoint, "config": args.config})

    device = torch.device(
        (args.device or cfg["train"].get("device", "cuda:0")) if torch.cuda.is_available() else "cpu"
    )
    _, test_loader, encoder = build_loaders(cfg, seed)

    model = build_model(cfg, num_classes=len(encoder.class_to_idx)).to(device)
    load_checkpoint(model, args.checkpoint, device)
    log.info("loaded %s | classes %d", args.checkpoint, len(encoder.class_to_idx))

    eval_cfg = dict(cfg["eval"])
    eval_cfg.update(eval_cfg.get("final", {}))
    for k in ("during_training", "final"):
        eval_cfg.pop(k, None)

    result = evaluate_model(
        model, test_loader, device, eval_cfg,
        dump_path=args.dump or str(run_dir / "predictions" / "pred.jsonl"),
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info(
        "S-F1 %.2f | L-F1 %.2f | Cov %.2f | Prefix %.2f | ADE %.3f | valid %.2f",
        result["sentence_f1"] * 100, result["link_f1"] * 100,
        result["coverage"] * 100, result["prefix_ratio"] * 100,
        result["ade"], result["valid_chain_rate"] * 100,
    )


if __name__ == "__main__":
    main()
