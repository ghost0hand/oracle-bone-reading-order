import argparse
from collections import defaultdict
import json
import os
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.optim as optim
from tqdm.auto import tqdm

from eval import evaluate_and_visualize_full
from seqgnn.cli_args import add_shared_experiment_args
from seqgnn.models import MODEL_NAME_CHOICES, STRUCTURE_EXTRA_MODULE_CHOICES, build_model_by_name
from seqgnn.training import compute_head_link_loss
from utils.dataset import getLoader


@dataclass
class ExperimentConfig:
    exp_name: str
    model_name: str
    data_path: str
    output_root: str
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 300
    eval_every: int = 20
    num_workers: int = 8
    seed: int = 42
    topk: int = 10
    consistency_weight: float = 0.5
    head_loss_weight: float = 1.0
    moe_route_weight: float = 0.0
    prev_link_weight: float = 1.0
    head_group_weight: float = 0.05
    slot_diversity_weight: float = 0.01
    slot_load_balance_weight: float = 0.01
    length_aware_link: bool = False
    length_power: float = 0.5
    length_ref: float = 10.0
    length_weight_min: float = 0.3
    length_weight_max: float = 2.0
    adj_matrix_weight: float = 0.0
    head_pointer_weight: float = 0.0
    decode_mode: str = "greedy"
    decode_beam_width: int = 8
    decode_beam_max_candidates: int = 32
    adj_matrix_max_pairs: int = 4096
    aux_warmup_epochs: int = 10
    aux_ramp_epochs: int = 20
    use_lr_scheduler: bool = True
    scheduler_factor: float = 0.5
    scheduler_patience: int = 2
    min_lr: float = 1e-6
    early_stop_patience: int = 5
    early_stop_metric: str = "link_f1"
    reset_logs: bool = True
    train_split_test_size: float = 0.1
    resplit_train_size: float = None
    device: str = "cuda:0"
    save_visualization: bool = False
    profile_flops_samples: int = 32
    v5_use_root_slot: bool = True
    v5_use_geom_attn: bool = True
    v5_use_prev_link: bool = True
    v5_use_head_group: bool = True
    v5_use_slot_link_bias: bool = True
    v5_moe_num_experts: int = 1
    v5_num_root_slots: int = 32
    v5_structure_extra_module: str = "geom"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(
    model_name: str,
    num_classes: int,
    v5_use_root_slot: bool = True,
    v5_use_geom_attn: bool = True,
    v5_use_prev_link: bool = True,
    v5_use_head_group: bool = True,
    v5_use_slot_link_bias: bool = True,
    v5_moe_num_experts: int = 1,
    v5_num_root_slots: int = 32,
    v5_structure_extra_module: str = "geom",
):
    return build_model_by_name(
        model_name=model_name,
        num_classes=num_classes,
        v5_use_root_slot=v5_use_root_slot,
        v5_use_geom_attn=v5_use_geom_attn,
        v5_use_prev_link=v5_use_prev_link,
        v5_use_head_group=v5_use_head_group,
        v5_use_slot_link_bias=v5_use_slot_link_bias,
        v5_moe_num_experts=v5_moe_num_experts,
        v5_num_root_slots=v5_num_root_slots,
        v5_structure_extra_module=v5_structure_extra_module,
    )


def model_forward_with_optional_topk(
    model,
    x_bbox: torch.Tensor,
    x_cls: torch.Tensor,
    batch_idx: torch.Tensor,
    topk: int,
):
    try:
        return model(x_bbox, x_cls, batch_idx, topk=topk)
    except TypeError:
        return model(x_bbox, x_cls, batch_idx)


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    consistency_weight: float,
    head_loss_weight: float,
    moe_route_weight: float,
    prev_link_weight: float,
    head_group_weight: float,
    slot_diversity_weight: float,
    slot_load_balance_weight: float,
    topk: int,
    length_aware_link: bool,
    length_power: float,
    length_ref: float,
    length_weight_min: float,
    length_weight_max: float,
    adj_matrix_weight: float,
    head_pointer_weight: float,
    adj_matrix_max_pairs: int,
    aux_scale: float,
) -> Dict[str, float]:
    model.train()

    running_total = 0.0
    running_head = 0.0
    running_link = 0.0
    active_layer_experts = set()
    moe_num_experts = int(getattr(model, "moe_num_experts", 0) or 0)
    max_layers_seen = 0

    for batch in tqdm(loader, total=len(loader), leave=False):
        batch = batch.to(device)

        x_bbox = batch.img_bboxs
        x_cls = batch.class_label_seq
        batch_idx = batch.batch

        optimizer.zero_grad(set_to_none=True)
        
        # judge whether debug mode

        # print(x_bbox.shape)
        # # print now device usage
        # print(
        #     "[DEBUG] Device: {}, Memory Allocated: {:.2f} GB, Memory Cached: {:.2f} GB".format(
        #         device,
        #         torch.cuda.memory_allocated(device) / 1024 ** 3,
        #         torch.cuda.memory_reserved(device) / 1024 ** 3
        #     )
        # )
        
        # # set a hook
        # if max([(batch_idx == x).sum().item() for x in range(64)]) > 270:
        #     print("[DEBUG] Batch idx distribution:", max([(batch_idx == x).sum().item() for x in range(64)]))
        #     print("[DEBUG] Batch idx:", batch_idx)
        
        head_logits, link_logits, mask = model_forward_with_optional_topk(
            model, x_bbox, x_cls, batch_idx, topk
        )
        
        loss, loss_head, loss_link = compute_head_link_loss(
            head_logits,
            link_logits,
            mask,
            batch,
            consistency_weight=consistency_weight,
            model_aux=getattr(model, "last_aux", None),
            adj_matrix_weight=adj_matrix_weight,
            head_pointer_weight=head_pointer_weight,
            adj_matrix_max_pairs=adj_matrix_max_pairs,
            head_loss_weight=head_loss_weight,
            tail_loss_weight=head_loss_weight,
            moe_route_weight=moe_route_weight,
            prev_link_weight=prev_link_weight,
            head_group_weight=head_group_weight,
            slot_diversity_weight=slot_diversity_weight,
            slot_load_balance_weight=slot_load_balance_weight,
        )
        
        loss.backward()
        optimizer.step()

        aux = getattr(model, "last_aux", None)
        if isinstance(aux, dict):
            moe_selected_idx = aux.get("moe_selected_idx")
            if isinstance(moe_selected_idx, torch.Tensor):
                max_layers_seen = max(max_layers_seen, 1)
                for e in moe_selected_idx.reshape(-1).tolist():
                    e = int(e)
                    if e >= 0:
                        active_layer_experts.add((0, e))
            elif isinstance(moe_selected_idx, (list, tuple)):
                # In GeometryAwareTransformer, this is a per-layer list.
                # Expert ids are layer-local, so we must key by (layer, expert).
                max_layers_seen = max(max_layers_seen, len(moe_selected_idx))
                for layer_idx, sel in enumerate(moe_selected_idx):
                    if not isinstance(sel, torch.Tensor):
                        continue
                    for e in sel.reshape(-1).tolist():
                        e = int(e)
                        if e >= 0:
                            active_layer_experts.add((layer_idx, e))
            

        running_total += loss.detach().item()
        running_head += loss_head.detach().item()
        running_link += loss_link.detach().item()

    n = max(len(loader), 1)
    active_expert_count = len(active_layer_experts)
    total_layer_experts = int(max_layers_seen * moe_num_experts)
    if moe_num_experts <= 0 or max_layers_seen <= 0:
        moe_expert_coverage = 0.0
        moe_dead_expert_count = 0
    else:
        moe_expert_coverage = float(active_expert_count / max(total_layer_experts, 1))
        moe_dead_expert_count = int(max(total_layer_experts - active_expert_count, 0))
    
    return {
        "loss_total": running_total / n,
        "loss_head": running_head / n,
        "loss_link": running_link / n,
        "moe_expert_coverage": moe_expert_coverage,
        "moe_dead_expert_count": moe_dead_expert_count,
    }


def ensure_dirs(cfg: ExperimentConfig) -> Dict[str, str]:
    exp_root = os.path.join(cfg.output_root, cfg.exp_name)
    ckpt_dir = os.path.join(exp_root, "checkpoints")
    vis_dir = os.path.join(exp_root, "visuals")
    log_dir = os.path.join(exp_root, "logs")

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    return {
        "exp_root": exp_root,
        "ckpt_dir": ckpt_dir,
        "vis_dir": vis_dir,
        "log_dir": log_dir,
    }


def aux_weight_scale(epoch: int, cfg: ExperimentConfig) -> float:
    if cfg.aux_warmup_epochs <= 0:
        return 1.0
    if epoch <= cfg.aux_warmup_epochs:
        return 0.0
    if cfg.aux_ramp_epochs <= 0:
        return 1.0
    t = (epoch - cfg.aux_warmup_epochs) / float(cfg.aux_ramp_epochs)
    return float(min(max(t, 0.0), 1.0))


def pick_eval_metric(eval_metrics: Dict[str, float], metric_name: str) -> float:
    if metric_name in eval_metrics:
        value = float(eval_metrics[metric_name])
        if metric_name == "ade":
            return -value
        return value
    if metric_name == "valid_chain_rate":
        return float(eval_metrics.get("Valid Forest Rate", 0.0))
    if metric_name == "ade":
        return -float(eval_metrics.get("ade", 0.0))
    return float(eval_metrics.get(metric_name, 0.0))


def run_single_experiment(cfg: ExperimentConfig) -> None:
    set_global_seed(cfg.seed)

    if not torch.cuda.is_available() and "cuda" in cfg.device:
        print("[WARN] CUDA not available, fallback to CPU")
        cfg.device = "cpu"

    device = torch.device(cfg.device)
    paths = ensure_dirs(cfg)

    print(f"[INFO] Start experiment: {cfg.exp_name}")
    print(f"[INFO] Device: {device}")

    train_loader, label_encoder = getLoader(
        json_path=cfg.data_path,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        mode="train",
        seed=cfg.seed,
        test_size=cfg.train_split_test_size,
        resplit_train_size=cfg.resplit_train_size,
    )
    test_loader, _ = getLoader(
        json_path=cfg.data_path,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.num_workers,
        mode="test",
        seed=cfg.seed,
        test_size=cfg.train_split_test_size,
        resplit_train_size=cfg.resplit_train_size,
    )

    model = build_model(
        cfg.model_name,
        num_classes=len(label_encoder.class_to_idx),
        v5_use_root_slot=cfg.v5_use_root_slot,
        v5_use_geom_attn=cfg.v5_use_geom_attn,
        v5_use_prev_link=cfg.v5_use_prev_link,
        v5_use_head_group=cfg.v5_use_head_group,
        v5_use_slot_link_bias=cfg.v5_use_slot_link_bias,
        v5_moe_num_experts=cfg.v5_moe_num_experts,
        v5_num_root_slots=cfg.v5_num_root_slots,
        v5_structure_extra_module=cfg.v5_structure_extra_module,
    )
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    scheduler = None
    if cfg.use_lr_scheduler:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=cfg.scheduler_factor,
            patience=cfg.scheduler_patience,
            min_lr=cfg.min_lr,
        )

    config_path = os.path.join(paths["log_dir"], "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    train_log_path = os.path.join(paths["log_dir"], "train_log.jsonl")
    eval_log_path = os.path.join(paths["log_dir"], "eval_log.jsonl")

    if cfg.reset_logs:
        for p in [train_log_path, eval_log_path]:
            if os.path.exists(p):
                os.remove(p)

    best_metric = float("-inf")
    stale_evals = 0

    for epoch in range(1, cfg.epochs + 1):
        aux_scale = aux_weight_scale(epoch, cfg)
        metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            consistency_weight=cfg.consistency_weight,
            head_loss_weight=cfg.head_loss_weight,
            moe_route_weight=cfg.moe_route_weight,
            prev_link_weight=cfg.prev_link_weight,
            head_group_weight=cfg.head_group_weight,
            slot_diversity_weight=cfg.slot_diversity_weight,
            slot_load_balance_weight=cfg.slot_load_balance_weight,
            topk=cfg.topk,
            length_aware_link=cfg.length_aware_link,
            length_power=cfg.length_power,
            length_ref=cfg.length_ref,
            length_weight_min=cfg.length_weight_min,
            length_weight_max=cfg.length_weight_max,
            adj_matrix_weight=cfg.adj_matrix_weight * aux_scale,
            head_pointer_weight=cfg.head_pointer_weight * aux_scale,
            adj_matrix_max_pairs=cfg.adj_matrix_max_pairs,
            aux_scale=aux_scale,
        )

        log_item = {
            "epoch": epoch,
            **metrics,
        }

        with open(train_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_item, ensure_ascii=False) + "\n")

        print(
            "[Epoch {:03d}] Loss: {:.4f} (Head: {:.4f}, Link: {:.4f}), MoE Expert Coverage: {:.2%}, MoE Dead Experts: {}".format(
                epoch,
                metrics["loss_total"],
                metrics["loss_head"],
                metrics["loss_link"],
                metrics["moe_expert_coverage"],
                metrics["moe_dead_expert_count"],
            )
        )

        aux = getattr(model, "last_aux", None)
        if isinstance(aux, dict) and "slot_usage_perplexity" in aux and "slot_usage_hist" in aux and aux["slot_usage_perplexity"] is not None:
            ppl = float(aux["slot_usage_perplexity"].item())
            hist = aux["slot_usage_hist"].detach().cpu().numpy()
            k = int(hist.shape[0])
            top5 = sorted(hist.tolist(), reverse=True)[:5]
            top5_fmt = [f"{x:.3f}" for x in top5]
            print(f"slot perplexity: {ppl:.2f} / {k}   top-5 usage: {top5_fmt}")

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            ckpt_path = os.path.join(paths["ckpt_dir"], f"model_{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"[INFO] Saved checkpoint: {ckpt_path}")

            head_loss_switch = cfg.head_loss_weight > 0
            eval_metrics = evaluate_and_visualize_full(
                model=model.eval(),
                loader=test_loader,
                encoder=label_encoder,
                device=device,
                output_folder=paths["vis_dir"],
                show_plot=cfg.save_visualization,
                top_k=cfg.topk,
                head_ptr_weight=cfg.head_pointer_weight,
                decode_mode=cfg.decode_mode,
                beam_width=cfg.decode_beam_width,
                beam_max_candidates=cfg.decode_beam_max_candidates,
                profile_flops_samples=cfg.profile_flops_samples,
                head_loss_switch=head_loss_switch
            )

            eval_item = {
                "epoch": epoch,
                "checkpoint": ckpt_path,
                **eval_metrics,
            }
            with open(eval_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(eval_item, ensure_ascii=False) + "\n")

            current_metric = pick_eval_metric(eval_metrics, cfg.early_stop_metric)
            if scheduler is not None:
                scheduler.step(current_metric)

            if current_metric > best_metric + 1e-8:
                best_metric = current_metric
                stale_evals = 0
            else:
                stale_evals += 1

            if stale_evals >= cfg.early_stop_patience:
                print(
                    f"[INFO] Early stop at epoch={epoch} "
                    f"metric={cfg.early_stop_metric} best={best_metric:.4f}"
                )
                break

            model.train()

    print(f"[DONE] Experiment finished: {cfg.exp_name}")


# def build_ablation_plan(args) -> List[ExperimentConfig]:
#     base = {
#         "data_path": args.data_path,
#         "output_root": args.output_root,
#         "batch_size": args.batch_size,
#         "lr": args.lr,
#         "weight_decay": args.weight_decay,
#         "epochs": args.epochs,
#         "eval_every": args.eval_every,
#         "num_workers": args.num_workers,
#         "seed": args.seed,
#         "topk": args.topk,
#         "consistency_weight": args.consistency_weight,
#         "head_loss_weight": args.head_loss_weight,
#         "moe_route_weight": args.moe_route_weight,
#         "prev_link_weight": args.prev_link_weight,
#         "head_group_weight": args.head_group_weight,
#         "slot_diversity_weight": args.slot_diversity_weight,
#         "slot_load_balance_weight": args.slot_load_balance_weight,
#         "length_aware_link": args.length_aware_link,
#         "length_power": args.length_power,
#         "length_ref": args.length_ref,
#         "length_weight_min": args.length_weight_min,
#         "length_weight_max": args.length_weight_max,
#         "adj_matrix_weight": args.adj_matrix_weight,
#         "head_pointer_weight": args.head_pointer_weight,
#         "decode_mode": args.decode_mode,
#         "decode_beam_width": args.decode_beam_width,
#         "decode_beam_max_candidates": args.decode_beam_max_candidates,
#         "adj_matrix_max_pairs": args.adj_matrix_max_pairs,
#         "aux_warmup_epochs": args.aux_warmup_epochs,
#         "aux_ramp_epochs": args.aux_ramp_epochs,
#         "use_lr_scheduler": args.use_lr_scheduler,
#         "scheduler_factor": args.scheduler_factor,
#         "scheduler_patience": args.scheduler_patience,
#         "min_lr": args.min_lr,
#         "early_stop_patience": args.early_stop_patience,
#         "early_stop_metric": args.early_stop_metric,
#         "reset_logs": args.reset_logs,
#         "train_split_test_size": args.test_size,
#         "device": args.device,
#         "save_visualization": args.save_visualization,
#         "profile_flops_samples": args.profile_flops_samples,
#         "v5_use_root_slot": args.v5_use_root_slot,
#         "v5_use_geom_attn": args.v5_use_geom_attn,
#         "v5_use_prev_link": args.v5_use_prev_link,
#         "v5_use_head_group": args.v5_use_head_group,
#         "v5_use_slot_link_bias": args.v5_use_slot_link_bias,
#         "v5_moe_num_experts": args.v5_moe_num_experts,
#         "v5_num_root_slots": args.v5_num_root_slots,
#         "v5_structure_extra_module": args.v5_structure_extra_module,
#     }

#     if args.ablation == "model":
#         model_names = [
#             "base",
#             "v2",
#             "v3",
#             "v4",
#             "v5",
#             "gcn",
#             "gat",
#             "mlp",
#             "deepset",
#             "sage",
#             "gin",
#             "gatv2",
#             "edge_tf",
#             "gps_lite",
#         ]
#         return [
#             ExperimentConfig(exp_name=f"ablation_model_{m}", model_name=m, **base)
#             for m in model_names
#         ]

#     if args.ablation == "model_core":
#         model_names = ["base", "v2", "v3", "v4", "v5"]
#         return [
#             ExperimentConfig(exp_name=f"ablation_model_core_{m}", model_name=m, **base)
#             for m in model_names
#         ]

#     if args.ablation == "topk":
#         ks = [5, 10, 15]
#         return [
#             ExperimentConfig(
#                 exp_name=f"ablation_topk_{k}",
#                 model_name=args.model,
#                 topk=k,
#                 **{k2: v2 for k2, v2 in base.items() if k2 != "topk"},
#             )
#             for k in ks
#         ]

#     if args.ablation == "consistency":
#         ws = [0.0, 0.1, 0.5, 1.0]
#         return [
#             ExperimentConfig(
#                 exp_name=f"ablation_consistency_{str(w).replace('.', '_')}",
#                 model_name=args.model,
#                 consistency_weight=w,
#                 **{
#                     k2: v2
#                     for k2, v2 in base.items()
#                     if k2 != "consistency_weight"
#                 },
#             )
#             for w in ws
#         ]

#     if args.ablation == "v5_modules":
#         # 当前 V5 实际有效的模块开关（纯加减法）: root_slot, geom_attn, prev_link
#         all_on = {
#             "v5_use_root_slot": True,
#             "v5_use_geom_attn": True,
#             "v5_use_prev_link": True,
#         }
#         modules = [
#             ("root_slot", "v5_use_root_slot"),
#             ("geom_attn", "v5_use_geom_attn"),
#             ("prev_link", "v5_use_prev_link"),
#         ]
#         plans = [
#             ExperimentConfig(
#                 exp_name="ablation_v5_modules_all_on",
#                 model_name="v5",
#                 **base,
#                 **all_on,
#             )
#         ]
#         for module_name, field_name in modules:
#             off_flags = dict(all_on)
#             off_flags[field_name] = False
#             plans.append(
#                 ExperimentConfig(
#                     exp_name=f"ablation_v5_module_{module_name}_off",
#                     model_name="v5",
#                     **base,
#                     **off_flags,
#                 )
#             )
#         return plans

#     if args.ablation == "v5_structure":
#         plans = []
#         for module_name in args.v5_structure_candidates:
#             plans.append(
#                 ExperimentConfig(
#                     exp_name=f"ablation_v5_structure_{module_name}",
#                     model_name="v5",
#                     v5_structure_extra_module=module_name,
#                     **{
#                         k2: v2
#                         for k2, v2 in base.items()
#                         if k2 != "v5_structure_extra_module"
#                     },
#                 )
#             )
#         return plans

#     if args.ablation == "moe_experts":
#         candidates = getattr(args, "moe_expert_candidates", [1, 3, 5, 8, 10])
#         plans = []
#         for e in candidates:
#             plans.append(
#                 ExperimentConfig(
#                     exp_name=f"ablation_moe_experts_{e}",
#                     model_name="v5",
#                     v5_moe_num_experts=e,
#                     **{k2: v2 for k2, v2 in base.items() if k2 != "v5_moe_num_experts"},
#                 )
#             )
#         return plans

#     if args.ablation == "root_slots":
#         candidates = getattr(args, "root_slot_candidates", [8, 16, 32, 48, 64])
#         plans = []
#         for s in candidates:
#             plans.append(
#                 ExperimentConfig(
#                     exp_name=f"ablation_root_slots_{s}",
#                     model_name="v5",
#                     v5_num_root_slots=s,
#                     **{k2: v2 for k2, v2 in base.items() if k2 != "v5_num_root_slots"},
#                 )
#             )
#         return plans

#     if args.ablation == "loss_weights":
#         # 逐个关闭辅助损失项
#         plans = []
#         # all_on baseline
#         plans.append(
#             ExperimentConfig(
#                 exp_name="ablation_loss_all_on",
#                 model_name="v5",
#                 prev_link_weight=1.0,
#                 head_group_weight=0.05,
#                 slot_diversity_weight=0.01,
#                 slot_load_balance_weight=0.01,
#                 consistency_weight=0.5,
#                 head_loss_weight=1.0,
#                 moe_route_weight=1.0,
#                 **{k2: v2 for k2, v2 in base.items()
#                    if k2 not in ("prev_link_weight", "head_group_weight", "slot_diversity_weight",
#                                  "slot_load_balance_weight", "consistency_weight", "head_loss_weight", "moe_route_weight")},
#             )
#         )
#         # 逐个关
#         loss_ablations = [
#             ("no_prev_link", {"prev_link_weight": 0.0}),
#             ("no_head_group", {"head_group_weight": 0.0}),
#             ("no_slot_diversity", {"slot_diversity_weight": 0.0}),
#             ("no_slot_load_balance", {"slot_load_balance_weight": 0.0}),
#             ("no_consistency", {"consistency_weight": 0.0}),
#             ("no_head_loss", {"head_loss_weight": 0.0}),
#             ("no_moe_route", {"moe_route_weight": 0.0}),
#         ]
#         for tag, overrides in loss_ablations:
#             merged = {
#                 "prev_link_weight": 1.0,
#                 "head_group_weight": 0.05,
#                 "slot_diversity_weight": 0.01,
#                 "slot_load_balance_weight": 0.01,
#                 "consistency_weight": 0.5,
#                 "head_loss_weight": 1.0,
#                 "moe_route_weight": 1.0,
#             }
#             merged.update(overrides)
#             plans.append(
#                 ExperimentConfig(
#                     exp_name=f"ablation_loss_{tag}",
#                     model_name="v5",
#                     **merged,
#                     **{k2: v2 for k2, v2 in base.items()
#                        if k2 not in ("prev_link_weight", "head_group_weight", "slot_diversity_weight",
#                                      "slot_load_balance_weight", "consistency_weight", "head_loss_weight", "moe_route_weight")},
#                 )
#             )
#         return plans

#     raise ValueError(f"Unknown ablation type: {args.ablation}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Experiment pipeline for seq_pred_gnn")

    parser.add_argument("--run-mode", choices=["single", "ablation"], default="single")

    parser.add_argument("--exp-name", type=str, default="baseline_gcn")

    parser.add_argument(
        "--ablation",
        type=str,
        default="model",
        choices=["model", "model_core", "topk", "consistency", "v5_modules", "v5_structure", "moe_experts", "root_slots", "loss_weights"],
    )

    parser.add_argument("--moe-expert-candidates", type=str, default="1,3,5,8,10",
                        help="Comma-separated MoE expert counts for moe_experts ablation")
    parser.add_argument("--root-slot-candidates", type=str, default="8,16,32,48,64",
                        help="Comma-separated root slot counts for root_slots ablation")

    add_shared_experiment_args(
        parser,
        include_model_arg=True,
        default_model="gcn",
        default_lr=1e-2,
        early_stop_choices=("link_f1", "sentence_f1"),
        default_early_stop_metric="sentence_f1",
        include_resplit_train_size=True,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("==========================================")
    print(args.v5_structure_extra_module)
    print("==========================================")
    

    args.v5_structure_candidates = [
        x.strip() for x in args.v5_structure_candidates.split(",") if x.strip()
    ]
    seen = set()
    deduped = []
    for name in args.v5_structure_candidates:
        if name in seen:
            continue
        seen.add(name)
        deduped.append(name)
    args.v5_structure_candidates = deduped

    args.moe_expert_candidates = [
        int(x.strip()) for x in args.moe_expert_candidates.split(",") if x.strip()
    ]
    args.root_slot_candidates = [
        int(x.strip()) for x in args.root_slot_candidates.split(",") if x.strip()
    ]

    if args.ablation == "v5_structure":
        if not args.v5_structure_candidates:
            raise ValueError("No structure modules were provided for v5_structure ablation.")
        unknown = [
            m for m in args.v5_structure_candidates if m not in STRUCTURE_EXTRA_MODULE_CHOICES
        ]
        if unknown:
            raise ValueError(
                "Unknown v5 structure module(s): "
                + ", ".join(unknown)
                + "; valid choices: "
                + ", ".join(STRUCTURE_EXTRA_MODULE_CHOICES)
            )

    if args.run_mode == "single":
        cfg = ExperimentConfig(
            exp_name=args.exp_name,
            model_name=args.model,
            data_path=args.data_path,
            output_root=args.output_root,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            eval_every=args.eval_every,
            num_workers=args.num_workers,
            seed=args.seed,
            topk=args.topk,
            consistency_weight=args.consistency_weight,
            head_loss_weight=args.head_loss_weight,
            moe_route_weight=args.moe_route_weight,
            prev_link_weight=args.prev_link_weight,
            head_group_weight=args.head_group_weight,
            slot_diversity_weight=args.slot_diversity_weight,
            slot_load_balance_weight=args.slot_load_balance_weight,
            length_aware_link=args.length_aware_link,
            length_power=args.length_power,
            length_ref=args.length_ref,
            length_weight_min=args.length_weight_min,
            length_weight_max=args.length_weight_max,
            adj_matrix_weight=args.adj_matrix_weight,
            head_pointer_weight=args.head_pointer_weight,
            decode_mode=args.decode_mode,
            decode_beam_width=args.decode_beam_width,
            decode_beam_max_candidates=args.decode_beam_max_candidates,
            adj_matrix_max_pairs=args.adj_matrix_max_pairs,
            aux_warmup_epochs=args.aux_warmup_epochs,
            aux_ramp_epochs=args.aux_ramp_epochs,
            use_lr_scheduler=args.use_lr_scheduler,
            scheduler_factor=args.scheduler_factor,
            scheduler_patience=args.scheduler_patience,
            min_lr=args.min_lr,
            early_stop_patience=args.early_stop_patience,
            early_stop_metric=args.early_stop_metric,
            reset_logs=args.reset_logs,
            train_split_test_size=args.test_size,
            resplit_train_size=args.resplit_train_size,
            device=args.device,
            save_visualization=args.save_visualization,
            profile_flops_samples=args.profile_flops_samples,
            v5_use_root_slot=args.v5_use_root_slot,
            v5_use_geom_attn=args.v5_use_geom_attn,
            v5_use_prev_link=args.v5_use_prev_link,
            v5_use_head_group=args.v5_use_head_group,
            v5_use_slot_link_bias=args.v5_use_slot_link_bias,
            v5_moe_num_experts=args.v5_moe_num_experts,
            v5_num_root_slots=args.v5_num_root_slots,
            v5_structure_extra_module=args.v5_structure_extra_module,
        )
        run_single_experiment(cfg)
        return

    plans = build_ablation_plan(args)
    for cfg in plans:
        run_single_experiment(cfg)


if __name__ == "__main__":
    main()
