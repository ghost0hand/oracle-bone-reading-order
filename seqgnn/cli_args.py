import argparse
from typing import Sequence

from seqgnn.models import MODEL_NAME_CHOICES, STRUCTURE_EXTRA_MODULE_CHOICES


DEFAULT_EARLY_STOP_CHOICES = (
    "link_f1",
    "sentence_exact_match",
    "valid_chain_rate",
    "head_f1",
    "prefix_ratio",
    "head_pointer_acc",
    "ade",
)


def add_shared_experiment_args(
    parser: argparse.ArgumentParser,
    *,
    include_model_arg: bool,
    default_model: str,
    default_lr: float,
    early_stop_choices: Sequence[str] = DEFAULT_EARLY_STOP_CHOICES,
    default_early_stop_metric: str = "link_f1",
    include_resplit_train_size: bool = True,
) -> argparse.ArgumentParser:
    """Register experiment CLI arguments shared by train/eval entrypoints."""
    if include_model_arg:
        parser.add_argument(
            "--model",
            type=str,
            default=default_model,
            choices=list(MODEL_NAME_CHOICES),
        )

    parser.add_argument("--data-path", type=str, default="data.json")
    parser.add_argument("--output-root", type=str, default="experiments")

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=default_lr)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.1)
    if include_resplit_train_size:
        parser.add_argument("--resplit-train-size", type=float, default=None)

    parser.add_argument("--topk", type=int, default=0)
    parser.add_argument("--consistency-weight", type=float, default=0.5)
    parser.add_argument("--head-loss-weight", type=float, default=1.0)
    parser.add_argument("--moe-route-weight", type=float, default=0.0)
    parser.add_argument("--prev-link-weight", type=float, default=1.0)
    parser.add_argument("--head-group-weight", type=float, default=0.05)
    parser.add_argument("--slot-diversity-weight", type=float, default=0.01)
    parser.add_argument("--slot-load-balance-weight", type=float, default=0.01)
    parser.add_argument("--length-aware-link", action="store_true")
    parser.add_argument("--length-power", type=float, default=0.5)
    parser.add_argument("--length-ref", type=float, default=10.0)
    parser.add_argument("--length-weight-min", type=float, default=0.3)
    parser.add_argument("--length-weight-max", type=float, default=2.0)
    parser.add_argument("--root-pair-weight", type=float, default=0.0)
    parser.add_argument("--adj-matrix-weight", type=float, default=0.0)
    parser.add_argument("--head-pointer-weight", type=float, default=0.0)
    parser.add_argument("--decode-mode", type=str, choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--decode-beam-width", type=int, default=8)
    parser.add_argument("--decode-beam-max-candidates", type=int, default=32)
    parser.add_argument("--root-pair-max-pairs", type=int, default=4096)
    parser.add_argument("--adj-matrix-max-pairs", type=int, default=4096)
    parser.add_argument("--aux-warmup-epochs", type=int, default=10)
    parser.add_argument("--aux-ramp-epochs", type=int, default=20)
    parser.add_argument("--use-lr-scheduler", action="store_true", default=True)
    parser.add_argument("--no-lr-scheduler", dest="use_lr_scheduler", action="store_false")
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--scheduler-patience", type=int, default=2)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument(
        "--early-stop-metric",
        choices=list(early_stop_choices),
        default=default_early_stop_metric,
    )
    parser.add_argument("--reset-logs", action="store_true", default=True)
    parser.add_argument("--no-reset-logs", dest="reset_logs", action="store_false")

    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save-visualization", action="store_true")
    parser.add_argument("--profile-flops-samples", type=int, default=32)

    parser.add_argument("--v5-use-root-slot", action="store_true", default=True)
    parser.add_argument("--no-v5-use-root-slot", dest="v5_use_root_slot", action="store_false")
    parser.add_argument("--v5-use-geom-attn", action="store_true", default=True)
    parser.add_argument("--no-v5-use-geom-attn", dest="v5_use_geom_attn", action="store_false")
    parser.add_argument("--v5-use-prev-link", action="store_true", default=True)
    parser.add_argument("--no-v5-use-prev-link", dest="v5_use_prev_link", action="store_false")
    parser.add_argument("--v5-use-head-group", action="store_true", default=True)
    parser.add_argument("--no-v5-use-head-group", dest="v5_use_head_group", action="store_false")
    parser.add_argument("--v5-use-slot-link-bias", action="store_true", default=True)
    parser.add_argument("--no-v5-use-slot-link-bias", dest="v5_use_slot_link_bias", action="store_false")
    parser.add_argument("--v5-moe-num-experts", type=int, default=1)
    parser.add_argument("--v5-num-root-slots", type=int, default=32)
    parser.add_argument(
        "--v5-structure-extra-module",
        type=str,
        default="geom",
        help="Structure module name used by V5 structure_extra_module",
    )
    parser.add_argument(
        "--v5-structure-candidates",
        type=str,
        default=",".join(STRUCTURE_EXTRA_MODULE_CHOICES),
        help="Comma-separated structure module candidates for v5_structure plans",
    )
    return parser