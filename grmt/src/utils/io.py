"""Path resolution, config loading, run directory management."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

# project root: src/utils/io.py -> parents[2]
ROOT = Path(__file__).resolve().parents[2]


def resolve(path_like: str | Path) -> Path:
    """Resolve a config path relative to the project root, never to the cwd."""
    p = Path(path_like)
    return p if p.is_absolute() else (ROOT / p)


def load_yaml(path_like: str | Path) -> dict:
    with resolve(path_like).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(obj: dict, path_like: str | Path) -> None:
    path = resolve(path_like)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def make_run_dir(cfg: dict, seed: int, suffix: str = "") -> Path:
    """runs/YYYYMMDD_HHMM_<dataset>_<method>_seed<seed>[_suffix]"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    name = f"{stamp}_{cfg['data']['name']}_{cfg['model']['name']}_seed{seed}"
    if suffix:
        name += f"_{suffix}"
    run_dir = ROOT / "runs" / name
    (run_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions").mkdir(parents=True, exist_ok=True)
    return run_dir


def dump_env(run_dir: Path, extra: dict | None = None) -> None:
    """Freeze the environment: versions, GPU, git commit. Paste into the paper."""
    lines = [
        f"date: {datetime.now().isoformat(timespec='seconds')}",
        f"host: {platform.node()} / {platform.platform()}",
        f"python: {sys.version.split()[0]}",
    ]
    for mod in ("torch", "torchvision", "numpy", "yaml"):
        try:
            m = __import__(mod)
            lines.append(f"{mod}: {getattr(m, '__version__', 'unknown')}")
        except Exception:
            lines.append(f"{mod}: not installed")
    try:
        import torch

        lines.append(f"cuda: {torch.version.cuda}")
        lines.append(f"cudnn: {torch.backends.cudnn.version()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                lines.append(f"gpu{i}: {props.name} ({props.total_memory / 2**30:.1f} GiB)")
    except Exception:
        pass
    lines.append(f"git: {_git(['rev-parse', '--short', 'HEAD'])}")
    dirty = _git(["status", "--porcelain"])
    if dirty == "n/a":          # _git returns "n/a" for empty output; that means clean
        dirty = ""
    lines.append(f"git_dirty: {'yes' if dirty else 'no'}")
    if dirty:
        lines.append("  (uncommitted changes present; results are not traceable)")
    for k, v in (extra or {}).items():
        lines.append(f"{k}: {v}")
    (run_dir / "env.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _git(args: list[str]) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10
        )
        return (out.stdout or out.stderr).strip() or "n/a"
    except Exception:
        return "n/a"


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
