"""Single source of truth for randomness and determinism."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every source of randomness. Call once, in the entry point."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    # required by torch.use_deterministic_algorithms on CUDA >= 10.2
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def worker_init_fn(worker_id: int) -> None:
    """Per-worker seeding; without this, augmentation streams repeat across workers."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_generator(seed: int) -> "torch.Generator":
    """Deterministic generator for DataLoader shuffle."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g
