from .model import ARPointerForestModel
from .eval_adapter import ARPointerEvalAdapter


def train_ar_pointer(*args, **kwargs):
    from .train import train_ar_pointer as _train_ar_pointer
    return _train_ar_pointer(*args, **kwargs)

__all__ = [
    "ARPointerForestModel",
    "ARPointerEvalAdapter",
    "train_ar_pointer",
]
