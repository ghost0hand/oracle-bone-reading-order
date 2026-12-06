"""Freeze a train/test split into a json file.

The split is drawn once and committed to ``datas/splits/``; training never
re-draws it. Page ids (the ``Rubbing`` field) are stored, not row indices.

    python scripts/make_split.py --data datas/raw/data.json --seed 42 \
        --out datas/splits/seed42.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datas/raw/data.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data_path = Path(args.data) if Path(args.data).is_absolute() else ROOT / args.data
    data = json.loads(data_path.read_text(encoding="utf-8"))
    ids = [item["Rubbing"] for item in data]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate Rubbing ids in data file; cannot build a stable split")

    idx = np.arange(len(data))
    train_idx, test_idx = train_test_split(
        idx, test_size=args.test_size, random_state=args.seed, shuffle=True
    )

    out = {
        "seed": args.seed,
        "test_size": args.test_size,
        "source": str(data_path.name),
        "train": [ids[int(i)] for i in train_idx],
        "test": [ids[int(i)] for i in test_idx],
    }
    out_path = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"train={len(out['train'])} test={len(out['test'])} -> {out_path}")


if __name__ == "__main__":
    main()
