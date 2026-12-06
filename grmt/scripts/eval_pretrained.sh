#!/usr/bin/env bash
# Evaluate the released seed-42 checkpoint (72.36 S-F1 on the frozen test split).
# usage: bash scripts/eval_pretrained.sh [config] [device]
set -euo pipefail

CONFIG=${1:-configs/obimd/grmt.yaml}
DEVICE=${2:-cuda:0}
CKPT=${CKPT:-checkpoints/model_180.pth}

if [[ ! -f "$CKPT" ]]; then
  echo "[error] checkpoint not found: $CKPT"
  echo "        Weights ship with the repo under grmt/checkpoints/."
  echo "        Set CKPT=/path/to/model_180.pth to use another file."
  exit 1
fi

python -m src.eval.main --config "$CONFIG" --checkpoint "$CKPT" --device "$DEVICE"
