#!/usr/bin/env bash
# Evaluate a GRMT checkpoint on the frozen test split (beam-8, top-15).
# usage: bash scripts/eval_obimd_grmt.sh <checkpoint> [config] [device]
set -euo pipefail

CKPT=${1:?usage: bash scripts/eval_obimd_grmt.sh <checkpoint> [config] [device]}
CONFIG=${2:-configs/obimd/grmt.yaml}
DEVICE=${3:-cuda:0}

python -m src.eval.main --config "$CONFIG" --checkpoint "$CKPT" --device "$DEVICE"
