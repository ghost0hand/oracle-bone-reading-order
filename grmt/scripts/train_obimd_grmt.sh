#!/usr/bin/env bash
# Train GRMT on OBIMD. The run directory is created by src/train/train.py.
# usage: bash scripts/train_obimd_grmt.sh [config] [seed]
set -euo pipefail

CONFIG=${1:-configs/obimd/grmt.yaml}
SEED=${2:-42}

export PYTHONHASHSEED=$SEED      # must be set before the interpreter starts

mkdir -p runs/_launches
LOG="runs/_launches/$(date +%Y%m%d_%H%M%S)_grmt_seed${SEED}.log"

if [[ -n "$(git status --porcelain 2>/dev/null)" ]]; then
  echo "[warn] uncommitted changes; this run cannot be traced to a commit"
fi

python -m src.train.train --config "$CONFIG" --seed "$SEED" 2>&1 | tee "$LOG"
echo "launch log: $LOG"
