# GRMT — reference implementation

This directory holds the reference implementation of the AAAI 2027 paper
*Recovering Textual Structures of Oracle Bone Inscriptions via Geometry-Aware
Relation Modeling*. The top-level [`../README.md`](../README.md) is the project
page (abstract, results, annotation toolkit); this file is the working manual for
the package.

Given the character boxes of one rubbing, the model predicts **several** ordered
character chains (one per inscription sentence) in a single forward pass — a
reading forest, not a single page-level permutation.

> This package contains the method and its training/evaluation pipeline only.
> Baseline implementations and ablation bookkeeping scripts are not included.
> Ablation switches live in `ABLATION_PRESETS` in `src/models/grmt.py`.

## Layout

```
configs/obimd/grmt.yaml   data / model / train / eval configuration
datas/                    data schema + frozen split (raw json not committed)
scripts/                  launch scripts, split generator, pretrained eval
src/models/               GRMT, geometry-aware attention, MoE FFN, losses
src/utils/                dataset, forest decoding, metrics, seed / io / logging
src/train/                training entry and epoch loop
src/eval/                 the single evaluation entry point
checkpoints/              released seed-42 weights (30 MB) + sha256
tests/                    metric unit tests + forward/loss/decode smoke test
history/                  experiment cards (what was run, with which config)
runs/                     run outputs (gitignored)
```

## Install

```bash
pip install -r requirements.txt
```

Python ≥ 3.9. Training wants a CUDA GPU (24 GB is plenty: batch 128 with the
node-budget sampler peaks well below 10 GB). Evaluation and tests run on CPU.

## Data

See [`datas/README.md`](datas/README.md). One JSON file, one entry per rubbing,
each with character boxes, character-class labels and the gold sentence groups.
Put it at `datas/raw/data.json`; the frozen split `datas/splits/seed42.json` is
already committed, so training never re-draws the split.

## Evaluate the released checkpoint

```bash
bash scripts/eval_pretrained.sh        # -> S-F1 72.36 on the frozen test split
```

The weights are tracked in git at `checkpoints/model_180.pth`
(`sha256 cd1bccad…a7eb8`, see `checkpoints/model_180.sha256`). Decoding follows
the paper setting: beam width 8, top-k 10, no head-pointer bias.

## Train

```bash
bash scripts/train_obimd_grmt.sh configs/obimd/grmt.yaml 42
# or directly
python -m src.train.train --config configs/obimd/grmt.yaml --seed 42
```

Each run writes `runs/<timestamp>_obimd_grmt_seed42/` with `config.yaml`,
`env.txt`, `stdout.log`, `metrics.jsonl`, `ckpt/` and `predictions/`. Model
selection uses `train.select_metric` (default `link_f1`, the criterion used for
the paper's checkpoints); the reported numbers come from a beam-8 re-evaluation
of the best checkpoint.

## Evaluate any checkpoint

```bash
bash scripts/eval_obimd_grmt.sh runs/<run>/ckpt/model_180.pth
# or
python -m src.eval.main --config configs/obimd/grmt.yaml \
    --checkpoint runs/<run>/ckpt/model_180.pth
```

## Metrics

The evaluation dump follows the paper's definitions (see `src/utils/metrics.py`):

- **S-F1** — pooled sentence-level precision/recall/F1; a predicted chain counts
  only if both its node set and its internal order match a gold sentence exactly.
- **L-F1** — edge-level F1 over next-character edges.
- **Cov.** — fraction of gold characters covered by the matched predicted chains
  (chains matched one-to-one by maximum contiguous-block overlap).
- **Prefix** — fraction of gold characters on the correct prefix of a matched
  chain (longest common prefix).
- **ADE** — mean absolute displacement between the predicted and gold position of
  a character inside its chain.

`metrics.json` additionally carries head-F1, the valid-chain rate and the
per-length buckets; they are diagnostics and are not reported in the paper.

## Reported numbers

The paper reports **74.47 ± 2.22 S-F1 / 90.44 ± 0.36 L-F1 / 0.557 ± 0.129 ADE**
on OBIMD (mean over five seeds); the tables, backbone comparison and ablations are
in the paper.

The checkpoint tracked here is the **seed-42** run. Re-evaluating it with this
code gives S-F1 72.36 / L-F1 90.65 / Cov. 92.26 / Prefix 83.85 / ADE 0.480 — a
single-seed result inside the five-seed spread, which is why the paper reports
means over seeds.

## Honest notes on the protocol

- The test split is also used for checkpoint selection inside the training loop
  (same protocol as the paper). For a clean val/test separation, carve out a
  validation split from `datas/splits/*.json` and point the evaluation at it.
- The released config is the full model (all components on). Ablation switches
  are constructor flags in `src/models/grmt.py` and change the forward path only;
  `ABLATION_PRESETS` names the variants used in the paper's ablation table.
- `history/0001_release_verification.md` records the single-seed check: the
  released code re-evaluates the checkpoint to S-F1 72.36 (the value recorded for
  it), and a 40-epoch from-scratch run matches the reference training trajectory
  within 0.2 pp at epoch 40.

## Tests

```bash
python -m pytest tests -q      # metric unit tests + forward/loss/decode smoke
```

## Licence

MIT — see [`../LICENSE`](../LICENSE).
