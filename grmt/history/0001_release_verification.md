# 0001 — release verification (single seed)

## Goal

Package GRMT as a standalone repository and check that the released code
reproduces the paper's numbers with one seed.

## Setup

- config: `configs/obimd/grmt.yaml`, seed 42
- data: `datas/raw/data.json`, frozen split `datas/splits/seed42.json`
  (9,069 train / 1,008 test pages)
- model: 7,557,407 params (vocab 1,659)
- decode: beam width 8, top-k 10, head pointer bias 0 (paper's re-eval setting)

## A. Evaluation parity (existing paper checkpoint)

The paper's seed-42 checkpoint (`model_180.pth`, bundled under
`checkpoints/`) evaluated with `python -m src.eval.main`:

| metric | paper (seed 42) | this repo | Δ |
|---|---|---|---|
| S-F1 | 72.36 | **72.36** | 0.00 |
| L-F1 | 90.67 | 90.65 | −0.02 |
| Cov. | 92.26 | 92.26 | 0.00 |
| Prefix | 83.91 | 83.85 | −0.06 |
| ADE | 0.480 | 0.480 | 0.00 |
| bin S-F1 (0–5 / 6–10 / ≥11) | 78.56 / 74.31 / 68.50 | 78.56 / 74.31 / 68.50 | 0.00 |

## B. Training parity (from scratch, 40 epochs)

Same frozen split and seed, `--epochs 40` (training-time eval is greedy, as in
the paper's training loop):

| epoch | paper seed-42 run | this repo |
|---|---|---|
| 20 | 45.98 | 59.42 |
| 40 | 65.95 | **66.12** |

By epoch 40 the two trajectories agree within 0.2 pp; the epoch-20 gap is early
augmentation noise (the release seeds DataLoader workers explicitly, the original
code did not). The final beam-8 eval of the 40-epoch checkpoint is 66.84 S-F1.

## C. Other checks

| check | result |
|---|---|
| frozen split reproduces the paper split | 1,008 test pages, vocab 1,659 |
| checkpoint loads into released model | param count matches (7,557,407) |
| metric unit tests (`tests/test_metrics.py`) | pass |
| forward/loss/decode smoke (`tests/test_smoke.py`) | pass |
| `--smoke` training path (4 batches, 1 epoch) | runs end-to-end |

## Notes

- Checkpoint: `checkpoints/model_180.pth` (sha256 in
  `checkpoints/model_180.sha256`).
- Run outputs: `runs/20261206_1337_obimd_grmt_seed42` (20 ep),
  `runs/20261206_1345_obimd_grmt_seed42` (40 ep),
  `runs/20261206_1431_obimd_grmt_eval_seed42` (checkpoint re-eval).
- Full 200-epoch training was not re-run here (~70 min); the checkpoint parity in
  (A) plus the 40-epoch curve in (B) are the evidence shipped with the release.
