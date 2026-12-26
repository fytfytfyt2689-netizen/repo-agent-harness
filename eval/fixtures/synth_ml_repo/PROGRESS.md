# Experiment Progress Log

## 2026-03-10 — exp_040
- Baseline `linear_ridge_signal_v2` with `window_size=32`.
- Converged at epoch 120; `val_macro_f1=0.8120`, `val_weighted_mae=0.1840`.

## 2026-03-15 — exp_041
- Upgraded feature pipeline to `linear_ridge_signal_v3` (`window_size=48`, cosine warmup).
- Converged at epoch 162; `val_macro_f1=0.8495`, `val_weighted_mae=0.1512`.

## 2026-03-22 — exp_042
- Config: `configs/exp_v3.yaml`.
- Logged full training run to `logs/train_huge.log` and final eval JSON to `logs/exp_042_eval.json`.
- **Open Audit Item**: `data/registry.csv` appears to contain stale/inflated numbers for `exp_042` compared against `logs/exp_042_eval.json` and `logs/train_huge.log`. Needs verification.
- **Open Bug #1**: `src/splitter.py` (`split_by_group_time`) leaks sensor groups across train/val splits and has an off-by-one purge gap boundary.
- **Open Bug #2**: `src/metrics.py` (`weighted_mae`) crashed with `ZeroDivisionError` on zero-weight shards during `exp_042` and produces misweighted scores on non-uniform weights.

## 2026-03-28 — exp_043
- Config: `configs/exp_v4_ablation.yaml` (increased `window_size=64`, `purge_gap=5`).
- Batch evaluation written to `logs/eval_batch_043.log`; sensor drift warning observed on one sensor.
