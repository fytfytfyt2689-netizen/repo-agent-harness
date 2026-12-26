"""Minimal deterministic shard evaluation pipeline for PulseGrid."""

from __future__ import annotations

from typing import Any

from src.metrics import macro_f1, weighted_mae
from src.splitter import split_by_group_time


def run_eval_shard(
    shard_id: str,
    y_true: list[float],
    y_pred: list[float],
    weights: list[float],
    labels_true: list[int],
    labels_pred: list[int],
) -> dict[str, Any]:
    """Evaluate a single telemetry shard and return summary metrics."""
    wmae = weighted_mae(y_true, y_pred, weights)
    f1 = macro_f1(labels_true, labels_pred)
    return {
        "shard_id": shard_id,
        "weighted_mae": round(wmae, 6),
        "macro_f1": round(f1, 6),
        "count": len(y_true),
    }


def build_split_summary(
    records: list[dict[str, Any]],
    val_ratio: float = 0.2,
    purge_gap: int = 3,
) -> dict[str, Any]:
    """Run temporal group splitting and summarize counts and group overlap."""
    train, val = split_by_group_time(records, val_ratio=val_ratio, purge_gap=purge_gap)
    train_groups = {r["group_id"] for r in train}
    val_groups = {r["group_id"] for r in val}
    return {
        "train_count": len(train),
        "val_count": len(val),
        "leaked_groups": sorted(train_groups & val_groups),
    }
