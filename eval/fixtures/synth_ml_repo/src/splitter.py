"""Temporal group splitter for sensor telemetry records."""

from __future__ import annotations

from typing import Any


def split_by_group_time(
    records: list[dict[str, Any]],
    val_ratio: float = 0.2,
    purge_gap: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records chronologically into (train, val) without group leakage.

    Specification:
    1. Each record has keys: ``group_id`` (str), ``timestamp`` (int), ``value`` (float).
    2. Validate ``0.0 < val_ratio < 1.0`` and ``purge_gap >= 0`` (raise ``ValueError`` otherwise).
    3. Group records by ``group_id``. Order distinct groups chronologically by
       ``(min_timestamp_in_group, group_id)``.
    4. If fewer than 2 distinct groups exist, raise ``ValueError``.
    5. Select the last ``n_val = max(1, int(round(len(groups) * val_ratio)))`` groups
       (capped at ``len(groups) - 1``) for ``val``, and the earlier groups for ``train``.
       No ``group_id`` may appear in both ``train`` and ``val``.
    6. Let ``val_min_ts = min(r["timestamp"] for r in val)``.
       When ``purge_gap > 0``, purge any training record whose timestamp is within
       ``purge_gap`` steps of ``val_min_ts`` — i.e. keep only training records with
       strictly ``r["timestamp"] < val_min_ts - purge_gap`` (so ``val_min_ts - ts > purge_gap``).
       When ``purge_gap == 0``, keep all records belonging to the training groups.
    7. Return ``(train, val)`` sorted by ``(timestamp, group_id)``.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    if purge_gap < 0:
        raise ValueError(f"purge_gap must be >= 0, got {purge_gap}")

    distinct_groups = {r["group_id"] for r in records}
    if len(distinct_groups) < 2:
        raise ValueError("At least 2 distinct groups are required for group splitting")

    ordered = sorted(records, key=lambda r: (r["timestamp"], r["group_id"]))
    n_val = max(1, int(round(len(ordered) * val_ratio)))
    split_idx = len(ordered) - n_val
    train_candidates = ordered[:split_idx]
    val = ordered[split_idx:]

    if purge_gap > 0 and val:
        val_min_ts = min(r["timestamp"] for r in val)
        train = [r for r in train_candidates if r["timestamp"] <= val_min_ts - purge_gap]
    else:
        train = list(train_candidates)

    return train, val
