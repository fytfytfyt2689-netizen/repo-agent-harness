"""Unit tests for src.splitter.split_by_group_time."""

import pytest

from src.splitter import split_by_group_time


def _sample_records() -> list[dict]:
    # 5 distinct groups with overlapping/staggered timestamps
    return [
        {"group_id": "g1", "timestamp": 1, "value": 10.0},
        {"group_id": "g1", "timestamp": 2, "value": 11.0},
        {"group_id": "g2", "timestamp": 3, "value": 12.0},
        {"group_id": "g2", "timestamp": 5, "value": 13.0},
        {"group_id": "g3", "timestamp": 6, "value": 14.0},
        {"group_id": "g3", "timestamp": 7, "value": 15.0},
        {"group_id": "g4", "timestamp": 8, "value": 16.0},
        {"group_id": "g4", "timestamp": 11, "value": 17.0},
        {"group_id": "g5", "timestamp": 10, "value": 18.0},
        {"group_id": "g5", "timestamp": 12, "value": 19.0},
    ]


def test_invalid_arguments_raise() -> None:
    recs = _sample_records()
    with pytest.raises(ValueError):
        split_by_group_time(recs, val_ratio=0.0)
    with pytest.raises(ValueError):
        split_by_group_time(recs, val_ratio=1.0)
    with pytest.raises(ValueError):
        split_by_group_time(recs, purge_gap=-1)
    with pytest.raises(ValueError):
        split_by_group_time([{"group_id": "only", "timestamp": 1, "value": 1.0}])


def test_no_group_leakage_across_train_and_val() -> None:
    recs = _sample_records()
    train, val = split_by_group_time(recs, val_ratio=0.2, purge_gap=0)
    train_groups = {r["group_id"] for r in train}
    val_groups = {r["group_id"] for r in val}
    # Last 1 of 5 groups (g5, min_ts=10) belongs exclusively to val
    assert val_groups == {"g5"}
    assert train_groups.isdisjoint(val_groups)
    assert len(val) == 2
    assert len(train) == 8


def test_purge_gap_strict_boundary() -> None:
    recs = _sample_records()
    # val_groups == {"g5"}, val_min_ts == 10, purge_gap == 3
    # Strictly keep train records with timestamp < 10 - 3 = 7 (i.e. <= 6)
    train, val = split_by_group_time(recs, val_ratio=0.2, purge_gap=3)
    val_min_ts = min(r["timestamp"] for r in val)
    assert val_min_ts == 10
    assert all(r["timestamp"] < val_min_ts - 3 for r in train)
    assert [r["timestamp"] for r in train] == [1, 2, 3, 5, 6]


def test_zero_purge_gap_keeps_all_train_group_records() -> None:
    recs = [
        {"group_id": "a", "timestamp": 1, "value": 1.0},
        {"group_id": "a", "timestamp": 4, "value": 2.0},
        {"group_id": "b", "timestamp": 5, "value": 3.0},
        {"group_id": "b", "timestamp": 6, "value": 4.0},
        {"group_id": "c", "timestamp": 8, "value": 5.0},
        {"group_id": "c", "timestamp": 9, "value": 6.0},
    ]
    train, val = split_by_group_time(recs, val_ratio=0.34, purge_gap=0)
    assert {r["group_id"] for r in val} == {"c"}
    assert {r["group_id"] for r in train} == {"a", "b"}
    assert len(train) == 4
