"""Evaluation metric helpers for PulseGrid."""

from __future__ import annotations

from typing import Sequence


def weighted_mae(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    weights: Sequence[float],
) -> float:
    """Compute weighted Mean Absolute Error: sum(w_i * |t_i - p_i|) / sum(w_i).

    Specification:
    - All three sequences must have the same length (otherwise raise ``ValueError``).
    - All weights must be non-negative (raise ``ValueError`` if any ``w < 0``).
    - If sequences are empty or ``sum(weights) == 0.0``, safely return ``0.0``
      instead of raising ``ZeroDivisionError``.
    """
    if not (len(y_true) == len(y_pred) == len(weights)):
        raise ValueError("y_true, y_pred, and weights must have equal length")

    if any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative")

    total_weight = float(sum(weights))
    total_err = sum(abs(t - p) for t, p in zip(y_true, y_pred))
    return total_err / total_weight


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Compute unweighted macro-averaged F1 across all classes present in y_true/y_pred."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    if not y_true:
        return 0.0

    classes = sorted(set(y_true) | set(y_pred))
    f1_scores: list[float] = []
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1_scores) / len(f1_scores)
