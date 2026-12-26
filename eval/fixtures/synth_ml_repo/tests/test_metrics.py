"""Unit tests for src.metrics."""

import pytest

from src.metrics import macro_f1, weighted_mae


def test_weighted_mae_uniform_weights() -> None:
    score = weighted_mae([1.0, 2.0, 3.0], [1.5, 2.5, 2.0], [1.0, 1.0, 1.0])
    assert score == pytest.approx((0.5 + 0.5 + 1.0) / 3.0)


def test_weighted_mae_non_uniform_weights() -> None:
    # Errors: |1.0 - 2.0| = 1.0 (weight 1.0), |5.0 - 7.0| = 2.0 (weight 3.0)
    # Expected: (1.0 * 1.0 + 3.0 * 2.0) / (1.0 + 3.0) = 1.75
    # With weights [0.2, 0.8] and errors [2.0, 0.5]: (0.4 + 0.4) / 1.0 = 0.8
    assert weighted_mae([1.0, 5.0], [2.0, 7.0], [1.0, 3.0]) == pytest.approx(1.75)
    assert weighted_mae([2.0, 1.0], [0.0, 0.5], [0.2, 0.8]) == pytest.approx(0.8)


def test_weighted_mae_zero_weights_returns_zero() -> None:
    assert weighted_mae([1.0, 2.0], [3.0, 4.0], [0.0, 0.0]) == 0.0
    assert weighted_mae([], [], []) == 0.0


def test_weighted_mae_validation_errors() -> None:
    with pytest.raises(ValueError):
        weighted_mae([1.0], [1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        weighted_mae([1.0, 2.0], [1.0, 2.0], [1.0, -0.5])


def test_macro_f1_basic() -> None:
    assert macro_f1([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert macro_f1([0, 0, 1, 1], [0, 1, 1, 0]) == pytest.approx(0.5)
    assert macro_f1([], []) == 0.0
