"""Unit tests for mini_cron."""

from datetime import datetime

import pytest

from mini_cron import matches_cron, parse_cron


def test_invalid_expressions() -> None:
    with pytest.raises(ValueError):
        parse_cron("* * * *")
    with pytest.raises(ValueError):
        parse_cron("60 * * * *")
    with pytest.raises(ValueError):
        parse_cron("*/0 * * * *")


def test_wildcards_and_exact_values() -> None:
    # 2026-04-06 is a Monday (cron weekday = 1)
    dt = datetime(2026, 4, 6, 9, 30)
    assert matches_cron("30 9 6 4 1", dt)
    assert matches_cron("30 9 * * *", dt)
    assert not matches_cron("31 9 * * *", dt)


def test_wildcard_step() -> None:
    sched = parse_cron("*/15 * * * *")
    assert sched.minutes == frozenset({0, 15, 30, 45})


def test_comma_lists() -> None:
    sched = parse_cron("0,15,45 8,12,18 * * 1,3,5")
    assert sched.minutes == frozenset({0, 15, 45})
    assert sched.hours == frozenset({8, 12, 18})
    assert sched.weekdays == frozenset({1, 3, 5})


def test_inclusive_range_and_stepped_range() -> None:
    sched_plain = parse_cron("10-12 * * * *")
    assert sched_plain.minutes == frozenset({10, 11, 12})

    sched_step = parse_cron("10-30/5 * * * *")
    assert sched_step.minutes == frozenset({10, 15, 20, 25, 30})
    assert matches_cron("10-30/5 9 * * *", datetime(2026, 4, 6, 9, 30))


def test_sunday_as_seven_matches_sunday() -> None:
    # 2026-04-05 is a Sunday (cron weekday = 0)
    sunday = datetime(2026, 4, 5, 9, 0)
    monday = datetime(2026, 4, 6, 9, 0)
    assert matches_cron("0 9 * * 0", sunday)
    assert matches_cron("0 9 * * 7", sunday)
    assert not matches_cron("0 9 * * 7", monday)


def test_weekday_range_ending_in_seven() -> None:
    # Fri(5), Sat(6), Sun(7 -> 0)
    sched = parse_cron("0 8 * * 5-7")
    assert sched.weekdays == frozenset({5, 6, 0})
    assert matches_cron("0 8 * * 5-7", datetime(2026, 4, 3, 8, 0))  # Friday
    assert matches_cron("0 8 * * 5-7", datetime(2026, 4, 4, 8, 0))  # Saturday
    assert matches_cron("0 8 * * 5-7", datetime(2026, 4, 5, 8, 0))  # Sunday
    assert not matches_cron("0 8 * * 5-7", datetime(2026, 4, 6, 8, 0))  # Monday
