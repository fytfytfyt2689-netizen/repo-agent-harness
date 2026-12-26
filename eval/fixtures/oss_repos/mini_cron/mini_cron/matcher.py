"""5-field cron expression parser and datetime matcher.

Fields: minute (0-59), hour (0-23), day-of-month (1-31), month (1-12), day-of-week (0-7).
In day-of-week, both 0 and 7 represent Sunday (1=Monday .. 6=Saturday).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


def _parse_field(expr: str, min_val: int, max_val: int, *, is_weekday: bool = False) -> frozenset[int]:
    """Parse a single cron field into the set of matched integer values.

    Specification:
    - Supports ``*``, ``*/step``, ``N``, ``A-B``, ``A-B/step``, and comma-separated lists.
    - Ranges ``A-B`` and stepped ranges ``A-B/step`` are INCLUSIVE of both ``A`` and ``B``
      (e.g., ``10-30/5`` yields ``{10, 15, 20, 25, 30}``).
    - For ``is_weekday=True``, both ``0`` and ``7`` are valid inputs representing Sunday
      and MUST be normalized to ``0`` in the returned set (so ``5-7`` yields ``{5, 6, 0}``).
    """
    values: set[int] = set()
    for part in expr.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"Empty cron token in {expr!r}")

        step = 1
        if "/" in part:
            base, step_str = part.split("/", 1)
            step = int(step_str)
            if step <= 0:
                raise ValueError(f"Cron step must be > 0, got {step}")
        else:
            base = part

        if base == "*":
            for v in range(min_val, max_val + 1, step):
                values.add(v)
        elif "-" in base:
            start_s, end_s = base.split("-", 1)
            start, end = int(start_s), int(end_s)
            if start < min_val or end > max_val or start > end:
                raise ValueError(f"Cron range out of bounds: {part!r}")
            for v in range(start, end, step):
                values.add(v)
        else:
            val = int(base)
            if val < min_val or val > max_val:
                raise ValueError(f"Cron value out of bounds: {val}")
            values.add(val)

    return frozenset(values)


@dataclass(frozen=True)
class CronSchedule:
    """Compiled 5-field cron schedule."""

    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]

    def matches(self, dt: datetime) -> bool:
        """Return True iff ``dt`` matches all 5 cron fields.

        Cron weekday convention: Sunday=0, Monday=1, ..., Saturday=6.
        Python ``dt.weekday()``: Monday=0, ..., Sunday=6 -> ``(dt.weekday() + 1) % 7``.
        """
        cron_dow = (dt.weekday() + 1) % 7
        return (
            dt.minute in self.minutes
            and dt.hour in self.hours
            and dt.day in self.days
            and dt.month in self.months
            and cron_dow in self.weekdays
        )


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression string."""
    parts = expression.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Cron expression must have 5 fields, got {len(parts)}: {expression!r}")
    return CronSchedule(
        minutes=_parse_field(parts[0], 0, 59),
        hours=_parse_field(parts[1], 0, 23),
        days=_parse_field(parts[2], 1, 31),
        months=_parse_field(parts[3], 1, 12),
        weekdays=_parse_field(parts[4], 0, 6, is_weekday=True),
    )


def matches_cron(expression: str, dt: datetime) -> bool:
    """Convenience wrapper to parse ``expression`` and match against ``dt``."""
    return parse_cron(expression).matches(dt)
