"""Shared identity rules for grouped pure-duration labels."""

from __future__ import annotations

import re

from .schema import Panel, Series

_DURATION_LABEL = re.compile(
    r"^\s*(\d+(?:\.\d+)?|\.\d+)\s*"
    r"(milliseconds?|ms|seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h)\s*$",
    flags=re.IGNORECASE,
)


def _duration_parts(value: str | None) -> tuple[float, str] | None:
    """Parse a pure duration label into a number and canonical time unit."""
    if not isinstance(value, str):
        return None
    match = _DURATION_LABEL.fullmatch(value)
    if match is None:
        return None
    raw_unit = match.group(2).casefold()
    if raw_unit in {"ms", "millisecond", "milliseconds"}:
        unit = "ms"
    elif raw_unit in {"s", "sec", "secs", "second", "seconds"}:
        unit = "s"
    elif raw_unit in {"min", "mins", "minute", "minutes"}:
        unit = "min"
    else:
        unit = "h"
    return float(match.group(1)), unit


def is_grouped_time_duration_label(panel: Panel, series: Series, value: str) -> bool:
    """Allow a duration label only when its panel contains a true time gradient.

    At least two distinct numeric values, expressed in the same normalized time
    unit, must occur on different series in the same panel.
    """
    parsed = _duration_parts(value)
    if parsed is None:
        return False
    number, unit = parsed

    panel_values: dict[str, set[float]] = {}
    current_labels = {series.object_name, series.series_label}
    for candidate in panel.series:
        label = next(
            (
                candidate_value
                for candidate_value in (candidate.object_name, candidate.series_label)
                if _duration_parts(candidate_value) is not None
            ),
            None,
        )
        candidate_parts = _duration_parts(label)
        if candidate_parts is None or candidate_parts[1] != unit:
            continue
        panel_values.setdefault(candidate.series_id, set()).add(candidate_parts[0])

    distinct_values = {
        candidate_number
        for candidate_numbers in panel_values.values()
        for candidate_number in candidate_numbers
    }
    current_parts = {
        parts for candidate_value in current_labels
        if (parts := _duration_parts(candidate_value)) is not None
    }
    return (
        len(panel_values) >= 2
        and len(distinct_values) >= 2
        and (number, unit) in current_parts
    )
