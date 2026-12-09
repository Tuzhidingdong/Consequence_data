"""Same-panel contrast engine.

For every pair of admitted series inside one panel the engine compares:

* documented condition values (shared slots that differ / are one-sided), and
* the aligned curve shape on a common x grid (overlap ratio, deltas).

The classification distinguishes real contrasts from pseudo contrasts (two
curves presented as a comparison although every shared condition is identical)
and from unsupported contrasts (curves differ without any documented condition
difference). No classification claims causality on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Profile
from .schema import Panel, Series

CLASS_REAL = "REAL_CONTRAST"
CLASS_PSEUDO = "PSEUDO_CONTRAST"
CLASS_UNSUPPORTED = "UNSUPPORTED_CONTRAST"
CLASS_COINCIDENT = "COINCIDENT_CONDITIONS_CONTRAST"
CLASS_INSUFFICIENT = "INSUFFICIENT_DATA"
CLASS_INCOMPATIBLE = "INCOMPATIBLE_UNITS"


@dataclass(frozen=True)
class ContrastPair:
    bundle: str
    panel_id: str
    series_a: str
    series_b: str
    classification: str
    condition_differences: tuple[str, ...]
    one_sided_conditions: tuple[str, ...]
    overlap_points: int
    overlap_ratio: float | None
    mean_abs_delta: float | None
    max_abs_delta: float | None
    reasons: tuple[str, ...]


def _signature(panel: Panel, series: Series) -> dict[str, tuple[str, str, str]]:
    effective = panel.effective_slots(series)
    return {
        slot: (condition.value_key(), condition.unit or "", condition.source_level or "")
        for slot, condition in effective.items()
        if condition.status == "REPORTED" and condition.value is not None
    }


def _compare_conditions(
    left: dict[str, tuple[str, str, str]], right: dict[str, tuple[str, str, str]]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    shared = sorted(set(left) & set(right))
    differences = tuple(
        slot
        for slot in shared
        if left[slot][0] != right[slot][0] or left[slot][1] != right[slot][1]
    )
    one_sided = tuple(sorted(slot for slot in set(left) | set(right) if (slot in left) != (slot in right)))
    return differences, one_sided


def _interp(x: list[float], y: list[float], grid: np.ndarray) -> np.ndarray | None:
    pairs = sorted(
        (float(px), float(py))
        for px, py in zip(x, y)
        if np.isfinite(px) and np.isfinite(py)
    )
    if len(pairs) < 2:
        return None
    xs = np.array([item[0] for item in pairs])
    ys = np.array([item[1] for item in pairs])
    unique_x, inverse = np.unique(xs, return_inverse=True)
    if unique_x.size < 2:
        return None
    sums = np.zeros(unique_x.size)
    counts = np.zeros(unique_x.size)
    np.add.at(sums, inverse, ys)
    np.add.at(counts, inverse, 1.0)
    return np.interp(grid, unique_x, sums / counts)


def compare_series(
    bundle: str, panel: Panel, left: Series, right: Series, profile: Profile
) -> ContrastPair:
    """Compare one ordered pair of series deterministically."""
    signature_left = _signature(panel, left)
    signature_right = _signature(panel, right)
    differences, one_sided = _compare_conditions(signature_left, signature_right)

    reasons: list[str] = []
    if left.y_unit and right.y_unit and left.y_unit != right.y_unit:
        return ContrastPair(
            bundle, panel.panel_id, left.series_id, right.series_id, CLASS_INCOMPATIBLE,
            differences, one_sided, 0, None, None, None,
            ("different y units",),
        )

    paired_left = left.curve.paired()
    paired_right = right.curve.paired()
    x_left = [item[0] for item in paired_left]
    y_left = [item[1] for item in paired_left]
    x_right = [item[0] for item in paired_right]
    y_right = [item[1] for item in paired_right]

    if len(paired_left) < 2 or len(paired_right) < 2:
        reasons.append("fewer than two paired points")
        return ContrastPair(
            bundle, panel.panel_id, left.series_id, right.series_id,
            CLASS_INSUFFICIENT, differences, one_sided, 0, None, None, None,
            tuple(reasons),
        )

    low = max(min(x_left), min(x_right))
    high = min(max(x_left), max(x_right))
    if high <= low:
        reasons.append("no common x range")
        return ContrastPair(
            bundle, panel.panel_id, left.series_id, right.series_id,
            CLASS_INSUFFICIENT, differences, one_sided, 0, None, None, None,
            tuple(reasons),
        )

    grid = np.linspace(low, high, int(profile.contrast.grid_size))
    values_left = _interp(x_left, y_left, grid)
    values_right = _interp(x_right, y_right, grid)
    if values_left is None or values_right is None:
        reasons.append("cannot interpolate on the common grid")
        return ContrastPair(
            bundle, panel.panel_id, left.series_id, right.series_id,
            CLASS_INSUFFICIENT, differences, one_sided, 0, None, None, None,
            tuple(reasons),
        )

    delta = np.abs(values_left - values_right)
    span = max(float(np.ptp(values_left)), float(np.ptp(values_right)), 1e-12)
    close = delta <= profile.contrast.tolerance * span
    overlap = float(np.mean(close))
    overlap_points = int(np.count_nonzero(close))
    mean_delta = float(np.mean(delta))
    max_delta = float(np.max(delta))

    if differences:
        reasons.append("documented condition values differ")
        if overlap >= profile.contrast.pseudo_overlap:
            classification = CLASS_COINCIDENT
            reasons.append("curves coincide despite condition differences")
        else:
            classification = CLASS_REAL
    else:
        reasons.append("no documented condition difference")
        if overlap >= profile.contrast.pseudo_overlap:
            classification = CLASS_PSEUDO
            reasons.append("curves coincide and conditions are identical")
        else:
            classification = CLASS_UNSUPPORTED
            reasons.append("curves diverge without condition evidence")
    if one_sided:
        reasons.append("some conditions are one-sided")

    return ContrastPair(
        bundle=bundle,
        panel_id=panel.panel_id,
        series_a=left.series_id,
        series_b=right.series_id,
        classification=classification,
        condition_differences=differences,
        one_sided_conditions=one_sided,
        overlap_points=overlap_points,
        overlap_ratio=overlap,
        mean_abs_delta=mean_delta,
        max_abs_delta=max_delta,
        reasons=tuple(reasons),
    )


def compare_panel(
    bundle: str,
    panel: Panel,
    profile: Profile,
    allowed_ids: set[str] | None = None,
) -> list[ContrastPair]:
    """Compare every eligible pair in a panel in deterministic order."""
    series = sorted(
        (
            item
            for item in panel.series
            if item.curve.points and (allowed_ids is None or item.series_id in allowed_ids)
        ),
        key=lambda item: item.series_id,
    )
    pairs = [
        (series[i], series[j])
        for i in range(len(series))
        for j in range(i + 1, len(series))
    ][: profile.contrast.max_pairs_per_panel]
    return [compare_series(bundle, panel, left, right, profile) for left, right in pairs]
