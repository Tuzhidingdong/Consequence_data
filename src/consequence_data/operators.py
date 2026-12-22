"""Pure numeric curve operators and deterministic outcome measures."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable, Sequence

import numpy as np


def _pairs(x: Iterable[float], y: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(list(x), dtype=float)
    ya = np.asarray(list(y), dtype=float)
    if xa.shape != ya.shape:
        raise ValueError("x and y must have the same length")
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if xa.size == 0:
        return xa, ya
    order = np.argsort(xa, kind="stable")
    xa, ya = xa[order], ya[order]
    unique_x, inverse = np.unique(xa, return_inverse=True)
    if unique_x.size != xa.size:
        sums = np.zeros(unique_x.size, dtype=float)
        counts = np.zeros(unique_x.size, dtype=float)
        np.add.at(sums, inverse, ya)
        np.add.at(counts, inverse, 1.0)
        return unique_x, sums / counts
    return xa, ya


def resample_linear(x: Sequence[float], y: Sequence[float], n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    if n < 2:
        raise ValueError("n must be at least 2")
    xa, ya = _pairs(x, y)
    if xa.size < 2 or xa[-1] <= xa[0]:
        return np.empty(0), np.empty(0)
    grid = np.linspace(float(xa[0]), float(xa[-1]), int(n))
    return grid, np.interp(grid, xa, ya)


def moving_average(y: Sequence[float], window: int = 5) -> np.ndarray:
    values = np.asarray(list(y), dtype=float)
    values = np.where(np.isfinite(values), values, np.nan)
    if window <= 1 or values.size == 0:
        return values.copy()
    window = min(int(window), int(values.size))
    kernel = np.ones(window, dtype=float)
    sums = np.convolve(np.nan_to_num(values, nan=0.0), kernel, mode="same")
    counts = np.convolve(np.isfinite(values).astype(float), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        smoothed = sums / counts
    smoothed[counts == 0] = np.nan
    return smoothed


def finite_difference(x: Sequence[float], y: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    xa, ya = _pairs(x, y)
    if xa.size < 2:
        return np.empty(0), np.empty(0)
    return xa, np.gradient(ya, xa)


def trapezoid_integral(x: Sequence[float], y: Sequence[float]) -> float:
    xa, ya = _pairs(x, y)
    if xa.size < 2:
        return 0.0
    return float(np.trapezoid(ya, xa))


@dataclass(frozen=True)
class FitResult:
    slope: float
    intercept: float
    r2: float
    n: int


def linear_fit(x: Sequence[float], y: Sequence[float]) -> FitResult:
    xa, ya = _pairs(x, y)
    if xa.size < 2 or np.ptp(xa) == 0:
        return FitResult(0.0, float(ya[0]) if ya.size else 0.0, 0.0, int(xa.size))
    slope, intercept = np.polyfit(xa, ya, 1)
    predicted = slope * xa + intercept
    residual = float(np.sum((ya - predicted) ** 2))
    total = float(np.sum((ya - np.mean(ya)) ** 2))
    r2 = 1.0 - residual / total if total > 0 else 0.0
    return FitResult(float(slope), float(intercept), float(r2), int(xa.size))


@dataclass(frozen=True)
class OutcomeResult:
    value: float | None
    dispersion: float | None
    n_points_used: int
    is_right_censored: bool
    status: str
    diagnostics: dict[str, Any]


def _mad(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    median = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - median)))


def _empty(status: str, diagnostics: dict[str, Any] | None = None) -> OutcomeResult:
    return OutcomeResult(None, None, 0, False, status, diagnostics or {})


def trimmed_plateau_mean(
    x: Sequence[float], y: Sequence[float], *, burn_in_x: float = 0.0,
    trim_fraction: float = 0.1, min_post_burnin_points: int = 3,
) -> OutcomeResult:
    xa, ya = _pairs(x, y)
    keep = xa >= float(burn_in_x)
    values = ya[keep]
    if values.size < int(min_post_burnin_points):
        return _empty("INSUFFICIENT_POST_BURN_IN_POINTS", {"available": int(values.size), "required": int(min_post_burnin_points)})
    if not 0.0 <= trim_fraction < 0.5:
        raise ValueError("trim_fraction must be in [0, 0.5)")
    ordered = np.sort(values, kind="stable")
    trim = min(int(np.floor(ordered.size * trim_fraction)), max(0, (ordered.size - 1) // 2))
    used = ordered[trim: ordered.size - trim] if trim else ordered
    return OutcomeResult(float(np.mean(used)), _mad(used), int(used.size), False, "OK", {"trimmed_each_tail": trim, "burn_in_x": float(burn_in_x)})


def threshold_survival_x(
    x: Sequence[float], y: Sequence[float], *, threshold_y: float,
    direction: str = "below", consecutive_k: int = 1, burn_in_x: float = 0.0,
) -> OutcomeResult:
    xa, ya = _pairs(x, y)
    keep = xa >= float(burn_in_x)
    xa, ya = xa[keep], ya[keep]
    if xa.size == 0:
        return _empty("INSUFFICIENT_POST_BURN_IN_POINTS")
    if consecutive_k < 1:
        raise ValueError("consecutive_k must be >= 1")
    if direction not in {"below", "above"}:
        raise ValueError("direction must be 'below' or 'above'")
    healthy = ya >= threshold_y if direction == "below" else ya <= threshold_y
    if not bool(np.any(healthy)):
        status = "NEVER_ABOVE_THRESHOLD" if direction == "below" else "NEVER_BELOW_THRESHOLD"
        return _empty(status, {
            "threshold_y": float(threshold_y),
            "direction": direction,
            "consecutive_k": int(consecutive_k),
            "first_x": float(xa[0]),
            "last_x": float(xa[-1]),
        })
    crossed = ya < threshold_y if direction == "below" else ya > threshold_y
    first_healthy = int(np.flatnonzero(healthy)[0])
    event_at = None
    for start in range(first_healthy + 1, crossed.size - consecutive_k + 1):
        if bool(np.all(crossed[start: start + consecutive_k])):
            event_at = start
            break
    if event_at is None:
        return OutcomeResult(float(xa[-1]), None, int(xa.size), True, "RIGHT_CENSORED", {"threshold_y": float(threshold_y), "direction": direction, "consecutive_k": int(consecutive_k), "last_x": float(xa[-1]), "first_healthy_x": float(xa[first_healthy])})
    return OutcomeResult(float(xa[event_at]), None, int(event_at + consecutive_k), False, "EVENT_OBSERVED", {"threshold_y": float(threshold_y), "direction": direction, "consecutive_k": int(consecutive_k), "first_healthy_x": float(xa[first_healthy])})


def residual_mad(
    x: Sequence[float], y: Sequence[float], *, burn_in_x: float = 0.0,
    smooth_window: int = 5,
) -> OutcomeResult:
    xa, ya = _pairs(x, y)
    keep = xa >= float(burn_in_x)
    xa, ya = xa[keep], ya[keep]
    if ya.size < 2:
        return _empty("INSUFFICIENT_POST_BURN_IN_POINTS")
    residuals = ya - moving_average(ya, window=max(1, int(smooth_window)))
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size == 0:
        return _empty("NO_FINITE_RESIDUALS")
    return OutcomeResult(_mad(residuals), float(np.median(np.abs(residuals))), int(residuals.size), False, "OK", {"smooth_window": int(smooth_window), "burn_in_x": float(burn_in_x)})


def value_at_x_nearest(
    x: Sequence[float], y: Sequence[float], *, target_x: float,
    max_x_tolerance: float,
) -> OutcomeResult:
    xa, ya = _pairs(x, y)
    if xa.size == 0:
        return _empty("NOT_OBSERVED_AT_ORIGIN", {"target_x": float(target_x), "max_x_tolerance": float(max_x_tolerance)})
    index = int(np.argmin(np.abs(xa - float(target_x))))
    distance = float(abs(xa[index] - target_x))
    if distance > max_x_tolerance:
        return _empty("NOT_OBSERVED_AT_ORIGIN", {"target_x": float(target_x), "nearest_x": float(xa[index]), "distance": distance, "max_x_tolerance": float(max_x_tolerance)})
    return OutcomeResult(float(ya[index]), 0.0, 1, False, "OK", {"target_x": float(target_x), "observed_x": float(xa[index]), "distance": distance})


def theil_sen_tail_slope(
    x: Sequence[float], y: Sequence[float], *, tail_fraction: float = 0.3,
    min_points: int = 3,
) -> OutcomeResult:
    xa, ya = _pairs(x, y)
    if not 0.0 < tail_fraction <= 1.0:
        raise ValueError("tail_fraction must be in (0, 1]")
    start = int(np.floor(xa.size * (1.0 - tail_fraction)))
    tail_x, tail_y = xa[start:], ya[start:]
    if tail_x.size < int(min_points):
        return _empty("INSUFFICIENT_TAIL_POINTS", {"available": int(tail_x.size), "required": int(min_points)})
    slopes = np.asarray([(tail_y[j] - tail_y[i]) / (tail_x[j] - tail_x[i]) for i, j in combinations(range(tail_x.size), 2) if tail_x[j] != tail_x[i]], dtype=float)
    if slopes.size == 0:
        return _empty("DEGENERATE_X_RANGE")
    slope = float(np.median(slopes))
    return OutcomeResult(slope, _mad(slopes), int(tail_x.size), False, "OK", {"tail_fraction": float(tail_fraction), "pairwise_slopes": int(slopes.size)})


OPERATORS = {
    "resample_linear": resample_linear,
    "moving_average": moving_average,
    "finite_difference": finite_difference,
    "trapezoid_integral": trapezoid_integral,
    "linear_fit": linear_fit,
}

OUTCOME_OPERATORS = {
    "trimmed_plateau_mean": trimmed_plateau_mean,
    "threshold_survival_x": threshold_survival_x,
    "residual_mad": residual_mad,
    "value_at_x_nearest": value_at_x_nearest,
    "theil_sen_tail_slope": theil_sen_tail_slope,
}


def calculate_outcomes(x: Sequence[float], y: Sequence[float], metrics: dict[str, Any]) -> dict[str, OutcomeResult]:
    results: dict[str, OutcomeResult] = {}
    for metric_name, specification in sorted(metrics.items()):
        operator_name = specification.operator
        function = OUTCOME_OPERATORS.get(operator_name)
        if function is None:
            raise ValueError(f"Unknown outcome operator: {operator_name}")
        results[metric_name] = function(x, y, **specification.parameters)
    return results
