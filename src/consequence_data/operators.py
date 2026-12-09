"""Five pure numeric curve operators.

Every operator is domain-neutral: it accepts sequences of numbers (values may
be None / NaN / inf, which are filtered) and returns plain numbers or arrays.
No operator knows what the axes mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


def _pairs(x: Iterable[float], y: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Filter to finite paired samples, sorted by x with duplicate x averaged."""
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


def resample_linear(
    x: Sequence[float], y: Sequence[float], n: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a curve onto ``n`` evenly spaced x values by linear interpolation.

    Returns empty arrays when fewer than two distinct finite x values exist.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    xa, ya = _pairs(x, y)
    if xa.size < 2 or xa[-1] <= xa[0]:
        return np.empty(0), np.empty(0)
    grid = np.linspace(float(xa[0]), float(xa[-1]), int(n))
    return grid, np.interp(grid, xa, ya)


def moving_average(y: Sequence[float], window: int = 5) -> np.ndarray:
    """Centered moving average with edge windows shrinking to available data."""
    values = np.asarray(list(y), dtype=float)
    values = np.where(np.isfinite(values), values, np.nan)
    if window <= 1 or values.size == 0:
        return values.copy()
    window = int(window)
    kernel = np.ones(window, dtype=float)
    sums = np.convolve(np.nan_to_num(values, nan=0.0), kernel, mode="same")
    counts = np.convolve(np.isfinite(values).astype(float), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        smoothed = sums / counts
    smoothed[counts == 0] = np.nan
    return smoothed


def finite_difference(
    x: Sequence[float], y: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """First derivative dy/dx at interior points (central, forward at edges)."""
    xa, ya = _pairs(x, y)
    if xa.size < 2:
        return np.empty(0), np.empty(0)
    return xa, np.gradient(ya, xa)


def trapezoid_integral(x: Sequence[float], y: Sequence[float]) -> float:
    """Signed area under the curve between the first and last finite x."""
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
    """Ordinary least squares fit y = slope * x + intercept."""
    xa, ya = _pairs(x, y)
    if xa.size < 2 or np.ptp(xa) == 0:
        return FitResult(slope=0.0, intercept=float(ya[0]) if ya.size else 0.0, r2=0.0, n=int(xa.size))
    slope, intercept = np.polyfit(xa, ya, 1)
    predicted = slope * xa + intercept
    residual = float(np.sum((ya - predicted) ** 2))
    total = float(np.sum((ya - np.mean(ya)) ** 2))
    r2 = 1.0 - residual / total if total > 0 else 0.0
    return FitResult(slope=float(slope), intercept=float(intercept), r2=float(r2), n=int(xa.size))


OPERATORS = {
    "resample_linear": resample_linear,
    "moving_average": moving_average,
    "finite_difference": finite_difference,
    "trapezoid_integral": trapezoid_integral,
    "linear_fit": linear_fit,
}
