from __future__ import annotations

import math

import numpy as np
import pytest

from consequence_data.operators import (
    finite_difference,
    linear_fit,
    moving_average,
    resample_linear,
    trapezoid_integral,
)


def test_resample_linear_on_a_line() -> None:
    grid, values = resample_linear([0, 1, 2], [0, 2, 4], n=5)
    assert grid.shape == values.shape == (5,)
    np.testing.assert_allclose(values, grid * 2)


def test_resample_linear_needs_two_points() -> None:
    grid, values = resample_linear([1], [1], n=4)
    assert grid.size == values.size == 0


def test_resample_linear_averages_duplicate_x() -> None:
    grid, values = resample_linear([0, 0, 2], [0, 2, 2], n=3)
    np.testing.assert_allclose(grid, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(values, [1.0, 1.5, 2.0])


def test_resample_linear_rejects_short_grid() -> None:
    with pytest.raises(ValueError):
        resample_linear([0, 1], [0, 1], n=1)


def test_moving_average_smooths() -> None:
    smoothed = moving_average([0, 0, 3, 0, 0], window=3)
    np.testing.assert_allclose(smoothed, [0, 1, 1, 1, 0])


def test_moving_average_preserves_nan_holes() -> None:
    smoothed = moving_average([math.nan, math.nan, 5.0, math.nan], window=3)
    assert math.isnan(smoothed[0])
    assert smoothed[2] == 5.0


def test_finite_difference_of_a_line() -> None:
    x, slope = finite_difference([0, 1, 2, 3], [1, 3, 5, 7])
    np.testing.assert_allclose(slope, [2, 2, 2, 2])


def test_finite_difference_needs_two_points() -> None:
    x, slope = finite_difference([1], [1])
    assert x.size == slope.size == 0


def test_trapezoid_integral() -> None:
    assert trapezoid_integral([0, 1], [0, 1]) == pytest.approx(0.5)
    assert trapezoid_integral([0, 1, 2], [0, 2, 4]) == pytest.approx(4.0)
    assert trapezoid_integral([0], [5]) == 0.0


def test_linear_fit_exact_line() -> None:
    fit = linear_fit([0, 1, 2, 3], [1, 3, 5, 7])
    assert fit.slope == pytest.approx(2.0)
    assert fit.intercept == pytest.approx(1.0)
    assert fit.r2 == pytest.approx(1.0)
    assert fit.n == 4


def test_linear_fit_degenerate() -> None:
    fit = linear_fit([], [])
    assert fit.n == 0
    assert fit.slope == 0.0


def test_operators_require_matching_lengths() -> None:
    with pytest.raises(ValueError):
        resample_linear([0, 1], [0])
