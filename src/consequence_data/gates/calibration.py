"""Level 2: single-axis calibration routing.

Decides which quantitative route a series supports and flags mixed or partial
calibration. A series is never silently treated as a two-axis curve.
"""

from __future__ import annotations

from .base import (
    BundleIndex,
    Finding,
    GateOutcome,
    SeriesContext,
    Severity,
)

ROUTE_XY = "XY"
ROUTE_Y_ONLY = "Y_ONLY"
ROUTE_X_ONLY = "X_ONLY"
ROUTE_GEOMETRY_ONLY = "GEOMETRY_ONLY"


class SingleAxisCalibrationRouting:
    name = "SingleAxisCalibrationRouting"
    level = 2

    def evaluate(self, context: SeriesContext, index: BundleIndex) -> GateOutcome:
        findings: list[Finding] = []
        threshold = max(1, context.profile.series_min_points)
        points = context.series.curve.points
        x_count = sum(1 for point in points if point.x is not None)
        y_count = sum(1 for point in points if point.y is not None)
        paired = sum(1 for point in points if point.x is not None and point.y is not None)

        if paired >= threshold:
            route = ROUTE_XY
        elif y_count >= threshold:
            route = ROUTE_Y_ONLY
            findings.append(
                Finding(
                    self.name,
                    self.level,
                    Severity.FLAG,
                    "SINGLE_AXIS_Y_ONLY",
                    f"only Y is calibrated ({y_count} points); routed to Y_ONLY",
                )
            )
        elif x_count >= threshold:
            route = ROUTE_X_ONLY
            findings.append(
                Finding(
                    self.name,
                    self.level,
                    Severity.FLAG,
                    "SINGLE_AXIS_X_ONLY",
                    f"only X is calibrated ({x_count} points); routed to X_ONLY",
                )
            )
        else:
            route = ROUTE_GEOMETRY_ONLY
            findings.append(
                Finding(
                    self.name,
                    self.level,
                    Severity.INFO,
                    "NO_CALIBRATED_AXIS",
                    f"x={x_count}, y={y_count}, paired={paired} below threshold {threshold}",
                )
            )

        if x_count >= threshold and y_count >= threshold and paired < threshold:
            findings.append(
                Finding(
                    self.name,
                    self.level,
                    Severity.FLAG,
                    "AXIS_MIXING",
                    f"x={x_count} and y={y_count} calibrated but only {paired} paired",
                )
            )
        for axis, count in (("X", x_count), ("Y", y_count)):
            if 0 < count < threshold:
                findings.append(
                    Finding(
                        self.name,
                        self.level,
                        Severity.FLAG,
                        "PARTIAL_CALIBRATION",
                        f"{axis} has {count} calibrated point(s) below threshold {threshold}",
                    )
                )
        return GateOutcome(tuple(findings), route=route)
