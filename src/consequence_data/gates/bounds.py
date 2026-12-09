"""Level 1: profile physical bounds gate."""

from __future__ import annotations

from .base import BundleIndex, Finding, GateOutcome, SeriesContext, Severity


def _severity(value: str, default: Severity = Severity.FLAG) -> Severity:
    try:
        return Severity(value)
    except ValueError:
        return default


class ProfilePhysicalBoundsGate:
    name = "ProfilePhysicalBoundsGate"
    level = 1

    def evaluate(self, context: SeriesContext, index: BundleIndex) -> GateOutcome:
        series = context.series
        profile = context.profile
        y_values = series.curve.y_values()
        threshold = max(1, profile.series_min_points)
        calibrated_y = len(y_values) >= threshold
        if not y_values or not calibrated_y:
            return GateOutcome(())

        minimum_expected = profile.axes.y.min_expected_y_max
        if minimum_expected is not None and max(y_values) < minimum_expected:
            return GateOutcome((Finding(
                self.name,
                self.level,
                Severity.REJECT,
                "SUSPECT_NON_TARGET_SCALE_Y",
                f"calibrated max(y)={max(y_values):g} is below the profile minimum "
                f"expected Y maximum {minimum_expected:g}",
            ),))

        axis_bounds = profile.axes.y.default_physical_bounds
        uses_profile_axis_default = not series.y_unit and axis_bounds is not None
        if uses_profile_axis_default:
            lower, upper = axis_bounds
            severity_name = "FLAG"
        else:
            rule = profile.bounds.rule_for(series.y_unit)
            lower, upper = rule.min, rule.max
            severity_name = rule.severity

        outside = [value for value in y_values if value < lower or value > upper]
        if not outside:
            return GateOutcome(())

        fraction = len(outside) / len(y_values)
        hard_reject = uses_profile_axis_default and fraction > 0.05
        findings = (
            Finding(
                self.name,
                self.level,
                Severity.REJECT if hard_reject else _severity(severity_name),
                "OUT_OF_PROFILE_Y_BOUNDS_NON_TARGET_PANEL" if hard_reject else "OUT_OF_PROFILE_BOUNDS",
                (
                    f"{len(outside)}/{len(y_values)} ({fraction:.1%}) values outside "
                    f"[{lower:g}, {upper:g}]; observed [{min(outside):g}, {max(outside):g}]"
                ),
            ),
        )
        return GateOutcome(findings)
