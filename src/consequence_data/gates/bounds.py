"""Level 1: profile physical bounds gate."""

from __future__ import annotations

from .base import BundleIndex, Finding, GateOutcome, SeriesContext, Severity


def _unit_key(value: str) -> str:
    return " ".join(value.split()).casefold()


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
        observed_unit_values = [
            unit
            for unit in [series.y_unit, *(point.y_unit for point in series.curve.points)]
            if isinstance(unit, str) and unit.strip()
        ]
        allowed_units = {
            _unit_key(unit)
            for unit in profile.axes.y.allowed_y_units
            if unit.strip()
        }
        incompatible_units = sorted(
            {unit.strip() for unit in observed_unit_values if allowed_units and _unit_key(unit) not in allowed_units},
            key=lambda value: (value.casefold(), value),
        )
        if incompatible_units:
            return GateOutcome((Finding(
                self.name,
                self.level,
                Severity.REJECT,
                "INCOMPATIBLE_Y_UNIT_NON_TARGET_PANEL",
                f"observed y_unit(s)={incompatible_units} are not in the profile allowlist "
                f"{sorted(profile.axes.y.allowed_y_units)}",
            ),))

        points = [point for point in series.curve.points if point.y is not None]
        y_values = [point.y for point in points]
        threshold = max(1, profile.series_min_points)
        if len(y_values) < threshold:
            return GateOutcome(())

        units_by_point = [
            series.y_unit or point.y_unit
            for point in points
        ]
        observed_units = sorted({unit or "UNSPECIFIED" for unit in units_by_point})
        unit_detail = f"; observed y_unit(s)={observed_units}"

        minimum_expected = profile.axes.y.min_expected_y_max
        if minimum_expected is not None and max(y_values) < minimum_expected:
            return GateOutcome((Finding(
                self.name,
                self.level,
                Severity.REJECT,
                "SUSPECT_NON_TARGET_SCALE_Y",
                f"calibrated max(y)={max(y_values):g} is below the profile minimum "
                f"expected Y maximum {minimum_expected:g}{unit_detail}",
            ),))

        axis_bounds = profile.axes.y.default_physical_bounds
        has_observed_unit = any(unit is not None for unit in units_by_point)
        uses_profile_axis_default = not has_observed_unit and axis_bounds is not None
        checked: list[tuple[float, float, float, str | None, str]] = []
        outside: list[tuple[float, float, float, str | None, str]] = []
        for point, unit in zip(points, units_by_point):
            if uses_profile_axis_default:
                lower, upper, severity_name = axis_bounds[0], axis_bounds[1], "FLAG"
            else:
                rule = profile.bounds.rule_for(unit)
                lower, upper, severity_name = rule.min, rule.max, rule.severity
            item = (point.y, lower, upper, unit, severity_name)
            checked.append(item)
            if point.y < lower or point.y > upper:
                outside.append(item)

        if not outside:
            if has_observed_unit:
                return GateOutcome((Finding(
                    self.name,
                    self.level,
                    Severity.INFO,
                    "OBSERVED_Y_UNIT",
                    f"observed y_unit(s)={observed_units}",
                ),))
            return GateOutcome(())

        fraction = len(outside) / len(y_values)
        hard_reject = uses_profile_axis_default and fraction > 0.05
        severity_name = next(
            (item[4] for item in outside if item[4] in {"REJECT", "REVIEW", "FLAG"}),
            "FLAG",
        )
        bounds_by_unit: dict[str, tuple[float, float]] = {}
        for _value, lower, upper, unit, _severity_name in checked:
            label = unit or "UNSPECIFIED"
            if label not in bounds_by_unit:
                bounds_by_unit[label] = (lower, upper)
        bounds_detail = ", ".join(
            f"{unit}:[{lower:g}, {upper:g}]"
            for unit, (lower, upper) in sorted(bounds_by_unit.items())
        )
        outside_values = [item[0] for item in outside]
        findings = (
            Finding(
                self.name,
                self.level,
                Severity.REJECT if hard_reject else _severity(severity_name),
                "OUT_OF_PROFILE_Y_BOUNDS_NON_TARGET_PANEL" if hard_reject else "OUT_OF_PROFILE_BOUNDS",
                (
                    f"{len(outside)}/{len(y_values)} ({fraction:.1%}) values outside "
                    f"bounds {{{bounds_detail}}}; observed "
                    f"[{min(outside_values):g}, {max(outside_values):g}]{unit_detail}"
                ),
            ),
        )
        return GateOutcome(findings)
