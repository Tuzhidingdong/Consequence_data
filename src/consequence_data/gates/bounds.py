"""Level 1: profile physical bounds gate.

Checks calibrated values against the numeric domain declared by the active
profile. The profile is the only place that knows which units mean what.
"""

from __future__ import annotations

from .base import (
    BundleIndex,
    Finding,
    GateOutcome,
    SeriesContext,
    Severity,
)


def _severity(value: str, default: Severity = Severity.FLAG) -> Severity:
    try:
        return Severity(value)
    except ValueError:
        return default


class ProfilePhysicalBoundsGate:
    name = "ProfilePhysicalBoundsGate"
    level = 1

    def evaluate(self, context: SeriesContext, index: BundleIndex) -> GateOutcome:
        findings: list[Finding] = []
        series = context.series
        y_values = series.curve.y_values()
        if not y_values:
            return GateOutcome(())
        rule = context.profile.bounds.rule_for(series.y_unit)
        outside = [value for value in y_values if value < rule.min or value > rule.max]
        if outside:
            findings.append(
                Finding(
                    self.name,
                    self.level,
                    _severity(rule.severity),
                    "OUT_OF_PROFILE_BOUNDS",
                    (
                        f"{len(outside)}/{len(y_values)} values outside "
                        f"[{rule.min:g}, {rule.max:g}]; observed "
                        f"[{min(outside):g}, {max(outside):g}]"
                    ),
                )
            )
        return GateOutcome(tuple(findings))
