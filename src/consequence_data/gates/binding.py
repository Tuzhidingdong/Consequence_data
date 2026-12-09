"""Level 3: overbinding and missing-condition guard.

Defensive checks for condition evidence:

* a reported condition inherited from a broad scope by many series
  (overbinding, e.g. one paper-level value pushed onto every sub-panel);
* required slots that are absent, unresolved or conflicting.
"""

from __future__ import annotations

from .base import (
    BundleIndex,
    Finding,
    GateOutcome,
    SeriesContext,
    Severity,
)


class OverbindingAndMissingGuard:
    name = "OverbindingAndMissingGuard"
    level = 3

    def evaluate(self, context: SeriesContext, index: BundleIndex) -> GateOutcome:
        findings: list[Finding] = []
        policy = context.profile.overbinding
        effective = context.panel.effective_slots(context.series)

        for slot in policy.required_slots:
            condition = effective.get(slot)
            if condition is None:
                findings.append(
                    Finding(
                        self.name,
                        self.level,
                        Severity.FLAG,
                        "MISSING_REQUIRED_CONDITION",
                        f"{slot} is absent",
                    )
                )
            elif condition.status in (None, "NOT_REPORTED"):
                findings.append(
                    Finding(
                        self.name,
                        self.level,
                        Severity.FLAG,
                        "MISSING_REQUIRED_CONDITION",
                        f"{slot} status is {condition.status or 'UNSET'}",
                    )
                )
            elif condition.status == "CONFLICTING_EVIDENCE":
                findings.append(
                    Finding(
                        self.name,
                        self.level,
                        Severity.FLAG,
                        "CONFLICTING_CONDITION",
                        f"{slot} has conflicting evidence",
                    )
                )

        for slot, condition in sorted(effective.items()):
            if (
                condition.status != "REPORTED"
                or condition.value is None
                or condition.source_level not in policy.broad_scopes
            ):
                continue
            fanout = index.fanout_of(
                slot, condition.value_key(), condition.unit, condition.source_level
            )
            if fanout > policy.max_fanout:
                findings.append(
                    Finding(
                        self.name,
                        self.level,
                        Severity.REVIEW,
                        "OVERBOUND_CONDITION",
                        (
                            f"{slot}={condition.value_key()}"
                            f"{(' ' + condition.unit) if condition.unit else ''} "
                            f"bound at {condition.source_level} is reused by "
                            f"{fanout} series (limit {policy.max_fanout})"
                        ),
                    )
                )

        return GateOutcome(tuple(findings))
