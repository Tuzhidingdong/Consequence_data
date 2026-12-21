"""Level 3: profile-scoped overbinding and missing-condition guard."""

from __future__ import annotations

from .base import BundleIndex, Finding, GateOutcome, SeriesContext, Severity


class OverbindingAndMissingGuard:
    name = "OverbindingAndMissingGuard"
    level = 3

    def evaluate(self, context: SeriesContext, index: BundleIndex) -> GateOutcome:
        findings: list[Finding] = []
        policy = context.profile.overbinding
        effective = context.profile.canonicalize_slots(
            context.panel.effective_slots(context.series)
        )
        ignored = {context.profile.canonical_slot(slot) for slot in policy.ignore_upstream_conflict_slots}
        required_slots = [context.profile.canonical_slot(slot) for slot in policy.required_slots]
        suspect_ranges = {
            context.profile.canonical_slot(slot): bounds
            for slot, bounds in policy.plausible_test_ranges.items()
        }
        suspect_scopes = {
            context.profile.canonical_slot(slot): scopes
            for slot, scopes in policy.suspect_overbinding_scopes.items()
        }
        suspect: set[str] = set()

        for slot, condition in sorted(effective.items()):
            scopes = suspect_scopes.get(slot, [])
            bounds = suspect_ranges.get(slot)
            if (
                condition.status == "REPORTED"
                and condition.value is not None
                and condition.source_level in scopes
                and bounds is not None
            ):
                try:
                    numeric = float(condition.value)
                except (TypeError, ValueError):
                    numeric = None
                if numeric is not None and not (bounds[0] <= numeric <= bounds[1]):
                    suspect.add(slot)
                    findings.append(
                        Finding(
                            self.name,
                            self.level,
                            Severity.INFO,
                            "SUSPECT_OVERBINDING",
                            (
                                f"{slot}={condition.value_key()} is outside the plausible "
                                f"range [{bounds[0]:g}, {bounds[1]:g}] at {condition.source_level}; "
                                "treated as NOT_REPORTED for downstream analysis"
                            ),
                        )
                    )
            if condition.status == "CONFLICTING_EVIDENCE" and slot in ignored:
                findings.append(
                    Finding(
                        self.name,
                        self.level,
                        Severity.INFO,
                        "IGNORED_UPSTREAM_CONFLICT",
                        f"{slot} retains upstream conflict in the audit trail but is excluded from admission blocking",
                    )
                )

        for slot in required_slots:
            condition = effective.get(slot)
            if slot in suspect or (condition is not None and condition.status == "EXPLICIT_ABSENT"):
                continue
            if condition is None:
                findings.append(
                    Finding(self.name, self.level, Severity.FLAG, "MISSING_REQUIRED_CONDITION", f"{slot} is absent")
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
            elif condition.status == "CONFLICTING_EVIDENCE" and slot not in ignored:
                findings.append(
                    Finding(self.name, self.level, Severity.FLAG, "CONFLICTING_CONDITION", f"{slot} has conflicting evidence")
                )

        for slot, condition in sorted(effective.items()):
            if condition.status == "CONFLICTING_EVIDENCE" and slot not in ignored and slot not in required_slots:
                findings.append(
                    Finding(self.name, self.level, Severity.FLAG, "CONFLICTING_CONDITION", f"{slot} has conflicting evidence")
                )

        return GateOutcome(tuple(findings))
