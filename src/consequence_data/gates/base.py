"""Gate framework shared by the four admission levels."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from ..config import Profile
from ..schema import Panel, Series


class Severity(str, Enum):
    INFO = "INFO"
    FLAG = "FLAG"
    REVIEW = "REVIEW"
    REJECT = "REJECT"


class AdmissionGrade(str, Enum):
    ADMITTED = "ADMITTED"
    ADMITTED_WITH_FLAGS = "ADMITTED_WITH_FLAGS"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class Finding:
    gate: str
    level: int
    severity: Severity
    code: str
    detail: str


@dataclass(frozen=True)
class GateOutcome:
    findings: tuple[Finding, ...] = ()
    route: str | None = None


@dataclass(frozen=True)
class SeriesContext:
    bundle_name: str
    panel: Panel
    series: Series
    profile: Profile


@dataclass
class BundleIndex:
    """Cross-series aggregates used by defensive checks."""

    fanout: dict[tuple[str, str, str, str], int] = field(default_factory=dict)
    duplicate_ids: frozenset[str] = frozenset()

    def fanout_of(self, slot: str, value_key: str, unit: str | None, level: str | None) -> int:
        return self.fanout.get((slot, value_key, unit or "", level or ""), 0)


class Gate(Protocol):
    name: str
    level: int

    def evaluate(
        self, context: SeriesContext, index: BundleIndex
    ) -> GateOutcome:  # pragma: no cover - protocol
        ...


def build_index(bundles) -> BundleIndex:
    """Fan-out counts and duplicate-id detection over an ingested corpus."""
    from collections import Counter

    fanout: Counter[tuple[str, str, str, str]] = Counter()
    ids: Counter[str] = Counter()
    for bundle in bundles:
        for panel in bundle.panels:
            for series in panel.series:
                ids[series.series_id] += 1
                effective = panel.effective_slots(series)
                for slot, condition in effective.items():
                    if condition.status != "REPORTED" or condition.value is None:
                        continue
                    key = (
                        slot,
                        condition.value_key(),
                        condition.unit or "",
                        condition.source_level or "",
                    )
                    fanout[key] += 1
    return BundleIndex(
        fanout=dict(fanout),
        duplicate_ids=frozenset(key for key, count in ids.items() if count > 1),
    )


def aggregate_grade(findings: tuple[Finding, ...]) -> AdmissionGrade:
    severities = {finding.severity for finding in findings}
    if Severity.REJECT in severities:
        return AdmissionGrade.REJECTED
    if Severity.REVIEW in severities:
        return AdmissionGrade.NEEDS_REVIEW
    if Severity.FLAG in severities:
        return AdmissionGrade.ADMITTED_WITH_FLAGS
    return AdmissionGrade.ADMITTED
