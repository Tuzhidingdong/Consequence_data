"""Level 0: placeholder identity guard.

Rejects empty identities and duplicate ids, flags auto-generated or missing
identity fields. It never invents a semantic identity.
"""

from __future__ import annotations

from .base import (
    BundleIndex,
    Finding,
    GateOutcome,
    SeriesContext,
    Severity,
)


class PlaceholderIdentityGuard:
    name = "PlaceholderIdentityGuard"
    level = 0

    def evaluate(self, context: SeriesContext, index: BundleIndex) -> GateOutcome:
        findings: list[Finding] = []
        series = context.series
        if not series.series_id.strip():
            findings.append(
                Finding(self.name, self.level, Severity.REJECT, "EMPTY_SERIES_ID", "series_id is empty")
            )
        elif series.series_id in index.duplicate_ids:
            findings.append(
                Finding(
                    self.name,
                    self.level,
                    Severity.REVIEW,
                    "DUPLICATE_SERIES_ID",
                    "series_id occurs more than once in the corpus",
                )
            )
        tokens = [value for value in (series.object_name, series.series_label) if value]
        placeholders = [token.lower() for token in context.profile.identity.placeholder_tokens]
        hits = sorted(
            {
                token
                for value in tokens
                for token in placeholders
                if token in value.lower()
            }
        )
        if hits:
            findings.append(
                Finding(
                    self.name,
                    self.level,
                    Severity.FLAG,
                    "PLACEHOLDER_IDENTITY",
                    "placeholder tokens in identity: " + ", ".join(hits),
                )
            )
        elif series.object_name is None and series.series_label is None:
            findings.append(
                Finding(
                    self.name,
                    self.level,
                    Severity.FLAG,
                    "UNNAMED_IDENTITY",
                    "object_name and series_label are both absent",
                )
            )
        if not series.curve.points:
            findings.append(
                Finding(self.name, self.level, Severity.INFO, "EMPTY_CURVE", "series has no points")
            )
        return GateOutcome(tuple(findings))
