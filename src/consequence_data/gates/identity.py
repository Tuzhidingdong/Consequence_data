"""Level 0: placeholder identity guard."""

from __future__ import annotations

import re

from .base import BundleIndex, Finding, GateOutcome, SeriesContext, Severity


class PlaceholderIdentityGuard:
    name = "PlaceholderIdentityGuard"
    level = 0

    def evaluate(self, context: SeriesContext, index: BundleIndex) -> GateOutcome:
        findings: list[Finding] = []
        series = context.series
        if not series.series_id.strip():
            findings.append(Finding(self.name, self.level, Severity.REJECT, "EMPTY_SERIES_ID", "series_id is empty"))
        elif series.series_id in index.duplicate_ids:
            findings.append(
                Finding(self.name, self.level, Severity.REVIEW, "DUPLICATE_SERIES_ID", "series_id occurs more than once in the corpus")
            )

        tokens = [value for value in (series.object_name, series.series_label) if value]
        placeholders = [token.lower() for token in context.profile.identity.placeholder_tokens]
        hits = {
            token
            for value in tokens
            for token in placeholders
            if token and token in value.lower()
        }
        for value in tokens:
            if re.fullmatch(r"series[_-]?\d+", value.strip(), flags=re.IGNORECASE):
                hits.add(value.strip())
        has_real_sample_name = any(
            value.strip()
            and not any(token in value.lower() for token in placeholders if token)
            and not re.fullmatch(r"series[_-]?\d+", value.strip(), flags=re.IGNORECASE)
            for value in tokens
        )
        if series.series_id.strip().lower().startswith("marker:") and not has_real_sample_name:
            hits.add("marker:")
        if hits:
            findings.append(
                Finding(self.name, self.level, Severity.REJECT, "PLACEHOLDER_IDENTITY", "placeholder tokens in identity: " + ", ".join(sorted(hits)))
            )
        elif series.object_name is None and series.series_label is None:
            findings.append(
                Finding(self.name, self.level, Severity.FLAG, "UNNAMED_IDENTITY", "object_name and series_label are both absent")
            )
        if not series.curve.points:
            findings.append(Finding(self.name, self.level, Severity.REJECT, "EMPTY_CURVE", "series has no points"))
        return GateOutcome(tuple(findings))
