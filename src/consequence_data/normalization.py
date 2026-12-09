"""Isolated, provenance-preserving label normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .config import Profile


class OptionalInferenceAdapter(Protocol):
    def infer(self, raw_label: str) -> str | None:
        ...


@dataclass(frozen=True)
class NormalizationResult:
    raw_label: str
    normalized_label: str | None
    intervention_category: str | None
    provenance_tag: str
    matched_rule: str | None = None


def normalize_label(
    raw_label: str,
    profile: Profile,
    *,
    dictionary: dict[str, str] | None = None,
    inference_adapter: OptionalInferenceAdapter | None = None,
    enable_llm: bool = False,
) -> NormalizationResult:
    """Normalize without losing the immutable source label or provenance."""
    raw = str(raw_label)
    exact = dictionary if dictionary is not None else profile.normalization.dictionary
    for label, category in sorted(exact.items(), key=lambda item: (item[0].casefold(), item[0])):
        if raw.strip().casefold() == label.strip().casefold():
            return NormalizationResult(raw, label, category, "DICTIONARY_EXACT", label)

    for rule in profile.normalization.intervention_rules:
        if re.search(rule.pattern, raw, flags=re.IGNORECASE):
            return NormalizationResult(raw, rule.canonical or raw.strip(), rule.category, "RULE_MATCHED", rule.pattern)

    if enable_llm and inference_adapter is not None:
        inferred = inference_adapter.infer(raw)
        if inferred:
            return NormalizationResult(raw, inferred, inferred, "LLM_INFERRED", "external_adapter")

    return NormalizationResult(raw, raw.strip() or None, None, "UNMATCHED", None)
