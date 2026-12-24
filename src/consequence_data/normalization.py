"""Isolated, provenance-preserving label normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Protocol

from .config import Profile
from .schema import Bundle, ConditionSlot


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

def normalize_label_candidates(
    raw_labels: Iterable[str | None],
    profile: Profile,
    *,
    dictionary: dict[str, str] | None = None,
    inference_adapter: OptionalInferenceAdapter | None = None,
    enable_llm: bool = False,
) -> NormalizationResult | None:
    """Try source labels in order, preferring the first Profile-classified candidate."""
    first_result: NormalizationResult | None = None
    seen: set[str] = set()
    for candidate in raw_labels:
        if candidate is None:
            continue
        raw = str(candidate)
        key = raw.strip().casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        result = normalize_label(
            raw,
            profile,
            dictionary=dictionary,
            inference_adapter=inference_adapter,
            enable_llm=enable_llm,
        )
        if first_result is None:
            first_result = result
        if result.intervention_category is not None:
            return result
    return first_result


def normalize_bundle_conditions(bundle: Bundle, profile: Profile) -> None:
    """Apply ordered, profile-declared slot replacements and preserve source values."""
    def normalize_one(slot_name: str, condition: ConditionSlot) -> None:
        canonical = profile.canonical_slot(condition.slot or slot_name)
        rules = profile.slot_value_normalizers.get(canonical)
        if rules is None:
            rules = profile.slot_value_normalizers.get(slot_name, [])
        if not rules:
            return
        if condition.raw_value is None:
            condition.raw_value = condition.value
        raw = condition.raw_value
        if not isinstance(raw, str):
            return
        normalized = raw
        for rule in rules:
            normalized = re.sub(rule.pattern, rule.replacement, normalized)
        condition.value = normalized.strip()

    for panel in bundle.panels:
        for name, condition in panel.shared_controls.items():
            normalize_one(name, condition)
        for series in panel.series:
            for name, condition in series.conditions.slots.items():
                normalize_one(name, condition)
