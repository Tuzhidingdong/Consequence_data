"""Profile configuration: the only layer allowed to speak domain language."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ProfileModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BoundsRule(ProfileModel):
    min: float
    max: float
    severity: str = "FLAG"


class BoundsPolicy(ProfileModel):
    default: BoundsRule
    by_unit: dict[str, BoundsRule] = Field(default_factory=dict)

    def rule_for(self, unit: str | None) -> BoundsRule:
        if unit and unit in self.by_unit:
            return self.by_unit[unit]
        return self.default


class AxisXPolicy(ProfileModel):
    min_points: int = Field(default=1, ge=1)


class AxisYPolicy(ProfileModel):
    default_physical_bounds: tuple[float, float] | None = None
    min_expected_y_max: float | None = None
    allowed_y_units: list[str] = Field(default_factory=list)


class AxesPolicy(ProfileModel):
    x: AxisXPolicy = Field(default_factory=AxisXPolicy)
    y: AxisYPolicy = Field(default_factory=AxisYPolicy)


class IdentityPolicy(ProfileModel):
    placeholder_tokens: list[str] = Field(default_factory=list)


class OverbindingPolicy(ProfileModel):
    broad_scopes: list[str] = Field(default_factory=lambda: ["PAPER", "FIGURE"])
    max_fanout: int = 4
    required_slots: list[str] = Field(default_factory=list)
    plausible_test_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    suspect_overbinding_scopes: dict[str, list[str]] = Field(default_factory=dict)
    ignore_upstream_conflict_slots: list[str] = Field(default_factory=list)


class ContrastPolicy(ProfileModel):
    min_points: int = 5
    grid_size: int = 64
    tolerance: float = 0.02
    pseudo_overlap: float = 0.98
    max_pairs_per_panel: int = 100
    dose_response_slots: list[str] = Field(default_factory=list)
    dose_response_excluded_slots: list[str] = Field(default_factory=list)


class OutcomeMetric(ProfileModel):
    operator: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    support_sign: str = "positive"


class NormalizationRule(ProfileModel):
    pattern: str
    category: str
    canonical: str | None = None


class SlotValueNormalizer(ProfileModel):
    pattern: str
    replacement: str


class NormalizationPolicy(ProfileModel):
    dictionary: dict[str, str] = Field(default_factory=dict)
    intervention_rules: list[NormalizationRule] = Field(default_factory=list)
    baseline_regex: str = r"\b(bare|pristine|blank|pure|unmodified|control)\b"


class EffectModifier(ProfileModel):
    slot: str
    kind: Literal["continuous", "categorical"] = "continuous"


class SynthesisPolicy(ProfileModel):
    core_confounder_slots: list[str] = Field(default_factory=list)
    stratify_shared_control_slots: list[str] = Field(default_factory=list)


class CausalTier(ProfileModel):
    tier: int
    variables: list[str] = Field(default_factory=list)


class OutputPolicy(ProfileModel):
    audit_report: str = "ingestion_audit_report.md"
    outcomes_csv: str = "deterministic_outcomes.csv"
    outcomes_parquet: str = "deterministic_outcomes.parquet"
    panel_evidence: str = "mvp_within_panel_causal_evidence.md"
    within_panel_contrasts_json: str = "within_panel_contrasts.json"
    synthesis_report_markdown: str = "cross_paper_synthesis_report.md"
    synthesis_report_json: str = "cross_paper_synthesis_report.json"
    layer2_report_markdown: str = "layer2_causal_analysis.md"
    layer2_report_json: str = "layer2_causal_analysis.json"
    layer3_report_markdown: str = "layer3_causal_discovery.md"
    layer3_report_json: str = "layer3_causal_discovery.json"


class Profile(ProfileModel):
    profile_id: str
    description: str = ""
    bundle_glob: str = "causal_ready_bundle.json"
    series_min_points: int = 2
    identity: IdentityPolicy = Field(default_factory=IdentityPolicy)
    non_identity_label_patterns: list[str] = Field(default_factory=list)
    bounds: BoundsPolicy
    axes: AxesPolicy = Field(default_factory=AxesPolicy)
    overbinding: OverbindingPolicy = Field(default_factory=OverbindingPolicy)
    contrast: ContrastPolicy = Field(default_factory=ContrastPolicy)
    fragment_suffix_regex: str = r"_branch_\d+$"
    outcomes: dict[str, OutcomeMetric] = Field(default_factory=dict)
    normalization: NormalizationPolicy = Field(default_factory=NormalizationPolicy)
    slot_value_normalizers: dict[str, list[SlotValueNormalizer]] = Field(default_factory=dict)
    synthesis: SynthesisPolicy = Field(default_factory=SynthesisPolicy)
    effect_modifiers: list[EffectModifier] = Field(default_factory=list)
    causal_tiers: list[CausalTier] = Field(default_factory=list)
    min_papers_for_layer3: int = 10
    layer3_min_effect_threshold: float = 0.1
    layer3_missing_confounder_threshold: float = 0.5
    layer3_ci_alpha: float = 0.05
    layer3_min_pair_observations: int = 6
    max_alerts_per_stratum: int = Field(default=50, ge=1)
    llm_hypothesis_drafter_enabled: bool = False
    slot_aliases: dict[str, str] = Field(default_factory=dict)
    outputs: OutputPolicy = Field(default_factory=OutputPolicy)

    def is_non_identity_label(self, value: str | None) -> bool:
        """Return whether a label matches a profile-declared non-identity pattern."""
        candidate = (value or "").strip()
        return bool(
            candidate
            and any(
                re.search(pattern, candidate, flags=re.IGNORECASE)
                for pattern in self.non_identity_label_patterns
            )
        )

    def canonical_slot(self, slot: str) -> str:
        """Resolve one legacy slot name to its profile-canonical name."""
        return self.slot_aliases.get(slot, slot)

    def canonicalize_slots(self, slots: dict[str, Any]) -> dict[str, Any]:
        """Canonicalize slot keys; an explicitly canonical key takes precedence."""
        result: dict[str, Any] = {}
        for name, value in slots.items():
            canonical = self.canonical_slot(name)
            if canonical not in result or canonical == name:
                result[canonical] = value
        return result

    def aliases_for_slot(self, slot: str) -> list[str]:
        """Return legacy names that resolve to the supplied canonical slot."""
        canonical = self.canonical_slot(slot)
        return sorted(
            name for name, target in self.slot_aliases.items()
            if self.canonical_slot(target) == canonical
        )


def load_profile(path: str | Path) -> Profile:
    """Load and validate a profile YAML document."""
    source = Path(path)
    try:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Unable to read profile {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Profile {source} must contain a mapping")
    return Profile.model_validate(payload)
