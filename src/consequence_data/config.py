"""Profile configuration: the only layer allowed to speak domain language."""

from __future__ import annotations

from pathlib import Path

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


class IdentityPolicy(ProfileModel):
    placeholder_tokens: list[str] = Field(default_factory=list)


class OverbindingPolicy(ProfileModel):
    broad_scopes: list[str] = Field(default_factory=lambda: ["PAPER", "FIGURE"])
    max_fanout: int = 4
    required_slots: list[str] = Field(default_factory=list)


class ContrastPolicy(ProfileModel):
    min_points: int = 5
    grid_size: int = 64
    tolerance: float = 0.02
    pseudo_overlap: float = 0.98
    max_pairs_per_panel: int = 100


class OutputPolicy(ProfileModel):
    audit_report: str = "ingestion_audit_report.md"
    outcomes_csv: str = "deterministic_outcomes.csv"
    panel_evidence: str = "mvp_within_panel_causal_evidence.md"


class Profile(ProfileModel):
    profile_id: str
    description: str = ""
    bundle_glob: str = "causal_ready_bundle.json"
    series_min_points: int = 2
    identity: IdentityPolicy = Field(default_factory=IdentityPolicy)
    bounds: BoundsPolicy
    overbinding: OverbindingPolicy = Field(default_factory=OverbindingPolicy)
    contrast: ContrastPolicy = Field(default_factory=ContrastPolicy)
    outputs: OutputPolicy = Field(default_factory=OutputPolicy)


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
