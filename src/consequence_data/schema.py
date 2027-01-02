"""Validated ingestion schema for digitized curve bundles.

The schema is deliberately domain-neutral: it models bundles, panels, series,
curves, points and condition slots without naming any scientific quantity.
Domain vocabulary lives exclusively in a profile file.
"""

from __future__ import annotations

import math
from typing import Any, Iterator

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


def _finite_or_none(value: Any) -> Any:
    """Coerce JSON numbers to finite floats; non-finite values become None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


class SchemaModel(BaseModel):
    """Base model: unknown upstream fields are ignored, never rejected."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class SourceSpan(SchemaModel):
    """Offsets of an evidence span. The span text itself is never retained."""

    level: str | None = None
    start: int | None = None
    end: int | None = None


class ConditionSlot(SchemaModel):
    """A resolved (or unresolved) condition attached to a series."""

    slot: str
    status: str | None = None
    value: Any = None
    raw_value: Any = None
    unit: str | None = None
    source_level: str | None = None
    source_span: SourceSpan | None = None
    extraction_method: str | None = None

    @field_validator("value", mode="before")
    @classmethod
    def _normalize_value(cls, value: Any) -> Any:
        return _finite_or_none(value)

    def value_key(self) -> str:
        if isinstance(self.value, (int, float)):
            return f"{float(self.value):.12g}"
        if self.value is None:
            return ""
        return str(self.value)


class ConditionRecord(SchemaModel):
    """A compact unresolved condition mention (no free text is retained)."""

    name: str | None = None
    scope: str | None = None
    value_kind: str | None = None
    operator: str | None = None
    numeric_values: list[float] = Field(default_factory=list)
    unit_canonical: str | None = None
    parse_status: str | None = None


class CurvePoint(SchemaModel):
    """One digitized point with calibrated and pixel coordinates."""

    x: float | None = None
    y: float | None = None
    px: float | None = None
    py: float | None = None
    y_status: str | None = None
    x_unit: str | None = None
    y_unit: str | None = None
    point_provenance: Any = None

    @field_validator("x", "y", "px", "py", mode="before")
    @classmethod
    def _numbers(cls, value: Any) -> Any:
        return _finite_or_none(value)


class Curve(SchemaModel):
    """A raw curve exactly as extracted upstream."""

    status: str | None = None
    points: list[CurvePoint] = Field(default_factory=list)

    def x_values(self) -> list[float]:
        return [point.x for point in self.points if point.x is not None]

    def y_values(self) -> list[float]:
        return [point.y for point in self.points if point.y is not None]

    def paired(self) -> list[tuple[float, float]]:
        return [
            (point.x, point.y)
            for point in self.points
            if point.x is not None and point.y is not None
        ]


class Conditions(SchemaModel):
    """Condition evidence for one series, split by upstream provenance."""

    slots: dict[str, ConditionSlot] = Field(default_factory=dict)
    linked: list[ConditionRecord] = Field(default_factory=list)
    linked_experiment: list[ConditionRecord] = Field(default_factory=list)
    linked_synthesis: list[ConditionRecord] = Field(default_factory=list)


class Series(SchemaModel):
    """One digitized series inside a panel."""

    series_id: str
    technique: str | None = None
    object_name: str | None = None
    series_label: str | None = None
    conditions: Conditions = Field(default_factory=Conditions)
    curve: Curve = Field(default_factory=Curve)
    plot_box: tuple[float, float, float, float] | None = None
    y_signal_mode: str | None = None
    x_unit: str | None = None
    y_unit: str | None = None


class Panel(SchemaModel):
    """A group of series that share one plotting region."""

    panel_id: str
    figure_id: str | None = None
    paper_id: str | None = None
    panel_contrast_group_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("panel_contrast_group_id", "contrast_group_id"),
    )
    shared_controls: dict[str, ConditionSlot] = Field(default_factory=dict)
    contrast_variables: dict[str, Any] = Field(default_factory=dict)
    causal_readiness: str | None = None
    readiness_reasons: list[str] = Field(default_factory=list)
    causal_readiness_warnings: list[str] = Field(default_factory=list)
    quarantined_out_of_bounds_series: list[Any] = Field(default_factory=list)
    series: list[Series] = Field(default_factory=list)

    def effective_slots(self, series: Series) -> dict[str, ConditionSlot]:
        """Panel-level shared controls overlaid by series-level slots."""
        merged = dict(self.shared_controls)
        merged.update(series.conditions.slots)
        return merged


class Bundle(SchemaModel):
    """One upstream causal-ready bundle for a single paper."""

    schema_version: str | None = None
    paper_id: str | None = None
    panels: list[Panel] = Field(default_factory=list)

    @property
    def panel_count(self) -> int:
        return len(self.panels)

    @property
    def series_count(self) -> int:
        return sum(len(panel.series) for panel in self.panels)

    @property
    def point_count(self) -> int:
        return sum(len(series.curve.points) for _, series in self.iter_series())

    def iter_series(self) -> Iterator[tuple[Panel, Series]]:
        for panel in self.panels:
            for series in panel.series:
                yield panel, series
