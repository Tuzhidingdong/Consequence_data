"""Shared synthetic fixtures. No real paper data is used in unit tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from consequence_data.config import Profile


def make_slot(
    slot: str,
    *,
    status: str = "REPORTED",
    value=None,
    unit: str | None = None,
    level: str = "SERIES",
) -> dict:
    return {
        "slot": slot,
        "status": status,
        "value": value,
        "unit": unit,
        "source_level": level,
        "source_span": {"level": level, "start": 0, "end": 4, "text": "SECRET SPAN TEXT"},
    }


def make_point(x=None, y=None, px: float = 0.0, py: float = 0.0) -> dict:
    return {
        "x": x,
        "y": y,
        "pixel_x": px,
        "pixel_y": py,
        "y_mapping_status": "ASSIGNED" if y is not None else "UNRESOLVED",
        "x_raw": "SECRET RAW",
        "source_reference": {"file": "SECRET FILE"},
    }


def make_series(
    series_id: str,
    points: list[dict],
    *,
    slots: dict | None = None,
    object_name: str | None = None,
    series_label: str | None = None,
    technique: str | None = None,
) -> dict:
    return {
        "series_id": series_id,
        "data_object": {
            "technique": technique,
            "object_name": object_name,
            "series_label": series_label,
        },
        "conditions": {
            "rule_bound_conditions": slots or {},
            "linked_unresolved_paper_conditions": [
                {
                    "name": "10 unit",
                    "condition_scope": "UNRESOLVED",
                    "value_json": json.dumps(
                        {
                            "raw_text": "SECRET CONDITION TEXT",
                            "value_kind": "QUANTITY",
                            "operator": "EQ",
                            "numeric_values": [10.0],
                            "unit_raw": "u",
                            "unit_canonical": "u",
                            "parse_status": "PARSED",
                        }
                    ),
                    "evidence_json": "SECRET EVIDENCE",
                }
            ],
        },
        "raw_curve": {"status": "AVAILABLE", "points": points},
        "trace_provenance": {
            "metadata": {
                "plot_box_pixels": [0, 0, 100, 100],
                "y_signal_mode": "ABSOLUTE",
                "condition_contexts": {"PAPER": "SECRET PAPER TEXT " * 50},
                "raster_qc": {"debug": "SECRET DEBUG"},
            }
        },
    }


def make_bundle(paper_id: str, panels: list[dict]) -> dict:
    return {
        "schema_version": "3",
        "filters": {"paper_id": paper_id},
        "panels": panels,
    }


def write_bundle(root: Path, paper_id: str, panels: list[dict]) -> Path:
    directory = root / paper_id
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "causal_ready_bundle.json"
    target.write_text(json.dumps(make_bundle(paper_id, panels)), encoding="utf-8")
    return target


def make_profile(**overrides) -> Profile:
    payload = {
        "profile_id": "test_profile",
        "bounds": {
            "default": {"min": -100.0, "max": 100.0, "severity": "FLAG"},
            "by_unit": {"%": {"min": 0.0, "max": 105.0, "severity": "FLAG"}},
        },
        "identity": {"placeholder_tokens": ["placeholder", "unassigned", "unnamed"]},
        "overbinding": {
            "broad_scopes": ["PAPER", "FIGURE"],
            "max_fanout": 2,
            "required_slots": ["load"],
        },
        "contrast": {
            "min_points": 3,
            "grid_size": 16,
            "tolerance": 0.02,
            "pseudo_overlap": 0.98,
            "max_pairs_per_panel": 10,
            "dose_response_slots": ["load"],
            "dose_response_excluded_slots": ["cycle_count"],
        },
    }
    payload.update(overrides)
    return Profile.model_validate(payload)


@pytest.fixture
def profile() -> Profile:
    return make_profile()
