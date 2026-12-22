from __future__ import annotations

import csv
import json
from pathlib import Path

from consequence_data.config import Profile
from consequence_data.gates import GATES, build_index
from consequence_data.gates.base import SeriesContext
from consequence_data.ingestion import load_bundle
from consequence_data.pipeline import run, write_outputs
from consequence_data.schema import ConditionSlot, Conditions, Panel, Series

from conftest import make_bundle, make_point, make_profile, make_series, write_bundle


def _raw_panel(figure_id: str, prefix: str, offset: float) -> dict:
    def curve_points(delta: float) -> list[dict]:
        return [
            make_point(x=0.0, y=offset + delta),
            make_point(x=1.0, y=offset + delta + 1.0),
            make_point(x=2.0, y=offset + delta + 2.0),
        ]

    return {
        "figure_id": figure_id,
        "panel_id": "auto-frame-03",
        "series": [
            make_series(
                f"{prefix}-a",
                curve_points(0.0),
                object_name=f"{prefix} curve A",
            ),
            make_series(
                f"{prefix}-b",
                curve_points(1.0),
                object_name=f"{prefix} curve B",
            ),
        ],
    }


def test_duplicate_local_panel_ids_are_isolated_end_to_end(tmp_path: Path) -> None:
    write_bundle(
        tmp_path,
        "paper-with-duplicate-panel-ids",
        [
            _raw_panel("MAIN_FIG_P5_01", "p5", 10.0),
            _raw_panel("MAIN_FIG_P6_02", "p6", 40.0),
        ],
    )
    profile = make_profile(
        outcomes={
            "mean": {
                "operator": "trimmed_plateau_mean",
                "parameters": {"min_post_burnin_points": 2},
            }
        }
    )

    result = run(tmp_path, profile)

    assert len(result.admissions) == 4
    assert {item.figure_id for item in result.admissions} == {
        "MAIN_FIG_P5_01",
        "MAIN_FIG_P6_02",
    }
    assert len({item.panel_key for item in result.admissions}) == 2
    assert len(result.outcomes) == 4
    assert len(result.contrasts) == 2
    assert {
        (item.figure_id, item.series_a.split("-")[0], item.series_b.split("-")[0])
        for item in result.contrasts
    } == {
        ("MAIN_FIG_P5_01", "p5", "p5"),
        ("MAIN_FIG_P6_02", "p6", "p6"),
    }
    for item in result.outcomes:
        assert item.figure_id in {"MAIN_FIG_P5_01", "MAIN_FIG_P6_02"}
        assert item.panel_key

    outputs = write_outputs(result, tmp_path / "out")
    with outputs["outcomes_csv"].open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    series_rows = [row for row in rows if row["record_type"] == "SERIES"]
    assert len(series_rows) == 4
    assert {row["figure_id"] for row in series_rows} == {
        "MAIN_FIG_P5_01",
        "MAIN_FIG_P6_02",
    }
    assert len({row["panel_key"] for row in series_rows}) == 2


def test_b22_point_and_panel_fields_survive_pruning_and_fail_closed(tmp_path: Path) -> None:
    points = []
    for x, y in ((0.0, 10.0), (1.0, 11.0), (2.0, 12.0)):
        point = make_point(x=x, y=y)
        point.update(
            {
                "x_unit": "cycle",
                "y_unit": "%",
                "point_provenance": {"method": "direct_digitization", "point_ref": f"pt-{x:g}"},
            }
        )
        points.append(point)
    path = write_bundle(
        tmp_path,
        "paper-with-b22-fields",
        [
            {
                "figure_id": "MAIN_FIG_P1_01",
                "panel_id": "auto-frame-03",
                "causal_readiness_warnings": ["review source mapping"],
                "quarantined_out_of_bounds_series": ["s1", "missing-series"],
                "series": [make_series("s1", points, object_name="curve one")],
            }
        ],
    )

    bundle = load_bundle(path)
    panel = bundle.panels[0]
    point = panel.series[0].curve.points[0]
    assert panel.causal_readiness_warnings == ["review source mapping"]
    assert panel.quarantined_out_of_bounds_series == ["s1", "missing-series"]
    assert point.x_unit == "cycle"
    assert point.y_unit == "%"
    assert point.point_provenance == {"method": "direct_digitization", "point_ref": "pt-0"}

    result = run(tmp_path, make_profile())
    s1 = next(item for item in result.admissions if item.series_id == "s1")
    assert "OBSERVED_Y_UNIT" in s1.codes()
    assert "MISSING_REFERENCED_SERIES" in s1.codes()
    assert len(result.admissions) == 1
    assert not any(item.series_id == "missing-series" for item in result.admissions)
    assert len(result.dangling_series_references) == 1
    assert result.dangling_series_references[0]["series_id"] == "missing-series"
    assert result.outcomes == ()
    assert result.contrasts == ()

    outputs = write_outputs(result, tmp_path / "outputs")
    with outputs["outcomes_csv"].open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert sum(row["record_type"] == "SERIES" for row in rows) == 1
    assert sum(row["record_type"] == "DANGLING_REFERENCE" for row in rows) == 1


def test_slot_aliases_accept_legacy_and_canonical_slot_names() -> None:
    profile = make_profile(
        slot_aliases={"electrolyte": "electrolyte_concentration"},
        overbinding={"required_slots": ["electrolyte_concentration"]},
    )
    for slot_name in ("electrolyte", "electrolyte_concentration"):
        series = Series(
            series_id=f"series-{slot_name}",
            conditions=Conditions(
                slots={
                    slot_name: ConditionSlot(
                        slot=slot_name,
                        status="REPORTED",
                        value=1.0,
                        unit="mol/L",
                    )
                }
            ),
        )
        panel = Panel(panel_id="p", series=[series])
        context = SeriesContext(
            bundle_name="synthetic",
            panel=panel,
            series=series,
            profile=profile,
        )
        outcome = GATES[3].evaluate(context, build_index([]))
        assert not any(
            finding.code == "MISSING_REQUIRED_CONDITION"
            for finding in outcome.findings
        )
        assert profile.canonicalize_slots(panel.effective_slots(series)).keys() == {
            "electrolyte_concentration"
        }
