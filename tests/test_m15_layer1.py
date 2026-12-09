from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from consequence_data.config import load_profile
from consequence_data.normalization import normalize_label
from consequence_data.operators import (
    residual_mad,
    theil_sen_tail_slope,
    threshold_survival_x,
    trimmed_plateau_mean,
    value_at_x_nearest,
)
from consequence_data.pipeline import run, write_outputs

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "fixtures" / "golden_synthetic_corpus"
PROFILE_PATH = ROOT / "profiles" / "azib_ce_v1.yaml"


def test_all_five_outcome_operators_have_explicit_contracts() -> None:
    plateau = trimmed_plateau_mean(
        [0, 1, 2, 3, 4], [1, 2, 3, 4, 100],
        burn_in_x=0, trim_fraction=0.2, min_post_burnin_points=5,
    )
    assert plateau.status == "OK"
    assert plateau.value == 3.0
    assert plateau.n_points_used == 3

    survival = threshold_survival_x(
        [0, 1, 2, 3], [100, 94, 93, 92],
        threshold_y=95, direction="below", consecutive_k=2,
    )
    assert survival.status == "EVENT_OBSERVED"
    assert survival.value == 1.0
    censored = threshold_survival_x([0, 1, 2], [100, 99, 98], threshold_y=95)
    assert censored.is_right_censored
    assert censored.value == 2.0

    residual = residual_mad([0, 1, 2], [2, 4, 6], smooth_window=5)
    assert residual.status == "OK"
    assert residual.n_points_used == 3

    nearest = value_at_x_nearest([0, 2], [4, 8], target_x=0, max_x_tolerance=0.1)
    assert nearest.value == 4.0
    missing = value_at_x_nearest([1, 2], [4, 8], target_x=0, max_x_tolerance=0.1)
    assert missing.status == "NOT_OBSERVED_AT_ORIGIN"
    assert missing.value is None

    slope = theil_sen_tail_slope(
        [0, 1, 2, 3, 4], [0, 1, 2, 4, 6], tail_fraction=0.6, min_points=3
    )
    assert slope.value == 2.0
    assert slope.status == "OK"


def test_normalization_provenance_and_source_label_are_preserved() -> None:
    profile = load_profile(PROFILE_PATH)
    exact = normalize_label("BBI", profile)
    assert exact.provenance_tag == "DICTIONARY_EXACT"
    rule = normalize_label("2 mM BBI", profile)
    assert rule.provenance_tag == "RULE_MATCHED"
    assert rule.intervention_category == "additive"
    assert rule.raw_label == "2 mM BBI"
    unmatched = normalize_label("opaque sample label", profile)
    assert unmatched.provenance_tag == "UNMATCHED"
    assert unmatched.raw_label == "opaque sample label"


def test_six_bundle_golden_corpus_closes_admission_outcome_contrast_and_synthesis(tmp_path: Path) -> None:
    profile = load_profile(PROFILE_PATH)
    result = run(GOLDEN, profile)

    assert len(result.bundles) == 6
    assert sum(bundle.panel_count for bundle in result.bundles) >= 12
    assert len(result.outcomes) == len([
        admission for admission in result.admissions
        if admission.route == "XY" and admission.grade.value != "REJECTED"
    ]) * 5

    admissions = {item.series_id: item for item in result.admissions}
    assert admissions["p004_voltage_a"].grade.value == "REJECTED"
    assert "SUSPECT_NON_TARGET_SCALE_Y" in admissions["p004_voltage_a"].codes()
    assert admissions["p006_empty_curve"].grade.value == "REJECTED"
    assert "EMPTY_CURVE" in admissions["p006_empty_curve"].codes()
    assert "NO_CALIBRATED_AXIS" in admissions["p006_empty_curve"].codes()

    assert admissions["p005_broad_0"].grade.value != "REJECTED"
    assert "SUSPECT_OVERBINDING" in admissions["p005_broad_0"].codes()
    assert "IGNORED_UPSTREAM_CONFLICT" in admissions["p005_broad_0"].codes()
    assert "OVERBOUND_CONDITION" not in admissions["p005_broad_0"].codes()
    assert not any(
        code == "SUSPECT_OVERBINDING"
        for series_id in ("p001_control", "p001_treatment")
        for code in admissions[series_id].codes()
        if "current_density" in code or "areal_capacity" in code
    )

    signed = {
        frozenset((item.series_a, item.series_b)): item
        for item in result.within_panel_contrasts
    }
    subset = signed[frozenset(("p001_control", "p001_treatment"))]
    assert subset.control_basis == "CONTROL_SUBSET_BASELINE"
    assert subset.intervention_delta_raw == "+ 2 mM BBI"
    assert subset.control_series_id == "p001_control"
    assert subset.treatment_series_id == "p001_treatment"
    assert subset.outcome_deltas["plateau_mean"]["delta_y"] > 0
    assert subset.survival_relations["survival_x"] == "TREATMENT_DOMINATES_LOWER_BOUND"

    dose = signed[frozenset(("p002_dose_1", "p002_dose_2"))]
    assert dose.control_basis == "DOSE_RESPONSE_GROUP"
    assert dose.control_series_id == "p002_dose_1"
    absent = signed[frozenset(("p002_absent_control", "p002_absent_treatment"))]
    assert absent.control_basis == "CONTROL_EXPLICIT_ABSENT"
    head_to_head = signed[frozenset(("p003_host_a", "p003_host_b"))]
    assert head_to_head.control_basis == "HEAD_TO_HEAD_CONTRAST"
    assert head_to_head.control_series_id is None
    assert head_to_head.outcome_deltas == {}

    broad_temperature_unbased = [
        item for item in result.within_panel_contrasts
        if item.panel_id == "p005_broad_temperature"
        and item.control_basis == "HEAD_TO_HEAD_CONTRAST"
    ]
    assert len(broad_temperature_unbased) == 15

    output_paths = write_outputs(result, tmp_path / "outputs")
    assert output_paths["outcomes_csv"].is_file()
    assert output_paths["outcomes_parquet"].is_file()
    assert output_paths["within_panel_contrasts"].is_file()
    assert output_paths["synthesis_markdown"].is_file()
    assert output_paths["synthesis_json"].is_file()
    assert output_paths["layer2_markdown"].is_file()
    assert output_paths["layer2_json"].is_file()
    audit_text = output_paths["audit_report"].read_text(encoding="utf-8")
    assert "Upstream conflict audit" in audit_text
    assert "IGNORED_UPSTREAM_CONFLICT" in audit_text
    assert "cycle_count" in audit_text

    with output_paths["outcomes_csv"].open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert "outcome__plateau_mean__value" in (reader.fieldnames or [])
        assert "outcome__survival_x__is_right_censored" in (reader.fieldnames or [])
    series_row = next(row for row in rows if row["series_a"] == "p001_treatment" and row["record_type"] == "SERIES")
    assert series_row["outcome__plateau_mean__value"] != ""
    assert series_row["outcome__survival_x__is_right_censored"] == "true"

    table = pq.read_table(output_paths["outcomes_parquet"])
    assert "outcome__plateau_mean__value" in table.column_names
    assert table.num_rows == len(rows)

    synthesis = json.loads(output_paths["synthesis_json"].read_text(encoding="utf-8"))
    additive_strata = [
        item for item in synthesis["strata"]
        if item["intervention_category"] == "additive"
    ]
    assert additive_strata
    plateau_stats = additive_strata[0]["outcomes"]["plateau_mean"]
    assert plateau_stats["n_papers"] >= 1
    assert plateau_stats["ci95_low"] <= plateau_stats["weighted_mean_delta_y"] <= plateau_stats["ci95_high"]
    assert "right_censored_win_ratio" in additive_strata[0]["outcomes"]["survival_x"]
    assert synthesis["n_within_panel_records"] < synthesis["n_records_received"]
    assert synthesis["excluded_from_primary_meta"]["total_records"] > 0
    assert synthesis["excluded_from_primary_meta"]["by_control_basis"]["HEAD_TO_HEAD_CONTRAST"] >= 15
    assert sum(synthesis["overall_confounder_coverage"]["temperature"].values()) == synthesis["n_within_panel_records"]


def test_outcome_results_are_deterministic() -> None:
    a = trimmed_plateau_mean(range(6), [1, 2, 3, 4, 5, 6], trim_fraction=0.1)
    b = trimmed_plateau_mean(range(6), [1, 2, 3, 4, 5, 6], trim_fraction=0.1)
    assert a == b
