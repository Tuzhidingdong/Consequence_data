from __future__ import annotations

import json
from pathlib import Path

from consequence_data.config import load_profile
from consequence_data.pipeline import run
from consequence_data.synthesis.meta_layer1 import build_layer1_report, PRIMARY_CONTROL_BASES
from consequence_data.synthesis.layer2_causal import build_layer2_report
from consequence_data.cli import main

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tests" / "fixtures" / "golden_catalysis_corpus"
PROFILE = ROOT / "profiles" / "catalysis_kinetics_v1.yaml"


def test_external_profile_runs_full_deterministic_pipeline_without_kernel_domain_code(tmp_path: Path) -> None:
    profile = load_profile(PROFILE)
    result = run(CORPUS, profile)

    assert len(result.bundles) == 2
    assert len(result.admissions) == 4
    assert all(item.grade.value != "REJECTED" for item in result.admissions)
    assert len(result.outcomes) == 8
    assert len(result.within_panel_contrasts) == 2
    assert all(item.control_basis == "CONTROL_REGEX_MATCHED" for item in result.within_panel_contrasts)
    assert all(item.control_basis in PRIMARY_CONTROL_BASES for item in result.within_panel_contrasts)
    assert all(item.classification == "REAL_CONTRAST" for item in result.contrasts)

    missing_case = next(item for item in result.within_panel_contrasts if item.paper_id == "cat_paper_102")
    assert "feed_rate:NOT_REPORTED" in missing_case.not_reported_confounders
    assert missing_case.effect_modifier_values["reaction_time"]["status"] == "REPORTED"
    assert missing_case.effect_modifier_values["reaction_time"]["value"] == 60.0

    layer1 = build_layer1_report(result.within_panel_contrasts, profile)
    assert layer1["n_within_panel_records"] == 2
    assert layer1["excluded_from_primary_meta"]["total_records"] == 0
    assert layer1["overall_confounder_coverage"]["feed_rate"]["NOT_REPORTED"] == 1

    layer2 = build_layer2_report(result.within_panel_contrasts, profile)
    assert layer2["n_primary_records"] == 2
    assert layer2["analyses"]
    assert all(item["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER2" for item in layer2["analyses"])
    assert all(
        item["e_value_sensitivity"]["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER2"
        for item in layer2["analyses"]
    )

    output_dir = tmp_path / "artifacts"
    assert main([
        "run", "--input-dir", str(CORPUS), "--profile", str(PROFILE),
        "--out-dir", str(output_dir),
    ]) == 0
    assert (output_dir / "layer2_causal_analysis.md").is_file()
    payload = json.loads((output_dir / "layer2_causal_analysis.json").read_text(encoding="utf-8"))
    assert payload["n_primary_records"] == 2
    evidence = (output_dir / "mvp_within_panel_causal_evidence.md").read_text(encoding="utf-8")
    assert "CONTROL_REGEX_MATCHED" in evidence
    assert "ΔY: conversion_at_60_min" in evidence
