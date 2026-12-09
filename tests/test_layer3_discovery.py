from __future__ import annotations

from pathlib import Path

from consequence_data.contrast import WithinPanelContrastRecord
from consequence_data.synthesis.layer3_discovery import (
    build_layer3_report,
    detect_contradictions,
    discover_constrained_graph,
)
from conftest import make_profile


def _record(index: int, delta: float, *, missing: bool = False) -> WithinPanelContrastRecord:
    return WithinPanelContrastRecord(
        bundle=f"bundle-{index}",
        paper_id=f"paper-{index}",
        panel_id="panel-a",
        series_a=f"control-{index}",
        series_b=f"treatment-{index}",
        control_series_id=f"control-{index}",
        treatment_series_id=f"treatment-{index}",
        control_basis="CONTROL_SUBSET_BASELINE",
        intervention_category="surface_change",
        intervention_delta_raw="treated",
        shared_controls=(("reference", "REPORTED", "fixed", "unit", "PANEL"),),
        not_reported_confounders=("pressure:NOT_REPORTED",) if missing else (),
        confounder_statuses=(
            ("reference", "REPORTED"),
            ("pressure", "NOT_REPORTED" if missing else "REPORTED"),
        ),
        outcome_deltas={
            "outcome": {
                "delta_y": delta,
                "control_dispersion": 0.2,
                "treatment_dispersion": 0.2,
                "control_n": 20,
                "treatment_n": 20,
                "control_value": 10.0,
                "treatment_value": 10.0 + delta,
            }
        },
        survival_relations={},
        effect_modifier_values={
            "dose": {"kind": "continuous", "status": "REPORTED", "value": float(index)}
        },
    )


def _profile():
    return make_profile(
        outcomes={"outcome": {"operator": "identity", "support_sign": "positive"}},
        synthesis={
            "core_confounder_slots": ["reference", "pressure"],
            "stratify_shared_control_slots": ["reference"],
        },
        effect_modifiers=[{"slot": "dose", "kind": "continuous"}],
        causal_tiers=[
            {"tier": 0, "variables": ["intervention_category"]},
            {"tier": 1, "variables": ["dose"]},
            {"tier": 2, "variables": ["outcome"]},
        ],
        min_papers_for_layer3=10,
        layer3_min_effect_threshold=0.1,
        layer3_missing_confounder_threshold=0.9,
        layer3_min_pair_observations=6,
    )


def test_contradiction_detector_reports_sign_flip_and_magnitude_outlier() -> None:
    records = [_record(i, -1.0 if i == 0 else 0.5) for i in range(12)]
    records[1] = _record(1, 2.0)
    records[2] = _record(2, -0.8, missing=True)
    alerts = detect_contradictions(records, _profile())
    assert any(item["type"] == "SIGN_FLIP" for item in alerts)
    assert any(item["type"] == "MAGNITUDE_OUTLIER" for item in alerts)
    alert = next(item for item in alerts if item["type"] == "SIGN_FLIP")
    assert alert["left"]["paper_id"] and alert["right"]["paper_id"]
    assert alert["left"]["panel_id"] == "panel-a"
    assert alert["left"]["control_series"] and alert["left"]["treatment_series"]
    assert alert["delta_y_difference_left_minus_right"] != 0
    assert any(
        item["slot"] == "pressure"
        for item in alert["candidate_hidden_confounders"]
    )


def test_constrained_graph_enforces_profile_tier_direction() -> None:
    records = [_record(index, 0.5 + 0.4 * index) for index in range(12)]
    graph = discover_constrained_graph(records, _profile())
    assert graph["status"] == "OK"
    assert graph["n_independent_papers"] == 12
    assert any(
        edge["source"] == "dose" and edge["target"] == "outcome:outcome" and edge["mark"] == "-->"
        for edge in graph["edges"]
    )
    assert all(edge["tier_source"] <= edge["tier_target"] for edge in graph["edges"])


def test_layer3_graph_fails_closed_below_independent_paper_minimum() -> None:
    graph = discover_constrained_graph([_record(0, 1.0), _record(1, 2.0)], _profile())
    assert graph["status"] == "INSUFFICIENT_SAMPLE_FOR_LAYER3"
    assert graph["edges"] == []
    assert graph["nodes"] == []


def test_evidence_ledger_keeps_contrast_and_source_provenance() -> None:
    records = [_record(index, -0.5 if index == 0 else 0.5 + index / 10) for index in range(12)]
    report = build_layer3_report(records, _profile())
    ledger = report["evidence_ledgers"][0]
    provenance_ids = {item["contrast_id"] for item in ledger["provenance"]}
    assert len(ledger["provenance"]) == 12
    assert set(ledger["supporting_contrast_ids"]) | set(ledger["contradicting_contrast_ids"]) <= provenance_ids
    assert all(item["paper_id"] and item["panel_id"] for item in ledger["provenance"])
    assert ledger["weighted_mean_delta_y"] is not None
    assert ledger["ci95_low"] is not None and ledger["ci95_high"] is not None
    assert ledger["e_value"]["status"] in {"OK", "DEGENERATE_LOW_VARIANCE", "INSUFFICIENT_SAMPLE_FOR_LAYER2"}
    assert report["llm_drafting_enabled"] is False
    assert report["deterministic"] is True


def test_layer3_writer_emits_mermaid_only_when_graph_is_available(tmp_path: Path) -> None:
    from consequence_data.synthesis.layer3_discovery import write_layer3_report

    report = build_layer3_report([_record(index, 0.5 + 0.4 * index) for index in range(12)], _profile())
    md = tmp_path / "layer3.md"
    js = tmp_path / "layer3.json"
    write_layer3_report(report, md, js)
    assert "flowchart LR" in md.read_text(encoding="utf-8")
    assert js.is_file()
