from __future__ import annotations

import json
from pathlib import Path

from consequence_data.pipeline import run, write_outputs
from consequence_data.reports import write_audit_report

from conftest import make_point, make_profile, make_series, make_slot, write_bundle


def build_corpus(root: Path) -> None:
    write_bundle(
        root,
        "10.0000_synthetic.a",
        [
            {
                "panel_id": "p1",
                "series": [
                    make_series(
                        "a1",
                        [make_point(x=0, y=0), make_point(x=1, y=1), make_point(x=2, y=2)],
                        slots={"load": make_slot("load", value=1.0, unit="u")},
                    ),
                    make_series(
                        "a2",
                        [make_point(x=0, y=0), make_point(x=1, y=1), make_point(x=2, y=2)],
                        slots={"load": make_slot("load", value=2.0, unit="u")},
                    ),
                    make_series(
                        "a3",
                        [make_point(x=0, y=0), make_point(x=1, y=0.5), make_point(x=2, y=1.0)],
                        slots={"load": make_slot("load", value=2.0, unit="u")},
                    ),
                ],
            }
        ],
    )
    write_bundle(
        root,
        "10.0000_synthetic.b",
        [
            {
                "panel_id": "p1",
                "series": [
                    make_series(
                        "b1",
                        [make_point(x=0, y=5), make_point(x=1, y=5), make_point(x=2, y=5)],
                        slots={
                            "load": make_slot("load", value=9.0, unit="u", level="PAPER")
                        },
                    )
                ],
            }
        ],
    )


def test_run_end_to_end(tmp_path: Path) -> None:
    corpus = tmp_path / "bundles"
    build_corpus(corpus)
    result = run(corpus, make_profile())
    assert len(result.bundles) == 2
    assert len(result.admissions) == 4
    assert result.grade_counts.get("ADMITTED_WITH_FLAGS", 0) >= 1
    assert result.contrast_counts


def test_outputs_are_deterministic(tmp_path: Path) -> None:
    corpus = tmp_path / "bundles"
    build_corpus(corpus)
    profile = make_profile()
    first = write_outputs(run(corpus, profile), tmp_path / "out1")
    second = write_outputs(run(corpus, profile), tmp_path / "out2")
    for role in first:
        assert first[role].read_bytes() == second[role].read_bytes(), role


def test_outputs_never_contain_pruned_text(tmp_path: Path) -> None:
    corpus = tmp_path / "bundles"
    build_corpus(corpus)
    paths = write_outputs(run(corpus, make_profile()), tmp_path / "out")
    for path in paths.values():
        if path.suffix == ".parquet":
            continue
        content = path.read_text(encoding="utf-8")
        assert "SECRET" not in content


def test_csv_has_series_and_contrast_rows(tmp_path: Path) -> None:
    corpus = tmp_path / "bundles"
    build_corpus(corpus)
    paths = write_outputs(run(corpus, make_profile()), tmp_path / "out")
    lines = paths["outcomes_csv"].read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("record_type,bundle,panel_id,series_a")
    assert any(line.startswith("SERIES,") for line in lines[1:])
    assert any(line.startswith("CONTRAST,") for line in lines[1:])


def test_run_rejects_missing_input(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError):
        run(tmp_path / "absent", make_profile())



def test_upstream_quarantines_are_not_dangling_references(tmp_path: Path) -> None:
    corpus = tmp_path / "bundles"
    bundle_path = write_bundle(
        corpus,
        "10.0000_quarantine",
        [{
            "panel_id": "p1",
            "series": [
                make_series(
                    "active",
                    [make_point(x=0, y=1), make_point(x=1, y=2), make_point(x=2, y=3)],
                )
            ],
        }],
    )
    payload = json.loads(bundle_path.read_text(encoding="utf-8"))
    payload["panels"][0]["quarantined_out_of_bounds_series"] = [
        {"series_id": f"upstream-quarantined-{index}"}
        for index in range(85)
    ]
    bundle_path.write_text(json.dumps(payload), encoding="utf-8")

    result = run(corpus, make_profile())
    assert len(result.dangling_series_references) == 0
    assert result.gate_counts.get("MISSING_REFERENCED_SERIES", 0) == 0
    assert result.upstream_quarantined_series == 85
    assert result.summary()["upstream_quarantined_series"] == 85

    audit_path = tmp_path / "audit.md"
    write_audit_report(result, audit_path)
    audit = audit_path.read_text(encoding="utf-8")
    assert "- Dangling series references: 0" in audit
    assert "- Upstream quarantined series: 85" in audit


def test_grouped_time_duration_labels_are_not_rejected_as_annotations(tmp_path: Path) -> None:
    corpus = tmp_path / "bundles"
    points = [
        make_point(x=0, y=1),
        make_point(x=1, y=2),
        make_point(x=2, y=3),
    ]
    write_bundle(
        corpus,
        "10.0000_time_gradient",
        [{
            "panel_id": "p1",
            "series": [
                make_series("time-0", points, object_name="0 min"),
                make_series("time-5", points, object_name="5 min"),
                make_series("time-10", points, object_name="10 min"),
            ],
        }],
    )
    profile = make_profile(non_identity_label_patterns=[
        r"(?i)^\\s*\\d+(?:\\.\\d+)?\\s*(?:min|sec|s|h|hr|hrs)\\s*$"
    ])
    result = run(corpus, profile)
    assert len(result.admissions) == 3
    assert all(admission.grade.value != "REJECTED" for admission in result.admissions)
    assert not any(
        finding.code == "NON_IDENTITY_ANNOTATION_LABEL"
        for admission in result.admissions
        for finding in admission.findings
    )
    assert len(result.within_panel_contrasts) == 3


def test_single_duration_annotation_remains_non_identity(tmp_path: Path) -> None:
    corpus = tmp_path / "bundles"
    points = [
        make_point(x=0, y=1),
        make_point(x=1, y=2),
        make_point(x=2, y=3),
    ]
    write_bundle(
        corpus,
        "10.0000_single_time_annotation",
        [{
            "panel_id": "p1",
            "series": [
                make_series("time-5", points, object_name="5 min"),
                make_series("named", points, object_name="sample"),
            ],
        }],
    )
    profile = make_profile(non_identity_label_patterns=[
        r"(?i)^\\s*\\d+(?:\\.\\d+)?\\s*(?:min|sec|s|h|hr|hrs)\\s*$"
    ])
    result = run(corpus, profile)
    assert any(
        finding.code == "NON_IDENTITY_ANNOTATION_LABEL"
        for admission in result.admissions
        for finding in admission.findings
    )
