from __future__ import annotations

from pathlib import Path

import yaml

from consequence_data.cli import main

from conftest import make_point, make_profile, make_series, make_slot, write_bundle


def write_profile(path: Path) -> Path:
    path.write_text(
        yaml.safe_dump(make_profile().model_dump(), sort_keys=True), encoding="utf-8"
    )
    return path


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
                ],
            }
        ],
    )


def test_validate_command(tmp_path: Path) -> None:
    profile_path = write_profile(tmp_path / "profile.yaml")
    assert main(["validate", "--profile", str(profile_path)]) == 0


def test_run_command(tmp_path: Path) -> None:
    corpus = tmp_path / "bundles"
    build_corpus(corpus)
    profile_path = write_profile(tmp_path / "profile.yaml")
    out = tmp_path / "out"
    code = main(
        [
            "run",
            "--input-dir",
            str(corpus),
            "--profile",
            str(profile_path),
            "--out-dir",
            str(out),
        ]
    )
    assert code == 0
    assert (out / "ingestion_audit_report.md").is_file()
    assert (out / "deterministic_outcomes.csv").is_file()
    assert (out / "mvp_within_panel_causal_evidence.md").is_file()


def test_no_command_exits() -> None:
    import pytest

    with pytest.raises(SystemExit):
        main([])
