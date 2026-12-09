from __future__ import annotations

from pathlib import Path

from consequence_data.pipeline import run, write_outputs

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
