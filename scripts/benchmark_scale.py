#!/usr/bin/env python3
"""Deterministic scale benchmark for the streaming evidence pipeline."""

from __future__ import annotations

import argparse
import json
try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

from consequence_data.config import load_profile
from consequence_data.pipeline import run, write_outputs


def _slot(slot: str, value: Any, unit: str = "") -> dict[str, Any]:
    return {
        "slot": slot,
        "status": "REPORTED",
        "value": value,
        "unit": unit,
        "source_level": "PANEL",
        "source_span": {"level": "PANEL", "start": 0, "end": 1},
    }


def _series(series_id: str, label: str, values: list[float], slots: dict[str, Any]) -> dict[str, Any]:
    return {
        "series_id": series_id,
        "data_object": {"technique": "synthetic", "object_name": label, "series_label": label},
        "conditions": {"rule_bound_conditions": slots},
        "raw_curve": {
            "status": "AVAILABLE",
            "points": [
                {
                    "x": float(index),
                    "y": value,
                    "pixel_x": float(index),
                    "pixel_y": 100.0 - value,
                    "y_mapping_status": "ASSIGNED",
                    "x_unit": "cycle",
                    "y_unit": "%",
                }
                for index, value in enumerate(values)
            ],
        },
        "trace_provenance": {
            "metadata": {
                "plot_box_pixels": [0.0, 0.0, 100.0, 100.0],
                "y_signal_mode": "ABSOLUTE",
            }
        },
    }


def _bundle(index: int) -> dict[str, Any]:
    paper_id = f"synthetic_{index:05d}"
    slots = {
        "current_density": _slot("current_density", 1.0 + (index % 20) * 0.1, "mA/cm2"),
        "areal_capacity": _slot("areal_capacity", 1.0 + (index % 15) * 0.2, "mAh"),
        "temperature": _slot("temperature", 20.0 + (index % 10), "°C"),
        "electrolyte": _slot("electrolyte", "A", ""),
    }
    # One predeclared negative case creates cross-paper contradiction alerts;
    # all remaining papers share the same direction to keep the benchmark output bounded.
    effect = -1.0 if index == 1 else 0.5 + (index % 7) * 0.02
    control = [80.0, 81.0, 82.0, 83.0, 84.0, 84.0, 84.0]
    treatment = [value + effect for value in control]
    panel = {
        "panel_id": "panel_0",
        "figure_id": "figure_0",
        "paper_id": paper_id,
        "shared_controls": slots,
        "contrast_variables": {},
        "series": [
            _series(f"{paper_id}_control", "bare control", control, {}),
            _series(f"{paper_id}_treated", "BBI treatment", treatment, {}),
        ],
    }
    return {"schema_version": "3", "filters": {"paper_id": paper_id}, "panels": [panel]}


def _peak_memory_mb() -> float:
    try:
        if resource is None:
            raise AttributeError("resource module is unavailable")
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        if value > 10**8:
            return value / (1024 * 1024)
        return value / 1024
    except (AttributeError, ImportError):
        _current, peak = tracemalloc.get_traced_memory()
        return peak / (1024 * 1024)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", type=int, default=2000)
    parser.add_argument("--profile", default="profiles/azib_ce_v1.yaml")
    parser.add_argument("--work-dir", default=None, help="optional directory; otherwise use a temporary directory")
    parser.add_argument("--stream-chunk-size", type=int, default=50)
    args = parser.parse_args()
    if args.papers < 10:
        parser.error("--papers must be >= 10 to exercise Layer 3")
    if args.stream_chunk_size < 1:
        parser.error("--stream-chunk-size must be >= 1")

    profile = load_profile(args.profile)
    if args.work_dir:
        root = Path(args.work_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        temporary = tempfile.TemporaryDirectory(prefix="consequence-scale-")
        root = Path(temporary.name)
        cleanup = True
    corpus = root / "bundles"
    output = root / "outputs"
    corpus.mkdir(parents=True, exist_ok=True)
    for index in range(args.papers):
        directory = corpus / f"paper_{index:05d}"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "causal_ready_bundle.json"
        target.write_text(
            json.dumps(_bundle(index), ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    tracemalloc.start()
    started = time.perf_counter()
    first = run(corpus, profile, out_dir=output)
    first_paths = write_outputs(first, output, stream_chunk_size=args.stream_chunk_size)
    first_elapsed = time.perf_counter() - started

    resume_started = time.perf_counter()
    second = run(corpus, profile, resume=True, out_dir=output)
    second_paths = write_outputs(second, output, stream_chunk_size=args.stream_chunk_size)
    resume_elapsed = time.perf_counter() - resume_started
    memory_mb = _peak_memory_mb()
    tracemalloc.stop()

    layer1 = json.loads(first_paths["synthesis_json"].read_text(encoding="utf-8"))
    layer2 = json.loads(first_paths["layer2_json"].read_text(encoding="utf-8"))
    layer3 = json.loads(first_paths["layer3_json"].read_text(encoding="utf-8"))
    validation = {
        "layer1_file": first_paths["synthesis_json"].is_file(),
        "layer1_strata": len(layer1.get("strata", [])),
        "layer2_file": first_paths["layer2_json"].is_file(),
        "layer2_analyses": len(layer2.get("analyses", [])),
        "layer3_file": first_paths["layer3_json"].is_file(),
        "layer3_graph_status": layer3.get("causal_graph", {}).get("status"),
        "layer3_alerts": len(layer3.get("contradiction_alerts", [])),
        "layer3_ledgers": len(layer3.get("evidence_ledgers", [])),
        "parquet_exists": first_paths["outcomes_parquet"].is_file(),
        "resume_manifest_exists": (output / "run_manifest.json").is_file(),
        "resume_reused_all": all(
            item.get("processed_from_cache") is True
            for item in json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))["bundles"].values()
        ),
        "resumed_summary_matches": {
            key: value for key, value in first.summary().items() if key != "duration_s"
        } == {
            key: value for key, value in second.summary().items() if key != "duration_s"
        },
    }
    result = {
        "papers": args.papers,
        "elapsed_s": round(first_elapsed, 3),
        "throughput_papers_per_s": round(args.papers / max(first_elapsed, 1e-9), 3),
        "peak_memory_mb": round(memory_mb, 2),
        "resume_elapsed_s": round(resume_elapsed, 3),
        "resume_speedup": round(first_elapsed / max(resume_elapsed, 1e-9), 3),
        "validation": validation,
        "output_dir": str(output),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if cleanup:
        temporary.cleanup()
    return 0 if all(
        validation[key] for key in (
            "layer1_file", "layer2_file", "layer3_file", "parquet_exists",
            "resume_manifest_exists", "resume_reused_all", "resumed_summary_matches",
        )
    ) else 2


if __name__ == "__main__":
    raise SystemExit(main())
