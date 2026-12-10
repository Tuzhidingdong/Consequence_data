#!/usr/bin/env python3
"""Deterministic scale benchmark for the streaming evidence pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any

import psutil

from consequence_data.config import CausalTier, EffectModifier, load_profile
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


def _bundle(index: int, total_papers: int = 2000) -> dict[str, Any]:
    paper_id = f"synthetic_{index:05d}"
    category_index = index % 2
    group_index = index // 2
    current_density = 0.8 + (group_index % 23) * 0.25
    temperature = 18.0 + ((group_index * 7) % 23) * 0.3
    areal_capacity = 1.0 + ((group_index * 11) % 17) * 0.2
    electrolyte = "A" if group_index % 3 else "B"
    cycle_count = 100 + (group_index % 9) * 10
    latent_pressure = -0.8 if category_index == 0 else 1.0
    slots = {
        "current_density": _slot("current_density", current_density, "mA/cm2"),
        "areal_capacity": _slot("areal_capacity", areal_capacity, "mAh"),
        "temperature": _slot("temperature", temperature, "°C"),
        "electrolyte": _slot("electrolyte", electrolyte),
        "additive_concentration": _slot("additive_concentration", 0.5, "wt%"),
        "cycle_count": _slot("cycle_count", cycle_count, "cycles"),
    }
    slots["reference_material"] = _slot("reference_material", "R1")
    # Pressure is a partially unreported shared cause: 25% reported in each category.
    pressure_stride = 2 if total_papers < 24 else 4
    if group_index % pressure_stride == 0:
        slots["pressure"] = _slot("pressure", latent_pressure, "a.u.")

    # A deterministic linear dose/temperature gradient supplies non-zero Layer 2 slopes.
    effect = (
        0.045 * current_density
        + 0.022 * temperature
        + 0.035 * areal_capacity
        + (0.20 if category_index == 0 else 0.32)
        + 0.48 * latent_pressure
        + ((index % 5) - 2) * 0.002
    )
    # Retain a small, balanced minority of papers with sign-reversed outcomes.
    minority_group = 1 if total_papers < 100 else 7
    if group_index % 101 == minority_group:
        effect = -0.9 - 0.02 * category_index

    control = [80.0, 81.0, 82.0, 83.0, 84.0, 84.0, 84.0]
    treatment = [value + effect for value in control]
    treatment_label = "BBI treatment" if category_index == 0 else "coating treatment"
    panel = {
        "panel_id": "panel_0",
        "figure_id": "figure_0",
        "paper_id": paper_id,
        "shared_controls": slots,
        "contrast_variables": {},
        "series": [
            _series(f"{paper_id}_control", "bare control", control, {}),
            _series(f"{paper_id}_treated", treatment_label, treatment, {}),
        ],
    }
    return {"schema_version": "3", "filters": {"paper_id": paper_id}, "panels": [panel]}


def _profile_for_scale(profile):
    """Add a synthetic high-missing shared cause without embedding domain logic in the kernel."""
    modifiers = list(profile.effect_modifiers)
    if not any(item.slot == "pressure" for item in modifiers):
        modifiers.append(EffectModifier(slot="pressure", kind="continuous"))
    tiers = []
    found_tier_one = False
    for tier in profile.causal_tiers:
        if tier.tier == 1:
            variables = list(tier.variables)
            if "pressure" not in variables:
                variables.append("pressure")
            tiers.append(tier.model_copy(update={"variables": variables}))
            found_tier_one = True
        else:
            tiers.append(tier)
    if not found_tier_one:
        tiers.append(CausalTier(tier=1, variables=["pressure"]))
    confounders = list(profile.synthesis.core_confounder_slots)
    if "pressure" not in confounders:
        confounders.append("pressure")
    synthesis = profile.synthesis.model_copy(update={"core_confounder_slots": confounders})
    return profile.model_copy(update={
        "effect_modifiers": modifiers,
        "causal_tiers": tiers,
        "synthesis": synthesis,
    })


class _PeakRssSampler:
    """Sample process RSS without the large runtime overhead of tracemalloc."""

    def __init__(self) -> None:
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self.peak_bytes = 0

    def _sample(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak_bytes = max(self.peak_bytes, self._process.memory_info().rss)
            except psutil.Error:
                pass
            self._stop.wait(0.05)

    def start(self) -> None:
        self.peak_bytes = self._process.memory_info().rss
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        self._thread.join()
        return self.peak_bytes / (1024 * 1024)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", type=int, default=2000)
    parser.add_argument("--profile", default="profiles/azib_ce_v1.yaml")
    parser.add_argument("--work-dir", default=None, help="optional directory; otherwise use a temporary directory")
    parser.add_argument("--stream-chunk-size", type=int, default=50)
    memory_group = parser.add_mutually_exclusive_group()
    memory_group.add_argument("--tracemalloc", action="store_true", help="opt in to Python allocation tracing (slower)")
    memory_group.add_argument("--no-tracemalloc", dest="tracemalloc", action="store_false", help="use process RSS only (default)")
    parser.set_defaults(tracemalloc=False)
    args = parser.parse_args()
    if args.papers < 10:
        parser.error("--papers must be >= 10 to exercise Layer 3")
    if args.stream_chunk_size < 1:
        parser.error("--stream-chunk-size must be >= 1")

    profile = _profile_for_scale(load_profile(args.profile))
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
    if corpus.exists():
        shutil.rmtree(corpus)
    if output.exists():
        shutil.rmtree(output)
    corpus.mkdir(parents=True, exist_ok=True)
    for index in range(args.papers):
        directory = corpus / f"paper_{index:05d}"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "causal_ready_bundle.json"
        target.write_text(
            json.dumps(_bundle(index, args.papers), ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    rss_sampler = _PeakRssSampler()
    rss_sampler.start()
    if args.tracemalloc:
        tracemalloc.start()

    started = time.perf_counter()
    first = run(corpus, profile, out_dir=output, stream_chunk_size=args.stream_chunk_size)
    first_paths = write_outputs(first, output, stream_chunk_size=args.stream_chunk_size)
    first_elapsed = time.perf_counter() - started
    first_output_mtimes = {
        role: path.stat().st_mtime_ns for role, path in first_paths.items()
    }
    manifest_path = output / "run_manifest.json"
    first_manifest_mtime = manifest_path.stat().st_mtime_ns

    resume_started = time.perf_counter()
    resume_run_started = time.perf_counter()
    second = run(
        corpus, profile, resume=True, out_dir=output,
        stream_chunk_size=args.stream_chunk_size,
    )
    resume_run_elapsed = time.perf_counter() - resume_run_started
    resume_write_started = time.perf_counter()
    second_paths = write_outputs(second, output, stream_chunk_size=args.stream_chunk_size)
    resume_write_elapsed = time.perf_counter() - resume_write_started
    resume_elapsed = time.perf_counter() - resume_started
    output_mtimes_unchanged = {
        role: path.stat().st_mtime_ns for role, path in second_paths.items()
    } == first_output_mtimes
    manifest_mtime_unchanged = manifest_path.stat().st_mtime_ns == first_manifest_mtime
    rss_peak_mb = rss_sampler.stop()
    traced_peak_mb = None
    if args.tracemalloc:
        _current, peak = tracemalloc.get_traced_memory()
        traced_peak_mb = peak / (1024 * 1024)
        tracemalloc.stop()

    layer1 = json.loads(first_paths["synthesis_json"].read_text(encoding="utf-8"))
    layer2 = json.loads(first_paths["layer2_json"].read_text(encoding="utf-8"))
    layer3 = json.loads(first_paths["layer3_json"].read_text(encoding="utf-8"))
    graph_edges = layer3.get("causal_graph", {}).get("edges", [])
    edge_marks = sorted({edge.get("mark") for edge in graph_edges})
    modifier_slopes = {}
    for analysis in layer2.get("analyses", []):
        for slot in ("current_density", "temperature"):
            item = analysis.get("effect_modifier_analysis", {}).get(slot, {})
            if item.get("status") == "OK" and item.get("slope") is not None:
                modifier_slopes[f"{analysis['intervention_category']}:{analysis['outcome']}:{slot}"] = item["slope"]

    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    validation = {
        "layer1_file": first_paths["synthesis_json"].is_file(),
        "layer1_strata": len(layer1.get("strata", [])),
        "layer2_file": first_paths["layer2_json"].is_file(),
        "layer2_analyses": len(layer2.get("analyses", [])),
        "layer2_modifier_slopes": modifier_slopes,
        "layer2_current_density_slope_detected": any(key.endswith(":current_density") for key in modifier_slopes),
        "layer2_temperature_slope_detected": any(key.endswith(":temperature") for key in modifier_slopes),
        "layer3_file": first_paths["layer3_json"].is_file(),
        "layer3_graph_status": layer3.get("causal_graph", {}).get("status"),
        "layer3_edge_marks": edge_marks,
        "layer3_edges": graph_edges,
        "layer3_has_directed_edge": "-->" in edge_marks,
        "layer3_has_bidirected_edge": "<->" in edge_marks,
        "layer3_has_undirected_edge": "o--o" in edge_marks,
        "layer3_alerts_retained": len(layer3.get("contradiction_alerts", [])),
        "layer3_total_contradiction_pairs": layer3.get("total_contradiction_pairs", 0),
        "layer3_ledgers": len(layer3.get("evidence_ledgers", [])),
        "parquet_exists": first_paths["outcomes_parquet"].is_file(),
        "resume_manifest_exists": (output / "run_manifest.json").is_file(),
        "resume_reused_all": second.reused_outputs,
        "resume_outputs_unchanged": output_mtimes_unchanged and manifest_mtime_unchanged,
        "manifest_flush_count": manifest.get("flush_count"),
        "manifest_expected_flush_count": (args.papers + args.stream_chunk_size - 1) // args.stream_chunk_size + 1,
        "manifest_flush_count_matches": manifest.get("flush_count") == (args.papers + args.stream_chunk_size - 1) // args.stream_chunk_size + 1,
        "resume_cache_files": len(list((output / "bundle_cache").glob("*.jsonl"))),
        "resume_cache_files_match_chunks": len(list((output / "bundle_cache").glob("*.jsonl"))) == (args.papers + args.stream_chunk_size - 1) // args.stream_chunk_size,
        "resume_elapsed_under_15s": args.papers != 2000 or resume_elapsed < 15.0,
        "resumed_summary_matches": {
            key: value for key, value in first.summary().items()
            if key not in {"duration_s", "reused_outputs"}
        } == {
            key: value for key, value in second.summary().items()
            if key not in {"duration_s", "reused_outputs"}
        },
    }
    result = {
        "papers": args.papers,
        "stream_chunk_size": args.stream_chunk_size,
        "elapsed_s": round(first_elapsed, 3),
        "throughput_papers_per_s": round(args.papers / max(first_elapsed, 1e-9), 3),
        "peak_rss_mb": round(rss_peak_mb, 2),
        "tracemalloc_peak_mb": None if traced_peak_mb is None else round(traced_peak_mb, 2),
        "resume_elapsed_s": round(resume_elapsed, 3),
        "resume_run_elapsed_s": round(resume_run_elapsed, 3),
        "resume_write_elapsed_s": round(resume_write_elapsed, 3),
        "resume_speedup": round(first_elapsed / max(resume_elapsed, 1e-9), 3),
        "validation": validation,
        "output_dir": str(output),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if cleanup:
        temporary.cleanup()
    required = [
        "layer1_file", "layer2_file", "layer3_file",
        "layer2_current_density_slope_detected", "layer2_temperature_slope_detected",
        "layer3_has_bidirected_edge", "layer3_has_undirected_edge",
        "parquet_exists", "resume_manifest_exists", "resume_reused_all",
        "resume_outputs_unchanged", "manifest_flush_count_matches", "resume_cache_files_match_chunks",
        "resume_elapsed_under_15s", "resumed_summary_matches",
    ]
    # Small smoke corpora validate the basic graph/report path; all three PAG
    # edge marks are mandatory at production scale where the sample supports
    # the tier-conditioned tests (the unit suite separately tests direction).
    if args.papers >= 100:
        required.append("layer3_has_directed_edge")
    return 0 if all(validation[key] for key in required) else 2


if __name__ == "__main__":
    raise SystemExit(main())
