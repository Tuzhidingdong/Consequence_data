# Consequence_data

Deterministic downstream evidence and cross-paper synthesis engine for existing V5.3.4 digitized curve bundles.

The package preserves the upstream causal_ready_bundle.json contract and prunes redundant/debug/free-text fields during parsing with object_pairs_hook. It applies four ordered admission levels, computes Profile-declared deterministic outcomes, resolves signed within-panel comparisons, and aggregates records across papers.

## Install

    python -m venv .venv
    .venv\Scripts\python -m pip install -e ".[dev]"

## CLI

    consequence validate --profile profiles/azib_ce_v1.yaml
    consequence run --input-dir <bundle_dir> --profile profiles/azib_ce_v1.yaml --out-dir <out_dir>

## Artifacts

- ingestion_audit_report.md
- deterministic_outcomes.csv
- deterministic_outcomes.parquet
- mvp_within_panel_causal_evidence.md
- within_panel_contrasts.json
- cross_paper_synthesis_report.md
- cross_paper_synthesis_report.json

## Architecture

The Python kernel is domain-neutral. Scientific terminology, units, bounds, intervention mappings, outcome definitions and synthesis strata live in Profile YAML. The standard path is deterministic and has no LLM dependency. Bundles are opened read-only; no upstream Figure_digitization code or data is changed.
