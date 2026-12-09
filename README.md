# Consequence_data

Deterministic within-panel causal evidence engine for digitized curve bundles.

The package ingests `causal_ready_bundle.json` documents exactly as produced by
the upstream digitization pipeline, validates them against a strict Pydantic v2
schema, runs four admission gates, and emits deterministic audit artifacts.

## Install

```
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

## CLI

```
consequence run --input-dir <bundle_dir> --profile profiles/azib_ce_v1.yaml --out-dir <out_dir>
consequence validate --profile profiles/azib_ce_v1.yaml
```

`consequence run` writes three artifacts into `--out-dir`:

- `ingestion_audit_report.md`
- `deterministic_outcomes.csv`
- `mvp_within_panel_causal_evidence.md`

## Design

- The kernel is domain-neutral. All scientific vocabulary, units, bounds and
  required condition slots live in a profile YAML.
- Redundant and free-text fields are pruned while the JSON is being parsed, so
  the full upstream bundle is never materialized in memory.
- Outputs are byte-for-byte deterministic: every collection is sorted and every
  float is formatted with a fixed representation.
