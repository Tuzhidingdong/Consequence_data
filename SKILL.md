# Consequence_data downstream Skill

> **v1.0.0 — 生产就绪。** 具备 2,000 篇规模实测基线；默认执行路径零 LLM 依赖；src/consequence_data/ 保持 100% 领域无关，科学术语与规则仅由 Profile YAML 承载。

## Positioning

Consequence_data is the downstream deterministic evidence and synthesis layer. It consumes existing digitized curve bundles. It does not digitize figures, re-run OCR, infer scientific values from pixels, or modify upstream source files.

## Upstream contract

The input contract is the V5.3.4 causal_ready_bundle.json structure. The reader maps the existing filters.paper_id, panels, shared_controls, contrast_variables, series, data_object, conditions.rule_bound_conditions, raw_curve.points, and trace_provenance.metadata fields. The loader retains object_pairs_hook pruning so large debug payloads and free-text carriers are dropped during JSON parsing. Bundles are opened read-only.

## Profile-driven behavior

Scientific terms, metric names, units, plausible ranges, physical bounds, baseline expressions, intervention rules, required slots and synthesis strata belong in Profile YAML. The Python package under src/consequence_data/ must remain domain-neutral. A profile may define the five deterministic outcome operators and their parameters; unknown operator names are errors rather than silently ignored calculations.

## Admission grades

The four ordered admission levels are:

0. Identity integrity: reject empty IDs and empty curves; flag unresolved identities.
1. Profile physical bounds: when Y is calibrated, check unit-specific bounds or axes.y.default_physical_bounds. For a configured default axis range, more than 5% out-of-range Y values is a hard rejection.
2. Calibration route: route to XY, Y_ONLY, X_ONLY or GEOMETRY_ONLY. A series without a calibrated axis is rejected.
3. Condition binding: check required slots, preserve upstream conflict evidence, and demote only profile-declared implausible broad-scope values to SUSPECT_OVERBINDING / NOT_REPORTED. There is no fixed series-fanout overbinding rule.

A rejected series is excluded from quantitative outcome and within-panel analysis. Review and flag findings remain in the audit trail.

## Determinism and LLM boundary

The default execution path is deterministic Python/NumPy and has zero LLM dependency. Normalization resolves exact dictionary entries, then Profile regex rules. An optional adapter protocol exists for external inference, but it is disabled unless a caller explicitly supplies an adapter and enables it; inferred labels are tagged LLM_INFERRED and never replace raw labels.

## CLI

Validate a Profile:

    consequence validate --profile profiles/azib_ce_v1.yaml

Run against one or more V5.3.4 bundle directories:

    consequence run --input-dir <bundle_dir> --profile profiles/azib_ce_v1.yaml --out-dir <out_dir>

Optional overrides for the two cross-paper report paths:

    consequence run --input-dir <bundle_dir> --profile profiles/azib_ce_v1.yaml --out-dir <out_dir> --synthesis-report-json <path> --synthesis-report-markdown <path>

The run writes the ingestion audit, wide deterministic outcomes CSV and Parquet, descriptive within-panel evidence, signed within-panel contrast JSON, and Layer 1, Layer 2, and Layer 3 Markdown/JSON reports.


## Layer 2 and Layer 3 synthesis

Layer 2 writes `layer2_causal_analysis.md` and `layer2_causal_analysis.json`. Standardized effects are bounded at an absolute value of 10; near-zero pooled variance or a clipped effect is explicitly reported as `DEGENERATE_LOW_VARIANCE` with a diagnostic. Modifier slots and graph tiers are declared in Profile YAML.

Layer 3 writes `layer3_causal_discovery.md` and `layer3_causal_discovery.json`. It contains cross-paper sign-flip / magnitude-outlier alerts, per-intervention/outcome majority/minority summaries, a tier-constrained deterministic PAG-style partial-correlation graph, and an evidence-bound ledger with contrast identifiers and source provenance. Alert detail is capped at `max_alerts_per_stratum` (default 50) after descending absolute ΔY difference; `total_contradiction_pairs` remains exact, and the JSON keeps full evidence IDs while Markdown shows counts plus the first 10 IDs. Graph discovery is fail-closed below `min_papers_for_layer3` (default 10). Missing and suspect values remain missing; they are never zero-filled. Optional hypothesis drafting is disabled by default and any adapter output is tagged `LLM_INFERRED`.

## Streaming and resume

Run with bounded Parquet flush batches:

    consequence run --input-dir <bundle_dir> --profile profiles/azib_ce_v1.yaml --out-dir <out_dir> --stream-chunk-size 50

The pipeline processes one bundle at a time and stores only compact per-paper summaries after its point arrays are released. It writes compact JSONL cache shards under `bundle_cache/` (one shard per chunk) and atomically flushes `run_manifest.json` once per `--stream-chunk-size` bundles plus one terminal flush. Resume recalculates SHA256 for strict validation, but reuses manifest identity/fan-out metadata and cached summaries so unchanged raw JSON is not parsed again. Legacy per-paper JSON fragments are retired after the new manifest is durable. Resume re-aggregates Layer 1/2/3:

    consequence run --input-dir <bundle_dir> --profile profiles/azib_ce_v1.yaml --out-dir <out_dir> --resume --stream-chunk-size 50

A source SHA256 or Profile change invalidates the relevant cache entry. Changes to the corpus-wide duplicate-series identity set also reprocess affected papers.

Scale benchmark for the production path (2,000 bundles by default; process RSS sampling is the default and does not use tracemalloc):

    python scripts/benchmark_scale.py --papers 2000 --stream-chunk-size 50 --no-tracemalloc

Use `--tracemalloc` only when Python-allocation detail is needed; its instrumentation can distort throughput. The benchmark validates the three PAG edge marks, the current-density/temperature Layer 2 slopes, chunk/manifest flush counts, cache reuse, and the 15-second 2,000-bundle resume target.
