# Eval Cards Frontend Data Contract

This document defines the additive, backward-compatible warehouse and sidecar
invariants that `eval_cards_backend_pipeline` guarantees for the Eval Cards
frontend (`evaleval/eval-cards`). Every invariant listed here is enforced by
automated contract tests in `tests/test_frontend_contract.py`.

## Compatibility Policy

- **Strictly additive schema evolution**: Existing columns on `models_view`,
  `evals_view`, `merged_evals_view`, `eval_results_view`, and existing keys in
  JSON sidecars are never removed or narrowed in place.
- **Stage cache safety**: Any column addition or type change on a cached table
  bumps `CACHE_SCHEMA_VERSION` in `src/eval_card_backend/canonicalise/cache.py`
  and updates `tests/cache_schema_fingerprint.json`.
- **Determinism**: Two builds over identical inputs produce byte-identical
  parquet files and sidecars (UTC DuckDB session, order-free decimal averages,
  deterministic sort/tiebreak keys).

---

## 1. View Parquet Invariants

### `models_view.parquet`

| Column | Type | Contract Invariant |
| --- | --- | --- |
| `developer` | `VARCHAR` | **Never `NULL` or empty.** Falls back to `"unknown"` when canonical org, lineage org, slug match, and name-pattern inference are all absent. |
| `developer` (hyphen-split guard) | `VARCHAR` | Upstream malformed slugs of shape `<prefix>/<prefix>-<tail>` where `<prefix>` has `>= 2` hyphens (e.g. `nvidia-nemotron-3-nano-30b-a3b-bf16-w/nvidia-nemotron-3-nano-30b-a3b-bf16-w-tools`) are never extracted as raw developer orgs; pattern matching runs on the model tail instead. Legitimate single-hyphen orgs (e.g. `meta-llama/meta-llama-3-8b`) are preserved. |
| `model_url` | `VARCHAR` | Populated from `registry_metadata.model_url`, `registry_metadata.url`, or `https://huggingface.co/<hf_repo_id>` when available; `NULL` otherwise. |
| `hf_repo_id` | `VARCHAR` | Preserved from `registry_metadata.hf_repo_id` or from `model_id` when `resolution_source = 'hf'` and `model_id` has `<org>/<repo>` form; `NULL` otherwise. |

### `evals_view.parquet`

| Column | Type | Contract Invariant |
| --- | --- | --- |
| `metrics_count` | `INTEGER` | Non-null count of distinct headline metrics reported on `(composite_slug, benchmark_id)`. |
| `has_cost_metric` | `BOOLEAN` | Non-null boolean (`TRUE` when any headline metric on the page is a cost/pricing/USD metric). |
| `has_latency_metric` | `BOOLEAN` | Non-null boolean (`TRUE` when any headline metric on the page is a latency, TTFT/TTFA, duration, or throughput/speed metric). |
| `top_score` | `DOUBLE` | Direction-aware best `score_canonical` on the page's primary metric (excluding answer-feedback protocol arms). |
| `is_slice` / `parent_benchmark_id` | `BOOLEAN` / `VARCHAR` | `parent_benchmark_id` is `NULL` for root benchmarks (`is_slice = FALSE`) and non-null for slice children (`is_slice = TRUE`). Multi-subtask suites (`fabv2-1`, `hlab-v1`, `emb-v1-1`, `robo-bench`, `aixamine-*`) group under their suite parent when `>= 2` siblings exist without overriding registry-authored edges. |

### `eval_results_view.parquet`

| Field | Contract Invariant |
| --- | --- |
| `model_info.developer` | Non-null (`"unknown"` fallback) and guarded against bogus hyphen-split org prefixes. |
| `model_info.model_url` | Populated using the same registry metadata / Hugging Face repo fallback as `models_view.model_url`. |
| Artificial Analysis zero-sentinels | Exact `0.0` scores on Artificial Analysis operational metrics (`blended-price-per-1m-tokens`, `price-per-1m-input-tokens`, `price-per-1m-output-tokens`, `median-output-tokens-per-second`, `median-time-to-first-token`, `median-time-to-first-answer-token`, `ttft`, `ttfa`) are converted to `NULL` in Stage D and dropped as unscored in Stage E. Legitimate non-zero values and non-AA `0.0` accuracy scores are untouched. |
| Throughput orientation & kind | Throughput metrics (`median-output-tokens-per-second`, `tokens-per-second`, `tok/s`, `rtfx`) resolve to `metric_kind = "throughput"` and `lower_is_better = FALSE` (higher is better). |

---

## 2. Sidecar JSON & Comparison Table Invariants

### `headline.json`

In addition to `reproducibility`, `completeness`, `provenance`, `comparability`,
`developers`, `model_families`, `composites`, and `tags`, `headline.json` emits:

1. **`saturation`** — Corpus-wide saturation rollup powering the `S` trust card:
   - `benchmarks_above_85_pct` (`int`): Comparable `[0, 1]` non-slice benchmarks with top distinct-model score `>= 0.85`.
   - `comparable_benchmarks_count` (`int`): Total comparable `[0, 1]` non-slice benchmarks with finite declared bounds and `>= 1` valid headline score.
   - `median_headroom` (`float | null`): Median remaining headroom in percentage points, `max(0.0, round((1 - median(top_scores)) * 100, 1))`, or `null` when no comparable benchmarks exist.
   - `statistically_saturated_count` (`int`): Benchmarks with `S_index >= 0.7`.
   - `statistically_evaluated_count` (`int`): Benchmarks with computable `S_index` (`>= 5` distinct models and positive resolved `test_set_size`).
   - **Distinct-model deduplication**: Every benchmark groups by `COALESCE(model_route_id, model_key)` and takes each model's best normalized `[0, 1]` score on the lead metric before selecting the top 5 scores. Multi-source merged benchmarks (e.g. HLE) never count one model multiple times.

2. **`reporting_orgs`** — Canonical reporting-organization rollup list:
   - Each entry contains `reporting_org`, `organization_slug`, `benchmarks_count`,
     `suites_count`, `max_models`, `is_single_model_artifact`, `website`, `logo_url`.
   - Unifies multi-suite organizations (e.g. `aiXamine` across its 10 suites,
     `Stanford CRFM` across HELM suites, `Epoch AI`, `Vals.ai`, `LLM Stats`,
     `Artificial Analysis`).
   - Flags and excludes single-model paper/run artifacts (`max_models < 2` or
     artifact titles such as `oruk-asr-evaluations` and
     `Fourier 2B BF16 GigaSpeechBench — All 20 English Splits (...)`) from the
     top reporting organizations list (with a safe fallback when a minimal
     corpus contains only single-model entries).

### `benchmark_index.json`

Each `benchmarks[benchmark_id]` entry and each item in `appearances[]` exposes:
- `metrics_count` (`int`)
- `has_cost_metric` (`bool`)
- `has_latency_metric` (`bool`)
- `top_score` (`float | null`, benchmark-level normalized `[0, 1]` top score when higher-is-better bounds are `[0, 1]`, plus raw primary-metric `top_score` on each appearance)

### `comparison_evals.parquet` / `comparison_metrics.parquet` / `comparison_scores.parquet`

- `metric_group_order`: `["capability", "robustness", "efficiency", "cost", "speed", "latency", "rank", "other"]`.
- Throughput metrics (`metric_kind = "throughput"`, e.g. `median-output-tokens-per-second`) classify under `"speed"` with `lower_is_better = FALSE`, separate from `"latency"` (`ttft`, `ttfa`, response time) where `lower_is_better = TRUE`.
- Frontend note: Ensure `MetricGroup` in `lib/backend-artifacts.ts` includes `"speed"` when syncing TS types against snapshots built with this contract.

---

## 3. Running the Contract Gate

```bash
HF_HUB_OFFLINE=1 uv run pytest tests/test_frontend_contract.py -q
```
