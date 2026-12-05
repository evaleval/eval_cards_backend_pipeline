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
| `developer` | `VARCHAR` | Registry org display name, then the registry developer, then the org the registry's aliases give the model id's namespace (`meta-llama/...` gives Meta), then the raw namespace of an unresolved model id when a record states a developer for the model. With `EEE_DATAFIX=1` the `paperswithcode_name_cut_developer` datafix withdraws a developer cut from the model's own name (`DINOv2 (ViT-g/14)`), so that namespace is not used. `NULL` when none of these exists, never the string `unknown`. |
| `model_url` | `VARCHAR` | `https://huggingface.co/<hf_repo_id>` when `hf_repo_id` is set; `NULL` otherwise. |
| `hf_repo_id` | `VARCHAR` | `model_id` when the registry attests it as a Hugging Face repo (`resolution_source = 'hf'`, or `registry_metadata.hf_id` equals `model_id`), the resolver's `_hf_repo_id_of` rule; `NULL` means not attested. |

### `evals_view.parquet`

| Column | Type | Contract Invariant |
| --- | --- | --- |
| `metrics_count` | `INTEGER` | Non-null count of distinct headline metrics reported on `(composite_slug, benchmark_id)`. |
| `has_cost_metric` | `BOOLEAN` | Non-null. `TRUE` when any headline metric on the page is in the `cost` comparison group (`metric_meta_hotfix.classify_metric_group`, the classifier `comparison_metrics` uses). |
| `has_latency_metric` | `BOOLEAN` | Non-null. `TRUE` when any headline metric on the page is in the `latency` or `speed` comparison group (same classifier). |
| `top_score` | `DOUBLE` | Direction-aware best `score_canonical` on the page's primary metric (excluding answer-feedback protocol arms). |
| `is_slice` / `parent_benchmark_id` | `BOOLEAN` / `VARCHAR` | `parent_benchmark_id` is `NULL` for root benchmarks (`is_slice = FALSE`) and non-null for slice children (`is_slice = TRUE`). |

### `eval_results_view.parquet`

| Field | Contract Invariant |
| --- | --- |
| `model_info.developer` | `models_view.developer`; for a model whose id has no namespace, the namespace of its raw id. `NULL` when none exists. |
| `model_info.model_url` | Same rule as `models_view.model_url`. |
| Artificial Analysis 0.0 placeholders | With `EEE_DATAFIX=1` (the sync workflow sets it), the `aa_zero_placeholders` datafix removes from Artificial Analysis records every median output speed, time to first token and time to first answer token of exactly `0.0`, and a `0.0` price when the record's three performance fields are all `0.0` or the same `model_info.id` states a positive price for that component in another record. A price of `0.0` in every record of a model, in a record that measured it or came from the current endpoint, is the source's own value and is kept. With the overlay off every value is kept. |
| Throughput orientation & kind | Throughput metrics (`median-output-tokens-per-second`, `tokens-per-second`, `tok/s`, `rtfx`) resolve to `metric_kind = "throughput"` and `lower_is_better = FALSE` (higher is better). |

---

## 2. Sidecar JSON & Comparison Table Invariants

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
