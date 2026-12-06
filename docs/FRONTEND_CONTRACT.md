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
| `developer` | `VARCHAR` | Registry org display name, then the registry developer, then the org the registry's aliases give the model id's namespace (`meta-llama/...` gives Meta), then the raw namespace of an unresolved model id when a record states a developer for the model. With `EEE_DATAFIX=1` the `paperswithcode_name_cut_developer` datafix withdraws a developer the adapter cut from the model's own name when the cut text cannot be a Hugging Face owner name (`DINOv2 (ViT-g/14)`), and in the 734 records its table lists by evaluation id and model id, whose namespace the saved checks of 2026-12-06 found to be no public Hub namespace or registry org (`ViT-B/14`, `DRCT/Conv-B`). So that namespace is not used. A later record outside the table keeps the cut as developer. `NULL` when none of these exists. The string `unknown` appears where the registry itself holds an org named `unknown` (72 models at registry 7147e25). |
| `model_url` | `VARCHAR` | `https://huggingface.co/<hf_repo_id>` when `hf_repo_id` is set; `NULL` otherwise. |
| `hf_repo_id` | `VARCHAR` | `model_id` when the registry attests it as a Hugging Face repo (`resolution_source = 'hf'`, or `registry_metadata.hf_id` equals `model_id`), the resolver's `_hf_repo_id_of` rule; `NULL` means not attested. |

### `evals_view.parquet`

| Column | Type | Contract Invariant |
| --- | --- | --- |
| `metrics_count` | `INTEGER` | Non-null count of distinct headline metrics reported on `(composite_slug, benchmark_id)`. |
| `top_score` | `DOUBLE` | Direction-aware best `score_canonical` on the page's primary metric (excluding answer-feedback protocol arms). |
| `is_slice` / `parent_benchmark_id` | `BOOLEAN` / `VARCHAR` | `parent_benchmark_id` is `NULL` for root benchmarks (`is_slice = FALSE`) and non-null for slice children (`is_slice = TRUE`). |

### `eval_results_view.parquet`

| Field | Contract Invariant |
| --- | --- |
| `model_info.developer` | `models_view.developer`; for a model whose id has no namespace, the namespace of its raw id. `NULL` when none exists. |
| `model_info.model_url` | Same rule as `models_view.model_url`. |
| Artificial Analysis 0.0 placeholders | With `EEE_DATAFIX=1` (the sync workflow sets it), the `aa_zero_placeholders` datafix removes from Artificial Analysis records every median output speed, time to first token and time to first answer token of exactly `0.0`, and a `0.0` price its vendored table lists under the record's evaluation id and model id. The table holds old-endpoint records only, at datastore revision `0337090c`: a price the source's own site showed as empty or positive in the captures before and after the record's date, one of a model that day's site page listed with no host before 2026-07-24, or one the provider's retail price list shows it charging for. A `0.0` price the site states as 0, any other one in a record from before 2026-07-24, and every one from the current endpoint are kept. With the overlay off every value is kept. |
| `aggregate_components[]` | One entry per reading that a pooled cell's value is computed from (`NULL` when one fact is the value). Besides `evaluation_id`, `score` and the source fields, a reading from a fact carries `model_id` (the registry leaf the record resolved to; `NULL` when it did not resolve), `model_display_name` (the registry's name for that leaf, `NULL` when there is no leaf), `model_raw` (the model name the record states) and `inference_platform` (the serving platform the record states, `NULL` when none). An entry of a suite row computed from its children has these four `NULL`. |
| Throughput orientation & kind | Throughput metrics (`median-output-tokens-per-second`, `tokens-per-second`, `tok/s`, `rtfx`) resolve to `metric_kind = "throughput"`. Their direction comes from the benchmark, the registry metric or the record, as for every metric. |

---

## 2. Sidecar JSON & Comparison Table Invariants

### `headline.json` `developers[]`

Each entry carries `developer`, `route_id` (`url_encode(developer)`), `model_count`, `benchmark_count`, `evaluation_count`, `popular_evals` and
`aliases` (`string[]`, sorted): the values the registry resolves to this developer's org. The candidates are the developer values records
state (`fact_results.model_developer_raw`) and the namespaces of model page keys (`models_view.model_key` before `/`). Each candidate goes
through the registry's org lookup, the one Stage G applies to a model id's namespace for `developer`, and is an alias of the developer whose
name is that org's display name. Where the candidate was seen plays no part: a value stated on another developer's model, or a serving
platform's name, is an alias only of the developer the registry resolves it to (`groq` is Groq's; `baseten` resolves to no org and is no
alias). A candidate the registry does not resolve to a published developer's org is no alias. A candidate equal to a published `developer`
is that developer's own address and no alias, so a developer published later under an alias's exact value takes the address from the alias.
One value resolves to one org, so no alias is in two lists. A `/developers/<x>` address resolves to the entry whose `route_id` is `x`;
failing that, to the one entry with an alias `a` where `url_encode(a)` is `x`. A name cut the `paperswithcode_name_cut_developer` datafix
withdraws is a candidate only as a page-key namespace, and an alias only if the registry resolves it to a published developer's org.

### `benchmark_index.json`

Each `benchmarks[benchmark_id]` entry and each item in `appearances[]` exposes:
- `metrics_count` (`int`)
- `top_score` (`float | null`, benchmark-level normalized `[0, 1]` top score when higher-is-better bounds are `[0, 1]`, plus raw primary-metric `top_score` on each appearance)

### `comparison_evals.parquet` / `comparison_metrics.parquet` / `comparison_scores.parquet`

- `metric_group_order`: `["capability", "robustness", "efficiency", "cost", "speed", "latency", "rank", "other"]`.
- Throughput metrics (`metric_kind = "throughput"`, e.g. `median-output-tokens-per-second`) classify under `"speed"`, separate from `"latency"` (`ttft`, `ttfa`, response time).
- Frontend note: Ensure `MetricGroup` in `lib/backend-artifacts.ts` includes `"speed"` when syncing TS types against snapshots built with this contract.

---

## 3. Running the Contract Gate

```bash
HF_HUB_OFFLINE=1 uv run pytest tests/test_frontend_contract.py -q
```
