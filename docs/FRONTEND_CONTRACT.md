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
| `derived_tags` | `VARCHAR` (JSON string list) | The benchmark's tags from the 20-tag vocabulary (`canonicalise/evalcard_tags.py`), decided once per `benchmark_id` and the same on every row of it and on `eval_results_view`, `comparison_evals` and the hierarchy's benchmark nodes. Subject tags in the order found, then `agentic`; `["general"]` only alone. Never null or empty. |
| `tags_basis` | `VARCHAR` | How the tags were decided, the first that yields: `curated` (the table `registry/evalcard_tags.json`; an entry of only `general` is decisive), `parent` (a slice takes its parent's tags), `model` (a language model's choice, for a community Kaggle board or a benchmark the later steps leave without a category; those steps' tags are kept after it when they include it), `name` (whole tokens of the names), `metric` (any metric the benchmark is scored on), `card` (card domains and tasks), `dataset`, `description` (card overview and goal, two hits), `source` (every source single-subject), `name` again (the name starts with a curated benchmark's name, e.g. "MGSM French"), `tasks` (more than half of its task titles), `none` (`["general"]`). `model` through `tasks` are inferred. Never null. |
| `primary_category` | `VARCHAR` | The tag the benchmark is filed under: the first tag of `derived_tags` that is not `general` or `agentic`, else `agentic`, else `general`. Never null. |

### Saturation (`evals_view`, `merged_evals_view`)

One struct type, `saturation`, at every grain (`signals/saturation.py` computes it; Stage J `stage_j_saturation` builds every pool once, in `saturation_values`, and every published copy is read from there).

| Column | Type | Contract Invariant |
| --- | --- | --- |
| `evals_view.saturation` | `STRUCT` | The evaluation's own headline rows on its `primary_metric_id`. Never `NULL`. |
| `evals_view.saturation_by_metric` | `LIST<STRUCT>` | One entry per metric the evaluation has rows on, and its primary metric, ordered by `metric_id`. Look up by `metric_id`. |
| `merged_evals_view.saturation` | `STRUCT` | Every source's rows of the benchmark (a slice-grain row: its first slice's) on `preferred_metric_id`. Never `NULL`. |
| `merged_evals_view.saturation_by_metric` | `LIST<STRUCT>` | One entry per `metrics[]` entry, in its order; a slice-grain row has one per slice and metric, slices in `slices[]` order. Look up by (`metric_id`, `slice_id`). |

A pool counts headline rows with a `score_canonical`, outside answer-feedback arms, placed on 0 to 1 by `score_normalized`. Each model (`COALESCE(model_route_id, model_key)`, the registry model group) contributes its best observation, across sources; the five best models are used. A metric the registry marks `role: diagnostic` is not indexed. Test-set size N, the number of items the five observations were scored on: an observation states one size when `eval_results_view.n_items_min` equals `n_items_max`, and none when both are `NULL`. The five are refused when one of them states no one size (its bounds differ, or its `value_level` is `pooled_parts` or `derived`) or two of them state different sizes; three or more stating one size and none another give N; otherwise the benchmark card gives N when its `data.size_breakdown` has exactly one key that is the test split (`test`, `testing`, `test set`), with a whole positive count, and no other key names an evaluation split (validation, dev, testmini, held-out, public, ...), unless a selected observation states a different size. A card total, a count in `data.size` text, a combined label (`dev+test`) or a range is never N. S_index = exp(-R_norm^2) as in evaleval/benchmark-saturation.

Struct fields: `metric_id`, `slice_id` (the slice benchmark the rows belong to, also on a `benchmark_index.json` struct whose benchmark is a slice, else `NULL`), `index` (`DOUBLE` in [0, 1]), `category` (`very_low` < 0.01 <= `low` < 0.3 <= `moderate` < 0.7 <= `high` < 0.9 <= `very_high`), `is_saturated` (`BOOLEAN`, category `high` or `very_high`), `reason`, `models_count` (`INTEGER`, never `NULL`), `top_n` (5), `s1`, `s_n` (the first and fifth 0 to 1 scores), `score_range` (`s1 - s_n`), `s1_reading`, `s_n_reading` (their canonical scores, after the producer's scale conversion: not the raw published value), `mean_top`, `scale_min`, `scale_max` (the registry's finite bounds, shared by every counted row, else `NULL`), `lower_is_better`, `test_set_size`, `test_set_size_source` (`results` or `card`), `n_eff`, `se_delta`, `r_norm`, `statistically_similar` (`BOOLEAN`, difference within 1.96 SE).

`index`, `category` and `is_saturated` are `NULL` exactly when `reason` is set: `no_scores`, `diagnostic_metric` (the registry marks the metric's role `diagnostic`), `too_few_models` (under 5 models), `scale_unknown` (a counted row has no `score_normalized`: the registry states no bounds for the metric), `scores_outside_bounds` (a counted row's canonical score lies outside the registry bounds), `direction_unknown`, `test_set_size_not_agreed` (the five state different sizes, one states no one size, or one contradicts the card), `no_test_set_size` (fewer than three state a size and the card gives none), `zero_standard_error` (best 1, fifth 0). On a refusal, `metric_id`, `slice_id`, `models_count`, `top_n`, `scale_min`, `scale_max` and `lower_is_better` are still filled by their own rules; `test_set_size` and `test_set_size_source` are set only when N was determined (a computed value or `zero_standard_error`); `s1`, `s_n`, `score_range`, `s1_reading`, `s_n_reading`, `mean_top`, `n_eff`, `se_delta`, `r_norm` and `statistically_similar` are `NULL`.

### `eval_results_view.parquet`

| Field | Contract Invariant |
| --- | --- |
| `model_info.developer` | `models_view.developer`; for a model whose id has no namespace, the namespace of its raw id. `NULL` when none exists. |
| `model_info.model_url` | Same rule as `models_view.model_url`. |
| Artificial Analysis 0.0 placeholders | With `EEE_DATAFIX=1` (the sync workflow sets it), the `aa_zero_placeholders` datafix removes from Artificial Analysis records every median output speed, time to first token and time to first answer token of exactly `0.0`, and a `0.0` price its vendored table lists under the record's evaluation id and model id. The table holds old-endpoint records only, at datastore revision `0337090c`: a price the source's own site showed as empty or positive in the captures before and after the record's date, one of a model that day's site page listed with no host before 2026-07-24, or one the provider's retail price list shows it charging for. A `0.0` price the site states as 0, any other one in a record from before 2026-07-24, and every one from the current endpoint are kept. With the overlay off every value is kept. |
| `aggregate_components[]` | One entry per reading that a pooled cell's value is computed from (`NULL` when one fact is the value). Besides `evaluation_id`, `score` and the source fields, a reading from a fact carries `model_id` (the registry leaf the record resolved to; `NULL` when it did not resolve), `model_display_name` (the registry's name for that leaf, `NULL` when there is no leaf), `model_raw` (the model name the record states) and `inference_platform` (the serving platform the record states, `NULL` when none). An entry of a suite row computed from its children has these four `NULL`. |
| `n_items_min` / `n_items_max` | `INTEGER`. The fewest and most items the row's value can have been scored on, from every count the records of its facts state: `uncertainty.num_samples`, `source_data.samples_number`, the distinct `source_data.sample_ids`, `source_data.additional_details.samples_number` and `tasks_evaluated`, and HELM's `"<name> - # eval"` detail (one run of c items: c; k runs of up to c items each, d in all: c to d). Equal when every count agrees; both `NULL` when none is stated and on a suite row derived from its children. A dataset total (`full_benchmark_size`, `dataset_total_questions`) is not read. A record whose `score_details.details` states a trial count (`n_trials` or `trials`) counts trials, not items: `n_items_min` is 1 and `n_items_max` the most it states, so it states no single size. Terminal-Bench 2.0 records state their 5 trials per task only in the description text, so their `num_samples` (435 trials) is read as 435 items. |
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

### `benchmark_index.json` saturation

Each `benchmarks[benchmark_id]` entry carries:
- `saturation`: the saturation struct above over every source's rows of the benchmark on its lead metric: the merged page's `preferred_metric_id`, else the `primary_metric_id` of the benchmark's evaluation with the most models (ties: lowest `evaluation_id`).
- `saturation_by_evaluator` (`object`): evaluator name (`evals_view.evaluator_names`) to the struct over that org's evaluations of the benchmark, on the primary metric of its evaluation with the most models.

### `headline.json` `saturation`

Counts over root benchmarks' `benchmark_index.json` `saturation`: `benchmarks_count`, `computed_count`, `saturated_count` (`is_saturated`), `by_category` and `by_reason` (every code, zero included).

### `benchmark_audits.json`

Independent reviews of benchmarks. `sources` maps each source key to its `name` and `url`. Each `audits[]` item:
- `source`, `slug`, `title` (the source's own title, which usually names the version reviewed), `url` (the review, or the source's list when it has no page of its own)
- `verdict`: `verified`, `flawed` or `not_enough_info`; `reviewed` (ISO date)
- `summary` (`string | null`), `defects`, `inspected` (`int | null`) and `unit` (`string | null`, what was counted, e.g. `tasks`): Open Benchmark Review only
- `benchmarks`: the `benchmark_id`s the review covers, the version reviewed only; empty when the snapshot has none

Two sources can review one benchmark and disagree; neither verdict takes precedence.

### `comparison_evals.parquet` / `comparison_metrics.parquet` / `comparison_scores.parquet`

- `metric_group_order`: `["capability", "robustness", "efficiency", "cost", "speed", "latency", "rank", "other"]`.
- Throughput metrics (`metric_kind = "throughput"`, e.g. `median-output-tokens-per-second`) classify under `"speed"`, separate from `"latency"` (`ttft`, `ttfa`, response time).
- Frontend note: Ensure `MetricGroup` in `lib/backend-artifacts.ts` includes `"speed"` when syncing TS types against snapshots built with this contract.

---

## 3. Running the Contract Gate

```bash
HF_HUB_OFFLINE=1 uv run pytest tests/test_frontend_contract.py -q
```
