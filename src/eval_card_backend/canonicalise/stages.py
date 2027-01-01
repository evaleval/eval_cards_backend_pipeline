"""DuckDB stages for canonicalisation. SQL-heavy; orchestrated by `pipeline.run`.

Each `stage_*` function takes a DuckDB connection and creates one or more
tables on the connection. Tables are wired by name across stages.

Implementation notes:
- EEE records arrive as a typed `pyarrow.Table` from `sources.eee.load_arrow_table`,
  validated against the vendored upstream contract. Stage A registers the
  Arrow table directly with DuckDB (zero-copy) under `eee_raw` — no temp JSONL,
  no schema drift between configs.
- Cards are pre-staged from a Python dict via a temp JSONL.
- `metric_kind` / `metric_unit` / `min_score` / `max_score` / `lower_is_better`
  on each fact row come from the metric-meta resolver UDF, not directly from
  `canonical_metrics` (which is sparse for those fields). Stage A loads the
  registry columns; Stage D's `joined` CTE invokes the UDF once per row,
  and the outer SELECT destructures `_meta.*` into flat columns.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

import duckdb
import pyarrow as pa

from eval_card_backend.canonicalise import aa_index, kaggle_boards
from eval_card_backend.signals import reproducibility
from eval_card_backend.canonicalise import evalcard_tags, taxonomy, udfs
from eval_card_backend.config import EEE_DATASET_REPO
from eval_card_backend.sources import collections as collections_src
from eval_card_backend.sources.benchmark_cards import LoadedCard
from eval_card_backend.sources.registry import read_parquet_arg
from eval_card_backend.sources.scoring_modes import (
    OUTPUT_TYPE_MODES,
    load_scoring_modes,
)


# DuckDB's duplicate-column suffix: `a` selected twice becomes `a`, `a_1`.
_AUTO_RENAME_RE = re.compile(r"(.+)_\d+")


def stated_items_sql(score_details: str, source_data: str) -> str:
    """SQL for `n_items_min` and `n_items_max`: the fewest and the most items
    the row's score can have been computed on, from every count its record
    states for that item set.

    The counts read: the typed `uncertainty.num_samples`,
    `source_data.samples_number` and the distinct `source_data.sample_ids`;
    the same count where a non-dataset source states it,
    `source_data.additional_details.samples_number`; HAL's
    `additional_details.tasks_evaluated` (the evaluated subset, beside a
    `full_benchmark_size` the score was not run on); and HELM's
    `score_details.details["<name> - # eval"]`, whose description
    `min=a, mean=b, max=c, sum=d (k)` covers k runs. One run states c items;
    k runs of up to c items each state between c and d, since the runs may
    share items or not. The two bounds are equal when every count agrees;
    both are NULL when the record states none. A dataset's total
    (`full_benchmark_size`, `dataset_total_questions`) is not a count of the
    items scored and is not read.

    A record whose `score_details.details` states a trial count (`n_trials`
    or `trials`) counts trials, not items: several trials may run on one
    item. Its items are between 1 and the most it states, so it states no
    single size.

    `score_details` and `source_data` are SQL expressions: the EEE
    `score_details` struct and the `source_data` JSON text.
    """
    def count(expr: str) -> str:
        return f"CASE WHEN ({expr}) > 0 THEN ({expr}) END"

    counts = [
        count(f"{score_details}.uncertainty.num_samples"),
        *(
            count(f"TRY_CAST(json_extract_string({source_data}, '$.{path}') AS BIGINT)")
            for path in (
                "samples_number",
                "additional_details.samples_number",
                "additional_details.tasks_evaluated",
            )
        ),
        count(
            f"len(list_distinct(TRY_CAST(json_extract({source_data}, '$.sample_ids') "
            f"AS VARCHAR[])))"
        ),
    ]
    runs = (
        f"list_transform("
        f"list_filter(map_entries({score_details}.details), e -> e.key LIKE '% - # eval'), "
        f"e -> {{'per_run': TRY_CAST(regexp_extract(json_extract_string(e.value, '$.description'), "
        f"'max=([0-9]+)', 1) AS BIGINT), "
        f"'all_runs': TRY_CAST(regexp_extract(json_extract_string(e.value, '$.description'), "
        f"'sum=([0-9]+) \\(([0-9]+)\\)', 1) AS BIGINT), "
        f"'runs': TRY_CAST(regexp_extract(json_extract_string(e.value, '$.description'), "
        f"'sum=[0-9]+ \\(([0-9]+)\\)', 1) AS INTEGER)}})"
    )
    helm_min = f"list_min(list_transform({runs}, r -> {count('r.per_run')}))"
    helm_max = (
        f"list_max(list_transform({runs}, r -> CASE WHEN r.runs = 1 THEN {count('r.per_run')} "
        f"ELSE {count('r.all_runs')} END))"
    )
    trials = [
        count(f"TRY_CAST({score_details}.details['{key}'] AS BIGINT)")
        for key in ("n_trials", "trials")
    ]
    lo = ", ".join([*counts, helm_min])
    hi = ", ".join([*counts, helm_max, *trials])
    return (
        f"CAST(CASE WHEN COALESCE({', '.join(trials)}) IS NOT NULL THEN 1 "
        f"ELSE LEAST({lo}) END AS INTEGER) AS n_items_min,\n"
        f"            CAST(GREATEST({hi}) AS INTEGER) AS n_items_max"
    )


def instance_file_path_sql(file_path: str, record_path: str) -> str:
    """SQL resolving an upstream sample-file pointer to one repo-relative path.

    Upstream `detailed_evaluation_results.file_path` arrives in three shapes,
    all of them seen in production:

        <uuid>_samples.jsonl                       bare filename
        ./<uuid>_samples.jsonl                     dot-relative
        data/<config>/<org>/<model>/<uuid>_samples.jsonl    already rooted

    The first two only mean anything next to the record that declared them,
    so they are resolved against that record's directory — `source_record_path`
    is the repo-relative path of the source JSON, carried since Stage A. All
    three then share one shape that addresses the EEE repo from its root, which
    is what `instance_file_url` and every downstream consumer needs.

    Returns NULL when the pointer is absent, or when a relative pointer has no
    usable record path to resolve against — a half-resolved path would 404 just
    as silently as the raw one, so emit nothing rather than guess.

    `file_path` and `record_path` are SQL expressions, not values.
    """
    return f"""CASE
                WHEN {file_path} IS NULL THEN NULL
                WHEN {file_path} LIKE '%/%'
                 AND {file_path} NOT LIKE './%'
                    THEN {file_path}
                WHEN {record_path} IS NULL
                  OR {record_path} NOT LIKE '%/%' THEN NULL
                ELSE regexp_replace({record_path}, '/[^/]*$', '')
                     || '/'
                     || regexp_replace({file_path}, '^\\./', '')
            END"""


def explicit_projection_sql(con, relation: str, alias: str | None = None) -> str:
    """Comma-separated column list of `relation` (a table name or a
    parenthesised subquery), in declared order and with every name quoted.

    `SELECT *` hides a whole class of projection defect: `SELECT t.*, t.*`
    binds without complaint, DuckDB auto-renames the second copy (`a` → `a_1`)
    and the materialised payload silently doubles. Enumerating the columns
    makes the emitted schema an explicit, order-stable statement, and the
    duplicate check below turns that defect into a hard failure instead of a
    memory bill. Binding-only (`DESCRIBE`), so it costs a parse, not a scan.
    """
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()]
    auto_renamed = sorted(
        c for c in cols
        if _AUTO_RENAME_RE.fullmatch(c)
        and _AUTO_RENAME_RE.fullmatch(c).group(1) in cols
    )
    if auto_renamed:
        raise RuntimeError(
            f"duplicate projection in {relation}: DuckDB auto-renamed "
            f"{auto_renamed}. A column is being selected twice (a repeated "
            f"`alias.*` is the usual cause); drop the duplicate rather than "
            f"letting the wide payload materialise twice."
        )
    prefix = f"{alias}." if alias else ""
    return ", ".join(f'{prefix}"{c}"' for c in cols)


def _batch_rows() -> int:
    """Source rows per batch for the row-local stage queries. The working
    set of a wide projection with window functions and Python UDFs scales
    with rows x columns per statement, not with the table on disk, so each
    statement sees one batch of source configs at a time."""
    return int(os.environ.get("CANONICALISE_BATCH_ROWS", "50000"))


def _sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def record_batches(
    con, source_table: str, key_col: str, target_rows: int | None = None
) -> tuple[str, int]:
    """Assign every record of `source_table` (one `key_col` value, e.g. the
    source JSON path) to a batch of about `target_rows` rows, in first-seen
    order, and return (temp map table, batch count). Rows of one record are
    never split, whatever their physical order: the explode's lateral
    `range()` interleaves records, so rowid ranges cannot be used."""
    target = target_rows if target_rows is not None else _batch_rows()
    map_table = f"_batch_map_{source_table.strip('_')}"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {map_table} AS
        WITH keys AS (
            SELECT {key_col} AS k, COUNT(*) AS n, MIN(rowid) AS first_rowid
            FROM {source_table}
            GROUP BY {key_col}
        )
        SELECT k,
               CAST(COALESCE(
                   SUM(n) OVER (ORDER BY first_rowid
                                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                   0) // {target} AS INTEGER) AS b
        FROM keys
        """
    )
    n_null = con.execute(
        f"SELECT COUNT(*) FROM {map_table} WHERE k IS NULL"
    ).fetchone()[0]
    if n_null:
        raise RuntimeError(
            f"{source_table}: {key_col} is NULL on some rows; cannot batch by record."
        )
    n_batches = con.execute(
        f"SELECT COALESCE(MAX(b) + 1, 0) FROM {map_table}"
    ).fetchone()[0]
    return map_table, int(n_batches)


def materialise_in_batches(
    con,
    table: str,
    select_for: "Callable[[str], str]",
    source_table: str,
    key_col: str,
    source_alias: str = "",
    target_rows: int | None = None,
) -> None:
    """CREATE `table` as the union of `select_for(predicate)` over record
    batches of `source_table` (see `record_batches`), so one statement's
    working set is one batch of rows rather than the corpus. The predicate
    is a membership test on `key_col` of the source relation (qualified by
    `source_alias` when the select aliases it); the select must be
    row-local or per-record in that relation. Batches follow first-seen
    record order; within a batch, rows keep the source's scan order."""
    map_table, n_batches = record_batches(con, source_table, key_col, target_rows)
    col = f"{source_alias}.{key_col}" if source_alias else key_col
    if n_batches == 0:
        con.execute(f"CREATE TABLE {table} AS {select_for('FALSE')}")
        con.execute(f"DROP TABLE {map_table}")
        return
    for i in range(n_batches):
        sql = select_for(f"{col} IN (SELECT k FROM {map_table} WHERE b = {i})")
        if i == 0:
            con.execute(f"CREATE TABLE {table} AS {sql}")
        else:
            con.execute(f"INSERT INTO {table} {sql}")
        log.info("  %s: batch %d/%d", table, i + 1, n_batches)
    con.execute(f"DROP TABLE {map_table}")


def protocol_exclusion_sql(col: str = "protocol_condition") -> str:
    """Answer-feedback exclusion predicate, NULL-safe canonical form.

    Used verbatim at every scalar-rollup site. A bare
    `feedback != 'answer_feedback'` would be WRONG: the extraction is NULL
    for every ordinary row and `NULL != x` is NULL, which would drop ALL
    ordinary rows from every pool.
    """
    return (
        f"COALESCE(json_extract_string({col}, '$.feedback'), 'none') "
        f"<> 'answer_feedback'"
    )


def _sorted_values_sql(expr: str, where: str | None) -> str:
    keep = f"({expr}) IS NOT NULL"
    if where:
        keep += f" AND ({where})"
    return f"list_sort(list({expr}) FILTER (WHERE {keep}))"


def order_free_avg_sql(expr: str, where: str | None = None) -> str:
    """Mean of a DOUBLE expression that depends on the values alone.

    `AVG` adds doubles in the order rows reach it, within each worker thread
    and then across threads, and double addition is not associative. The
    same values under another storage layout or thread count sum to a
    neighbouring double, which can round to a different 12th decimal.
    Collecting the values and sorting them fixes the order of the additions.

    NULL for no values, like `AVG`. An `AVG` or `SUM` over a DECIMAL or an
    integer expression is exact in any order and does not need this.
    """
    return f"list_avg({_sorted_values_sql(expr, where)})"


def order_free_sum_sql(expr: str, where: str | None = None) -> str:
    """Sum of a DOUBLE expression that depends on the values alone; see
    `order_free_avg_sql`. NULL for no values, like `SUM`."""
    return f"list_sum({_sorted_values_sql(expr, where)})"


def json_array_guard_sql(expr: str) -> str:
    """Predicate: `expr` holds a JSON array.

    `json_valid(x) AND json_type(x) = 'ARRAY'` is NOT safe — DuckDB evaluates
    both sides of the AND and `json_type` raises on a malformed string. Feeding
    `json_type` a NULL instead keeps the validity guard inside one expression.
    """
    return f"json_type(CASE WHEN json_valid({expr}) THEN {expr} END) = 'ARRAY'"


# Stage J view-layer signal-summary STRUCT shapes. Identical across
# `models_view` and `evals_view`; declared here so a shape change is a
# one-line edit.
_REPRODUCIBILITY_SUMMARY_STRUCT = (
    "STRUCT("
    "results_total INTEGER, "
    "has_reproducibility_gap_count INTEGER, "
    "populated_ratio_avg DOUBLE"
    ")"
)
# One result's reading under the setup-item rule. `has_reproducibility_gap`
# is whether any applicable item is undisclosed, `missing_fields` those
# items' ids, `populated_count` / `required_count` the disclosed and
# applicable counts, and `item_states` one character per setup item in
# `reproducibility.SETUP_ITEMS` order: d disclosed, m missing (applies,
# undisclosed), n not applicable, u applicability unknown.
_REPRODUCIBILITY_GAP_STRUCT = (
    "STRUCT("
    "has_reproducibility_gap BOOLEAN, "
    "missing_fields VARCHAR[], "
    "populated_count INTEGER, "
    "required_count INTEGER, "
    "item_states VARCHAR"
    ")"
)
_PROVENANCE_SUMMARY_STRUCT = (
    "STRUCT("
    "total_results INTEGER, total_groups INTEGER, "
    "multi_source_groups INTEGER, first_party_only_groups INTEGER, "
    "source_type_distribution STRUCT("
    "  first_party INTEGER, third_party INTEGER, "
    "  collaborative INTEGER, unspecified INTEGER"
    ")"
    ")"
)
_COMPARABILITY_SUMMARY_STRUCT = (
    "STRUCT("
    "total_groups INTEGER, "
    "groups_with_variant_check INTEGER, "
    "groups_with_cross_party_check INTEGER, "
    "variant_divergent_count INTEGER, "
    "cross_party_divergent_count INTEGER"
    ")"
)


def _source_type_distribution_sql(alias: str) -> str:
    """Emit four SQL aggregate columns for the
    `source_type_distribution` four-way breakdown derived from
    `coverage_cell` + `has_third_party`. Caller must reference the
    output names `pst_first_party`, `pst_third_party`,
    `pst_collaborative`, `pst_unspecified`.
    """
    a = alias
    return (
        f"CAST(SUM(CASE WHEN {a}.coverage_cell = 'self'                              THEN 1 ELSE 0 END) AS INTEGER) AS pst_first_party,\n"
        f"                CAST(SUM(CASE WHEN {a}.coverage_cell = 'third' AND {a}.has_third_party     THEN 1 ELSE 0 END) AS INTEGER) AS pst_third_party,\n"
        f"                CAST(SUM(CASE WHEN {a}.coverage_cell = 'both'                              THEN 1 ELSE 0 END) AS INTEGER) AS pst_collaborative,\n"
        f"                CAST(SUM(CASE WHEN {a}.coverage_cell = 'third' AND NOT {a}.has_third_party THEN 1 ELSE 0 END) AS INTEGER) AS pst_unspecified"
    )


def org_normalize_sql(column_expr: str) -> str:
    r"""Return the SQL expression that lowercases, collapses ASCII
    whitespace runs, trims, and NULLs out the empty string. Mirrors
    `signals/comparability.normalize_org_name` for the same input shape;
    parity is asserted in `tests/test_udf_roundtrip.py`. Use this helper
    everywhere instead of inlining the regex so the two paths stay in
    sync.

    The regex is ASCII-only (`\s` in DuckDB / RE2). Unicode whitespace
    (e.g. NBSP) is left intact in the SQL path; Python's `re.sub` would
    collapse it. Production data has not exhibited this divergence.
    """
    return (
        f"NULLIF(trim(regexp_replace(lower({column_expr}), '\\s+', ' ', 'g')), '')"
    )


def org_display_normalize_sql(column_expr: str) -> str:
    r"""Display-preserving counterpart of `org_normalize_sql`.

    Collapses ASCII whitespace runs, trims, and NULLs out the empty
    string and the literal placeholder `unknown` — but **does not**
    lowercase, so values stay in their original casing for rendering
    (e.g. `Hugging Face`, `Allen Institute for AI`, `LLM Stats`).

    Applied at ingestion (`source_organization_name → org_raw`) so
    downstream aggregations distinct-count cleaned strings. Without
    this, upstream whitespace inconsistencies (e.g. one source writing
    `New York University,  Princeton University …` with a double space
    and another with a single space) inflate the distinct-eval-provider
    count. There's no canonical-org registry behind this — eval-provider
    orgs proliferate freely in the wild and we don't want to build a
    seed/orgs.yaml entry for every new leaderboard — so this is a
    light-touch surface clean rather than alias resolution.
    """
    cleaned = f"trim(regexp_replace({column_expr}, '\\s+', ' ', 'g'))"
    return (
        f"CASE WHEN {cleaned} = '' OR lower({cleaned}) = 'unknown' "
        f"THEN NULL ELSE {cleaned} END"
    )


# Stage E observation key: (struct field, staging column) in struct order.
# Rows equal on every field are one observation re-emitted under fresh ids.
_OBSERVATION_KEY_FIELDS: tuple[tuple[str, str], ...] = (
    # Reporter. source_config is load-bearing: observations from
    # different leaderboards are independent even when every
    # other field agrees. org_raw protects multi-reporter configs.
    ("source_config", "source_config"),
    ("reporting_org", "org_raw"),
    ("evaluator_relationship", "evaluator_relationship"),
    ("source_type", "source_type"),

    # Model and benchmark identity. Raw benchmark spelling is
    # substantive in configs whose broad canonical fallback can
    # cover several measurements (notably Artificial Analysis).
    ("model_raw", "model_raw"),
    ("inference_platform", "inference_platform"),
    ("evaluation_name", "evaluation_name"),
    ("benchmark_raw", "benchmark_raw"),
    ("benchmark_id", "benchmark_id"),
    ("benchmark_subset", "benchmark_subset"),
    ("slice_key", "slice_key"),
    ("slice_name", "slice_name"),
    ("aggregate_level", "aggregate_level"),
    ("observation_role", "observation_role"),
    ("collection_id", "collection_id"),

    # Metric identity. Declared bounds, unit and direction are
    # left out: a re-scrape restates them (Artificial Analysis
    # derives bounds from observed values each run) without
    # changing the observation; the surviving row keeps the
    # latest declaration.
    ("metric_raw", "metric_raw"),
    ("metric_id", "metric_id"),
    ("metric_key", "metric_key"),
    ("metric_qualifier", "metric_qualifier"),
    ("split", "split"),

    # Measurement and the source-stated eval time. The same value
    # re-reported for the same (model, benchmark, metric, split)
    # under the same conditions is one observation; uncertainty
    # fields are left out because re-scrapes restate them with
    # rounding drift. retrieved_timestamp is intentionally
    # absent: it says when we scraped the row, not when the
    # evaluation ran.
    ("score", "score"),
    ("n_samples", "n_samples"),
    ("evaluation_timestamp", "evaluation_timestamp"),

    # Evaluation conditions that change what was measured. The
    # typed generation_args struct and its additional details
    # stay in the key: a submission's filter or reasoning
    # variants can share a value and are still distinct runs.
    ("generation_args", "generation_args_json"),
    ("generation_details", "generation_additional_details"),
    ("agent_scaffold", "agent_scaffold_raw"),
    ("harness_raw", "harness_raw"),
    ("harness_id", "harness_id"),
    ("eval_library_name", "eval_library_name"),
    ("eval_library_version", "eval_library_version"),
    ("protocol_condition", "protocol_condition"),
    ("judge_condition", "judge_condition"),
    ("instance_checksum", "instance_checksum"),
    ("instance_hash_algorithm", "instance_hash_algorithm"),
    ("instance_rows", "instance_rows"),
)

# Two fields a re-scrape can restate for one observation, reported apart:
# survivors that collide once the stated eval time is dropped are the same
# run re-dated; survivors that collide once generation_args is dropped are
# either a re-emission with its arguments restated or a legitimate
# generation-config variant, which only the source can tell apart.
_TIMESTAMP_ONLY_EXCLUDES: frozenset[str] = frozenset({"evaluation_timestamp"})
_GENERATION_ARGS_ONLY_EXCLUDES: frozenset[str] = frozenset({"generation_args"})
_TIMESTAMP_AND_GENERATION_ARGS_EXCLUDES: frozenset[str] = (
    _TIMESTAMP_ONLY_EXCLUDES | _GENERATION_ARGS_ONLY_EXCLUDES
)
# Rows that share a fact_id share an evaluation_id, so they are copies of
# one source's record wherever they were ingested: the source_config they
# sit under does not tell two of them apart.
_SOURCE_CONFIG_ONLY_EXCLUDES: frozenset[str] = frozenset({"source_config"})

# The supersession slot: what one source states about one model on one
# benchmark and metric, under one protocol and judge condition. It is the
# observation key without the measurement (score, sample count, stated eval
# time, instance file) and without the fields an adapter restates or relabels
# between runs while the measured thing stays the same: the reporter's
# spelling and collection (ARC Prize became ARC Prize Foundation), the
# evaluator relationship, the source type, and the generation arguments a
# datafix fills on some records and not others. A later cron run that states
# the slot again replaces what an earlier run said for it.
_SUPERSESSION_SLOT_EXCLUDES: frozenset[str] = frozenset({
    "score", "n_samples", "evaluation_timestamp",
    "instance_checksum", "instance_hash_algorithm", "instance_rows",
    "reporting_org", "collection_id", "evaluator_relationship", "source_type",
    "generation_args", "generation_details",
})


def _observation_key_sql(*, exclude: frozenset[str] = frozenset()) -> str:
    """Render the observation key as a `struct_pack(...)` over the staging
    columns, leaving out the fields named in `exclude`."""
    unknown = exclude - {alias for alias, _ in _OBSERVATION_KEY_FIELDS}
    if unknown:
        raise ValueError(f"not observation key fields: {sorted(unknown)}")
    fields = ", ".join(
        f"{alias} := {column}"
        for alias, column in _OBSERVATION_KEY_FIELDS if alias not in exclude
    )
    return f"struct_pack({fields})"


class StageEStats(NamedTuple):
    """Row-count breakdown for Stage E. Exposed so the orchestrator can
    populate snapshot_meta with each drop reason separately."""
    pre: int                    # rows in fact_results_staging
    n_dropped_no_score: int     # score IS NULL
    n_dropped_sentinel: int     # score = -1 sentinel
    n_dropped_dedup: int        # fact_id collisions
    n_dropped_content_dedup: int  # same observation re-emitted in a new record
    n_dropped_superseded: int   # restated by a later cron run of the source
    post: int                   # final fact_results_signaled count
    # see read_stage_e_dedup_stats; None when the stats table is unavailable
    dedup_by_config: dict[str, dict[str, int]] | None

log = logging.getLogger(__name__)


_DEDUP_BY_CONFIG_KEYS = (
    "staging", "after_fact_id_pass", "after_content_pass",
    "after_supersession_pass", "residual_timestamp_only",
    "residual_generation_args_only", "residual_both",
)


class StageEInvariantError(RuntimeError):
    """A Stage E row count failed an exact conservation check."""


def read_stage_e_dedup_stats(con) -> dict[str, dict[str, int]] | None:
    """Per-source_config row counts at each Stage E dedup boundary, read
    from the `stage_e_dedup_stats` table Stage E writes next to
    `fact_results_signaled`; None when the table is not in the connection.

    `residual_timestamp_only` counts survivors that still match another
    survivor once the observation key drops evaluation_timestamp;
    `residual_generation_args_only` does the same for generation_args, and
    `residual_both` for the key without either field (each is survivors
    minus distinct looser keys). The three overlap and do not add up."""
    try:
        rows = con.execute(
            f"SELECT source_config, {', '.join(_DEDUP_BY_CONFIG_KEYS)} "
            f"FROM stage_e_dedup_stats ORDER BY source_config"
        ).fetchall()
    except duckdb.CatalogException:
        return None
    return {
        config: dict(zip(_DEDUP_BY_CONFIG_KEYS, (int(c) for c in counts)))
        for config, *counts in rows
    }


def dedup_by_config_totals(
    by_config: dict[str, dict[str, int]] | None,
) -> dict[str, int] | None:
    """Sum each `stage_e_dedup_stats` count over configs; None in, None out."""
    if by_config is None:
        return None
    return {
        key: sum(counts[key] for counts in by_config.values())
        for key in _DEDUP_BY_CONFIG_KEYS
    }


# What a cell made only of PART observations is worth, when the registry does
# not say what the benchmark consists of.
#
# A source that publishes only per-subject rows (35 HELM MMLU subjects, 315
# AIR-Bench categories) never stated a benchmark total. Two answers:
#
#   "pooled_parts" — (current) pool the parts exactly as the pipeline always
#                    pooled them, and label the value so the page says it is a
#                    pooling of parts rather than something the source
#                    published. No page that had a number loses it.
#   "none"         — show nothing at all.
#
# Neither is the same as inventing a total: whole observations always win when
# the cell has any, so a source's own figure is never diluted by the rows
# underneath it, and a complete registry task set still produces a mean
# (`_build_slice_parent_candidates`) rather than a pool.
AGGREGATE_LESS_CELL_LEVEL = "pooled_parts"


def _cell_level_tail_sql() -> str:
    """The `value_level` branches below `whole`, in precedence order.

    `single` — a cell holding exactly one row, whose value is that row's own
    number and a pooling of nothing — is a statement about ARITHMETIC, so it
    outranks the parts-only label: calling one row a pooling of parts
    describes an average that never happened. It must not outrank the
    parts-only SWITCH when that switch is set to blank, though; one part is
    no more a benchmark total than five are. So the order flips with the
    switch, and `AGGREGATE_LESS_CELL_LEVEL = "none"` keeps blanking every
    parts-only cell including the one-row ones.
    """
    parts_only = (
        "WHEN NOT BOOL_OR(NOT is_part AND score IS NOT NULL) "
        f"THEN '{AGGREGATE_LESS_CELL_LEVEL}'"
    )
    single = "WHEN COUNT(*) = 1 THEN 'single'"
    order = (
        [parts_only, single]
        if AGGREGATE_LESS_CELL_LEVEL == "none"
        else [single, parts_only]
    )
    return "\n                       ".join([*order, "ELSE 'pooled'"])


# How a shown number was computed from its inputs, published on
# `eval_results_view.value_aggregation`:
#
#   NULL      the value is one row's own number, or there is none
#   'median'  several SUBMITTED readings of one quantity at one level —
#             MMLU's three answer-extraction totals, MATH's two lm-eval
#             tasks. Repeated measurements of the same thing, so the
#             middle one represents them.
#   'mean'    the pipeline combined the PARTS of a benchmark into a whole.
#             An unweighted average across parts so every model and source
#             uses the same formula regardless of whether sample counts are
#             reported.
AGG_MEDIAN = "median"
AGG_MEAN = "mean"


# ---------------------------------------------------------------------------
# MODEL DEVELOPER name-pattern fallback.
#
# Applied in Stage G to orgless model rows — display-name strings that have
# no `org/` slug prefix (e.g. `chatgpt-4o-latest-2025-01-30`,
# `claude-3-5-opus-20240229`, `Qwen2-0.5B-Instruct`). For these we infer the
# developer org by regex on the lowercased model_key. Each tuple is
# `(case-insensitive regex, canonical_orgs.id)`. The org_id MUST exist in
# `seed/orgs.yaml`; misses are silent (the join produces no row and the
# COALESCE chain falls through to the next fallback).
#
# Order does not matter here — the SQL CASE picks the first matching pattern,
# but patterns are intentionally non-overlapping. Keep narrowest patterns
# (e.g. `^o[1-4][-_]`) tight enough not to match unrelated prefixes.
#
# This is intentionally MODEL-DEVELOPER only. Eval-provider org inference
# (HELM, LLM Stats, …) lives in a separate pathway via
# `evals_view.evaluator_names` / `eval_results_view.reporting_orgs`.
# ---------------------------------------------------------------------------
MODEL_DEVELOPER_NAME_PATTERNS: list[tuple[str, str]] = [
    # OpenAI
    (r'^chatgpt[-_]', 'openai'),
    (r'^gpt[-_]', 'openai'),
    (r'^o[1-4][-_]', 'openai'),
    # Anthropic
    (r'^claude', 'anthropic'),
    (r'^anthropic[-_ ]', 'anthropic'),
    # Google
    (r'^gemini', 'google'),
    (r'^gemma', 'google'),
    (r'^palm[-_]', 'google'),
    (r'^bison', 'google'),
    (r'^bard', 'google'),
    # xAI
    (r'^grok', 'xai'),
    # Cohere
    (r'^cohere[ _-]', 'cohere'),
    (r'^command[-_]r', 'cohere'),
    (r'^aya[-_]', 'cohere'),
    # DeepSeek
    (r'^deepseek', 'deepseek'),
    # Alibaba (Qwen)
    (r'^qwen', 'alibaba'),
    # Meta
    (r'^llama[-_ ]?[0-9]', 'meta'),
    (r'^opt[-_][0-9]', 'meta'),
    (r'^galactica', 'meta'),
    # Mistral AI
    (r'^mistral', 'mistralai'),
    (r'^mixtral', 'mistralai'),
    (r'^codestral', 'mistralai'),
    # Microsoft
    (r'^phi[-_]', 'microsoft'),
    (r'^wizardlm', 'microsoft'),
    (r'^wizardcoder', 'microsoft'),
    # IBM Granite
    (r'^granite[-_]', 'ibm-granite'),
    # 01.AI
    (r'^yi[-_][0-9]', '01-ai'),
    # Nous Research
    (r'^openhermes', 'nous-research'),
    (r'^hermes[-_][0-9]', 'nous-research'),
    # Perplexity
    (r'^perplexity', 'perplexity'),
    (r'^sonar[-_]', 'perplexity'),
    # Allen AI
    (r'^olmo', 'allenai'),
    (r'^tulu', 'allenai'),
    # NVIDIA
    (r'^nvidia[-_]', 'nvidia'),
    (r'^nemotron', 'nvidia'),
    # ZAI / Zhipu
    (r'^chatglm', 'zai'),
    (r'^glm[-_][0-9]', 'zai'),
    # MiniMax
    (r'^minimax', 'minimax'),
    (r'^abab[-_]', 'minimax'),
    # StepFun
    (r'^step[-_][0-9]', 'stepfun'),
    # TII (UAE)
    (r'^falcon[-_]', 'tiiuae'),
    # Inception (Jais)
    (r'^jais', 'inception'),
    # EleutherAI
    (r'^pythia', 'eleutherai'),
    (r'^gpt-neox', 'eleutherai'),
    (r'^gpt-j', 'eleutherai'),
    # Databricks
    (r'^dbrx', 'databricks'),
    # BigScience
    (r'^bloom', 'bigscience'),
    # Upstage
    (r'^solar[-_][0-9]', 'upstage'),
    # Writer
    (r'^palmyra', 'writer'),
    # AI21
    (r'^jamba', 'ai21'),
    (r'^jurassic', 'ai21'),
    # MoonshotAI
    (r'^kimi', 'moonshotai'),
    # Stability AI
    (r'^stablelm', 'stabilityai'),
]


def _model_hf_repo_id_sql(meta_expr: str, res_src_expr: str, model_id_expr: str) -> str:
    """The model's Hugging Face repo id when the registry attests it: the
    resolver's rule (`canonical_store._hf_repo_id_of`), HF oracle provenance
    or hub-stats `metadata.hf_id` naming this exact id. NULL is "not
    attested", not "not on HF"."""
    return (
        f"CASE WHEN {model_id_expr} LIKE '%/%' AND ({res_src_expr} = 'hf' "
        f"OR json_extract_string({meta_expr}, '$.hf_id') = {model_id_expr}) "
        f"THEN {model_id_expr} END"
    )


def _model_url_sql(meta_expr: str, res_src_expr: str, model_id_expr: str) -> str:
    """The model's Hugging Face page when its repo id is attested."""
    hf_repo = _model_hf_repo_id_sql(meta_expr, res_src_expr, model_id_expr)
    return f"'https://huggingface.co/' || ({hf_repo})"


def _model_developer_pattern_case_sql(slug_expr: str) -> str:
    """Compile MODEL_DEVELOPER_NAME_PATTERNS into a SQL CASE expression
    that maps `slug_expr` (e.g. `um.model_key`) to a canonical org_id, or
    NULL when no pattern matches. Used in Stage G's models-dim CTE."""
    if not MODEL_DEVELOPER_NAME_PATTERNS:
        return "CAST(NULL AS VARCHAR)"
    whens = "\n".join(
        # DuckDB `regexp_matches` is case-sensitive; we lower() the input.
        # Pattern strings are SQL-escaped against single quotes (none of
        # ours contain `'`, but be defensive in case future entries do).
        f"            WHEN regexp_matches(lower({slug_expr}), "
        f"'{regex.replace(chr(39), chr(39)*2)}') THEN '{org_id}'"
        for regex, org_id in MODEL_DEVELOPER_NAME_PATTERNS
    )
    return f"CASE\n{whens}\n        END"


# ---------------------------------------------------------------------------
# Stage A drop tracking. The actual counter lives in `sources.eee` (where the
# loader writes to it); these names exist as backward-compat shims for the
# pipeline orchestrator + Stage A test fixtures that pre-date the move.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Stage A — typed load via pyarrow
# ---------------------------------------------------------------------------


def stage_a_load_eee(
    con, tables: pa.Table | Iterable[tuple[str, pa.Table]]
) -> int:
    """Load typed EEE Arrow tables into DuckDB as `eee_raw`.

    Accepts one table or an iterable of (config, table) batches as yielded
    by `sources.eee.iter_arrow_tables`; batches are appended in order, so
    the result is identical to loading the concatenation. Per-config
    batches keep only one config's rows alive on the Python side at a
    time. Every table carries the schema derived from the JSON Schema and
    has been validated against the vendored upstream Pydantic models.

    Hard-fails on NULL `source_config`: downstream Stage D's
    composite_slug fallback regex evaluates to NULL on NULL input, which
    causes the row to silently disappear from `composites` /
    `benchmarks` / `evals_view`. A loud failure here is better than a
    silent dropout — every EEE record is expected to carry a config
    name; a NULL means upstream contract is broken.
    """
    if isinstance(tables, pa.Table):
        tables = [("", tables)]
    n_rows = 0
    created = False
    for _cfg, table in tables:
        con.register("eee_raw_arrow", table)
        if created:
            con.execute("INSERT INTO eee_raw SELECT * FROM eee_raw_arrow")
        else:
            con.execute("CREATE TABLE eee_raw AS SELECT * FROM eee_raw_arrow")
            created = True
        con.unregister("eee_raw_arrow")
        n_rows += table.num_rows
    if not created:
        from eval_card_backend.sources.eee import _arrow_table_schema

        _, table_schema = _arrow_table_schema()
        con.register("eee_raw_arrow", pa.Table.from_pylist([], schema=table_schema))
        con.execute("CREATE TABLE eee_raw AS SELECT * FROM eee_raw_arrow")
        con.unregister("eee_raw_arrow")

    null_cfg_count = con.execute(
        "SELECT COUNT(*) FROM eee_raw WHERE source_config IS NULL"
    ).fetchone()[0]
    if null_cfg_count:
        sample = con.execute(
            "SELECT evaluation_id FROM eee_raw "
            "WHERE source_config IS NULL LIMIT 3"
        ).fetchall()
        raise RuntimeError(
            f"Stage A: {null_cfg_count} EEE record(s) have NULL source_config. "
            f"Downstream stages can't bucket these into a composite/benchmark. "
            f"Sample evaluation_ids: {[r[0] for r in sample]}. Either fix "
            f"upstream EEE to emit a non-null config, or add a coalesce in "
            f"the source loader if a default makes sense."
        )

    return n_rows


def stage_a_record_drops(con, drops: list[dict]) -> None:
    """Write the records the loader rejected to `stage_a_drops`, one row per
    (config, reason) as `sources.eee.drop_breakdown` reports them.

    The loader counts in a module global that only the run which read the
    records fills. `snapshot_meta.json` reads this table instead, so a
    resumed run reports the drops of the records it restored.
    """
    con.execute(
        "CREATE OR REPLACE TABLE stage_a_drops "
        "(config VARCHAR, reason VARCHAR, count BIGINT, first_path VARCHAR)"
    )
    if drops:
        con.executemany(
            "INSERT INTO stage_a_drops VALUES (?, ?, ?, ?)",
            [(d["config"], d["reason"], d["count"], d["first_path"]) for d in drops],
        )


def read_stage_a_drops(con) -> list[dict]:
    """`stage_a_drops` as `snapshot_meta.json` publishes it, sorted."""
    rows = con.execute(
        "SELECT config, reason, count, first_path FROM stage_a_drops "
        "ORDER BY config, reason"
    ).fetchall()
    return [
        {"config": cfg, "reason": reason, "count": int(count), "first_path": path}
        for cfg, reason, count, path in rows
    ]


def stage_a_load_cards(con, cards: dict[str, LoadedCard]) -> int:
    """Stage AutoBenchmarkCards into `cards_raw_in`, then resolve card keys to
    canonical benchmark_ids into `cards_raw`.
    """
    if not cards:
        # Empty placeholder so LEFT JOINs cleanly miss.
        con.execute(
            "CREATE TABLE cards_raw (card_key VARCHAR, card JSON, "
            "benchmark_card_source_path VARCHAR, "
            "benchmark_id VARCHAR, card_resolution_strategy VARCHAR)"
        )
        return 0

    tmp = tempfile.NamedTemporaryFile(
        "w", suffix=".jsonl", delete=False, encoding="utf-8"
    )
    with tmp:
        for k, v in cards.items():
            tmp.write(json.dumps({
                "card_key": k,
                "card": v.payload,
                "benchmark_card_source_path": v.source_path,
            }, default=str, ensure_ascii=False))
            tmp.write("\n")

    con.execute(
        f"""
        CREATE TABLE cards_raw_in AS
        SELECT * FROM read_json_auto('{tmp.name}', format = 'newline_delimited',
                                      union_by_name = true,
                                      maximum_object_size = 268435456)
        """
    )

    con.execute(
        """
        CREATE TABLE cards_resolved AS
        SELECT
            card_key,
            card,
            CAST(benchmark_card_source_path AS VARCHAR) AS benchmark_card_source_path,
            resolve_canonical_id(card_key, 'benchmark', NULL) AS benchmark_id,
            resolve_strategy(card_key, 'benchmark', NULL)     AS card_resolution_strategy
        FROM cards_raw_in
        WHERE card_key IS NOT NULL
        """
    )

    # Dedupe per benchmark_id — multiple card_keys can resolve to the same
    # canonical benchmark (e.g. dataset alias and registered name). Without
    # dedup the LEFT JOIN at Stage D / G fans out fact rows.
    # First-seen-by-card_key wins (deterministic via ORDER BY card_key).
    con.execute(
        """
        CREATE TABLE cards_raw AS
        SELECT card_key, card, benchmark_card_source_path, benchmark_id, card_resolution_strategy
        FROM (
            SELECT *,
                row_number() OVER (
                    PARTITION BY benchmark_id ORDER BY card_key
                ) AS _rn
            FROM cards_resolved
            WHERE benchmark_id IS NOT NULL
        )
        WHERE _rn = 1

        UNION ALL BY NAME

        -- Cards whose key didn't resolve (benchmark_id IS NULL) are kept as
        -- orphans for the triage path. They never join to fact_results because
        -- benchmark_id IS NULL on both sides.
        SELECT card_key, card, benchmark_card_source_path, benchmark_id, card_resolution_strategy
        FROM cards_resolved
        WHERE benchmark_id IS NULL
        """
    )

    # Surface the collision count so the operator knows when two card files
    # are competing for the same canonical benchmark (one wins, one is dropped
    # silently from JOINs). Aggregate; per-pair detail available via the
    # `cards_resolved` table for ad-hoc inspection.
    collisions = con.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT benchmark_id, COUNT(*) AS n
            FROM cards_resolved
            WHERE benchmark_id IS NOT NULL
            GROUP BY benchmark_id
            HAVING n > 1
        )
        """
    ).fetchone()[0]
    if collisions:
        log.warning(
            "Stage A: %d benchmark_id(s) had multiple cards resolve to them; "
            "first-by-card_key wins. Inspect cards_resolved for detail.",
            collisions,
        )

    return con.execute("SELECT count(*) FROM cards_raw").fetchone()[0]


def _table_columns(con, table_path: Path) -> set[str]:
    path = read_parquet_arg(table_path)
    rows = con.execute(
        f"SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet('{path}'))"
    ).fetchall()
    return {r[0] for r in rows}


_DIM_SCHEMAS: dict[str, list[tuple[str, str]]] = {
    # canonical_orgs
    "canonical_orgs": [
        ("id", "VARCHAR"),
        ("display_name", "VARCHAR"),
        ("parent_org_id", "VARCHAR"),
        ("website", "VARCHAR"),
        ("logo_url", "VARCHAR"),
        ("hf_org", "VARCHAR"),
        ("kind", "VARCHAR"),
        ("tags", "VARCHAR"),
        ("metadata", "VARCHAR"),
        ("review_status", "VARCHAR"),
    ],
    # canonical_models — mirrors the registry's `canonical_models` table.
    # Lineage is encoded as a typed `parents` JSON list (see decode_parents
    # in eval_entity_resolver.canonical_store) plus scalar `model_group_id`
    # / `lineage_origin_model_org_id`. Stage A derives `parent_model_id` from
    # the first `variant` edge so downstream SQL keeps a flat scalar.
    #
    # Model-resolution-rework end-state names (registry columns, renamed in
    # place, NOT duplicated): `model_group_id` is the always-present GROUP
    # key (membership; self at a group root), `model_family_id` is the
    # STRUCTURAL family-release id (the M3 family walk), `lineage_origin_org_id`
    # -> `lineage_origin_model_org_id`. Other columns: `lineage_origin_model_id`
    # (deepest non-variant ancestor id, null-at-origin), and the resolution provenance
    # enums `resolution_source` / `resolution_granularity`. `_load_dim`
    # NULL-pads any column the published parquet doesn't carry yet, so the
    # load stays backward-safe against an older registry snapshot.
    "canonical_models": [
        ("id", "VARCHAR"),
        ("display_name", "VARCHAR"),
        ("developer", "VARCHAR"),
        ("org_id", "VARCHAR"),
        ("family", "VARCHAR"),
        ("architecture", "VARCHAR"),
        ("params_billions", "DOUBLE"),
        ("parents", "VARCHAR"),
        ("model_group_id", "VARCHAR"),
        ("model_family_id", "VARCHAR"),
        ("lineage_origin_model_id", "VARCHAR"),
        ("lineage_origin_model_org_id", "VARCHAR"),
        ("resolution_source", "VARCHAR"),
        ("resolution_granularity", "VARCHAR"),
        ("open_weights", "BOOLEAN"),
        ("release_date", "VARCHAR"),
        # JSON-encoded list of modality strings (e.g. ["text","image"]) per
        # the registry's canonical_models schema. Surfaced unchanged on
        # `models` dim and unwrapped to VARCHAR[] on `models_view` /
        # `eval_results_view.model_info.modalities`.
        ("input_modalities", "VARCHAR"),
        ("output_modalities", "VARCHAR"),
        ("tags", "VARCHAR"),
        ("metadata", "VARCHAR"),
        ("review_status", "VARCHAR"),
    ],
    # canonical_benchmarks
    "canonical_benchmarks": [
        ("id", "VARCHAR"),
        ("display_name", "VARCHAR"),
        ("description", "VARCHAR"),
        ("dataset_repo", "VARCHAR"),
        ("parent_benchmark_id", "VARCHAR"),
        # Registry-declared merged-view default metric (registry.3.2+);
        # NULL-padded on older snapshots.
        ("preferred_metric_id", "VARCHAR"),
        # Registry-declared "the benchmark's PREFERRED metric is produced by
        # an LLM judge" (registry.3.3+). Gates the judge-condition fallback
        # extraction in Stage D, together with `preferred_metric_id` — the
        # flag says nothing about a benchmark's other channels, which may be
        # keyword detectors or encoder models. NULL-padded on older snapshots.
        ("preferred_metric_llm_judged", "BOOLEAN"),
        ("tags", "VARCHAR"),
        ("metadata", "VARCHAR"),
        ("review_status", "VARCHAR"),
    ],
    # benchmark_metric_folds — curated per-benchmark metric naming folds
    # (registry.3.2+): `from_metric_id` on `benchmark_id` is the same
    # measurement as `to_metric_id` under a generic name. Drives
    # `metric_id_effective`; empty table on older registry snapshots.
    "benchmark_metric_folds": [
        ("benchmark_id", "VARCHAR"),
        ("from_metric_id", "VARCHAR"),
        ("to_metric_id", "VARCHAR"),
        # Curated published-scale -> registry-scale multiplier (0.1 =
        # raw 1-10 onto a [0,1] metric). NULL = detection-based only.
        ("scale_factor", "DOUBLE"),
        # Additive term of the same conversion (registry.3.3+):
        # canonical = published * scale_factor + scale_offset. NULL = 0.
        ("scale_offset", "DOUBLE"),
        # Scope of the row (registry.3.3+). NULL = the benchmark-wide NAMING
        # rule (from -> to). A CONVERSION is only ever valid for the one
        # source whose published scale it describes, so factor/offset live on
        # source-scoped rows; sources without one keep the rename and fall
        # through to the scale classifier.
        ("source_config", "VARCHAR"),
        ("note", "VARCHAR"),
        # The benchmark's own direction for `to_metric_id`, overriding the
        # registry metric's default. NULL = no override (older snapshots too).
        ("lower_is_better", "BOOLEAN"),
    ],
    # canonical_metrics — registry has score_type/lower_is_better/min/max
    # today; metric_kind / metric_unit are forward-looking. score_type stays
    # as-is (binary/continuous/levels), distinct from metric_kind
    # (accuracy/f1/elo/...). The hotfix UDF synthesises metric_kind /
    # metric_unit per row via a layered chain.
    "canonical_metrics": [
        ("id", "VARCHAR"),
        ("display_name", "VARCHAR"),
        ("metric_kind", "VARCHAR"),
        ("metric_unit", "VARCHAR"),
        ("score_type", "VARCHAR"),
        ("lower_is_better", "BOOLEAN"),
        ("min_score", "DOUBLE"),
        ("max_score", "DOUBLE"),
        ("metadata", "VARCHAR"),
        ("review_status", "VARCHAR"),
    ],
    # eval_harnesses
    "eval_harnesses": [
        ("id", "VARCHAR"),
        ("display_name", "VARCHAR"),
        ("version", "VARCHAR"),
        ("fork_url", "VARCHAR"),
        ("metadata", "VARCHAR"),
        ("review_status", "VARCHAR"),
    ],
    # canonical_families — multi-benchmark / multi-composite groupings.
    # Loaded into the connection so write_hierarchy can read curation
    # for the family-rooted tree.
    # Older registry snapshots that predate this table don't ship it;
    # _load_dim falls back to an empty table with this schema
    # and the hierarchy degrades gracefully (every composite becomes
    # its own singleton family).
    "canonical_families": [
        ("id", "VARCHAR"),
        ("display_name", "VARCHAR"),
        ("category", "VARCHAR"),
        ("benchmark_ids", "VARCHAR"),
        ("primary_benchmark_key", "VARCHAR"),
        ("folder_aliases", "VARCHAR"),
        ("composite_keys", "VARCHAR"),
        ("tags", "VARCHAR"),
        ("metadata", "VARCHAR"),
        ("review_status", "VARCHAR"),
    ],
    # canonical_composites — leaderboard-level groupings. Carries
    # `family_id` (FK to canonical_families.id) so write_hierarchy can
    # bucket composites under their parent family. Same back-compat
    # fallback as canonical_families.
    "canonical_composites": [
        ("id", "VARCHAR"),
        ("display_name", "VARCHAR"),
        ("category", "VARCHAR"),
        ("source_configs", "VARCHAR"),
        ("family_id", "VARCHAR"),
        ("tags", "VARCHAR"),
        ("metadata", "VARCHAR"),
        ("review_status", "VARCHAR"),
    ],
    # canonical_inference_platforms — new dim table introduced by the
    # model-resolution-rework. PK `id` is a models.dev provider slug or
    # EEE host token; rows describe the serving platform an alias maps to.
    # `aliases.inference_platform` is an FK into this table. Loaded so the
    # view layer (and downstream readers) can join platform display
    # metadata; same back-compat fallback as canonical_families — older
    # registry snapshots that predate the table get an empty table.
    # Name matches the registry's published parquet (canonical_* prefix).
    "canonical_inference_platforms": [
        ("id", "VARCHAR"),
        ("display_name", "VARCHAR"),
        ("kind", "VARCHAR"),
        ("aliases", "VARCHAR"),              # JSON-encoded list
        ("canonical_org", "VARCHAR"),
        ("variant_of", "VARCHAR"),
        ("homepage", "VARCHAR"),
        ("created_at", "VARCHAR"),
        ("updated_at", "VARCHAR"),
    ],
}


def _load_aliases_table(con, registry_root: Path | None) -> None:
    """Materialise the registry's aliases table on the DuckDB connection.

    Schema mirrors the registry parquet (raw_value / canonical_id /
    entity_type / status / ...). When the registry doesn't carry an
    aliases parquet (cold-start dev fixture), an empty table is
    created so downstream code can JOIN unconditionally.
    """
    schema = (
        ("raw_value",     "VARCHAR"),
        ("canonical_id",  "VARCHAR"),
        ("entity_type",   "VARCHAR"),
        ("status",        "VARCHAR"),
        ("source_config", "VARCHAR"),
        # Model-resolution-rework: per-alias serving platform (FK ->
        # inference_platforms.id). NULL-safe — the CAST-NULL branch below
        # handles an older aliases parquet that predates this column.
        ("inference_platform", "VARCHAR"),
    )
    ddl = ", ".join(f"{c} {t}" for c, t in schema)

    from eval_card_backend.sources import registry as _registry_src

    path = _registry_src.aliases_path(registry_root) if registry_root else None
    if path is None or not path.exists():
        con.execute(f"CREATE TABLE aliases ({ddl})")
        return

    rp = read_parquet_arg(path)
    present = _table_columns(con, path)
    select_parts = [
        f"CAST({col} AS {t}) AS {col}" if col in present
        else f"CAST(NULL AS {t}) AS {col}"
        for col, t in schema
    ]
    con.execute(
        f"CREATE TABLE aliases AS SELECT {', '.join(select_parts)} "
        f"FROM read_parquet('{rp}')"
    )


def _load_dim(con, name: str, dim_paths: dict) -> None:
    """Load one registry dim table to its spec shape, padding missing
    columns with typed NULLs. When the registry doesn't carry the dim at
    all, create an empty table with the same schema so downstream stages
    can JOIN unconditionally.

    CASTs each present column to the spec'd type so all-NULL columns
    don't poison downstream type inference. Without the cast, an upstream
    parquet with a column of all NULLs lands as INTEGER, then any
    `COALESCE(dim.col, varchar_col)` downstream binds against the wrong
    type.
    """
    schema = _DIM_SCHEMAS[name]
    if name not in dim_paths:
        ddl = ", ".join(f"{c} {t}" for c, t in schema)
        con.execute(f"CREATE TABLE {name} ({ddl})")
        return
    path = read_parquet_arg(dim_paths[name])
    present = _table_columns(con, dim_paths[name])
    select_parts = [
        f"CAST({col} AS {ddl}) AS {col}" if col in present
        else f"CAST(NULL AS {ddl}) AS {col}"
        for col, ddl in schema
    ]
    con.execute(
        f"CREATE TABLE {name} AS SELECT {', '.join(select_parts)} "
        f"FROM read_parquet('{path}')"
    )


_IDENTITY_VARIANT_AXES: frozenset[str] = frozenset({"version", "mode"})
_NON_IDENTITY_VARIANT_AXES: frozenset[str] = frozenset(
    {"size", "training_stage", "tier", "modality"}
)


def _identity_parent_id(
    parents_json: str | None,
    *,
    current_id: str,
    current_org: str | None,
    org_by_id: dict[str, str | None],
    known_ids: set[str],
    has_org: bool,
) -> str | None:
    """Return the deterministic identity-preserving parent id from `parents`,
    or None.

    Mirrors the registry's `model_group_id` edge rule: same-org `quantized`
    edges and `variant` edges on `axis in ('version', 'mode')`. Structural
    family axes (`size`, `training_stage`, `tier`, `modality`) and untyped
    `variant` edges stay out so distinct sizes, base/chat stages, tiers, and
    modalities remain separate model groups.
    """
    from eval_entity_resolver.canonical_store import decode_parents

    candidates: list[str] = []
    for edge in decode_parents(parents_json):
        if not isinstance(edge, dict):
            continue
        rel = edge.get("relationship")
        is_identity = rel == "quantized" or (
            rel == "variant" and edge.get("axis") in _IDENTITY_VARIANT_AXES
        )
        if not is_identity:
            continue
        pid = edge.get("id")
        if not pid or pid == current_id or pid not in known_ids:
            continue
        if has_org:
            target_org = org_by_id.get(pid)
            if current_org is None or target_org is None:
                if current_org is not None or target_org is not None:
                    continue
                cur_prefix = current_id.split("/", 1)[0].lower() if "/" in current_id else None
                tgt_prefix = pid.split("/", 1)[0].lower() if "/" in pid else None
                if cur_prefix != tgt_prefix:
                    continue
            elif target_org != current_org:
                continue
        candidates.append(pid)
    return min(candidates) if candidates else None


def _assert_model_groups_preserve_non_identity_axes(con) -> None:
    """Refuse any `canonical_models` table where a non-identity variant edge
    (`size`, `training_stage`, `tier`, `modality`) collapses child and parent
    into the same `model_group_id`.
    """
    cols = {
        r[0]
        for r in con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'canonical_models'"
        ).fetchall()
    }
    if "parents" not in cols or "model_group_id" not in cols:
        return

    from eval_entity_resolver.canonical_store import decode_parents

    rows = con.execute(
        "SELECT id, model_group_id, parents FROM canonical_models"
    ).fetchall()
    group_by_id: dict[str, str | None] = {r[0]: r[1] for r in rows}
    collisions: list[str] = []
    for mid, child_group, parents_json in rows:
        if not child_group or not parents_json:
            continue
        for edge in decode_parents(parents_json):
            if not isinstance(edge, dict):
                continue
            if (
                edge.get("relationship") == "variant"
                and edge.get("axis") in _NON_IDENTITY_VARIANT_AXES
            ):
                pid = edge.get("id")
                if not pid or pid == mid:
                    continue
                parent_group = group_by_id.get(pid)
                target_group = parent_group if parent_group is not None else pid
                if child_group in (target_group, pid):
                    collisions.append(
                        f"{mid} -> {pid} (axis={edge.get('axis')}, group={child_group})"
                    )
    if collisions:
        sample = "; ".join(sorted(collisions)[:10])
        raise ValueError(
            f"canonical_models.model_group_id collapses {len(collisions)} "
            f"non-identity variant edge(s): {sample}"
        )


def _derive_model_root_id(con) -> None:
    """Populate `canonical_models.model_group_id` with each row's transitive
    identity-group root.

    The registry populates `model_group_id` over same-org `quantized` and
    `variant` (`axis in ('version', 'mode')`) edges, setting self at every
    group root. When a row carries a non-null `model_group_id`, the walk
    follows `model_group_id` transitively and stops at a self-edge without
    climbing structural variant edges (`size`, `training_stage`, `tier`,
    `modality`).

    When a row has a NULL `model_group_id`, the walk falls back to
    identity-preserving edges in `parents` using the same predicate, or self
    when none applies. Cycle-safe: a revisited node terminates the walk.
    """
    cols = {
        r[0]
        for r in con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'canonical_models'"
        ).fetchall()
    }
    has_parents = "parents" in cols
    has_org = "org_id" in cols
    select_cols = ["id", "model_group_id"]
    if has_parents:
        select_cols.append("parents")
    if has_org:
        select_cols.append("org_id")
    rows = con.execute(
        f"SELECT {', '.join(select_cols)} FROM canonical_models"
    ).fetchall()
    if not rows:
        return

    known_ids: set[str] = set()
    group_root: dict[str, str | None] = {}
    parents_by_id: dict[str, str | None] = {}
    org_by_id: dict[str, str | None] = {}
    for row in rows:
        mid = row[0]
        known_ids.add(mid)
        group_root[mid] = row[1]
        idx = 2
        if has_parents:
            parents_by_id[mid] = row[idx]
            idx += 1
        if has_org:
            org_by_id[mid] = row[idx]

    identity_parent: dict[str, str | None] = {}
    if has_parents:
        for mid in known_ids:
            identity_parent[mid] = _identity_parent_id(
                parents_by_id.get(mid),
                current_id=mid,
                current_org=org_by_id.get(mid) if has_org else None,
                org_by_id=org_by_id,
                known_ids=known_ids,
                has_org=has_org,
            )

    def walk_to_root(start: str) -> str:
        visited = {start}
        current = start
        while True:
            qr = group_root.get(current)
            if qr is not None:
                if qr != current and qr not in visited:
                    visited.add(qr)
                    current = qr
                    continue
                return current
            ip = identity_parent.get(current)
            if ip and ip != current and ip not in visited:
                visited.add(ip)
                current = ip
                continue
            return current

    roots = [(model_id, walk_to_root(model_id)) for model_id in known_ids]

    con.execute("DROP TABLE IF EXISTS _model_root_updates")
    con.execute("CREATE TEMP TABLE _model_root_updates (id VARCHAR, root VARCHAR)")
    con.executemany(
        "INSERT INTO _model_root_updates VALUES (?, ?)", roots
    )
    con.execute(
        "UPDATE canonical_models AS cm "
        "SET model_group_id = u.root "
        "FROM _model_root_updates u "
        "WHERE cm.id = u.id"
    )
    con.execute("DROP TABLE _model_root_updates")

    _assert_model_groups_preserve_non_identity_axes(con)


def stage_a_backfill_open_weights(
    con,
    *,
    probe=None,
    hf_token: str | None = None,
    cache_path: Path | None = None,
) -> int:
    """Fill `canonical_models.open_weights` where the registry left it NULL,
    using the presence of a Hugging Face model repo as evidence.

    The registry curates the flag for a minority of models (3,932 of 8,815
    set in the 2026-09-20 snapshot); the rest are NULL, which the frontend
    cannot distinguish from "closed" and so cannot filter on. A model whose
    weights are published has a repo on the Hub, so a resolvable id is
    positive evidence of open weights.

    Only ever writes TRUE, and only over a NULL — a curated verdict is never
    overwritten, and a lookup that misses leaves the row NULL rather than
    asserting closed (see `sources.hf_openness` for why a miss is not
    evidence). Returns the number of rows filled.

    Runs after the registry dims are loaded so the backfill flows into the
    `models` dim and every view built from it. Never raises: an unreachable
    Hub leaves every row exactly as the registry had it.
    """
    try:
        pending = [
            row[0]
            for row in con.execute(
                "SELECT id FROM canonical_models "
                "WHERE open_weights IS NULL AND id IS NOT NULL AND id LIKE '%/%'"
            ).fetchall()
        ]
    except Exception:  # noqa: BLE001 - no canonical_models on this connection
        log.debug("open-weights backfill: canonical_models unavailable", exc_info=True)
        return 0

    if not pending:
        return 0

    try:
        if probe is None:
            from eval_card_backend.sources.hf_openness import confirm_open_weights

            confirmed = confirm_open_weights(
                pending, hf_token=hf_token, cache_path=cache_path
            )
        else:
            confirmed = probe.confirm(pending)
    except Exception as exc:  # noqa: BLE001 - probing must never fail the bake
        log.warning(
            "open-weights backfill skipped (%s: %s); %d model(s) keep the "
            "registry's NULL",
            type(exc).__name__, exc, len(pending),
        )
        return 0

    open_ids = [(model_id,) for model_id, is_open in confirmed.items() if is_open]
    if not open_ids:
        log.info("open-weights backfill: no candidates confirmed on the Hub")
        return 0

    con.execute("DROP TABLE IF EXISTS _open_weight_updates")
    con.execute("CREATE TEMP TABLE _open_weight_updates (id VARCHAR)")
    con.executemany("INSERT INTO _open_weight_updates VALUES (?)", open_ids)
    # The NULL guard is belt-and-braces: `pending` was already filtered to
    # NULL rows, but it keeps the statement correct if that ever changes.
    con.execute(
        "UPDATE canonical_models AS cm "
        "SET open_weights = TRUE "
        "FROM _open_weight_updates u "
        "WHERE cm.id = u.id AND cm.open_weights IS NULL"
    )
    filled = con.execute(
        "SELECT count(*) FROM canonical_models cm "
        "JOIN _open_weight_updates u ON cm.id = u.id"
    ).fetchone()[0]
    con.execute("DROP TABLE _open_weight_updates")

    log.info(
        "open-weights backfill: %d of %d unset model(s) confirmed open via a "
        "Hugging Face model repo; the rest stay NULL (unknown, not closed)",
        filled, len(pending),
    )
    return filled


def stage_a_load_registry(
    con,
    dim_paths: dict,
    *,
    registry_root: Path | None = None,
    taxonomy_seed_dir: Path | None = None,
) -> None:
    """Load registry dim tables. Aliases each dim's columns to the spec shape;
    where the registry doesn't carry a column yet, project NULL.

    Also derives `canonical_models.parent_model_id` from the typed
    `parents` JSON list — the registry switched from a scalar
    `parent_model_id` column to a list of typed edges, and downstream
    SQL still wants the flat scalar.

    Loads the composite/family/slice taxonomy seed (`composites.yaml`,
    `families.yaml`, `slice_overrides.yaml`) into three small tables on
    the connection (`composite_config_map`, `family_membership`,
    `slice_promotions`). Applies slice grouping to
    `canonical_benchmarks.parent_benchmark_id` so sibling benchmarks
    (e.g., `gaia` + `gaia-level-1/2/3`) share a slice parent, with the
    promotion set respected so e.g. `bfcl-live` stays a top-level
    benchmark rather than collapsing to a phantom `bfcl` stem.
    """
    from eval_card_backend.canonicalise import taxonomy
    from eval_card_backend.canonicalise.slice_grouping import (
        apply_slice_grouping,
    )

    for name in _DIM_SCHEMAS:
        _load_dim(con, name, dim_paths)

    # Loud presence check: `_load_dim` degrades a missing table/column to an
    # empty table / NULL column, which is correct for pre-registry.3.2
    # snapshots but silently disables the merged-view defaults on a
    # name/pin mismatch. Warn so a bad wiring change can't ship quietly.
    _folds = con.execute("SELECT count(*) FROM benchmark_metric_folds").fetchone()[0]
    _preferred = con.execute(
        "SELECT count(*) FROM canonical_benchmarks WHERE preferred_metric_id IS NOT NULL"
    ).fetchone()[0]
    if _folds == 0 or _preferred == 0:
        log.warning(
            "registry merged-view curation missing: benchmark_metric_folds=%d rows, "
            "preferred_metric_id set on %d benchmarks — expected non-zero on "
            "registry.3.2+; check ENTITY_REGISTRY_REVISION / published table names",
            _folds, _preferred,
        )

    # The benchmark-resolution alias table is registered as a DuckDB-side
    # source so slice_promotion (Stage C) can run its resolver replay
    # in Python without re-reading the parquet. Small table, cheap to materialise.
    _load_aliases_table(con, registry_root)

    con.execute("ALTER TABLE canonical_models ADD COLUMN parent_model_id VARCHAR")
    con.execute(
        "UPDATE canonical_models SET parent_model_id = variant_parent_id_udf(parents)"
    )

    _derive_model_root_id(con)

    _composites, _families, promotions = taxonomy.load_and_materialise(
        con, registry_root, taxonomy_seed_dir,
    )

    apply_slice_grouping(con, promote_to_benchmark=promotions)


# ---------------------------------------------------------------------------
# Stage B — explode evaluation_results[]
# ---------------------------------------------------------------------------


def _eee_raw_columns(con) -> set[str]:
    rows = con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'eee_raw'"
    ).fetchall()
    return {r[0] for r in rows}


def stage_b_explode_evaluation_results(con) -> int:
    """One row per (evaluation, result_idx). result_idx is 0-based to match the registry.

    EEE arrives as a typed pyarrow Table (validated by `sources.eee.load_arrow_table`
    against the vendored Pydantic models), so every nested field has a stable
    STRUCT type and we can read it with dot notation directly.
    """
    cols = _eee_raw_columns(con)
    if "evaluation_results" not in cols:
        con.execute(
            "CREATE TABLE results_exploded AS SELECT * FROM eee_raw WHERE 0=1"
        )
        return 0

    materialise_in_batches(
        con, "results_exploded",
        lambda pred: explode_select_sql(
            f"(SELECT * FROM eee_raw WHERE {pred})",
            source_index_col="_result_source_index",
        ),
        source_table="eee_raw", key_col="_record_path",
    )

    con.execute(
        """
        ALTER TABLE results_exploded
        ADD COLUMN evaluation_result_id VARCHAR
        """
    )
    con.execute(
        """
        UPDATE results_exploded
        SET evaluation_result_id = COALESCE(
            evaluation_result_id_raw,
            evaluation_id || '#' || result_idx::VARCHAR
        )
        """
    )
    con.execute("ALTER TABLE results_exploded ADD COLUMN fact_id VARCHAR")
    con.execute(
        "UPDATE results_exploded "
        "SET fact_id = fact_id_udf(evaluation_id, CAST(result_idx AS INTEGER))"
    )

    return con.execute("SELECT count(*) FROM results_exploded").fetchone()[0]


def explode_select_sql(src: str, source_index_col: str | None = None) -> str:
    """The Stage B explode SELECT, parameterised on the source table.

    `result_idx` is the result's index in the source record. When the
    datafix overlay removed results, `source_index_col` lists the source
    index of each kept one, so `fact_id` and `evaluation_result_id` still
    name the same result they name without the overlay.

    Shared with the collection extractors
    (`scripts/collections/*.py`), which run the same explode over their
    synthetic EEE-shaped records so the vendored `results.parquet` matches
    `results_exploded` column-for-column (collections spec).
    """
    result_idx_sql = (
        f"COALESCE(e.{source_index_col}[idx_1based], idx_1based - 1)"
        if source_index_col else "(idx_1based - 1)"
    )
    return f"""
        SELECT
            e.evaluation_id,
            e.retrieved_timestamp,
            -- Top-level evaluation_timestamp on the EEE record:
            -- "Timestamp for when the evaluation was run" per the
            -- vendored Pydantic schema. Distinct from
            -- retrieved_timestamp (snapshot ingestion time). Carried
            -- through here so Stage D can prefer it over the scrape
            -- time when populating fact_results.evaluation_timestamp.
            e.evaluation_timestamp                                AS record_evaluation_timestamp,
            e.source_metadata,
            e.eval_library,
            e.model_info,
            e.detailed_evaluation_results,
            e.source_config,
            -- Repo-relative path of the EEE source JSON this record was
            -- read from (e.g. flat/objects/<s1>/<s2>/<uuid>.json), injected at
            -- Stage A ingestion. Carried through the pipeline so Stage J
            -- can build a deep-link back to the upstream record
            -- (eval_results_view.eee_record_url).
            e._record_path AS source_record_path,
            {result_idx_sql} AS result_idx,
            e.evaluation_results[idx_1based].evaluation_result_id AS evaluation_result_id_raw,
            e.evaluation_results[idx_1based].evaluation_name      AS evaluation_name,
            e.evaluation_results[idx_1based].source_data          AS source_data,
            e.evaluation_results[idx_1based].metric_config        AS metric_config,
            e.evaluation_results[idx_1based].score_details        AS score_details,
            e.evaluation_results[idx_1based].generation_config    AS generation_config,
            -- Per-result evaluation_timestamp — preferred over the
            -- record-level field when the source disagrees across
            -- evaluation_results[] entries.
            e.evaluation_results[idx_1based].evaluation_timestamp AS result_evaluation_timestamp
        FROM {src} e,
             range(1, len(e.evaluation_results) + 1) AS t(idx_1based)
        WHERE e.evaluation_results IS NOT NULL
          AND len(e.evaluation_results) > 0
    """


def stage_b_count_synth_id_collisions(con) -> int:
    """Count rows whose synthesised `<evaluation_id>#<result_idx>` happens to
    equal a real `evaluation_result_id` from another EEE record.

    The synthesised id feeds `fact_id` via `fact_id_udf`, so a collision
    means two different (evaluation_id, result_idx) tuples could produce
    the same fact_id and the (snapshot_id, fact_id) primary key contract
    silently breaks. The counter surfaces in `snapshot_meta.row_counts`
    so the operator sees it before downstream consumers do; expected to
    be 0 in normal data.
    """
    return con.execute(
        """
        WITH synth AS (
            SELECT evaluation_id || '#' || result_idx::VARCHAR AS synth_id
            FROM results_exploded
            WHERE evaluation_result_id_raw IS NULL
        )
        SELECT COUNT(*) FROM synth s
        WHERE EXISTS (
            SELECT 1 FROM results_exploded r
            WHERE r.evaluation_result_id_raw = s.synth_id
        )
        """
    ).fetchone()[0]


# ---------------------------------------------------------------------------
# Stage C — resolve identity
# ---------------------------------------------------------------------------


def stage_c_resolve_identities(con) -> None:
    # Identity inputs come from struct dot notation; the typed Arrow loader
    # in `sources.eee.load_arrow_table` guarantees stable STRUCT shapes so
    # JSON-path extraction isn't needed here.
    # Resolve provenance fields once per distinct input. The canonical-id UDF
    # stays in the row projection because it also counts misses and exceptions.
    # Materialize the narrow keys first so the Python UDFs scan a small table
    # independently of the parallel hash aggregation over the fact rows.
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _model_keys AS "
        "SELECT DISTINCT model_info.id AS model_key, source_config AS config_key "
        "FROM results_exploded"
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _resolved_models AS
        SELECT model_key, config_key,
               resolve_leaf_id(model_key, 'model', config_key) AS model_leaf_id,
               resolve_inference_platform(model_key, 'model', config_key) AS inference_platform,
               resolve_protocol_condition(model_key, 'model', config_key) AS model_protocol_condition,
               resolve_resolution_source(model_key, 'model', config_key) AS resolution_source,
               resolve_resolution_granularity(model_key, 'model', config_key) AS resolution_granularity,
               resolve_strategy(model_key, 'model', config_key) AS model_resolution_strategy
        FROM _model_keys
        """
    )
    con.execute("DROP TABLE _model_keys")
    org_raw_clean = org_display_normalize_sql('source_metadata.source_organization_name')
    metric_text = "COALESCE(metric_config.evaluation_description, metric_config.metric_name, evaluation_name)"
    con.execute("""
        CREATE TEMP TABLE _metric_map AS
        WITH inputs AS MATERIALIZED (
            SELECT DISTINCT metric_config.metric_id AS raw_id, source_config AS config_key
            FROM results_exploded
        )
        SELECT *, resolve_structured_metric_id(raw_id, config_key) AS resolved,
               CASE WHEN resolved IS NOT NULL
                    THEN resolve_structured_metric_qualifier(raw_id, config_key)
               END AS qualifier
        FROM inputs
    """)
    con.execute(f"""
        CREATE TEMP TABLE _description_map AS
        WITH inputs AS MATERIALIZED (
            SELECT DISTINCT {metric_text} AS metric_text FROM results_exploded
        )
        SELECT metric_text, extract_metric_udf(metric_text) AS extracted FROM inputs
    """)
    resolved_body = f"""(
        WITH raw AS (
            SELECT
                results_exploded.*,
                model_info.id                                                     AS _model_raw,
                -- Structured-id pre-step: positionless registry-membership
                -- resolution over the namespaced metric_config.metric_id
                -- segments (lmarena.elo.overall → elo). A registry-flagged
                -- catch-all hit (raw field names like `.score`) and any
                -- ambiguity return NULL, so those rows fall through to the
                -- extract_metric path unchanged.
                mm.resolved AS _metric_id_structured,
                -- The tail of that same match: the scoring variant spelled
                -- after the segment that named the metric
                -- (`gpqa.accuracy.diamond`, `squadv2.f1.has_ans`). Aggregate
                -- markers and numeric segments are not tails, so
                -- `lmarena.elo.overall` reports none. Stage D appends it to
                -- the observation key so variants a source publishes side by
                -- side stay separate readings instead of pooling into one
                -- median. NULL for every other resolution path.
                mm.qualifier AS _metric_qualifier,
                dm.extracted AS _metric_extracted,
                -- Direct pre-step: the record's own metric_name decides the
                -- row when it resolves to a non-catch-all metric and either
                -- the record has no description, extraction found nothing or
                -- a catch-all, or the name refines the extracted keyword
                -- ("Macro Accuracy" vs "Accuracy"). A description naming a
                -- MORE specific metric ("Task success rate" beside
                -- metric_name "Success Rate"; "final_acc" beside "Accuracy")
                -- keeps winning, as it did before the pre-step existed.
                -- (udfs.metric_name_wins; catch-all hits like "Score" never
                -- take a row.)
                metric_name_wins(metric_config.metric_name,
                                 metric_config.evaluation_description,
                                 _metric_extracted, source_config)                AS _metric_name_wins,
                -- metric_raw records the value that actually resolved: the
                -- structured id when that pre-step fired, the record's own
                -- metric_name when it won, else the extraction result. NOTE
                -- resolution_hotfixes.py matches on literal metric_raw values
                -- ('mean', 'score', 'Codegolf v2.2 benchmark'); a row whose
                -- metric_name now resolves no longer carries the extraction
                -- literal there.
                -- An extracted phrase the registry does not know is a guess
                -- at free text (a slice label, the subject of a sentence),
                -- so a record that itself states a catch-all metric keeps
                -- that statement (udfs.metric_stated_catch_all).
                CASE WHEN _metric_id_structured IS NOT NULL
                     THEN trim(metric_config.metric_id)
                     WHEN _metric_name_wins
                     THEN trim(metric_config.metric_name)
                     ELSE COALESCE(
                         -- A record with no metric_id and no metric_name
                         -- whose description names no metric: its
                         -- evaluation_name, when that is a registry metric
                         -- and not a benchmark or part
                         -- (udfs.metric_from_evaluation_name).
                         metric_from_evaluation_name(
                             evaluation_name,
                             metric_config.metric_id,
                             metric_config.metric_name,
                             metric_config.evaluation_description,
                             _metric_extracted, source_config,
                             json_extract_string(source_data, '$.dataset_name')),
                         metric_stated_catch_all(
                             metric_config.metric_name,
                             metric_config.metric_id,
                             metric_config.evaluation_description,
                             _metric_extracted, source_config),
                         _metric_extracted)
                END                                                               AS _metric_raw,
                -- The metric the row resolved to, before any curated rewrite
                -- (hotfixes, folds). The benchmark probe below and Stage D's
                -- subset/role reads take it, so a trailing name segment that
                -- only an alias makes a metric (`xstest.CD`: Chamfer
                -- Distance) is a metric tail only on a row measuring it.
                COALESCE(_metric_id_structured,
                         resolve_canonical_id(_metric_raw, 'metric', source_config)) AS _metric_id_resolved,
                -- Structured-name pre-step: for a dotted evaluation_name, the
                -- segments are probed against the benchmark vocabulary and the
                -- most specific surface form the registry knows wins
                -- (bbq.bbq.overall → bbq; MMLU.MMLU-Pro.overall → MMLU-Pro;
                -- vals_ai.mmlu_pro.biology → mmlu pro biology). NULL for every
                -- name where no segment resolves, so those fall through to the
                -- clean_eval_name spelling (source and declared namespace
                -- segments dropped, metric tail dropped).
                resolve_structured_benchmark_id(
                    evaluation_name, source_config, _metric_id_resolved)          AS _benchmark_id_structured,
                COALESCE(
                    resolve_structured_benchmark_raw(
                        evaluation_name, source_config, _metric_id_resolved),
                    clean_eval_name_udf(evaluation_name, source_config))          AS _benchmark_raw,
                -- Dataset-scoped placement: the row's name read inside the
                -- dataset the row itself states, plus the evidence that placed
                -- it (Resolver.match_benchmark_in_dataset). Only for names
                -- whose structured reading leaves no subset, so a part the
                -- structured probe found keeps its subset. NULL = no opinion.
                json_extract_string(source_data, '$.dataset_name')                AS _dataset_name,
                CASE WHEN resolve_structured_benchmark_subset(
                              evaluation_name, source_config, _metric_id_resolved) IS NULL
                     THEN resolve_benchmark_in_dataset(
                              _benchmark_raw, _dataset_name, source_config,
                              metric_config.evaluation_description)
                END                                                               AS _benchmark_id_dataset,
                CASE WHEN _benchmark_id_dataset IS NOT NULL
                     THEN resolve_benchmark_in_dataset_evidence(
                              _benchmark_raw, _dataset_name, source_config,
                              metric_config.evaluation_description)
                END                                                               AS _benchmark_dataset_evidence,
                {org_raw_clean}                                                   AS _org_raw,
                -- Concatenate name + version for resolver lookup, but treat
                -- 'unknown'/empty version as no version at all. Upstream EEE
                -- writes 'unknown' verbatim when the version isn't recorded;
                -- feeding 'helm unknown' to the resolver guarantees no_match
                -- (no real registry alias covers the literal 'unknown'
                -- token). Stripping it gives the resolver a fightable string.
                trim(
                    COALESCE(eval_library.name, '')
                    || CASE
                        WHEN eval_library.version IS NULL THEN ''
                        WHEN lower(trim(eval_library.version)) IN ('', 'unknown') THEN ''
                        ELSE ' ' || eval_library.version
                    END
                )                                                                 AS _harness_raw
            FROM results_exploded
            JOIN _metric_map mm ON mm.raw_id IS NOT DISTINCT FROM metric_config.metric_id
                               AND mm.config_key IS NOT DISTINCT FROM source_config
            JOIN _description_map dm ON dm.metric_text IS NOT DISTINCT FROM {metric_text}
            WHERE __BATCH_PRED__
        )
        SELECT
            raw.*,
            _model_raw      AS model_raw,
            _benchmark_raw  AS benchmark_raw,
            _metric_raw     AS metric_raw,
            _metric_qualifier AS metric_qualifier,
            _org_raw        AS org_raw,
            NULLIF(_harness_raw, '') AS harness_raw,

            resolve_canonical_id(_model_raw,     'model',     source_config) AS model_id,
            m.model_leaf_id, m.inference_platform, m.model_protocol_condition,
            m.resolution_source, m.resolution_granularity,
            -- The row's own stated dataset (`source_data.dataset_name`) scopes
            -- its name: `Safety` in a RewardBench 2 row is RewardBench 2's
            -- Safety even in a folder that also holds RewardBench records.
            COALESCE(_benchmark_id_dataset,
                     _benchmark_id_structured,
                     resolve_canonical_id(_benchmark_raw, 'benchmark', source_config)) AS benchmark_id,
            _metric_id_resolved                                          AS metric_id,
            resolve_canonical_id(_org_raw,       'org',       source_config) AS org_id,
            resolve_canonical_id(NULLIF(_harness_raw, ''), 'harness', source_config) AS harness_id,

            m.model_resolution_strategy,
            CASE WHEN _benchmark_id_dataset IS DISTINCT FROM COALESCE(_benchmark_id_structured,
                          resolve_canonical_id(_benchmark_raw, 'benchmark', source_config))
                      AND _benchmark_id_dataset IS NOT NULL
                 THEN 'dataset_scoped'
                 WHEN _benchmark_id_structured IS NOT NULL THEN 'benchmark_structured'
                 ELSE resolve_strategy(_benchmark_raw, 'benchmark', source_config)
            END                                                          AS benchmark_resolution_strategy,
            CASE WHEN _metric_id_structured IS NOT NULL THEN 'metric_id_structured'
                 WHEN _metric_name_wins THEN 'metric_name_direct'
                 ELSE resolve_strategy(_metric_raw, 'metric', source_config)
            END                                                          AS metric_resolution_strategy,
            resolve_strategy(_org_raw,       'org',       source_config) AS org_resolution_strategy,
            resolve_strategy(NULLIF(_harness_raw, ''), 'harness', source_config) AS harness_resolution_strategy
        FROM raw
        JOIN _resolved_models m
          ON m.model_key IS NOT DISTINCT FROM raw._model_raw
         AND m.config_key IS NOT DISTINCT FROM raw.source_config
    )"""
    # Resolver UDFs over the wide exploded rows, one source-config batch at
    # a time; the cross-record passes below (slice promotion, folds,
    # slice_key) are UPDATEs on narrow columns.
    resolved_cols = explicit_projection_sql(
        con, resolved_body.replace("__BATCH_PRED__", "FALSE")
    )
    materialise_in_batches(
        con, "results_resolved",
        lambda pred: f"SELECT {resolved_cols} FROM {resolved_body.replace('__BATCH_PRED__', pred)}",
        source_table="results_exploded", key_col="source_record_path",
    )

    for name in ("_metric_map", "_description_map", "_resolved_models"):
        con.execute(f"DROP TABLE {name}")

    # v2-style slice promotion: for dot-notation aggregator records
    # (llm-stats, artificial-analysis, vals-ai, openeval) whose row-level
    # resolver answer collapses many distinct sub-benchmarks into the
    # source name, replay v2's bucket-then-promote logic and override
    # benchmark_id with the canonical the slice actually denotes.
    from eval_card_backend.canonicalise import slice_promotion
    slice_promotion.apply_overrides(con)

    # After slice promotion, which would place a Kaggle question on the
    # benchmark its board is named after.
    kaggle_boards.place_results(con)

    # Fact-level hot fix: repair HELM composite-aggregate rows (metric name
    # sits in the benchmark field upstream). Runs before _apply_slice_key so
    # the helm_mmlu → `mmlu` mis-resolution never forms a bogus slice.
    from eval_card_backend.canonicalise import resolution_hotfixes
    resolution_hotfixes.fix_helm_composite_aggregates(con)
    # Scorer-wrapper fix must precede the vague-metric fix: it assigns the
    # benchmark_id that "mean" namespacing keys on (l2-bench.mean).
    resolution_hotfixes.fix_scorer_wrapper_benchmarks(con)
    resolution_hotfixes.fix_vague_metric_labels(con)
    # Must precede apply_metric_folds: the (hle, score → accuracy) fold is
    # only safe once hle's mislabelled calibration rows are off `score`.
    resolution_hotfixes.fix_hle_calibration_error(con)
    resolution_hotfixes.fix_scicode_hal_main_rate(con)

    _apply_metric_folds(con)

    aa_index.qualify_scores(con)

    _apply_slice_key(con)
    kaggle_boards.apply_slices(con)

    # Collection-synthetic rows are exempt from slice-key minting by default:
    # they carry the clean benchmark name as evaluation_name, but other
    # sources' raw strings under the same benchmark would otherwise turn
    # them into pseudo-slices. Curated collections declaring `slices: explicit`
    # opt in to keeping slice_key on structured dotted part rows while still
    # keeping their bare whole rows unsliced.
    collections_src.create_collection_tables(con)
    explicit_slice_cids = sorted(
        cid
        for cid, entry in collections_src.load_curated().items()
        if entry.get("slices") == "explicit"
    )
    if explicit_slice_cids:
        quoted_explicit = ", ".join(
            "'" + cid.replace("'", "''") + "'" for cid in explicit_slice_cids
        )
        con.execute(
            f"""
            UPDATE results_resolved
            SET slice_key = NULL, slice_name = NULL
            WHERE evaluation_id IN (
                SELECT evaluation_id FROM collection_member_ids
                WHERE collection_id NOT IN ({quoted_explicit})
            )
            """
        )
        con.execute(
            f"""
            UPDATE results_resolved
            SET slice_key = NULL, slice_name = NULL
            WHERE evaluation_id IN (
                SELECT evaluation_id FROM collection_member_ids
                WHERE collection_id IN ({quoted_explicit})
            )
              AND resolve_structured_benchmark_subset(
                  evaluation_name, source_config, _metric_id_resolved
              ) IS NULL
            """
        )
    else:
        con.execute(
            """
            UPDATE results_resolved
            SET slice_key = NULL, slice_name = NULL
            WHERE evaluation_id IN
                  (SELECT evaluation_id FROM collection_member_ids)
            """
        )


def _apply_metric_folds(con) -> None:
    """Apply the registry's curated per-benchmark metric naming folds.

    `metric_id_effective` = the target of the NAMING row in
    `benchmark_metric_folds` that matches (benchmark_id, metric_id) and
    applies to the row's source, else `metric_id` unchanged. A row scoped to
    the row's `source_config` wins over the benchmark-wide row: one source's
    `score` can be a rubric another source's `score` is not (XSTest: HELM's
    two-judge appropriateness score vs aiXamine's pass rate). A naming row
    renames (to != from); a scoped row with to == from is only a published-
    scale conversion and names nothing. Raw `metric_id` is never overwritten
    — it is what the rename rule and the resolution hotfixes key on.

    A registry slice child is the same benchmark's data, so a naming fold
    defined for the benchmark applies to its slices: a row on a child with no
    naming row of its own for that metric and source inherits the PARENT's,
    scoped rows only for their own source. Global-MMLU-Lite's 18 language
    rows resolve to `global-mmlu-lite-<lang>`; without this they kept `score`
    while the totals folded to `accuracy`, and the page forked into two
    metrics. A child's own fold wins; one level only, which is all the
    registry has. Scale conversions are joined in Stage D on the row's own
    benchmark and only when they target the effective metric, so they are
    never inherited.
    """
    con.execute(
        "ALTER TABLE results_resolved ADD COLUMN metric_id_effective VARCHAR"
    )
    con.execute("UPDATE results_resolved SET metric_id_effective = metric_id")
    inherited = con.execute(
        f"""
        SELECT cb.parent_benchmark_id, f.from_metric_id, f.to_metric_id,
               f.source_config,
               COUNT(*) AS n, COUNT(DISTINCT r.benchmark_id) AS n_children
        FROM results_resolved r
        JOIN canonical_benchmarks cb ON cb.id = r.benchmark_id
        JOIN benchmark_metric_folds f
          ON f.benchmark_id = cb.parent_benchmark_id
         AND f.from_metric_id = r.metric_id
         AND {_NAMING_FOLD_APPLIES}
        WHERE {_INHERITED_FOLD_PREDICATE}
          AND (f.source_config IS NOT NULL OR NOT EXISTS (
              SELECT 1 FROM benchmark_metric_folds sf
              WHERE sf.benchmark_id = f.benchmark_id
                AND sf.from_metric_id = f.from_metric_id
                AND sf.source_config = r.source_config
                AND sf.to_metric_id <> sf.from_metric_id))
        GROUP BY 1, 2, 3, 4
        ORDER BY n DESC, 1, 2
        """
    ).fetchall()
    # Lowest precedence first, each pass overwriting the one before: the
    # parent's benchmark-wide row, the parent's row for this source, the
    # row's own benchmark-wide row, its own row for this source.
    for scoped in (False, True):
        con.execute(
            f"""
            UPDATE results_resolved AS r
            SET metric_id_effective = f.to_metric_id
            FROM canonical_benchmarks cb, benchmark_metric_folds f
            WHERE cb.id = r.benchmark_id
              AND f.benchmark_id = cb.parent_benchmark_id
              AND f.from_metric_id = r.metric_id
              AND {_NAMING_FOLD_APPLIES}
              AND f.source_config IS {'NOT ' if scoped else ''}NULL
              AND {_INHERITED_FOLD_PREDICATE}
            """
        )
    for scoped in (False, True):
        con.execute(
            f"""
            UPDATE results_resolved AS r
            SET metric_id_effective = f.to_metric_id
            FROM benchmark_metric_folds f
            WHERE r.benchmark_id = f.benchmark_id
              AND r.metric_id = f.from_metric_id
              AND {_NAMING_FOLD_APPLIES}
              AND f.source_config IS {'NOT ' if scoped else ''}NULL
            """
        )
    n = con.execute(
        "SELECT COUNT(*) FROM results_resolved "
        "WHERE metric_id_effective IS DISTINCT FROM metric_id"
    ).fetchone()[0]
    log.info("stage C: metric folds re-keyed %d row(s)", n)
    for parent, from_id, to_id, scope, n_rows, n_children in inherited:
        log.info(
            "stage C: fold %s %s→%s%s inherited by %d row(s) on %d slice "
            "child(ren)", parent, from_id, to_id,
            f" (source {scope})" if scope else "", n_rows, n_children,
        )
    _log_metric_fold_source_labels(con)


# A fold row names a metric for a row when it renames (to != from; a scoped
# self-row is a scale conversion only) and is benchmark-wide or scoped to the
# row's source. `f` is the fold, `r` the results_resolved row.
_NAMING_FOLD_APPLIES = """(f.to_metric_id <> f.from_metric_id
              AND (f.source_config IS NULL OR f.source_config = r.source_config))"""

# A row inherits its parent's naming fold only when it is on a real slice child
# (a parent edge that is not the row itself) that is the parent's own data,
# and the child has no naming row of its own for that metric name and the
# row's source. A child
# the registry marks `metadata.role = "diagnostic"` measures a DIFFERENT
# quantity under the parent's name (BFCL's format-sensitivity standard
# deviation is not an accuracy), so the parent's rename of its catch-all
# `score` does not describe it; an `aggregate` child is the same quantity
# rolled up and does inherit. Shared by the count and the UPDATE so the log
# describes exactly the rows that moved.
_INHERITED_FOLD_PREDICATE = """
              cb.parent_benchmark_id IS NOT NULL
          AND cb.parent_benchmark_id <> cb.id
          AND COALESCE(json_extract_string(cb.metadata, '$.role'), '')
              <> 'diagnostic'
          AND NOT EXISTS (
              SELECT 1 FROM benchmark_metric_folds own
              WHERE own.benchmark_id = r.benchmark_id
                AND own.from_metric_id = r.metric_id
                AND own.to_metric_id <> own.from_metric_id
                AND (own.source_config IS NULL
                     OR own.source_config = r.source_config)
          )"""


class ResultKeyNotUniqueError(RuntimeError):
    """(source_record_path, result_idx) names more than one result row."""


def assert_result_keys_unique(con, table: str, stage: str, top_n: int = 5) -> None:
    """Refuse a `table` in which (source_record_path, result_idx) names more
    than one row.

    The pair is how a result row is addressed once two records can share an
    evaluation_id: Stage C writes slice-promotion overrides by it. Run on
    `results_exploded` when Stage B has built it, before anything reads the
    pair, and again on `results_resolved` when Stage D starts, so a resume
    from an earlier stage's cache or a fan-out in Stage C is refused too."""
    rows = con.execute(
        f"""
        SELECT source_record_path, result_idx, count(*) AS n
        FROM {table}
        GROUP BY 1, 2
        HAVING count(*) > 1
        ORDER BY n DESC, 1, 2
        """
    ).fetchall()
    if not rows:
        return
    shown = "; ".join(f"{path!r}#{idx} x{n}" for path, idx, n in rows[:top_n])
    raise ResultKeyNotUniqueError(
        f"{stage}: {len(rows)} (source_record_path, result_idx) key(s) name "
        f"more than one {table} row: {shown}"
    )


def _log_metric_fold_source_labels(con) -> None:
    """One INFO line per rename rule that fired, listing the source labels it
    swept up and their row counts.

    A rule keyed on the catch-all `score` fires for ANY source channel whose
    own metric name failed to resolve, including channels that land later via
    cron. The 2026-09-13 corpus already renames OpenEval's `haiku-llm-judge`
    (an attack-success-rate judge, inversely correlated with the refusal score)
    and `refusal-strings` (a keyword detector) onto harmbench-refusal-score
    through the harmbench rule. The log is what makes a new label visible
    before it silently joins someone else's page.
    """
    rows = con.execute(
        """
        SELECT benchmark_id, metric_id, metric_id_effective,
               -- the full metric_source_label chain: a channel that only
               -- names itself in metric_id or metric_raw must not be
               -- reported as unlabelled.
               COALESCE(
                   metric_config.additional_details['raw_metric_name'],
                   metric_config.metric_name,
                   metric_config.metric_id,
                   metric_raw,
                   '(unlabelled)'
               )        AS source_label,
               COUNT(*) AS n
        FROM results_resolved
        WHERE metric_id_effective IS DISTINCT FROM metric_id
        GROUP BY 1, 2, 3, 4
        ORDER BY 1, 2, 3, n DESC, source_label ASC
        """
    ).fetchall()
    by_rule: dict[tuple[str, str, str], list[tuple[str, int]]] = {}
    for benchmark_id, from_id, to_id, label, n in rows:
        by_rule.setdefault((benchmark_id, from_id, to_id), []).append((label, n))
    for (benchmark_id, from_id, to_id), labels in by_rule.items():
        log.info(
            "stage C: rename %s %s\u2192%s renamed %d row(s); source labels: %s",
            benchmark_id, from_id, to_id, sum(n for _, n in labels),
            ", ".join(f"{label}={n}" for label, n in labels),
        )


# A row its own description placed on its stated dataset is that dataset's
# own reading, not a slice of it: its raw spelling (`RewardBench` under
# RewardBench 2) neither forms a slice nor counts towards one.
_DATASET_OWN_READING = (
    "COALESCE(benchmark_resolution_strategy = 'dataset_scoped' "
    "AND _benchmark_dataset_evidence = 'description', FALSE)"
)


def _apply_slice_key(con) -> None:
    """Derive `slice_key` / `slice_name` on `results_resolved`.

    A slice is a within-benchmark subdivision that the registry collapses to
    one canonical: e.g. EEE rows with `evaluation_name` = "Abstract Algebra",
    "Anatomy", "Astronomy" all resolve to canonical_benchmark_id = `mmlu`.
    Without a slice column, downstream signals fold those rows into one
    group keyed on (model, mmlu, accuracy) and treat the natural cross-
    subject score spread as variant divergence — wrong, and headline on
    the divergence-magnitude leaderboard.

    Heuristic: the cleaned `benchmark_raw` is the slice when ≥2 distinct
    cleaned-and-normalised raws map to the same `benchmark_id` within the
    snapshot. Single-raw benchmarks get NULL — there's no slice axis to
    differentiate.

    `slice_key` is the case-insensitive normalised form ("Anatomy" and
    "anatomy" collapse to one slice). `slice_name` keeps the per-row raw
    casing for display; downstream picks a deterministic representative
    per slice_key when rendering.
    """
    con.execute("ALTER TABLE results_resolved ADD COLUMN slice_key VARCHAR")
    con.execute("ALTER TABLE results_resolved ADD COLUMN slice_name VARCHAR")
    con.execute(
        f"""
        UPDATE results_resolved
        SET slice_key  = LOWER(TRIM(results_resolved.benchmark_raw)),
            slice_name = results_resolved.benchmark_raw
        FROM (
            SELECT benchmark_id
            FROM results_resolved
            WHERE benchmark_id  IS NOT NULL
              AND benchmark_raw IS NOT NULL
              AND NOT {_DATASET_OWN_READING}
            GROUP BY benchmark_id
            HAVING COUNT(DISTINCT LOWER(TRIM(benchmark_raw))) >= 2
        ) AS multi_slice
        WHERE results_resolved.benchmark_id  = multi_slice.benchmark_id
          AND results_resolved.benchmark_raw IS NOT NULL
          AND NOT {_DATASET_OWN_READING}
        """
    )


# ---------------------------------------------------------------------------
# Stage D — flatten + join canonical dims
# ---------------------------------------------------------------------------


def stage_d_join_dims_and_flatten(
    con,
    *,
    strict_collections: bool = False,
    include_private: bool = False,
    allow_zero_private_members: bool = False,
) -> None:
    """Flatten + JOIN.

    Reads typed STRUCT fields directly via dot notation. The metric-meta
    hotfix UDF still takes a JSON string for `metric_config` because its
    internal heuristics walk JSON paths — we `to_json()` at the call site
    rather than rewriting the UDF.

    `additional_details`, `agentic_eval_config`, `eval_plan`, `eval_limits`,
    `sandbox` are emitted as JSON strings to preserve the column shape that
    downstream `fact_results.parquet` consumers expect (the upstream typed
    shapes for these are still in flux). `generation_args_json` is the
    canonical serialised form fed to `variant_key_udf` and divergence UDFs.

    `include_private` is the processed-extract toggle. Collection curation
    remains active in both modes because aggregate members are public.
    """
    assert_result_keys_unique(con, "results_resolved", "Stage D")
    # Curated "was the evaluation submitted by the org that ran it" lookup,
    # keyed by evaluation_id. Materialised as a deduped view (an evaluation_id can
    # recur with a consistent value across records; bool_or collapses it to one
    # row so the LEFT JOIN below can't fan out facts). Missing file -> empty view
    # -> every row defaults to false, so the pipeline still runs without it.
    # Collection tables are Stage B outputs; create empty stand-ins when a
    # pre-collections cache (or a test harness) skipped that step.
    collections_src.create_collection_tables(con)

    validated_path = Path(__file__).resolve().parents[3] / "vendor" / "is_verified_evaluator.parquet"
    if validated_path.exists():
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW is_verified_evaluator AS
            SELECT evaluation_id, bool_or(is_verified_evaluator) AS is_verified_evaluator
            FROM read_parquet('{validated_path.as_posix()}')
            WHERE evaluation_id IS NOT NULL AND evaluation_id <> ''
            GROUP BY evaluation_id
            """
        )
    else:
        con.execute(
            "CREATE OR REPLACE TEMP VIEW is_verified_evaluator AS "
            "SELECT NULL::VARCHAR AS evaluation_id, FALSE AS is_verified_evaluator WHERE FALSE"
        )

    collection_raw_key = collections_src.collection_raw_key_sql(
        "rr.source_metadata.source_organization_name",
        "rr.source_metadata.source_name",
        "rr.eval_library.name",
        "rr.source_config",
    )
    org_token = taxonomy.org_token_sql("rr0.org_id", "rr0.org_raw")
    source_label_slug = collections_src.source_label_slug_sql(
        "rr0.source_metadata.source_name",
        "rr0.eval_library.name",
        "rr0.source_config",
    )
    config_slug = taxonomy.config_slug_sql("rr.source_config")
    _MODELS_JSON = "j.metric_config.additional_details['metric_models_json']"
    staging_body = f"""(
        WITH rr_tok AS (
            -- Composite-partition inputs: org_token is the
            -- partition key; _curated_source_slug is what a curated
            -- `source:` member matches (the source-name half of the raw
            -- collection key). Computed once here so the three
            -- precedence joins below share one definition.
            SELECT
                rr0.*,
                {org_token}          AS org_token,
                {source_label_slug}  AS _curated_source_slug
            FROM results_resolved rr0
            WHERE __BATCH_PRED__
        ),
        joined AS (
            -- LEFT JOIN dims, then call the metric-meta hotfix UDF once per row
            -- so its STRUCT result can be destructured cleanly in the outer SELECT
            -- (single UDF invocation per row, not five).
            --
            -- composite_slug joins on the curated map (registry
            -- seed/composites.yaml → canonical_composites), precedence-
            -- resolved over (config, org, source) scopes. Default fallback
            -- for non-curated rows is kebab-case(source_config); display
            -- name falls back to the leaderboard's source_name on EEE
            -- source_metadata (the human-facing label upstream actually
            -- emits) so a brand-new uncurated config still renders.
            -- Multi-org configs are re-keyed per org partition in Stage E,
            -- over the post-supersession population.
            SELECT
                rr.*,
                cb.parent_benchmark_id                                 AS _cb_parent_benchmark_id,
                cb.preferred_metric_llm_judged                         AS _cb_preferred_metric_llm_judged,
                cb.preferred_metric_id                                 AS _cb_preferred_metric_id,
                -- Registry bounds of the EFFECTIVE metric, unmasked (NULL
                -- stays NULL = 'no_bounds'), for the scale classifier below.
                -- An INFINITE bound is no bound for scale placement: a
                -- [0, inf) metric can be neither a fraction nor a percent.
                CASE WHEN isinf(cmet.min_score) THEN NULL ELSE cmet.min_score END AS _eff_min_score,
                CASE WHEN isinf(cmet.max_score) THEN NULL ELSE cmet.max_score END AS _eff_max_score,
                rr.metric_config.min_score                             AS _rec_min_score,
                rr.metric_config.max_score                             AS _rec_max_score,
                -- Curated published-scale conversion from the registry's
                -- rename rule, joined on the PRE-rename metric id (the rule's
                -- own key) AND the row's source. canonical = published *
                -- factor + offset. A source with no scoped rule gets no
                -- conversion and falls through to the classifier below —
                -- two publishers of one metric rarely share a scale
                -- (OpenEval's WildBench is 1-10, BenchPress's is 33-68).
                bmf.scale_factor                                       AS _scale_factor,
                bmf.scale_offset                                       AS _scale_offset,
                cm_model.parent_model_id                               AS _cm_parent_model_id,
                -- Model-resolution-rework: `model_group_id` is the
                -- always-present GROUP key. Stage A's `_derive_model_root_id`
                -- has already overwritten it with the transitive group root,
                -- so this carries the identity-group key for aggregation.
                cm_model.model_group_id                                AS _cm_model_group_id,
                -- New structural lineage fields (NULL-padded by _load_dim
                -- when an older registry snapshot doesn't ship them).
                cm_model.model_family_id                               AS _cm_model_family_id,
                cm_model.lineage_origin_model_id                       AS _cm_lineage_origin_model_id,
                CASE WHEN c.card IS NOT NULL THEN rr.benchmark_id ELSE NULL END AS _benchmark_card_id,
                -- Curated composite claims resolve finest-first:
                -- (config, org, source) > (config, org) > (config). Each
                -- join level matches at most one map row (same-specificity
                -- overlap is a build error in taxonomy validation), so the
                -- fact grain can't fan out. Uncurated rows fall back to
                -- kebab(source_config); Stage E re-keys them when the
                -- config is multi-org over the surviving-row population.
                COALESCE(
                    ccm3.composite_slug,
                    ccm2.composite_slug,
                    ccm.composite_slug,
                    {config_slug}
                )                                                      AS _composite_slug,
                COALESCE(
                    ccm3.composite_display_name,
                    ccm2.composite_display_name,
                    ccm.composite_display_name,
                    -- Skip source_metadata.source_name when it equals
                    -- eval_library.name — that's the upstream harness
                    -- ('inspect_ai', 'helm', ...) bleeding into the
                    -- display field, not a publisher/leaderboard name.
                    -- Aggregator folders (Mercor, Vals.ai, LLM Stats, ...)
                    -- have meaningfully-distinct source_name vs harness
                    -- and survive this guard.
                    CASE
                        WHEN rr.source_metadata.source_name IS NOT NULL
                             AND rr.source_metadata.source_name = rr.eval_library.name
                        THEN NULL
                        ELSE rr.source_metadata.source_name
                    END,
                    rr.source_config
                )                                                      AS _composite_display_name,
                (ccm3.composite_slug IS NOT NULL
                 OR ccm2.composite_slug IS NOT NULL
                 OR ccm.composite_slug IS NOT NULL)                    AS _composite_curated,
                derive_metric_meta_udf(
                    to_json(rr.metric_config),
                    cmet.metric_kind, cmet.metric_unit,
                    cmet.min_score,   cmet.max_score,
                    -- Direction: the registry wins, EXCEPT when the row
                    -- landed on a catch-all bucket (`score`, `mean-score`,
                    -- `overall` — registry rows flagged `catch_all`). Those
                    -- carry a nominal higher-is-better that says nothing
                    -- about the measurement, and it was overriding submitters
                    -- who declared their own metric lower-is-better: a
                    -- toxicity rate read as if more toxicity were better. A
                    -- catch-all direction, like a NULL one, falls through to
                    -- the row's declaration.
                    CASE WHEN COALESCE(
                             CAST(json_extract(cmet.metadata, '$.catch_all')
                                  AS BOOLEAN), FALSE)
                         THEN NULL ELSE cmet.lower_is_better END,
                    rr.metric_config.metric_name,
                    cmet.score_type,
                    -- The benchmark's own direction for the metric the row
                    -- landed on (a registry fold row carrying
                    -- `lower_is_better`); a row scoped to this source wins
                    -- over the benchmark-wide one.
                    (SELECT bd.lower_is_better
                     FROM benchmark_metric_folds bd
                     WHERE bd.benchmark_id = rr.benchmark_id
                       AND bd.to_metric_id = COALESCE(rr.metric_id_effective, rr.metric_id)
                       AND bd.lower_is_better IS NOT NULL
                       AND (bd.source_config IS NULL OR bd.source_config = rr.source_config)
                     ORDER BY bd.source_config IS NULL
                     LIMIT 1),
                    json_extract_string(cmet.metadata, '$.direction')
                )                                                      AS _meta,
                co_org.display_name                                    AS org_display_canonical,
                -- Raw collection key: slug(org)/slug(source_name)
                -- from the raw upstream fields — registry-free so the id
                -- can't drift across registry pins. Guards: harness bleed
                -- keys on source_config; missing parts fall back to
                -- unknown/unlabeled.
                {collection_raw_key} AS _collection_raw_key
            FROM rr_tok rr
            LEFT JOIN canonical_benchmarks cb       ON cb.id = rr.benchmark_id
            LEFT JOIN canonical_models     cm_model ON cm_model.id = rr.model_id
            -- Registry metric metadata comes from the RENAMED metric
            -- (rename-at-resolution): bounds, direction and score_type all
            -- describe the measurement the row actually reports.
            LEFT JOIN canonical_metrics    cmet     ON cmet.id = COALESCE(rr.metric_id_effective, rr.metric_id)
            -- The source's published-scale conversion, only when it
            -- converts into the metric the row was folded to.
            LEFT JOIN benchmark_metric_folds bmf
                   ON bmf.benchmark_id   = rr.benchmark_id
                  AND bmf.from_metric_id = rr.metric_id
                  AND bmf.source_config  = rr.source_config
                  AND bmf.to_metric_id   = COALESCE(rr.metric_id_effective, rr.metric_id)
            LEFT JOIN canonical_orgs       co_org   ON co_org.id = rr.org_id
            LEFT JOIN cards_raw            c        ON c.benchmark_id = rr.benchmark_id
            LEFT JOIN composite_config_map ccm
                   ON ccm.source_config = rr.source_config
                  AND ccm.specificity = 1
            LEFT JOIN composite_config_map ccm2
                   ON ccm2.source_config = rr.source_config
                  AND ccm2.specificity = 2
                  AND ccm2.org_token = rr.org_token
            LEFT JOIN composite_config_map ccm3
                   ON ccm3.source_config = rr.source_config
                  AND ccm3.specificity = 3
                  AND ccm3.org_token = rr.org_token
                  AND ccm3.source_slug = rr._curated_source_slug
        ),
        judged AS (
            -- The judges of each row, read off the row itself, so a row
            -- can only ever carry its own.
            SELECT j.*,
                -- Judge condition, source 1 (D9): the typed `llm_scoring`
                -- struct. `model_info.id` is required by the vendored EEE
                -- schema, so a judge that reaches Stage D always has an id —
                -- no name fallback. Resolve first, THEN dedupe and sort, so
                -- two raw spellings of one judge collapse to a single
                -- canonical entry.
                CASE WHEN j.metric_config.llm_scoring IS NOT NULL
                THEN list_sort(list_distinct(list_transform(
                    list_filter(
                        list_transform(j.metric_config.llm_scoring.judges,
                                       jc -> jc.model_info.id),
                        x -> x IS NOT NULL AND trim(x) <> ''
                    ),
                    x -> COALESCE(resolve_canonical_id(x, 'judge_model', j.source_config), x)
                ))) END AS _judges_typed,
                -- Judge condition, source 2 (D9): OpenEval's stringified
                -- `metric_models_json`. The registry flag is about the
                -- benchmark's PREFERRED metric only, so the gate is the
                -- row's effective metric being that metric AND the flag
                -- being TRUE. Anything else — an encoder backbone
                -- (CNN/DailyMail's DeBERTa), a keyword detector published
                -- beside a judged channel — never reaches the model
                -- resolver and never pollutes its miss counters. Malformed
                -- JSON yields no condition and is counted (see the
                -- diagnostic below), never fatal; `[]` is no judges.
                CASE
                    WHEN ({_judge_gate_sql(
                              "j._cb_preferred_metric_llm_judged",
                              "j._cb_preferred_metric_id",
                              "j.metric_id_effective", "j.metric_id")})
                         AND {_MODELS_JSON} IS NOT NULL
                         AND {json_array_guard_sql(_MODELS_JSON)}
                    THEN list_sort(list_distinct(list_transform(
                        list_filter(
                            json_extract_string({_MODELS_JSON}, '$[*]'),
                            x -> x IS NOT NULL AND trim(x) <> ''
                        ),
                        x -> COALESCE(resolve_canonical_id(x, 'judge_model', j.source_config), x)
                    )))
                END AS _judges_fallback
            FROM joined j
        ),
        flat AS (
        SELECT
            j.fact_id,
            j.evaluation_id, j.result_idx, j.evaluation_result_id,
            -- Carried into Stage E so the fact_id dedup tie-break can keep the
            -- latest record. Stage F.4 EXCLUDEs it before emitting fact_results.
            j.retrieved_timestamp,

            -- evaluation_timestamp = "when did the eval actually run".
            -- Sourced strictly from EEE's evaluation_timestamp field
            -- (per EEE Pydantic schema): per-result entry first, then
            -- the record-level top-level field. NULL when EEE carries
            -- neither — the snapshot ingestion time
            -- (retrieved_timestamp) is intentionally NOT used as a
            -- fallback because it conflates "when the eval ran" with
            -- "when our pipeline scraped it".
            COALESCE(
                NULLIF(j.result_evaluation_timestamp, ''),
                NULLIF(j.record_evaluation_timestamp, '')
            )                                                                            AS evaluation_timestamp,
            -- benchmark_updated = when the source-of-truth (e.g.
            -- Vals.ai) last refreshed the benchmark itself. Carried on
            -- some EEE records via
            -- source_metadata.additional_details.benchmark_updated;
            -- distinct semantic from evaluation_timestamp (which is
            -- per-eval-run) and retrieved_timestamp (pipeline scrape).
            -- Emitted as its own column so consumers don't have to
            -- destructure the additional_details JSON to reach it.
            NULLIF(j.source_metadata.additional_details['benchmark_updated'], '')
                                                                                          AS benchmark_updated,

            j.model_raw,     j.model_id,     j.model_leaf_id,
            -- Model-resolution-rework per-row provenance (from the resolver
            -- output on Stage C). Carried through to fact_results and the
            -- view layer so each warehouse row records its serving platform
            -- and how the model id was resolved.
            j.inference_platform,
            j.resolution_source,
            j.resolution_granularity,
            j.benchmark_raw, j.benchmark_id,
            j.slice_key,     j.slice_name,
            -- Aggregation level of the submitted number, read off the raw
            -- `evaluation_name`'s last dotted segment. Sources mark their own
            -- rollups: `…overall` is the benchmark-level figure the publisher
            -- stands behind, `…<group>_overall` a group rollup inside it
            -- (global_mmlu's `fr_overall`), anything else one leaf task.
            -- Stage J picks the coarsest level a cell actually has instead of
            -- taking a median over whatever rows happen to be there, so a
            -- page shows the publisher's own aggregate rather than a number
            -- nobody reported. Resolution is untouched by this.
            CASE
                WHEN lower(trim(split_part(
                         COALESCE(j.evaluation_name, ''), '.', -1))) = 'overall'
                    THEN 'root'
                WHEN ends_with(lower(trim(split_part(
                         COALESCE(j.evaluation_name, ''), '.', -1))), '_overall')
                    THEN 'subgroup'
                ELSE 'leaf'
            END                                                                          AS aggregate_level,
            -- WHAT the row measured, relative to the benchmark it resolved
            -- to: the WHOLE benchmark, or one PART inside it.
            --
            -- This comes from RESOLUTION, never from `slice_key`. `slice_key`
            -- is a display axis minted whenever a benchmark sees more than
            -- one raw spelling, so it lands on the total as readily as on the
            -- parts: all 186 Apertus MMLU rows carry one, the three
            -- extraction totals included. Classifying on it would leave MMLU,
            -- MATH, INCLUDE and ACPBench with no whole observation at all.
            --
            -- The structured resolver already reports the subset it found,
            -- and whether that subset is a real part or just a longer way of
            -- spelling the benchmark (an exact curated alias — RealToxicity's
            -- `.small` IS the benchmark; MMLU's `anatomy` is one subject).
            -- A row with no real subset measured the whole thing.
            --
            -- There is no second clause for "resolved to a slice child": a
            -- fact that resolves to a child is IN the child's cell, where it
            -- is that child's own whole observation. Whole-vs-part is a
            -- relation between a fact and its cell's benchmark, not a
            -- property of the fact alone — which is what lets
            -- `bfcl-v3-single-turn` be a whole of its own page and a part of
            -- BFCL-v3.
            --
            -- A row whose source states the relation (`kaggle_boards`) is not
            -- read by name at all.
            CASE WHEN j._stated_role IS NOT NULL THEN j._stated_part
                 ELSE resolve_structured_benchmark_subset(
                          j.evaluation_name, j.source_config, j._metric_id_resolved)
            END                                                                          AS benchmark_subset,
            -- The source's own name for the result. Two results of one
            -- record can resolve to the same benchmark, metric and value
            -- (BFCL's web_search channels); Stage E's observation key needs
            -- the native name to keep them apart. Dropped from the emitted
            -- facts, so the fact schema is unchanged.
            j.evaluation_name                                                            AS evaluation_name,
            CASE WHEN j._stated_role IS NOT NULL THEN j._stated_role = 'part'
                 ELSE resolve_structured_benchmark_subset(
                          j.evaluation_name, j.source_config, j._metric_id_resolved) IS NOT NULL
            END                                                                          AS is_part,
            -- The same question with the third answer kept: `whole`, `part`,
            -- or `unknown`. `is_part` is the two-way split (`part` vs the
            -- rest) that decides which rows enter a value; this column
            -- records whether resolution actually CHECKED, and is what the
            -- cell's `value_level` label is built from.
            --
            -- `unknown` is every name neither path could verify. The
            -- structured path declines anything flat or spaced, which is
            -- most of HELM; those rows resolve through the plain alias
            -- index, and only its byte-exact answer is a verification: the
            -- registry spelling `MMLU All Subjects` as `mmlu`, as written,
            -- makes the row a whole of `mmlu`, while `Anatomy` scoped to
            -- HELM lands on the slice child `mmlu-anatomy` and is the whole
            -- of THAT cell. A normalized or fuzzy hit says two spellings
            -- probably mean one benchmark and nothing about what the row
            -- measured, so a cell made of those is labelled a pooling. The
            -- exact hit must name the benchmark the row was resolved to
            -- (hotfixes and slice promotion can move a row afterwards).
            -- A row its stated dataset placed is whole only when its name
            -- spells, byte for byte, the benchmark it still sits on (the
            -- same identity statement as an exact alias), or its description
            -- placed it on the dataset itself. Such rows never
            -- carry a structured subset, so `is_part` stays false.
            -- A `description` placement is D's own reading: the row's own
            -- description names D around the row name.
            CASE WHEN j._stated_role IS NOT NULL THEN j._stated_role
                 WHEN j.benchmark_resolution_strategy = 'dataset_scoped'
                      AND j._benchmark_dataset_evidence IN ('name_exact', 'description')
                      AND j._benchmark_id_dataset = j.benchmark_id
                 THEN 'whole'
                 ELSE resolve_benchmark_observation_role(
                          j.evaluation_name, j.source_config, j.benchmark_id,
                          j._metric_id_resolved)
            END                                                                          AS observation_role,
            -- Which split of the dataset the run scored, as the row states
            -- it. The `flat_split` CTE below fills in a total's split from
            -- its record's part rows (the split is a property of the RUN,
            -- and sources state it on the parts and leave the total bare);
            -- what leaves this stage joins the comparability key (Stage F)
            -- and the cell grain (Stage J), so a run on `test` and a run on
            -- `train` are never compared or pooled as one.
            json_extract_string(j.source_data, '$.hf_split')                             AS split,
            j.metric_raw,    j.metric_id,
            j.org_raw,       j.org_id,
            -- De-aliased eval-provider name. When the registry has a
            -- canonical_orgs row matching `org_id` (e.g. `Ai2` and
            -- `Allen Institute for AI` both resolve to canonical
            -- `allenai`), use the canonical display_name so downstream
            -- aggregations fold the dual-named entries together. When
            -- there's no canonical match (most upstream evaluators —
            -- Vals.ai, LLM Stats, etc. — aren't in seed/orgs.yaml and
            -- aren't expected to be), fall back to the raw upstream
            -- string. Computed once here so view stages can read it
            -- as a column without rejoining canonical_orgs.
            COALESCE(j.org_display_canonical, j.org_raw)                                  AS org_display,
            j.harness_raw,   j.harness_id,

            -- Aggregation keys: addressable-or-canonical-or-raw. Used by
            -- group signals (Stage F) and the view layer (Stage J) so
            -- unresolved rows still pool by raw string and variants
            -- collapse to their transitive root for headline aggregation.
            -- `model_aggregation_key` collapses the variant chain via
            -- `model_group_id` (the always-present GROUP key); `model_id`
            -- and `model_key` stay variant-level for per-row
            -- addressability. Critically this groups via the GROUP id, not
            -- the (now leaf) canonical_id, so post-flip aggregation is
            -- unchanged.
            COALESCE(j._cm_model_group_id, j.model_id, j.model_raw)                      AS model_aggregation_key,
            COALESCE(j.benchmark_id, j.benchmark_raw)                                    AS benchmark_key,
            -- Rename-at-resolution: the registry's per-benchmark rename rule
            -- is already applied (Stage C `metric_id_effective`), so the
            -- grouping/ranking/link key is the renamed metric. Fact-level
            -- `metric_id` above stays PRE-rename — the rename lookup and the
            -- resolution hotfixes key on it.
            -- When the structured match reported a scoring-variant tail, it
            -- joins the key: `gpqa.accuracy.diamond` and
            -- `gpqa.accuracy.extended` are two readings of one metric, and
            -- pooling them would median two different question sets into a
            -- number neither run produced. The un-qualified identity stays
            -- available as `metric_base_key` below, which is what every
            -- registry lookup (bounds, direction, display name, the
            -- benchmark's preferred metric) reads.
            COALESCE(j.metric_id_effective, j.metric_raw)
                || COALESCE('::' || j.metric_qualifier, '')                              AS metric_key,
            -- Retained alias of metric_key so downstream SQL that binds the
            -- fold-aware name keeps working; the two are the same identity.
            COALESCE(j.metric_id_effective, j.metric_raw)
                || COALESCE('::' || j.metric_qualifier, '')                              AS metric_key_effective,
            -- The metric identity without the variant tail: the registry id
            -- to look bounds, direction, display name and the benchmark's
            -- preferred metric up by. Equal to `metric_key` for every row
            -- that carries no qualifier, which is all but the structured ids
            -- that spell one.
            COALESCE(j.metric_id_effective, j.metric_raw)                                AS metric_base_key,
            j.metric_qualifier                                                           AS metric_qualifier,
            -- The source's own label for this published number. Display and
            -- provenance only: never a join key, never aggregated at page
            -- grain (one renamed metric can carry several source labels).
            COALESCE(
                j.metric_config.additional_details['raw_metric_name'],
                j.metric_config.metric_name,
                j.metric_config.metric_id,
                j.metric_raw
            )                                                                            AS metric_source_label,

            j._cb_parent_benchmark_id                                                   AS parent_benchmark_id,
            j._cm_parent_model_id                                                       AS parent_model_id,
            -- Identity-group root from the registry. The always-present GROUP
            -- key on fact_results is `model_aggregation_key` (above); this
            -- registry passthrough is kept only under the legacy
            -- `root_model_id` alias for back-compat. `model_family_id` is the
            -- registry's STRUCTURAL family-release id (the M3 family walk).
            j._cm_model_group_id                                                        AS root_model_id,
            j._cm_model_family_id                                                       AS model_family_id,
            j._cm_lineage_origin_model_id                                               AS lineage_origin_model_id,

            j._composite_slug                                                           AS composite_slug,
            j._composite_display_name                                                   AS composite_display_name,
            j.source_config                                                             AS source_config,
            -- Composite-partition helpers, consumed (and dropped) by
            -- Stage E's org-partition pass.
            j.org_token,
            j._curated_source_slug,
            j._composite_curated,

            j._benchmark_card_id                                                        AS benchmark_card_id,

            j.model_resolution_strategy, j.benchmark_resolution_strategy,
            j.metric_resolution_strategy, j.org_resolution_strategy,
            j.harness_resolution_strategy,

            -- score (typed STRUCT access; uncertainty paths are NULL-safe in
            -- DuckDB when the parent struct is NULL).
            j.score_details.score                                                       AS score,
            j.score_details.uncertainty.standard_error.value                            AS score_se,
            j.score_details.uncertainty.standard_deviation                              AS score_sd,
            j.score_details.uncertainty.confidence_interval.lower                       AS score_ci_lower,
            j.score_details.uncertainty.confidence_interval.upper                       AS score_ci_upper,
            j.score_details.uncertainty.confidence_interval.confidence_level            AS score_ci_level,
            CAST(j.score_details.uncertainty.num_samples AS INTEGER)                    AS n_samples,
            {stated_items_sql("j.score_details", "j.source_data")},
            CASE
                WHEN j.score_details.details IS NOT NULL
                 AND cardinality(j.score_details.details) > 0
                THEN CAST(to_json(j.score_details.details) AS VARCHAR)
                ELSE NULL
            END                                                                         AS score_details_json,

            -- source / provenance
            -- The submitter's own declaration is the answer. Every EEE record
            -- carries `source_metadata.evaluator_relationship`, and a lab that
            -- submits its own evaluation says `first_party`; overriding that
            -- relabelled every submitter in the corpus as a third party.
            --
            -- Hotfix (mega-aggregators `llm-stats` and `paperswithcode`):
            -- Both scrape a mix of developer blog posts/system cards and
            -- independent third-party leaderboards. Previously `llm-stats`
            -- forced `raw_verified='false' -> 'first_party'` and
            -- `paperswithcode` emitted blanket `third_party`. Derive each row's
            -- relationship from its cited original publisher URL relative to
            -- the model developer (resolution_hotfixes.aggregator_relationship),
            -- falling back to `other` when no original publisher URL exists. Remove once
            -- upstream EEE records carry cited-URL relationships natively.
            --
            -- Hotfix (aiXamine): QCRI's configs declare `first_party` on every
            -- record but score other developers' models, so a row is first
            -- party only when the model's developer is QCRI. Remove when the
            -- upstream adapter emits the relationship per model.
            --
            -- Hotfix (BenchPress): scores labelled `other` take the relationship
            -- of the cited document's publisher (benchpress_relationship.py);
            -- an unknown publisher keeps `other`. Remove when the upstream
            -- adapter derives the relationship from the cited document.
            CASE
                WHEN j.source_config = 'llm-stats'
                THEN COALESCE(
                        aggregator_relationship_udf(
                            j.model_info.developer,
                            j.score_details.details['raw_self_reported_source'],
                            j.score_details.details['source_url'],
                            json_extract_string(j.source_data, '$.url[0]')),
                        'other')
                WHEN j.source_config = 'paperswithcode'
                THEN COALESCE(
                        aggregator_relationship_udf(
                            j.model_info.developer,
                            CASE WHEN j.score_details.details['external'] = 'true'
                                 THEN j.score_details.details['external_source_url']
                                 ELSE j.score_details.details['paper_source_url']
                            END,
                            CASE WHEN j.score_details.details['external'] = 'true'
                                 THEN j.score_details.details['paper_source_url']
                                 ELSE j.score_details.details['external_source_url']
                            END,
                            j.score_details.details['source_url']),
                        'other')
                WHEN j.source_config LIKE 'aixamine%'
                THEN CASE
                        WHEN lower(TRIM(j.model_info.developer)) = 'qcri'
                        THEN 'first_party'
                        ELSE 'third_party'
                     END
                WHEN j.source_config = 'benchpress'
                     AND j.source_metadata.evaluator_relationship = 'other'
                THEN COALESCE(
                        benchpress_relationship_udf(
                            j.model_info.developer,
                            json_extract_string(j.source_data, '$.additional_details.reference_url')),
                        'other')
                ELSE NULLIF(TRIM(j.source_metadata.evaluator_relationship), '')
            END                                                                          AS evaluator_relationship,
            -- Curated provenance flag: was this evaluation submitted by the org
            -- that ran it (vs re-hosted from another leaderboard). Joined from the
            -- vendored lookup on evaluation_id; unmatched rows default to false.
            COALESCE(ev.is_verified_evaluator, FALSE)                                    AS is_verified_evaluator,
            j.source_metadata.source_type                                               AS source_type,
            j.source_metadata.source_organization_url                                   AS source_organization_url,
            j.eval_library.name                                                         AS eval_library_name,
            j.eval_library.version                                                      AS eval_library_version,

            -- metric meta destructured from the resolver UDF struct (see joined CTE).
            -- Layered chain: registry > EEE per-record > heuristic > NULL.
            -- The *_provenance columns surface which step of the chain produced
            -- the value; lets consumers distinguish a real metric_kind='score'
            -- from the catchall and filter rows for registry-side fixes.
            j._meta.metric_kind                                                         AS metric_kind,
            j._meta.metric_unit                                                         AS metric_unit,
            j._meta.lower_is_better                                                     AS lower_is_better,
            -- Which layer decided the direction: `benchmark`, `registry`,
            -- `record` or `default` (higher is better).
            j._meta.lower_is_better_source                                              AS lower_is_better_source,
            j._meta.min_score                                                           AS min_score,
            j._meta.max_score                                                           AS max_score,
            j._meta.metric_kind_provenance                                              AS metric_kind_provenance,
            j._meta.metric_unit_provenance                                              AS metric_unit_provenance,

            -- generation config — typed STRUCT access for scalars; nested
            -- objects (agentic config / eval plan / etc.) emitted as JSON to
            -- match the existing parquet column shape.
            j.generation_config.generation_args.temperature                              AS temperature,
            j.generation_config.generation_args.top_p                                    AS top_p,
            j.generation_config.generation_args.top_k                                    AS top_k,
            CAST(j.generation_config.generation_args.max_tokens AS INTEGER)              AS max_tokens,
            j.generation_config.generation_args.prompt_template                          AS prompt_template,
            j.generation_config.generation_args.reasoning                                AS reasoning,
            CAST(to_json(j.generation_config.generation_args.agentic_eval_config) AS VARCHAR) AS agentic_eval_config,
            CAST(to_json(j.generation_config.generation_args.eval_plan)           AS VARCHAR) AS eval_plan,
            CAST(to_json(j.generation_config.generation_args.eval_limits)         AS VARCHAR) AS eval_limits,
            CAST(to_json(j.generation_config.generation_args.sandbox)             AS VARCHAR) AS sandbox,

            CAST(to_json(j.generation_config.generation_args) AS VARCHAR)                AS generation_args_json,

            CAST(to_json(j.source_metadata.additional_details)   AS VARCHAR) AS source_additional_details,
            CAST(to_json(j.generation_config.additional_details) AS VARCHAR) AS generation_additional_details,
            CAST(to_json(j.metric_config.additional_details)     AS VARCHAR) AS metric_additional_details,

            -- Agent scaffold the run was executed under, when the source
            -- publishes one. Field contract: sources participate by emitting
            -- `model_info.additional_details.agent_name` (terminal_bench_2,
            -- exgentic, cocoabench, researchgym) or `agent_scaffold` (HAL).
            -- Distinct from `harness_raw`/`harness_id` — the scaffold is the
            -- agent loop, not the eval library that ran it.
            COALESCE(
                NULLIF(TRIM(j.model_info.additional_details['agent_name']), ''),
                NULLIF(TRIM(j.model_info.additional_details['agent_scaffold']), '')
            )                                                                            AS agent_scaffold_raw,
            -- The developer the record states for the model, if any.
            NULLIF(TRIM(j.model_info.developer), '')                                    AS model_developer_raw,

            -- upstream EEE record pointer (repo-relative path of the source
            -- JSON this row was exploded from; Stage J builds the HF URL).
            j.source_record_path,

            -- instance pointer, normalised to one repo-relative shape
            -- (see `instance_file_path_sql`); Stage J builds the HF URL.
            {instance_file_path_sql(
                "j.detailed_evaluation_results.file_path", "j.source_record_path"
            )}                                                                           AS instance_file_path,
            j.detailed_evaluation_results.format                                         AS instance_file_format,
            j.detailed_evaluation_results.checksum                                       AS instance_checksum,
            j.detailed_evaluation_results.hash_algorithm                                 AS instance_hash_algorithm,
            CAST(j.detailed_evaluation_results.total_rows AS INTEGER)                    AS instance_rows,

            -- Collection tagging: curated merge folds the raw key
            -- when declared; every row carries a non-NULL collection_id.
            COALESCE(cmm.collection_id, j._collection_raw_key)                           AS collection_id,
            -- Protocol point: canonical sorted-key JSON for
            -- collection-adapter synthetic rows.
            -- An ordinary row whose model name states a reasoning-effort
            -- tier, a thinking-token budget or an evaluation setup is a run
            -- under that condition, in the same canonical form (keys
            -- sorted, absent keys left out).
            COALESCE(cpm.protocol_condition, j.model_protocol_condition)                 AS protocol_condition,

            -- LLM-judge identity for this published number (D2): canonical
            -- JSON with a fixed key order and the judge list sorted and
            -- de-duplicated. NULL means "undisclosed", never "no judge".
            -- Source 1 (typed llm_scoring) outranks source 2
            -- (metric_models_json). Orthogonal to protocol_condition.
            CASE
                WHEN len(COALESCE(j._judges_typed, j._judges_fallback)) > 0
                THEN CAST(to_json({{
                    'judges': COALESCE(j._judges_typed, j._judges_fallback),
                    'label':  metric_source_label
                }}) AS VARCHAR)
                ELSE NULL
            END                                                                          AS judge_condition,


            -- Scale-classifier inputs; dropped from the emitted table below.
            j._eff_min_score,
            j._eff_max_score,
            j._rec_min_score,
            j._rec_max_score,
            j._scale_factor,
            j._scale_offset
        FROM judged j
        LEFT JOIN is_verified_evaluator ev ON ev.evaluation_id = j.evaluation_id
        LEFT JOIN collection_merge_map cmm ON cmm.raw_key = j._collection_raw_key
        LEFT JOIN collection_protocol_map cpm
               ON cpm.evaluation_id = j.evaluation_id
              AND cpm.result_idx    = j.result_idx
        ),
        part_splits AS (
            -- The split a record's rows state for one benchmark: the
            -- record's own evidence about which split the run scored. The
            -- split is a property of the RUN, and one record on one
            -- benchmark is one run: Apertus stamps all 171 MMLU subject rows
            -- `validation` and leaves the three extraction totals and the
            -- twelve category rollups bare, and the same run produced all of
            -- them. Rows that resolved to a registry slice child count as
            -- parts of the parent (`_split_evidence_sql`), so a suite total
            -- beside its children's rows reads their split as well.
            {_part_splits_sql("flat")}
        ),
        flat_split AS (
            -- A row that states no split inherits the one split its record's
            -- rows on that benchmark agree on — the bare total from its
            -- parts, a bare group rollup from its siblings. Rows that
            -- disagree, or rows that state nothing, leave it unspecified
            -- (NULL); the disagreeing records are named in the log
            -- (`_log_split_inheritance`). A stated split is never
            -- overridden. `split_source` records which happened.
            SELECT f.* REPLACE (
                CASE WHEN f.split IS NULL AND ps._n_part_splits = 1
                     THEN ps._part_split
                     ELSE f.split
                END AS split
            ),
            CASE WHEN f.split IS NOT NULL THEN 'stated'
                 WHEN ps._n_part_splits = 1 THEN 'inherited'
            END AS split_source
            FROM flat f
            LEFT JOIN part_splits ps
              ON ps.evaluation_id      IS NOT DISTINCT FROM f.evaluation_id
             AND ps.source_record_path IS NOT DISTINCT FROM f.source_record_path
             AND ps.benchmark_key      IS NOT DISTINCT FROM f.benchmark_key
        )
        SELECT * FROM flat_split
    )"""
    scale_body = """(
        WITH scale_grp AS (
            -- Scale-suspect detection is per (source, benchmark, renamed
            -- metric) GROUP; the group max is what tells a percent-scaled
            -- publication apart from genuine fractions. Answer-feedback rows
            -- are excluded from the max so an assisted run can't flip scale
            -- detection for the pool.
            --
            -- On the BASE metric, not the variant-qualified key: a publisher
            -- reports every variant of one metric on one scale, and splitting
            -- the group by variant hides the evidence. SQuAD's no-answer arms
            -- are genuinely 0.0, and alone in a group of their own they read
            -- as fractions while the answerable arms at 44-64 read as
            -- percents.
            --
            -- The group max is a GROUP BY over the narrow keys joined back,
            -- not a window over the wide rows: the window would hold every
            -- column of every row at once, and the rows are built one
            -- source-config batch at a time (see `materialise_in_batches`).
            SELECT sp.*, g._grp_max
            FROM _staging_pre sp
            LEFT JOIN _scale_grp_max g
              ON g.composite_slug   IS NOT DISTINCT FROM sp.composite_slug
             AND g.benchmark_key    IS NOT DISTINCT FROM sp.benchmark_key
             AND g.metric_base_key  IS NOT DISTINCT FROM sp.metric_base_key
            WHERE __BATCH_PRED__
        ),
        scale_class AS (
            -- Canonical-scale classification, on facts so every later stage
            -- (comparability grouping included) reads one already-canonical
            -- number. Magnitude decides first: the group max says whether a
            -- source publishes percents or fractions, and a row converts only
            -- where its own value is unambiguous.
            --
            -- Magnitude cannot read a small percent. A percent group holds
            -- 0.833 (2 of 240 AIME attempts), 1.0 or 0 next to 99.583, and
            -- under [0,100] bounds a weak model's whole group can stay under
            -- 1.5. Where the record declares its range as [0, 100], that
            -- declaration decides these two cases: every row of a percent
            -- group divides by 100, and a [0,100]-bounded group of small
            -- values stays as published.
            --
            -- A [0,1]-bounded group whose values all stay at or under 1.5
            -- keeps the magnitude reading whatever the record declares:
            -- aggregator records state a [0, 100] benchmark range over
            -- scores they publish as fractions, and nothing in such a group
            -- shows a percent. Outside the declared cases the 1-1.5 band
            -- under [0,1] bounds is ambiguous and flagged, never guessed.
            SELECT *,
                CASE
                    WHEN score IS NULL THEN NULL
                    -- curated affine conversion from the registry's rename
                    -- rule: a known fact, never detected, and range-checked on
                    -- the affine RESULT rather than the multiplied score. The
                    -- registry contract allows either half alone, so a rule
                    -- with an offset and no factor is an identity-factor shift.
                    WHEN _scale_factor IS NOT NULL OR _scale_offset IS NOT NULL THEN
                        CASE
                            WHEN _eff_min_score IS NULL OR _eff_max_score IS NULL
                                THEN 'curated'
                            WHEN score * COALESCE(_scale_factor, 1)
                                 + COALESCE(_scale_offset, 0)
                                 BETWEEN _eff_min_score AND _eff_max_score
                                THEN 'curated'
                            ELSE 'flagged'
                        END
                    WHEN _eff_min_score IS NULL OR _eff_max_score IS NULL
                        THEN 'no_bounds'
                    -- fraction-bounded metric, percent-looking group
                    WHEN _eff_max_score <= 1.5 AND _grp_max > 1.5 THEN
                        CASE
                            WHEN _rec_min_score = 0 AND _rec_max_score = 100 THEN
                                CASE WHEN score / 100.0 BETWEEN _eff_min_score AND _eff_max_score
                                     THEN 'div100' ELSE 'flagged' END
                            WHEN score > 1.5
                             AND score / 100.0
                                 BETWEEN _eff_min_score AND _eff_max_score
                                THEN 'div100'
                            WHEN score
                                 BETWEEN _eff_min_score AND _eff_max_score
                                THEN 'none'
                            ELSE 'flagged'
                        END
                    -- percent-bounded metric, small values the record
                    -- declares as percents
                    WHEN _eff_min_score = 0 AND _eff_max_score = 100
                     AND _grp_max <= 1.5
                     AND _rec_min_score = 0 AND _rec_max_score = 100 THEN
                        CASE WHEN score BETWEEN 0 AND 100 THEN 'none' ELSE 'flagged' END
                    -- percent-bounded metric, whole group reported as fractions
                    WHEN _eff_min_score = 0 AND _eff_max_score = 100
                     AND _grp_max <= 1.0 THEN
                        CASE
                            WHEN score BETWEEN 0 AND 1.0 THEN 'mul100'
                            ELSE 'flagged'
                        END
                    -- percent-bounded group topping out in (1, 1.5]:
                    -- ambiguous fractions-vs-tiny-percents — never guess
                    WHEN _eff_min_score = 0 AND _eff_max_score = 100
                     AND _grp_max <= 1.5 THEN 'flagged'
                    WHEN score BETWEEN _eff_min_score AND _eff_max_score
                        THEN 'none'
                    ELSE 'flagged'
                END AS scale_conversion
            FROM scale_grp
        ),
        scale_applied AS (
            -- One affine pair per row drives score AND uncertainty:
            -- score/CI endpoints take factor+offset, SE and SD take the
            -- magnitude of the factor only, sample size is untouched.
            -- 'flagged' gets no pair, so every canonical value is NULL.
            SELECT *,
                CASE scale_conversion
                    WHEN 'div100'    THEN 0.01
                    WHEN 'mul100'    THEN 100.0
                    WHEN 'curated'   THEN COALESCE(_scale_factor, 1.0)
                    WHEN 'none'      THEN 1.0
                    WHEN 'no_bounds' THEN 1.0
                    ELSE NULL
                END AS _scale_mult,
                CASE scale_conversion
                    WHEN 'curated' THEN COALESCE(_scale_offset, 0)
                    WHEN 'div100'  THEN 0.0
                    WHEN 'mul100'  THEN 0.0
                    WHEN 'none'    THEN 0.0
                    WHEN 'no_bounds' THEN 0.0
                    ELSE NULL
                END AS _scale_off
            FROM scale_class
        )
        SELECT * EXCLUDE (
            _eff_min_score, _eff_max_score, _rec_min_score, _rec_max_score,
            _scale_factor, _scale_offset, _grp_max, _scale_mult, _scale_off
        ),
            score          * _scale_mult + _scale_off AS score_canonical,
            score_se       * abs(_scale_mult)         AS score_se_canonical,
            score_sd       * abs(_scale_mult)         AS score_sd_canonical,
            score_ci_lower * _scale_mult + _scale_off AS score_ci_lower_canonical,
            score_ci_upper * _scale_mult + _scale_off AS score_ci_upper_canonical
        FROM scale_applied
    )"""
    # Row-local flatten per source-config batch, then the one cross-record
    # input (the scale group max) on narrow keys, then the scale pass per
    # batch again. Each statement's working set is a batch of wide rows.
    pre_cols = explicit_projection_sql(con, staging_body.replace("__BATCH_PRED__", "FALSE"))
    materialise_in_batches(
        con, "_staging_pre",
        lambda pred: f"SELECT {pre_cols} FROM {staging_body.replace('__BATCH_PRED__', pred)}",
        source_table="results_resolved", key_col="source_record_path",
        source_alias="rr0",
    )
    con.execute(
        f"""
        CREATE TEMP TABLE _scale_grp_max AS
        SELECT composite_slug, benchmark_key, metric_base_key,
               MAX(score) FILTER (
                   WHERE {protocol_exclusion_sql("protocol_condition")}
               ) AS _grp_max
        FROM _staging_pre
        GROUP BY composite_slug, benchmark_key, metric_base_key
        """
    )
    staging_cols = explicit_projection_sql(con, scale_body.replace("__BATCH_PRED__", "FALSE"))
    materialise_in_batches(
        con, "fact_results_staging",
        lambda pred: f"SELECT {staging_cols} FROM {scale_body.replace('__BATCH_PRED__', pred)}",
        source_table="_staging_pre", key_col="source_record_path",
        source_alias="sp",
    )
    con.execute("DROP TABLE _staging_pre")
    con.execute("DROP TABLE _scale_grp_max")

    _log_malformed_metric_models(con)
    _log_split_inheritance(con)
    _log_flat_exact_wholes(con)

    _build_collection_keys(
        con,
        collection_raw_key,
        strict_collections,
        include_private,
        allow_zero_private_members,
    )


def _log_flat_exact_wholes(con, top_n: int = 20) -> None:
    """Account for the flat-name rule in `resolve_benchmark_observation_role`:
    how many facts per source are `whole` on the strength of a byte-exact
    alias rather than a structured match, and — the guard — every (source,
    benchmark) whose cells hold two or more DISTINCT such spellings. Two exact
    spellings of the whole benchmark inside one (model, metric) cell are
    either a real re-spelling of the total or a category alias the registry
    still points at the parent instead of a child; the line exists so a
    reader can tell which."""
    rows = con.execute(
        """
        SELECT source_config, COUNT(*) AS n_facts,
               COUNT(DISTINCT benchmark_key) AS n_benchmarks
        FROM fact_results_staging
        WHERE observation_role = 'whole'
          AND benchmark_resolution_strategy = 'exact'
        GROUP BY 1 ORDER BY n_facts DESC, 1
        """
    ).fetchall()
    if not rows:
        return
    log.info(
        "stage D: %d flat-name fact(s) across %d source(s) are whole on a "
        "byte-exact alias of their benchmark",
        sum(r[1] for r in rows), len(rows),
    )
    for source_config, n_facts, n_benchmarks in rows[:top_n]:
        log.info("  flat exact whole: %s — %d fact(s), %d benchmark(s)",
                 source_config, n_facts, n_benchmarks)
    if len(rows) > top_n:
        log.info("  ... and %d more source(s)", len(rows) - top_n)
    multi = con.execute(
        """
        SELECT source_config, benchmark_key,
               COUNT(*) AS n_cells,
               MAX(n_spellings) AS max_spellings,
               arg_max(spellings, n_spellings) AS example
        FROM (
            SELECT source_config, benchmark_key, model_aggregation_key,
                   metric_key, protocol_condition, judge_condition, split,
                   COUNT(DISTINCT benchmark_raw) AS n_spellings,
                   list_sort(list_distinct(list(benchmark_raw))) AS spellings
            FROM fact_results_staging
            WHERE observation_role = 'whole'
              AND benchmark_resolution_strategy = 'exact'
            GROUP BY ALL
        )
        WHERE n_spellings > 1
        GROUP BY 1, 2
        ORDER BY n_cells DESC, 1, 2
        """
    ).fetchall()
    if not multi:
        return
    log.warning(
        "stage D: %d (source, benchmark) group(s) have cells holding 2+ "
        "distinct flat exact-alias spellings classified whole — a leftover "
        "category alias on the parent looks exactly like this",
        len(multi),
    )
    for source_config, benchmark_key, n_cells, max_spellings, example in multi[:top_n]:
        log.warning(
            "  multi-spelling whole: %s / %s — %d cell(s), up to %d "
            "spellings, e.g. %s",
            source_config, benchmark_key, n_cells, max_spellings,
            list(example)[:6],
        )
    if len(multi) > top_n:
        log.warning("  ... and %d more group(s)", len(multi) - top_n)


def _split_evidence_sql(src: str) -> str:
    """The rows of `src` that observed a benchmark or a part of it, keyed by
    that benchmark: every row keyed by its own benchmark (the total, the
    subject rows, the group rollups of one run), and rows that resolved to a
    registry slice child keyed a second time by the child's parent (a fact in
    a child's cell is a part of the parent, which is how TruthfulQA-
    multilingual's 31 language rows relate to its total). `split` is carried
    as stated, NULLs included, so a caller can tell "rows that disagree" from
    "rows that say nothing"."""
    return f"""
            SELECT evaluation_id, source_record_path,
                   benchmark_key AS total_benchmark_key, split, is_part
            FROM {src}
            UNION ALL
            SELECT evaluation_id, source_record_path,
                   parent_benchmark_id AS total_benchmark_key, split, TRUE
            FROM {src}
            WHERE parent_benchmark_id IS NOT NULL
              AND parent_benchmark_id <> benchmark_key"""


def _part_splits_sql(src: str) -> str:
    """Per (record, benchmark): how many distinct splits the record's rows on
    that benchmark state, and the one split when they agree. The `flat_split`
    CTE in Stage D reads `_n_part_splits = 1` as "a bare row inherits
    `_part_split`". `_n_parts` counts the rows that are parts, so a caller
    can tell a record with parts that say nothing from one with no parts."""
    return f"""
            SELECT evaluation_id, source_record_path,
                   total_benchmark_key AS benchmark_key,
                   CAST(COUNT(DISTINCT split) FILTER (WHERE split IS NOT NULL)
                        AS INTEGER)                                AS _n_part_splits,
                   CAST(COUNT(*) FILTER (WHERE is_part) AS INTEGER) AS _n_parts,
                   MAX(split)                                       AS _part_split
            FROM ({_split_evidence_sql(src)})
            GROUP BY 1, 2, 3"""


def _log_split_inheritance(con, top_n: int = 50) -> None:
    """Account for the split-inheritance rule in `flat_split`.

    One INFO line for how many rows took their split from the rest of their
    record; one INFO line per record whose rows DISAGREE about the split (its
    bare rows stay unspecified, and a reader should know which record to
    look at); one summary line for records whose bare rows sit beside part
    rows that state no split at all, which is the corpus norm and not worth
    a line each."""
    n_inherited, n_records = con.execute(
        """
        SELECT COUNT(*),
               COUNT(DISTINCT struct_pack(e := evaluation_id,
                                          p := source_record_path,
                                          b := benchmark_key))
        FROM fact_results_staging
        WHERE split_source = 'inherited'
        """
    ).fetchone()
    if n_inherited:
        log.info(
            "stage D: %d row(s) across %d record(s) inherited the split the "
            "rest of their record states for the benchmark",
            n_inherited, n_records,
        )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _split_bare_totals AS
        SELECT t.evaluation_id, t.benchmark_key, t.n_bare,
               ps._n_part_splits, ps._n_parts,
               list_sort(list_distinct(ev.splits)) AS part_splits
        FROM (
            SELECT evaluation_id, source_record_path, benchmark_key,
                   CAST(COUNT(*) AS INTEGER) AS n_bare
            FROM fact_results_staging
            WHERE split IS NULL
            GROUP BY 1, 2, 3
        ) t
        JOIN ({_part_splits_sql("fact_results_staging")}) ps
          ON ps.evaluation_id      IS NOT DISTINCT FROM t.evaluation_id
         AND ps.source_record_path IS NOT DISTINCT FROM t.source_record_path
         AND ps.benchmark_key      IS NOT DISTINCT FROM t.benchmark_key
        JOIN (
            SELECT evaluation_id, source_record_path, total_benchmark_key,
                   list(split) FILTER (WHERE split IS NOT NULL) AS splits
            FROM ({_split_evidence_sql("fact_results_staging")})
            GROUP BY 1, 2, 3
        ) ev
          ON ev.evaluation_id       IS NOT DISTINCT FROM t.evaluation_id
         AND ev.source_record_path  IS NOT DISTINCT FROM t.source_record_path
         AND ev.total_benchmark_key IS NOT DISTINCT FROM t.benchmark_key
        """
    )
    disagree = con.execute(
        "SELECT evaluation_id, benchmark_key, part_splits, n_bare "
        "FROM _split_bare_totals WHERE _n_part_splits > 1 ORDER BY 1, 2"
    ).fetchall()
    for evaluation_id, benchmark_key, part_splits, n_bare in disagree[:top_n]:
        log.info(
            "stage D: record %s / %s: rows disagree on the split %s; "
            "%d row(s) left with split unspecified",
            evaluation_id, benchmark_key, list(part_splits), n_bare,
        )
    if len(disagree) > top_n:
        log.info("stage D: ... and %d more record(s) with disagreeing "
                 "splits", len(disagree) - top_n)
    n_no_evidence = con.execute(
        "SELECT COUNT(*) FROM _split_bare_totals "
        "WHERE _n_part_splits = 0 AND _n_parts > 0"
    ).fetchone()[0]
    if n_no_evidence:
        log.info(
            "stage D: %d record(s) have bare rows beside part rows that "
            "state no split; those rows stay unspecified", n_no_evidence,
        )
    con.execute("DROP TABLE _split_bare_totals")


def _judge_gate_sql(flag: str, preferred_metric: str,
                    metric_effective: str, metric_id: str) -> str:
    """The source-2 judge gate: a row is eligible only when its effective
    metric IS the benchmark's preferred metric and the registry marks that
    metric LLM-judged. Shared by the extraction CTE and the malformed-JSON
    diagnostic so the count always describes the rows extraction looked at."""
    return (f"({flag} IS TRUE AND "
            f"COALESCE({metric_effective}, {metric_id}) = {preferred_metric})")


def _log_malformed_metric_models(con) -> None:
    """Count the judge-condition fallback rows whose `metric_models_json`
    isn't a JSON array. Those rows get a NULL judge condition rather than
    aborting the run, so the count is the only signal an upstream source has
    started emitting a shape we can't read."""
    models_json = "rr.metric_config.additional_details['metric_models_json']"
    n = con.execute(
        f"""
        SELECT COUNT(*)
        FROM results_resolved rr
        JOIN canonical_benchmarks cb ON cb.id = rr.benchmark_id
        WHERE {_judge_gate_sql("cb.preferred_metric_llm_judged",
                               "cb.preferred_metric_id",
                               "rr.metric_id_effective", "rr.metric_id")}
          AND {models_json} IS NOT NULL
          AND NOT COALESCE({json_array_guard_sql(models_json)}, FALSE)
        """
    ).fetchone()[0]
    if n:
        log.warning(
            "stage D: %d row(s) carry a malformed metric_models_json on a "
            "judged preferred metric; judge_condition left NULL for those "
            "rows", n,
        )


def _build_collection_keys(
    con, collection_raw_key: str, strict_collections: bool,
    include_private: bool = False,
    allow_zero_private_members: bool = False,
) -> None:
    """Materialise `collection_keys` — one row per observed raw collection
    key with its post-merge collection_id, a representative source_name
    (stub display names, a standing decision), and a record count. Feeds the
    collections.json sidecar and the curated-match assertion.

    Observation universe is RECORD grain (`eee_raw`), not the exploded
    grain: collection membership is a record-level property, and
    sample-carrier records (no evaluation_results — e.g. the one
    Initiative-spelled AISI record) never produce exploded rows but must
    still count as observing their raw key.

    A processed private extract can be applied before its public members are
    available. In that transition state, members are observed through their
    synthetic rows, one per member evaluation_id.
    """
    con.execute(
        f"""
        CREATE TABLE collection_keys AS
        WITH records AS (
            SELECT source_metadata, eval_library, source_config
            FROM eee_raw
            UNION ALL
            SELECT source_metadata, eval_library, source_config
            FROM results_exploded
            WHERE evaluation_id IN (SELECT evaluation_id FROM collection_member_ids)
              AND evaluation_id NOT IN
                  (SELECT evaluation_id FROM eee_raw WHERE evaluation_id IS NOT NULL)
            QUALIFY row_number() OVER (
                PARTITION BY evaluation_id ORDER BY result_idx
            ) = 1
        ),
        keyed AS (
            SELECT
                {collection_raw_key}                     AS raw_key,
                COALESCE(rr.source_metadata.source_name,
                         rr.source_config)               AS src_name
            FROM records rr
        ),
        name_pick AS (
            -- Most-frequent source_name per raw key, tie-broken
            -- lexicographically, so stub display names are byte-stable.
            SELECT raw_key, src_name
            FROM (
                SELECT raw_key, src_name,
                       ROW_NUMBER() OVER (
                           PARTITION BY raw_key
                           ORDER BY COUNT(*) DESC, src_name ASC
                       ) AS _rk
                FROM keyed
                WHERE src_name IS NOT NULL
                GROUP BY raw_key, src_name
            )
            WHERE _rk = 1
        )
        SELECT
            k.raw_key,
            COALESCE(m.collection_id, k.raw_key) AS collection_id,
            np.src_name                          AS display_source_name,
            COUNT(*)                             AS n_rows
        FROM keyed k
        LEFT JOIN collection_merge_map m ON m.raw_key = k.raw_key
        LEFT JOIN name_pick np           ON np.raw_key = k.raw_key
        GROUP BY 1, 2, 3
        """
    )
    active = collections_src.active_collections(
        include_private,
        allow_zero_private_members=allow_zero_private_members,
    )
    collections_src.validate_curated_organizations(
        con,
        active.curated,
        observed={
            r[0] for r in con.execute(
                "SELECT DISTINCT collection_id FROM collection_keys"
            ).fetchall()
        },
    )
    collections_src.assert_curated_keys_observed(
        con,
        active.curated,
        strict=strict_collections,
        optional=active.optional_curated,
    )


# ---------------------------------------------------------------------------
# Stage E — per-row signals (pass 1)
# ---------------------------------------------------------------------------


_SENTINEL_DROP_PREDICATE = """
    score = -1.0
    AND (
        -- (1) Declared scale excludes -1 explicitly: proportion/percent
        --     metrics or anything with a non-negative min_score.
        (metric_unit IS NOT NULL AND metric_unit IN ('proportion', 'percent'))
        OR (min_score IS NOT NULL AND -1.0 < min_score)
        -- (2) Inference fallback: when the metric still has NULL meta on
        --     this row (registry hadn't backfilled metric_unit yet AND
        --     the EEE per-record fields didn't carry it), look for
        --     siblings of the same canonical metric on the same
        --     benchmark that score in [0, 1] — strong indicator the
        --     metric is a proportion. Without this, HELM `-1` rows on
        --     accuracy-shaped metrics with sparse meta survive Stage E
        --     and poison divergence/avg_score downstream.
        OR (
            metric_unit IS NULL
            AND min_score IS NULL
            AND EXISTS (
                SELECT 1 FROM fact_results_staging sib
                WHERE sib.benchmark_key = fact_results_staging.benchmark_key
                  AND sib.metric_key   = fact_results_staging.metric_key
                  AND sib.score IS NOT NULL
                  AND sib.score >= 0.0
                  AND sib.score <= 1.0
            )
        )
    )
"""


def stage_e_per_row_signals(
    con,
    *,
    strict_composites: bool = False,
    exempt_composites: frozenset[str] = frozenset(),
) -> StageEStats:
    """Compute per-row signals + apply drop policies, in this order:

    1. **No-score drop** — `score IS NULL`. The row carries no measurement.
    2. **Sentinel drop** — `score = -1` on a metric whose declared scale
       (`metric_unit ∈ {proportion, percent}` or `min_score > -1`)
       excludes it. HELM emits `-1` as "evaluation failed / not scored";
       without this filter the negative sentinel poisons divergence +
       comparability aggregations. Rows whose declared scale could
       legitimately include `-1` (e.g. a delta or correlation metric)
       pass through untouched.
    3. **fact_id dedup** — multiple records may collide on
       `(snapshot_id, fact_id)`. Only the latest retrieval stays; within
       it, rows with the same observation key collapse to one and rows
       that differ are all kept, each under its own derived `fact_id`.
    4. **observation-content dedup** — a source may emit a fresh record id
       for the same observation on every scrape.  Collapse only rows whose
       source/reporter, raw model, benchmark/metric identity, value,
       evaluation conditions, stated evaluation time, uncertainty and sample
       size all match.  Retrieval and record bookkeeping are deliberately not
       part of this identity.  As above, keep the latest retrieval and use a
       total deterministic tie-break.  Both passes record their decision
       per row, and `stage_e_dedup_stats` aggregates those decisions per
       source_config (see `read_stage_e_dedup_stats`).
    5. **supersession by a later cron run** — a cron record is one scheduled
       pull of a live source (`type_of_addition: cron`, one run per
       `cron_run_url`). When a later run states a slot again (see
       `_SUPERSESSION_SLOT_EXCLUDES`), the rows earlier runs or earlier
       uploads gave for it are superseded: the source now says something
       else, and pooling the two would show neither. Rows of one run all
       stay, so reruns the source lists side by side still pool. A slot
       that any run states through more than one record is left alone: the
       cron publishes only records whose content changed, so a run that
       restates one of them says nothing about the other. A slot no later
       run states is never touched, and a non-cron row never supersedes.

    Per-row signals computed: provenance source-type collapse, variant_key, score_scale_anomaly, reporting completeness.
    Completeness is per-row (3 of the 28 fields are EEE source_metadata
    that vary across reports). Rows with identical completeness inputs share
    one UDF result.

    After the drops, the composite org-partition pass re-keys multi-org
    configs over the surviving-row population (see
    `_apply_composite_partitions`); `strict_composites` mirrors Stage D's
    collections strictness (hard curated-member guards only on full runs).
    `exempt_composites` skips that guard for composites whose only
    producer is a private source that is switched off this run.
    """
    staging_cols = {
        r[1] for r in con.execute(
            "PRAGMA table_info('fact_results_staging')"
        ).fetchall()
    }
    if "org_token" not in staging_cols:
        raise RuntimeError(
            "fact_results_staging lacks the composite-partition columns "
            "(org_token / _curated_source_slug / _composite_curated) — it was "
            "restored from a cache written before the composite-partition "
            "schema. Re-run with --from-stage D (or A) to rebuild it."
        )
    n_cards = udfs.set_card_registry(con)
    log.info("  card registry: %d benchmark card(s)", n_cards)
    pre = con.execute("SELECT count(*) FROM fact_results_staging").fetchone()[0]
    n_dropped_no_score = con.execute(
        "SELECT count(*) FROM fact_results_staging WHERE score IS NULL"
    ).fetchone()[0]
    n_dropped_sentinel = con.execute(
        f"SELECT count(*) FROM fact_results_staging "
        f"WHERE score IS NOT NULL AND ({_SENTINEL_DROP_PREDICATE})"
    ).fetchone()[0]
    # Per-row signals (Python UDFs over wide rows) run one source-config
    # batch at a time; the two dedup decisions run over a narrow projection
    # keyed by rowid; the survivors are then copied out per batch again.
    con.execute(f"""
        CREATE TEMP TABLE _completeness_map AS
        WITH inputs AS MATERIALIZED (
            SELECT DISTINCT benchmark_id, source_type, org_raw, evaluator_relationship
            FROM fact_results_staging
            WHERE score IS NOT NULL AND NOT ({_SENTINEL_DROP_PREDICATE})
        )
        SELECT *, compute_completeness_by_benchmark_udf(
            benchmark_id, source_type, org_raw, evaluator_relationship, NULL, NULL
        ) AS completeness
        FROM inputs
    """)
    signaled_body = f"""(
        WITH base AS (
            SELECT
                *,
                temperature           IS NOT NULL  AS has_temperature,
                top_p                 IS NOT NULL  AS has_top_p,
                top_k                 IS NOT NULL  AS has_top_k,
                max_tokens            IS NOT NULL  AS has_max_tokens,
                prompt_template       IS NOT NULL  AS has_prompt_template,
                eval_plan             IS NOT NULL  AS has_eval_plan,
                eval_limits           IS NOT NULL  AS has_eval_limits,
                agentic_eval_config   IS NOT NULL  AS has_agentic_eval_config,
                -- reserved EvalCards fields (registry doesn't carry them today;
                -- defined here so completeness UDF and final fact_results column
                -- read the same source)
                CAST(NULL AS VARCHAR) AS lifecycle_status,
                CAST(NULL AS VARCHAR) AS preregistration_url
            FROM fact_results_staging
            WHERE score IS NOT NULL
              AND NOT ({_SENTINEL_DROP_PREDICATE})
              AND __BATCH_PRED__
        ),
        scored AS (
            SELECT base.*, cm.completeness AS _completeness
            FROM base JOIN _completeness_map cm
              ON cm.benchmark_id IS NOT DISTINCT FROM base.benchmark_id
             AND cm.source_type IS NOT DISTINCT FROM base.source_type
             AND cm.org_raw IS NOT DISTINCT FROM base.org_raw
             AND cm.evaluator_relationship IS NOT DISTINCT FROM base.evaluator_relationship
        ),
        signaled AS (
            SELECT
                *,
                COALESCE(
                    CASE WHEN evaluator_relationship = 'other' THEN 'unspecified'
                         ELSE evaluator_relationship
                    END, 'unspecified'
                ) AS provenance_source_type,

                variant_key_udf(generation_args_json) AS variant_key,

                -- score_scale_anomaly: row claims a score that contradicts the
            -- metric's declared range. Two cases, OR-ed together:
            --   (1) metric_unit='proportion' but score ∉ [0,1]
            --       (handles registry-missing min/max for proportion metrics).
            --   (2) min_score/max_score declared and score falls outside.
            -- Both clauses are NULL-safe — a NULL declared bound or unit
            -- contributes FALSE, not NULL.
            (
                (metric_unit IS NOT NULL AND metric_unit = 'proportion'
                 AND (score < 0 OR score > 1))
                OR (min_score IS NOT NULL AND score < min_score)
                OR (max_score IS NOT NULL AND score > max_score)
            ) AS score_scale_anomaly,

                -- reporting completeness destructured from the `scored` CTE
                _completeness.completeness_score                   AS completeness_score,
                _completeness.total_fields_evaluated               AS completeness_total_fields_evaluated,
                _completeness.populated_count                      AS completeness_populated_count,
                _completeness.missing_required_fields              AS completeness_missing_required_fields,
                _completeness.partial_fields                       AS completeness_partial_fields
            FROM scored
        )
        SELECT * FROM signaled
    )"""
    signaled_cols = explicit_projection_sql(
        con, signaled_body.replace("__BATCH_PRED__", "FALSE")
    )
    materialise_in_batches(
        con, "_signaled_rows",
        lambda pred: f"SELECT {signaled_cols} FROM {signaled_body.replace('__BATCH_PRED__', pred)}",
        source_table="fact_results_staging", key_col="source_record_path",
    )
    con.execute(
        f"""
        CREATE TEMP TABLE _e_decisions AS
        WITH _e_narrow AS (
            SELECT rowid AS _rid,
                   -- retrieved_timestamp is a VARCHAR holding either epoch
                   -- seconds or ISO-8601; text order would rank every ISO
                   -- string above every epoch string, so both passes order
                   -- on the parsed instant and keep the raw string as the
                   -- next key so unparseable values still order totally.
                   {retrieved_instant_sql("retrieved_timestamp")} AS _retrieved_at,
                   fact_id, retrieved_timestamp, evaluation_id,
                   evaluation_result_id, source_record_path,
                   source_config, org_raw, evaluator_relationship, source_type,
                   model_raw, inference_platform, evaluation_name,
                   benchmark_raw, benchmark_id, benchmark_subset, slice_key,
                   slice_name, aggregate_level, observation_role, collection_id,
                   metric_raw, metric_id, metric_key, metric_qualifier, split,
                   score, n_samples, evaluation_timestamp,
                   generation_args_json, generation_additional_details,
                   agent_scaffold_raw, harness_raw, harness_id,
                   eval_library_name, eval_library_version,
                   protocol_condition, judge_condition,
                   instance_checksum, instance_hash_algorithm, instance_rows,
                   -- The scheduled pull a cron record came from: its
                   -- workflow run, else its adapter and run date (two
                   -- same-day runs without a URL count as one). NULL for
                   -- every record not written by the cron.
                   CASE WHEN json_extract_string(source_additional_details,
                                                 '$.type_of_addition') = 'cron'
                        THEN COALESCE(
                            json_extract_string(source_additional_details,
                                                '$.cron_run_url'),
                            json_extract_string(source_additional_details,
                                                '$.cron_adapter') || ' '
                            || json_extract_string(source_additional_details,
                                                   '$.cron_run_date'))
                   END AS _cron_run
            FROM _signaled_rows
        ),
        latest_retrieval AS (
            -- fact_id is sha256(evaluation_id:result_idx), and EEE writes
            -- evaluation_id as <source>/<model slug>/<retrieved_timestamp>.
            -- Rows sharing a fact_id are therefore one of two things:
            --   * one record scraped again, which states a later
            --     retrieval; the latest retrieval supersedes the rest;
            --   * distinct records of one retrieval whose slug leaves out
            --     what tells them apart (LiveBench reasoning effort,
            --     HF-OpenLLM precision, a result set split over two files).
            -- Only the rows of the latest retrieval stay candidates.
            -- NULL fact_ids cannot collide and are always candidates.
            SELECT *,
                fact_id IS NULL OR RANK() OVER (
                    PARTITION BY fact_id
                    ORDER BY _retrieved_at DESC NULLS LAST,
                             retrieved_timestamp DESC NULLS LAST
                ) = 1 AS _in_latest_retrieval,
                {_observation_key_sql()} AS _observation_key,
                -- Only a row whose fact_id repeats is ever compared on this
                -- key; a row alone under its fact_id is alone in its
                -- partition below whatever the key says, so it carries NULL
                -- and the second struct is not built for it.
                CASE WHEN fact_id IS NOT NULL
                          AND COUNT(*) OVER (PARTITION BY fact_id) > 1
                     THEN {_observation_key_sql(exclude=_SOURCE_CONFIG_ONLY_EXCLUDES)}
                END AS _record_key
            FROM _e_narrow
        ),
        fact_id_ranked AS (
            -- Among the candidates of one fact_id, rows with the same
            -- observation key are one record uploaded twice and one is
            -- kept; rows that differ are distinct results and all are
            -- kept. The key leaves out source_config here: one record
            -- ingested under two configs is still one record.
            -- source_record_path is unique per EEE record file, so
            -- it completes the total order and the pick is byte-stable.
            SELECT *,
                CASE WHEN fact_id IS NULL THEN TRUE
                     WHEN NOT _in_latest_retrieval THEN FALSE
                     ELSE ROW_NUMBER() OVER (
                         PARTITION BY fact_id, _in_latest_retrieval,
                                      _record_key
                         ORDER BY evaluation_id DESC,
                                  evaluation_result_id DESC,
                                  source_record_path DESC
                     ) = 1
                END AS kept_by_fact_id_pass
            FROM latest_retrieval
        ),
        content_keyed AS (
            -- Carries the struct and three hashes rather than every raw
            -- key column. The hashes are diagnostics for the residual
            -- counts; the pass itself partitions on the exact struct.
            SELECT _rid, source_config, _retrieved_at, retrieved_timestamp,
                   evaluation_id, evaluation_result_id, source_record_path,
                   fact_id, kept_by_fact_id_pass, _observation_key,
                   _cron_run,
                   {_observation_key_sql(exclude=_SUPERSESSION_SLOT_EXCLUDES)}
                       AS _slot_key,
                   hash({_observation_key_sql(exclude=_TIMESTAMP_ONLY_EXCLUDES)})
                       AS hash_no_timestamp,
                   hash({_observation_key_sql(exclude=_GENERATION_ARGS_ONLY_EXCLUDES)})
                       AS hash_no_generation_args,
                   hash({_observation_key_sql(exclude=_TIMESTAMP_AND_GENERATION_ARGS_EXCLUDES)})
                       AS hash_no_both
            FROM fact_id_ranked
        ),
        content_ranked AS (
            -- Partitioning on the survivor flag too ranks fact-id losers
            -- among themselves, so survivors see exactly the fact-id pass
            -- output and every row keeps a decision in one streamed pass.
            SELECT _rid, source_config, kept_by_fact_id_pass,
                   fact_id, source_record_path, _observation_key,
                   _retrieved_at, evaluation_id, _cron_run, _slot_key,
                   hash_no_timestamp, hash_no_generation_args, hash_no_both,
                   ROW_NUMBER() OVER (
                       PARTITION BY kept_by_fact_id_pass, _observation_key
                       ORDER BY _retrieved_at DESC NULLS LAST,
                                retrieved_timestamp DESC NULLS LAST,
                                evaluation_id DESC NULLS LAST,
                                evaluation_result_id DESC NULLS LAST,
                                source_record_path DESC NULLS LAST,
                                fact_id DESC NULLS LAST
                   ) AS _content_dedup_rank
            FROM content_keyed
        ),
        decided AS (
            SELECT *,
                   kept_by_fact_id_pass AND _content_dedup_rank = 1
                       AS kept_by_content_pass
            FROM content_ranked
        ),
        run_spans AS (
            -- Each cron run's rows for one slot: when the run reached the
            -- slot, and whether it did so through more than one record.
            -- Partitioning on the survivor flag keeps losers out of the
            -- survivors' comparison, as above.
            SELECT *,
                   min(_retrieved_at) OVER w_run AS _run_first_at,
                   max(_retrieved_at) OVER w_run AS _run_last_at,
                   min(evaluation_id) OVER w_run
                       IS DISTINCT FROM max(evaluation_id) OVER w_run
                       AS _run_spans_records
            FROM decided
            WINDOW w_run AS (
                PARTITION BY kept_by_content_pass, _slot_key, _cron_run
            )
        ),
        slot_latest AS (
            -- The latest cron run stating each slot, ordered by its last
            -- retrieval and then its run id so the pick is total.
            SELECT *,
                   bool_or(_cron_run IS NOT NULL AND _run_spans_records)
                       OVER w_slot AS _slot_spans_records,
                   arg_max(_cron_run, struct_pack(at := _run_last_at,
                                                  run := _cron_run))
                       FILTER (WHERE _cron_run IS NOT NULL
                                 AND _run_last_at IS NOT NULL)
                       OVER w_slot AS _latest_run,
                   arg_max(_run_first_at, struct_pack(at := _run_last_at,
                                                      run := _cron_run))
                       FILTER (WHERE _cron_run IS NOT NULL
                                 AND _run_last_at IS NOT NULL)
                       OVER w_slot AS _latest_run_first_at
            FROM run_spans
            WINDOW w_slot AS (PARTITION BY kept_by_content_pass, _slot_key)
        ),
        superseded AS (
            -- A survivor gives way when a later cron run states its slot and
            -- it is not part of that run. A row retrieved after the run
            -- started is newer than the run and stays.
            SELECT *,
                   kept_by_content_pass AND NOT COALESCE(
                       NOT _slot_spans_records
                       AND _latest_run IS NOT NULL
                       AND _cron_run IS DISTINCT FROM _latest_run
                       AND _retrieved_at < _latest_run_first_at,
                       FALSE
                   ) AS kept_by_supersession_pass
            FROM slot_latest
        )
        SELECT _rid, source_config, kept_by_fact_id_pass,
               kept_by_content_pass, kept_by_supersession_pass,
               fact_id, source_record_path,
               -- Survivors that still share a fact_id are distinct results,
               -- and fact_id must stay unique per fact row. Each takes an
               -- id derived from the shared one and its own observation
               -- key. A fact_id held by one survivor is left as it is.
               CASE WHEN kept_by_supersession_pass AND fact_id IS NOT NULL
                         AND count(*) FILTER (WHERE kept_by_supersession_pass)
                                 OVER (PARTITION BY fact_id) > 1
                    THEN substr(sha256(
                        fact_id || ':' || sha256(CAST(_observation_key AS VARCHAR))
                    ), 1, 16)
               END AS distinct_fact_id,
               hash_no_timestamp, hash_no_generation_args, hash_no_both
        FROM superseded
        """
    )
    con.execute(
        """
        CREATE TABLE stage_e_dedup_stats AS
        WITH staged AS (
            SELECT source_config, count(*) AS staging
            FROM fact_results_staging
            GROUP BY 1
        ),
        decided AS (
            SELECT source_config,
                   count(*) FILTER (WHERE kept_by_fact_id_pass)
                       AS after_fact_id_pass,
                   count(*) FILTER (WHERE kept_by_content_pass)
                       AS after_content_pass,
                   count(*) FILTER (WHERE kept_by_supersession_pass)
                       AS after_supersession_pass,
                   count(*) FILTER (WHERE kept_by_supersession_pass)
                     - count(DISTINCT hash_no_timestamp)
                           FILTER (WHERE kept_by_supersession_pass)
                       AS residual_timestamp_only,
                   count(*) FILTER (WHERE kept_by_supersession_pass)
                     - count(DISTINCT hash_no_generation_args)
                           FILTER (WHERE kept_by_supersession_pass)
                       AS residual_generation_args_only,
                   count(*) FILTER (WHERE kept_by_supersession_pass)
                     - count(DISTINCT hash_no_both)
                           FILTER (WHERE kept_by_supersession_pass)
                       AS residual_both
            FROM _e_decisions
            GROUP BY 1
        )
        SELECT source_config,
               staging,
               COALESCE(after_fact_id_pass, 0) AS after_fact_id_pass,
               COALESCE(after_content_pass, 0) AS after_content_pass,
               COALESCE(after_supersession_pass, 0) AS after_supersession_pass,
               COALESCE(residual_timestamp_only, 0) AS residual_timestamp_only,
               COALESCE(residual_generation_args_only, 0)
                   AS residual_generation_args_only,
               COALESCE(residual_both, 0) AS residual_both
        FROM staged
        LEFT JOIN decided USING (source_config)
        ORDER BY source_config
        """
    )
    # _rid is the rowid the decision was made on, so it names exactly the
    # row that takes the derived id. Updating a plain VARCHAR column is in
    # place and leaves rowids as they are for the copy below.
    con.execute(
        """
        UPDATE _signaled_rows AS s
        SET fact_id = d.distinct_fact_id
        FROM _e_decisions d
        WHERE d.distinct_fact_id IS NOT NULL
          AND s.rowid = d._rid
        """
    )
    final_cols = explicit_projection_sql(
        con, "(SELECT * EXCLUDE (evaluation_name) FROM _signaled_rows WHERE FALSE)"
    )
    materialise_in_batches(
        con, "fact_results_signaled",
        lambda pred: (
            f"SELECT {final_cols} FROM _signaled_rows "
            f"WHERE rowid IN (SELECT _rid FROM _e_decisions "
            f"WHERE kept_by_supersession_pass) AND {pred}"
        ),
        source_table="_signaled_rows", key_col="source_record_path",
    )
    con.execute("DROP TABLE _completeness_map")
    con.execute("DROP TABLE _signaled_rows")
    _apply_composite_partitions(
        con, strict=strict_composites, exempt=exempt_composites
    )
    # Exact counts, unlike the residual diagnostics: a mismatch is lost or
    # duplicated rows, so it fails the run rather than publish them.
    n_dropped_dedup, n_dropped_content_dedup, n_dropped_superseded = (
        _assert_stage_e_conservation(
            con, pre=pre, n_dropped_no_score=n_dropped_no_score,
            n_dropped_sentinel=n_dropped_sentinel,
        )
    )
    con.execute("DROP TABLE _e_decisions")
    post = con.execute("SELECT count(*) FROM fact_results_signaled").fetchone()[0]
    if n_dropped_sentinel:
        log.warning(
            "Stage E: dropped %d row(s) on the score=-1 sentinel policy "
            "(metric scale excludes -1).",
            n_dropped_sentinel,
        )
    if n_dropped_dedup:
        log.warning(
            "Stage E: dropped %d fact_id collision(s); kept latest by "
            "retrieved_timestamp.",
            n_dropped_dedup,
        )
    if n_dropped_content_dedup:
        log.warning(
            "Stage E: dropped %d re-emitted observation(s) by content; kept "
            "latest by retrieved_timestamp.",
            n_dropped_content_dedup,
        )
    if n_dropped_superseded:
        log.warning(
            "Stage E: dropped %d row(s) a later cron run of the same source "
            "restates.",
            n_dropped_superseded,
        )
    return StageEStats(
        pre=pre,
        n_dropped_no_score=n_dropped_no_score,
        n_dropped_sentinel=n_dropped_sentinel,
        n_dropped_dedup=n_dropped_dedup,
        n_dropped_content_dedup=n_dropped_content_dedup,
        n_dropped_superseded=n_dropped_superseded,
        post=post,
        dedup_by_config=read_stage_e_dedup_stats(con),
    )


def _assert_stage_e_conservation(
    con, *, pre: int, n_dropped_no_score: int, n_dropped_sentinel: int,
) -> tuple[int, int, int]:
    """Check Stage E's row counts against each other and return the
    (fact_id, content, supersession) drop counts.

    Each count comes from a different place: staging and the two policy
    drops from `fact_results_staging`, the dedup drops from `_e_decisions`,
    the survivors from the materialised `fact_results_signaled`, and the
    per-config boundaries from `stage_e_dedup_stats`. These are exact, so a
    disagreement means lost or duplicated rows and the run stops here,
    leaving the Stage D cache (when caching is on) for investigation."""
    n_materialised = con.execute(
        "SELECT count(*) FROM fact_results_signaled"
    ).fetchone()[0]
    (n_entrants, n_kept, n_dropped_dedup, n_dropped_content_dedup,
     n_dropped_superseded) = (
        int(n) for n in con.execute(
            """
            SELECT count(*),
                   count(*) FILTER (WHERE kept_by_supersession_pass),
                   count(*) FILTER (WHERE NOT kept_by_fact_id_pass),
                   count(*) FILTER (WHERE kept_by_fact_id_pass
                                      AND NOT kept_by_content_pass),
                   count(*) FILTER (WHERE kept_by_content_pass
                                      AND NOT kept_by_supersession_pass)
            FROM _e_decisions
            """
        ).fetchone()
    )
    failures: list[str] = []
    if n_materialised != n_kept:
        failures.append(
            f"fact_results_signaled has {n_materialised} rows but "
            f"_e_decisions keeps {n_kept} by the supersession pass"
        )
    expected = (
        pre - n_dropped_no_score - n_dropped_sentinel
        - n_dropped_dedup - n_dropped_content_dedup - n_dropped_superseded
    )
    if expected != n_materialised:
        failures.append(
            f"staging {pre} - no_score {n_dropped_no_score} - sentinel "
            f"{n_dropped_sentinel} - fact_id drops {n_dropped_dedup} - "
            f"content drops {n_dropped_content_dedup} - superseded "
            f"{n_dropped_superseded} = {expected}, but "
            f"fact_results_signaled has {n_materialised} rows "
            f"({n_entrants} rows entered the dedup passes)"
        )
    staging_total, bad_configs = con.execute(
        """
        SELECT COALESCE(SUM(staging), 0),
               list(source_config ORDER BY source_config) FILTER (
                   WHERE NOT (after_supersession_pass >= 0
                              AND after_content_pass >= after_supersession_pass
                              AND after_fact_id_pass >= after_content_pass
                              AND staging >= after_fact_id_pass))
        FROM stage_e_dedup_stats
        """
    ).fetchone()
    if staging_total != pre:
        failures.append(
            f"stage_e_dedup_stats staging sums to {staging_total}, but "
            f"fact_results_staging has {pre} rows"
        )
    if bad_configs:
        failures.append(
            "stage_e_dedup_stats boundaries are not nonnegative with staging "
            ">= after_fact_id_pass >= after_content_pass >= "
            "after_supersession_pass for source_config(s) "
            + ", ".join(repr(c) for c in bad_configs)
        )
    n_repeated_fact_ids = con.execute(
        """
        SELECT count(*) FROM (
            SELECT fact_id FROM fact_results_signaled
            WHERE fact_id IS NOT NULL GROUP BY 1 HAVING count(*) > 1
        )
        """
    ).fetchone()[0]
    if n_repeated_fact_ids:
        failures.append(
            f"{n_repeated_fact_ids} fact_id(s) name more than one row of "
            "fact_results_signaled"
        )
    if failures:
        raise StageEInvariantError(
            "Stage E row-count conservation failed: " + "; ".join(failures)
        )
    return n_dropped_dedup, n_dropped_content_dedup, n_dropped_superseded


def _apply_composite_partitions(
    con, *, strict: bool, exempt: frozenset[str] = frozenset()
) -> None:
    """Composite organization partition pass applied to
    `fact_results_signaled`, the post-supersession
    population, so a superseded row can never split a page whose
    surviving rows are single-org.

    1. **Scoped-member guard**: a curated (config, org[, source]) member
       matching zero surviving rows is a hard error while its config
       still exists in the corpus — a drifted org/source key must not
       silently dump the study's rows back onto the automatic rule. It
       degrades to a warning when the config itself has left the corpus;
       a composite whose scoped members ALL match nothing always fails.
       `strict=False` (a --configs/--config-limit subset run) downgrades
       everything to warnings — a subset legitimately omits configs.
    2. **Multi-org predicate**: a config is multi-org iff its surviving
       rows carry >1 distinct org_token, excluding 'unknown-org' (a junk
       NULL-org row must not re-key an established page).
    3. **Re-key**: every uncurated row of a multi-org config gets
       `<config-slug>--<org_token>` — no partition keeps the bare slug —
       and a partition-scoped display name: the partition's single
       distinct source label when there is exactly one, else
       `<org display> — <source_config>`.

    The Stage D helper columns (org_token, _curated_source_slug,
    _composite_curated) are dropped here, so `fact_results` keeps its
    pre-existing shape.
    """
    # 1. Scoped-member guard.
    member_rows = con.execute(
        """
        SELECT m.composite_slug, m.source_config, m.org_token, m.source_slug,
               m.specificity, count(f.source_config) AS n_matches
        FROM composite_config_map m
        LEFT JOIN fact_results_signaled f
          ON f.source_config = m.source_config
         AND (m.specificity < 2 OR f.org_token = m.org_token)
         AND (m.specificity < 3 OR f._curated_source_slug = m.source_slug)
        GROUP BY 1, 2, 3, 4, 5
        """
    ).fetchall()
    live_configs = {
        r[0] for r in con.execute(
            "SELECT DISTINCT source_config FROM fact_results_signaled"
        ).fetchall()
    }
    problems: list[str] = []
    warnings: list[str] = []
    scoped_by_composite: dict[str, list] = {}
    for slug, cfg, org, source, specificity, n_matches in member_rows:
        if specificity < 2 or slug in exempt:
            continue
        scoped_by_composite.setdefault(slug, []).append(n_matches)
        if n_matches == 0:
            member = f"(config={cfg!r}, org={org!r}" + (
                f", source={source!r})" if source is not None else ")"
            )
            if cfg in live_configs:
                problems.append(
                    f"composite {slug!r}: scoped member {member} matches zero "
                    f"surviving rows while config {cfg!r} is in the corpus — "
                    f"drifted org/source key?"
                )
            else:
                warnings.append(
                    f"composite {slug!r}: scoped member {member} matches "
                    f"nothing and config {cfg!r} has left the corpus."
                )
    for slug, counts in scoped_by_composite.items():
        if counts and all(n == 0 for n in counts):
            problems.append(
                f"composite {slug!r}: no scoped member matches any surviving "
                f"row — the curated entry is fully detached."
            )
    for msg in warnings:
        log.warning("Stage E composite partitions: %s", msg)
    if problems:
        if strict:
            raise RuntimeError(
                "Stage E composite partitions: curated scoped members failed "
                "the match guard:\n  " + "\n  ".join(problems)
            )
        for msg in problems:
            log.warning(
                "Stage E composite partitions (non-strict subset run): %s", msg
            )

    # 2. Multi-org predicate over the surviving-row population.
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _multi_org_configs AS
        SELECT source_config
        FROM fact_results_signaled
        GROUP BY source_config
        HAVING COUNT(DISTINCT org_token)
                   FILTER (WHERE org_token <> 'unknown-org') > 1
        """
    )

    # 3. Partition display names, computed over the automatic (uncurated)
    # rows of each multi-org partition. For uncurated rows
    # composite_display_name IS the guard-adjusted source label
    # (Stage D's COALESCE), so the label census reads it directly.
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _partition_names AS
        WITH auto_rows AS (
            SELECT f.source_config, f.org_token,
                   f.composite_display_name, f.org_display
            FROM fact_results_signaled f
            JOIN _multi_org_configs mo USING (source_config)
            WHERE NOT f._composite_curated
        ),
        label_census AS (
            SELECT source_config, org_token,
                   COUNT(DISTINCT composite_display_name) AS n_labels,
                   MAX(composite_display_name)            AS only_label
            FROM auto_rows
            GROUP BY 1, 2
        ),
        org_display_pick AS (
            -- Most-frequent org display per partition, tie-broken
            -- lexicographically so the fallback name is byte-stable.
            SELECT source_config, org_token, org_display
            FROM (
                SELECT source_config, org_token, org_display,
                       ROW_NUMBER() OVER (
                           PARTITION BY source_config, org_token
                           ORDER BY COUNT(*) DESC, org_display ASC
                       ) AS _rk
                FROM auto_rows
                WHERE org_display IS NOT NULL AND org_display <> ''
                GROUP BY source_config, org_token, org_display
            )
            WHERE _rk = 1
        )
        SELECT
            lc.source_config,
            lc.org_token,
            -- Post-split partitions are label-homogeneous in the normal
            -- case and the label IS the source's recognizable name; a
            -- label-heterogeneous partition (one org, several
            -- publications) has no true name in the data, so the
            -- org-prefixed fallback is always correct.
            CASE WHEN lc.n_labels = 1 THEN lc.only_label
                 ELSE COALESCE(odp.org_display, 'Unknown org')
                      || ' — ' || lc.source_config
            END AS partition_display
        FROM label_census lc
        LEFT JOIN org_display_pick odp USING (source_config, org_token)
        """
    )

    config_slug = taxonomy.config_slug_sql("f.source_config")
    con.execute(
        f"""
        CREATE TABLE fact_results_partitioned AS
        SELECT f.* EXCLUDE (org_token, _curated_source_slug, _composite_curated)
               REPLACE (
            CASE WHEN mo.source_config IS NOT NULL AND NOT f._composite_curated
                 THEN {config_slug} || '--' || f.org_token
                 ELSE f.composite_slug
            END AS composite_slug,
            CASE WHEN mo.source_config IS NOT NULL AND NOT f._composite_curated
                 THEN pn.partition_display
                 ELSE f.composite_display_name
            END AS composite_display_name)
        FROM fact_results_signaled f
        LEFT JOIN _multi_org_configs mo ON mo.source_config = f.source_config
        LEFT JOIN _partition_names pn
               ON pn.source_config = f.source_config
              AND pn.org_token     = f.org_token
        """
    )
    con.execute("DROP TABLE fact_results_signaled")
    con.execute(
        "ALTER TABLE fact_results_partitioned RENAME TO fact_results_signaled"
    )

    n_multi = con.execute("SELECT count(*) FROM _multi_org_configs").fetchone()[0]
    if n_multi:
        parts = con.execute(
            "SELECT count(*) FROM _partition_names"
        ).fetchone()[0]
        log.info(
            "Stage E composite partitions: %d multi-org config(s) split into "
            "%d automatic partition(s).",
            n_multi, parts,
        )


# ---------------------------------------------------------------------------
# Stage F — group signals (pass 2)
# ---------------------------------------------------------------------------


def _divergence_rollup_sql(column: str) -> str:
    """Roll a comparability-group divergence boolean up to a coarser grain.

    Plain `BOOL_OR` ignores NULLs, so a group that could not be assessed
    sitting next to one that agreed would surface as FALSE — a claim nobody
    checked. A real divergence still wins; otherwise any contributing group
    that is not `ok` collapses the rollup to NULL.
    """
    return (
        f"CASE WHEN BOOL_OR({column}) THEN TRUE "
        f"WHEN BOOL_OR(comparability_status IS NOT NULL "
        f"AND comparability_status <> 'ok') THEN CAST(NULL AS BOOLEAN) "
        f"ELSE BOOL_OR({column}) END"
    )


def count_unit_inconsistent_groups(con) -> int:
    """Comparability groups whose rows disagree about metric_unit.

    Read off `fact_results`, the table Stage F caches, so the count is the
    same whether Stage F ran in this process or was restored. Only rows
    with all three keys were ever grouped; the rest have no group.
    """
    return con.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT model_aggregation_key, benchmark_key, slice_key, metric_key,
                   protocol_condition, judge_condition, split
            FROM fact_results
            WHERE model_aggregation_key IS NOT NULL
              AND benchmark_key         IS NOT NULL
              AND metric_key            IS NOT NULL
            GROUP BY 1, 2, 3, 4, 5, 6, 7
            HAVING COUNT(DISTINCT metric_unit)
                   FILTER (WHERE metric_unit IS NOT NULL) > 1
        )
        """
    ).fetchone()[0]


def stage_f_group_signals(con, snapshot_id: str) -> None:
    """Group-level signal pass. Two distinct groupings:

      - **Provenance** (F.1) — `(model_aggregation_key, benchmark_key)`.
        Multi-source / first-party-only is a property of the model's
        reporting coverage on a benchmark; orthogonal to which metric
        or which slice. A third-party that reports any metric or slice
        on the pair counts as cross-party verification.
      - **Comparability** (F.2) — `(model_aggregation_key, benchmark_key,
        slice_key, metric_key)`. Divergence asks whether parties /
        setups disagree on the same measurement, so the group key is
        the actual measurement. Slices (e.g. MMLU subjects) are
        different measurements; folding them into one divergence
        calculation conflates natural cross-subject score spread with
        methodological disagreement.

    Both passes group on `*_key` (canonical-or-raw fallback) rather
    than the canonical-only `*_id`. This lets reports with unresolved
    benchmark or metric still pool with each other when their raw
    strings match, and collapses variant chains to a single root for
    aggregation (`grok-4-0407` and `grok-4` reports merge into one
    pool keyed on `grok-4`).

    Returns the count of comparability groups whose rows reported >1
    distinct `metric_unit`. A non-zero count means the per-group divergence
    threshold was computed against a deterministic-but-not-row-matching
    unit, and the operator should backfill the registry's metric_unit
    column for the offending canonical metric.
    """
    # F.1 — provenance, per (model_aggregation_key, benchmark_key).
    #
    # The filter excludes rows where every form of identity is missing
    # — i.e. neither resolved nor raw — which can happen if EEE
    # ships a record with no model name, evaluation_name, or metric_name.
    # Rows that have raw strings but no canonical id still pool here
    # (their raw string acts as the key).
    con.execute(
        f"""
        CREATE TABLE fact_results_grouped AS
        WITH org_normalized AS (
            SELECT *,
                {org_normalize_sql('org_raw')}
                  AS org_normalized_key
            FROM fact_results_signaled
            WHERE model_aggregation_key IS NOT NULL
              AND benchmark_key         IS NOT NULL
              AND metric_key            IS NOT NULL
        ),
        group_orgs AS (
            SELECT
                model_aggregation_key, benchmark_key,
                COUNT(DISTINCT org_normalized_key)
                  FILTER (WHERE org_normalized_key IS NOT NULL)
                  AS distinct_reporting_orgs
            FROM org_normalized
            GROUP BY 1, 2
        )
        SELECT
            o.*,
            go.distinct_reporting_orgs,
            go.distinct_reporting_orgs > 1 AS is_multi_source,
            (o.provenance_source_type = 'first_party' AND go.distinct_reporting_orgs = 1)
              AS first_party_only
        FROM org_normalized o
        JOIN group_orgs go USING (model_aggregation_key, benchmark_key)
        """
    )

    # F.2 — comparability, per (model, benchmark, slice, metric,
    # protocol, judge).
    #
    # The group's scores are `score_canonical` — every row already placed
    # on the renamed metric's scale in Stage D — and a row that could not
    # be placed (NULL canonical) is not assessable and never reaches the
    # UDFs.
    #
    # The bounds the threshold is computed against are the group's, not a
    # per-field MAX across disagreeing rows: the renamed metric's registry
    # bounds when it has a finite ordered pair, else the one record-declared
    # pair the assessable rows agree on. Disagreement (`mixed_scale`) or no
    # pair at all (`no_bounds`) means the group is NOT assessable — the UDFs
    # are not called and every divergence field stays NULL, which is how a
    # consumer tells "we could not compare" from "we compared and they
    # agree".
    #
    # `slice_key` IS NOT DISTINCT FROM in the JOIN treats NULL slice_key
    # (single-raw benchmarks) as equal — a plain `=` would drop those
    # rows since SQL NULL = NULL is unknown. GROUP BY collapses NULL
    # slice_keys to one group automatically, so the JOIN must mirror that;
    # protocol_condition and judge_condition follow the same rule.
    con.execute(
        """
        CREATE TABLE fact_results_grouped_annotated AS
        WITH group_payloads AS (
            -- protocol_condition, judge_condition and split join the
            -- comparability key: a different protocol point, a different LLM
            -- judge or a different dataset split is a different measurement,
            -- displayed unfolded, never averaged into one divergence pool.
            -- NULL (ordinary rows / undisclosed judge / unstated split)
            -- groups as one, exactly as slice_key does.
            SELECT
                model_aggregation_key, benchmark_key, slice_key, metric_key,
                protocol_condition, judge_condition, split,
                -- ORDER BY fact_id is load-bearing for determinism: the
                -- comparability UDFs that consume group_rows record
                -- `differing_setup_fields` in first-seen order and build
                -- `scores_by_organization` in row-encounter order, so an
                -- unordered array_agg (DuckDB scan order varies run-to-run)
                -- would shuffle those array elements / dict keys between
                -- runs. The divergence magnitudes/booleans are order-free,
                -- but a stable input order makes the whole pass byte-stable.
                array_agg(struct_pack(
                    fact_id                  := fact_id,
                    evaluation_id            := evaluation_id,
                    score                    := score_canonical,
                    generation_args          := generation_args_json,
                    evaluator_relationship   := evaluator_relationship,
                    source_organization_name := org_raw
                ) ORDER BY fact_id)
                  FILTER (WHERE score_canonical IS NOT NULL) AS group_rows,
                MAX(metric_kind) FILTER (WHERE metric_kind IS NOT NULL)
                  AS _metric_kind,
                -- Guard for the registry-bounds join below: an unresolved
                -- metric's `metric_key` is its raw string, which must not
                -- match a canonical id by coincidence.
                BOOL_OR(metric_id IS NOT NULL) AS _metric_resolved,
                -- The registry id behind the key, which a scoring-variant
                -- qualifier would otherwise hide from the bounds join. It is
                -- functionally determined by `metric_key`, so MAX picks the
                -- one value the group has.
                MAX(metric_base_key) AS _metric_base_key,
                -- Record-declared bounds over the ASSESSABLE rows only. A
                -- usable pair is present, finite and ordered; the COALESCE is
                -- load-bearing, because `isfinite(NULL)` is NULL and an
                -- unguarded `NOT (...)` would leave a bare row counted as
                -- neither usable nor missing. `_n_bounds_missing` counts the
                -- assessable rows that have no usable pair, so one shared pair
                -- plus a bare row still reads as partial. The status tree
                -- states its own finiteness requirement rather than trusting
                -- Stage D's sanitisation or the registry loader's validation.
                COUNT(DISTINCT struct_pack(lo := min_score, hi := max_score))
                  FILTER (WHERE score_canonical IS NOT NULL
                            AND COALESCE(isfinite(min_score), FALSE)
                            AND COALESCE(isfinite(max_score), FALSE)
                            AND max_score > min_score)     AS _n_record_bounds,
                COUNT(*) FILTER (WHERE score_canonical IS NOT NULL
                             AND NOT (COALESCE(isfinite(min_score), FALSE)
                                      AND COALESCE(isfinite(max_score), FALSE)
                                      AND max_score > min_score)) AS _n_bounds_missing,
                MAX(min_score) FILTER (WHERE score_canonical IS NOT NULL
                            AND COALESCE(isfinite(min_score), FALSE)
                            AND COALESCE(isfinite(max_score), FALSE)
                            AND max_score > min_score)     AS _record_min,
                MAX(max_score) FILTER (WHERE score_canonical IS NOT NULL
                            AND COALESCE(isfinite(min_score), FALSE)
                            AND COALESCE(isfinite(max_score), FALSE)
                            AND max_score > min_score)     AS _record_max
            FROM fact_results_grouped
            GROUP BY 1, 2, 3, 4, 5, 6, 7
        ),
        group_status AS (
            -- Registry bounds of the renamed metric win outright;
            -- otherwise the assessable rows must agree
            -- on one record-declared pair. `min_score`/`max_score` on a fact
            -- row is registry-then-record, so once the registry contributes
            -- no usable bound the row's pair IS the record's own.
            SELECT p.*,
                CASE
                    WHEN _reg_min IS NOT NULL AND _reg_max IS NOT NULL
                        THEN 'ok'
                    WHEN _n_record_bounds = 1 AND _n_bounds_missing = 0
                        THEN 'ok'
                    WHEN _n_record_bounds >= 1 THEN 'mixed_scale'
                    ELSE 'no_bounds'
                END AS comparability_status,
                CASE WHEN _reg_min IS NOT NULL AND _reg_max IS NOT NULL
                     THEN _reg_min
                     WHEN _n_record_bounds = 1 AND _n_bounds_missing = 0
                     THEN _record_min
                END AS _bound_min,
                CASE WHEN _reg_min IS NOT NULL AND _reg_max IS NOT NULL
                     THEN _reg_max
                     WHEN _n_record_bounds = 1 AND _n_bounds_missing = 0
                     THEN _record_max
                END AS _bound_max,
                -- Threshold config, built from the CHOSEN bounds alone:
                -- [0,1] is a proportion and [0,100] a percentage by
                -- construction, so thresholds.py takes its two unit-keyed
                -- bases from the interval itself. The record's own
                -- `metric_unit` label is neither read nor rewritten.
                struct_pack(
                    metric_kind := _metric_kind,
                    metric_unit := CASE
                        WHEN _bound_min = 0 AND _bound_max = 1   THEN 'proportion'
                        WHEN _bound_min = 0 AND _bound_max = 100 THEN 'percent'
                    END,
                    min_score   := _bound_min,
                    max_score   := _bound_max
                ) AS metric_config
            FROM (
                SELECT gp.*,
                    -- The renamed metric's registry bounds: `metric_key` IS
                    -- the effective metric id, so this is the same row Stage
                    -- D read when it placed `score_canonical` on scale. A
                    -- missing, non-finite (NaN or infinite) or inverted
                    -- bound is no bound — a cached dimension table never
                    -- validated by the current loader can still carry one.
                    CASE WHEN COALESCE(isfinite(cmet.min_score), FALSE)
                              AND COALESCE(isfinite(cmet.max_score), FALSE)
                              AND cmet.max_score > cmet.min_score
                         THEN cmet.min_score END AS _reg_min,
                    CASE WHEN COALESCE(isfinite(cmet.min_score), FALSE)
                              AND COALESCE(isfinite(cmet.max_score), FALSE)
                              AND cmet.max_score > cmet.min_score
                         THEN cmet.max_score END AS _reg_max
                FROM group_payloads gp
                LEFT JOIN canonical_metrics cmet
                       ON cmet.id = gp._metric_base_key AND gp._metric_resolved
            ) p
        ),
        group_annotations AS (
            -- Only an `ok` group is compared; the rest keep NULL flags,
            -- magnitudes and thresholds.
            SELECT
                model_aggregation_key, benchmark_key, slice_key, metric_key,
                protocol_condition, judge_condition, split, comparability_status,
                CASE WHEN comparability_status = 'ok' THEN
                    compute_variant_divergence_udf(group_rows, metric_config)
                END AS variant,
                CASE WHEN comparability_status = 'ok' THEN
                    compute_cross_party_divergence_udf(group_rows, metric_config)
                END AS cross_party
            FROM group_status
        )
        SELECT
            fr.*,
            -- Hash each key separately before concatenation so a `|`
            -- character inside a raw fallback string can't collide
            -- with the separator. Each inner md5 produces a fixed-
            -- width hex digest, making the concatenation unambiguous.
            md5(md5(fr.model_aggregation_key)
                || md5(fr.benchmark_key)
                || md5(COALESCE(fr.slice_key, ''))
                || md5(fr.metric_key)
                || md5(COALESCE(fr.protocol_condition, ''))
                || md5(COALESCE(fr.judge_condition, ''))
                || md5(COALESCE(fr.split, '')))
              AS comparability_group_id,
            ga.comparability_status                 AS comparability_status,
            ga.variant.has_variant_divergence       AS has_variant_divergence,
            ga.variant.divergence_magnitude         AS variant_divergence_magnitude,
            ga.variant.threshold_used               AS variant_divergence_threshold,
            ga.variant.threshold_basis              AS variant_threshold_basis,
            ga.variant.differing_setup_fields       AS variant_differing_fields,

            ga.cross_party.has_cross_party_divergence  AS has_cross_party_divergence,
            ga.cross_party.divergence_magnitude        AS cross_party_divergence_magnitude,
            ga.cross_party.threshold_used              AS cross_party_divergence_threshold,
            ga.cross_party.threshold_basis             AS cross_party_threshold_basis,
            ga.cross_party.differing_setup_fields      AS cross_party_differing_fields,
            ga.cross_party.organization_count          AS cross_party_org_count,
            ga.cross_party.scores_by_organization      AS scores_by_organization
        FROM fact_results_grouped fr
        LEFT JOIN group_annotations ga
          ON ga.model_aggregation_key = fr.model_aggregation_key
         AND ga.benchmark_key         = fr.benchmark_key
         AND ga.slice_key             IS NOT DISTINCT FROM fr.slice_key
         AND ga.metric_key            = fr.metric_key
         AND ga.protocol_condition    IS NOT DISTINCT FROM fr.protocol_condition
         AND ga.judge_condition       IS NOT DISTINCT FROM fr.judge_condition
         AND ga.split                 IS NOT DISTINCT FROM fr.split
        """
    )

    # F.4 — final fact_results: union resolved-with-group-signals + unresolved passthrough
    #
    # `model_key = COALESCE(model_id, model_raw)` is the row's
    # variant-level addressable identifier (URLs, per-variant fact
    # rows). `model_aggregation_key = COALESCE(root_model_id, model_id,
    # model_raw)` is the root-collapsed grouping key (already on the
    # row from Stage D); the view layer uses it for one-row-per-root
    # rollups while fact_results retains the variant grain.
    #
    # The unresolved passthrough now only fires when the row lacks
    # raw identity entirely (model_aggregation_key / benchmark_key /
    # metric_key all NULL) — rare, since Stage C always extracts the
    # raw strings when the source carries them. Group signals are NULL
    # on these rows because there is no identity to pool against.
    fact_body = f"""(
        SELECT
            TIMESTAMP '{snapshot_id_to_sql(snapshot_id)}' AS snapshot_id,
            * EXCLUDE (org_normalized_key, generation_args_json,
                       _completeness),
            COALESCE(model_id, model_raw) AS model_key
        FROM fact_results_grouped_annotated

        UNION ALL BY NAME

        SELECT
            TIMESTAMP '{snapshot_id_to_sql(snapshot_id)}' AS snapshot_id,
            fr.* EXCLUDE (generation_args_json, _completeness),
            COALESCE(fr.model_id, fr.model_raw)                AS model_key,
            CAST(NULL AS INTEGER)                              AS distinct_reporting_orgs,
            CAST(NULL AS VARCHAR)                              AS comparability_group_id,
            CAST(NULL AS BOOLEAN)                              AS is_multi_source,
            CAST(NULL AS BOOLEAN)                              AS first_party_only,
            CAST(NULL AS VARCHAR)                              AS comparability_status,
            CAST(NULL AS BOOLEAN)                              AS has_variant_divergence,
            CAST(NULL AS DOUBLE)                               AS variant_divergence_magnitude,
            CAST(NULL AS DOUBLE)                               AS variant_divergence_threshold,
            CAST(NULL AS VARCHAR)                              AS variant_threshold_basis,
            CAST(NULL AS STRUCT(field VARCHAR, "values" JSON)[]) AS variant_differing_fields,
            CAST(NULL AS BOOLEAN)                              AS has_cross_party_divergence,
            CAST(NULL AS DOUBLE)                               AS cross_party_divergence_magnitude,
            CAST(NULL AS DOUBLE)                               AS cross_party_divergence_threshold,
            CAST(NULL AS VARCHAR)                              AS cross_party_threshold_basis,
            CAST(NULL AS STRUCT(field VARCHAR, "values" JSON)[]) AS cross_party_differing_fields,
            CAST(NULL AS INTEGER)                              AS cross_party_org_count,
            CAST(NULL AS MAP(VARCHAR, DOUBLE))                 AS scores_by_organization
        FROM fact_results_signaled fr
        WHERE fr.model_aggregation_key IS NULL
           OR fr.benchmark_key         IS NULL
           OR fr.metric_key            IS NULL
    )"""
    con.execute(
        f"CREATE TABLE fact_results AS "
        f"SELECT {explicit_projection_sql(con, fact_body)} FROM {fact_body}"
    )

    # Defensive sanity check: the two UNION BY NAME arms above MUST have
    # identical column sets. UNION BY NAME silently fills NULL when one
    # arm has a column the other doesn't — that drops signal data on the
    # floor when a future field gets added to `fact_results_signaled`
    # without a matching `CAST(NULL AS …)` line in the unresolved-row
    # passthrough. Re-run the two SELECTs in isolation, compare column
    # name sets, and fail fast on drift.
    _resolved_cols = {
        r[0] for r in con.execute(
            f"DESCRIBE SELECT TIMESTAMP '{snapshot_id_to_sql(snapshot_id)}' AS snapshot_id, "
            "* EXCLUDE (org_normalized_key, generation_args_json, _completeness), "
            "COALESCE(model_id, model_raw) AS model_key "
            "FROM fact_results_grouped_annotated"
        ).fetchall()
    }
    _passthrough_cols = {
        r[0] for r in con.execute(
            "DESCRIBE SELECT * FROM fact_results LIMIT 0"
        ).fetchall()
    }
    _drift = _resolved_cols.symmetric_difference(_passthrough_cols)
    if _drift:
        raise RuntimeError(
            f"Stage F.4 column drift between resolved and unresolved "
            f"UNION arms: {sorted(_drift)}. Add a matching "
            f"`CAST(NULL AS …) AS <col>` to the passthrough SELECT, or "
            f"add the column to the EXCLUDE list on the resolved SELECT. "
            f"UNION ALL BY NAME would otherwise silently NULL these out."
        )

    _log_comparability_status(con)

    # Operator-visible counter, at the real comparability grain: groups whose
    # rows disagree about metric_unit. The label no longer feeds the
    # threshold (that comes from the group's chosen bounds), but a group that
    # cannot agree on its own unit is a registry-backfill signal.
    n_unit_inconsistent = count_unit_inconsistent_groups(con)
    if n_unit_inconsistent:
        log.warning(
            "Stage F: %d comparability group(s) had >1 distinct metric_unit "
            "across rows. Backfill the registry's metric_unit for the "
            "offending canonical metric to silence.",
            n_unit_inconsistent,
        )


def _log_comparability_status(con) -> None:
    """Report the groups the divergence pass could not assess, and why.

    `mixed_scale` means the assessable rows declared more than one bounds
    pair (or only some of them declared one) on a metric the registry does
    not bound; `no_bounds` means nobody declared one. Both leave every
    divergence field NULL. The examples name a stable group id and the
    distinct bounds pairs the operator has to reconcile — usually by giving
    the renamed metric registry bounds. The example names the full grouping
    grain (model, benchmark, slice, metric, protocol, judge), not just the
    benchmark/metric pair the count is taken over.
    """
    rows = con.execute(
        """
        SELECT comparability_status,
               COUNT(DISTINCT comparability_group_id)                AS n_groups,
               COUNT(*)                                              AS n_rows,
               MIN(comparability_group_id)                           AS example_group,
               arg_min(model_aggregation_key
                       || ' on ' || benchmark_key
                       || '/' || COALESCE(slice_key, '-')
                       || '/' || metric_key
                       || ' protocol=' || COALESCE(protocol_condition, '-')
                       || ' judge=' || COALESCE(judge_condition, '-')
                       || ' split=' || COALESCE(split, '-'),
                       comparability_group_id)                       AS example_pair
        FROM fact_results_grouped_annotated
        WHERE comparability_status IN ('mixed_scale', 'no_bounds')
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()
    for status, n_groups, n_rows, example_group, example_pair in rows:
        bounds = con.execute(
            """
            SELECT DISTINCT min_score, max_score
            FROM fact_results_grouped_annotated
            WHERE comparability_group_id = ?
            ORDER BY 1 NULLS FIRST, 2 NULLS FIRST
            """,
            [example_group],
        ).fetchall()
        log.warning(
            "Stage F: %d comparability group(s) (%d row(s)) are not "
            "assessable — %s. Example %s on %s, declared bounds: %s.",
            n_groups, n_rows, status, example_group, example_pair,
            ", ".join(f"[{lo}, {hi}]" for lo, hi in bounds),
        )


def snapshot_id_to_sql(snapshot_id: str) -> str:
    """DuckDB's TIMESTAMP literal doesn't accept the trailing 'Z'. Strip it
    and the parser does the right thing.
    """
    return snapshot_id[:-1] if snapshot_id.endswith("Z") else snapshot_id


def ts_cast_sql(column_expr: str) -> str:
    """Return the SQL expression that coerces a `retrieved_timestamp`
    value to a TIMESTAMP. EEE's schema declares the field as a
    `format: date-time` string, but in practice upstream sources also
    emit numeric Unix-epoch values (e.g. `1775549757.575894`). A bare
    `TRY_CAST(x AS TIMESTAMP)` only parses ISO strings — epoch numerics
    fail and silently land as NULL, which is what produces the
    "Updated: Unknown" rendering on every evaluation page.

    The COALESCE chain tries ISO first, then falls back to interpreting
    the value as a Unix-epoch double via `to_timestamp(...)`. NULL in
    both branches preserves NULL.

    `to_timestamp` returns a TIMESTAMPTZ, and casting that to TIMESTAMP
    renders it in the session time zone. `epoch_us` reads the instant
    instead, so the result is naive UTC on every machine.
    """
    return (
        f"COALESCE("
        f"TRY_CAST({column_expr} AS TIMESTAMP), "
        f"make_timestamp(epoch_us(to_timestamp(TRY_CAST({column_expr} AS DOUBLE))))"
        f")"
    )


# An ISO-8601 time followed by an explicit zone (`Z`, `+02:00`, `-0700`,
# `+02`). A bare date's `-01` is not a zone: the time must come first.
_ISO_WITH_ZONE_RE = r"\d{2}:\d{2}(:\d{2}(\.\d+)?)?\s*([Zz]|[+-]\d{2}(:?\d{2})?)$"


def retrieved_instant_sql(column_expr: str) -> str:
    """Return the SQL expression that parses a `retrieved_timestamp` string
    to a naive UTC TIMESTAMP for ordering. Three shapes are accepted and
    anything else is NULL:

    - A number is Unix epoch seconds, accepted only between 1e9 and 4e9
      (2001 to 2096): a bare `20260501` or epoch milliseconds would
      otherwise parse as a date in 1970 or the year 58305.
    - An ISO-8601 string with an explicit zone goes through TIMESTAMPTZ and
      `epoch_us`, so `+02:00` shifts the instant instead of being dropped.
    - An ISO-8601 string without a zone is read as UTC by the plain cast.

    No branch reads the session time zone, so two rows order the same on
    every machine.
    """
    as_double = f"TRY_CAST({column_expr} AS DOUBLE)"
    return (
        f"CASE "
        f"WHEN {as_double} IS NOT NULL THEN "
        f"CASE WHEN {as_double} BETWEEN 1e9 AND 4e9 "
        f"THEN make_timestamp(CAST({as_double} * 1000000 AS BIGINT)) END "
        f"WHEN regexp_matches({column_expr}, '{_ISO_WITH_ZONE_RE}') "
        f"THEN make_timestamp(epoch_us(TRY_CAST({column_expr} AS TIMESTAMPTZ))) "
        f"ELSE TRY_CAST({column_expr} AS TIMESTAMP) END"
    )


# ---------------------------------------------------------------------------
# Stage G — dim tables (benchmarks, composites, families, models)
# ---------------------------------------------------------------------------


def _build_benchmark_catalog(con) -> int:
    """Create `benchmark_catalog`: every `canonical_benchmarks` row, plus a
    row for each stem referenced as parent_benchmark_id but missing as id,
    plus a row naming each Kaggle board the registry does not know.

    When ≥2 siblings share a stem and no bare-stem canonical exists
    (e.g. `caparena-*` with no bare `caparena`), the slice-grouping
    pass sets `parent_benchmark_id = caparena` on every sibling. This
    helper materialises a synthetic row with that key, display name
    derived from the longest common prefix of slice display names
    (falling back to a title-cased stem), and tags as the union of
    slice tags.

    The catalog is a Stage G output with the columns of
    `canonical_benchmarks`, and it is what Stage G, Stage J and the
    sidecars read. `canonical_benchmarks` belongs to Stage A's cache and
    stays as Stage A wrote it: a row added to it here would be missing
    from every run resumed after this stage.

    Returns the number of synthetic rows added.
    """
    con.execute(
        "CREATE OR REPLACE TABLE benchmark_catalog AS "
        "SELECT * FROM canonical_benchmarks"
    )
    boards = kaggle_boards.unregistered_boards(con)
    if boards:
        con.executemany(
            "INSERT INTO benchmark_catalog (id, display_name) VALUES (?, ?)", boards)
        log.info("Stage G: named %d Kaggle board(s) the registry does not know",
                 len(boards))
    rows = con.execute(
        """
        WITH phantom_stems AS (
            SELECT DISTINCT cb.parent_benchmark_id AS stem
            FROM canonical_benchmarks cb
            WHERE cb.parent_benchmark_id IS NOT NULL
              AND cb.parent_benchmark_id != cb.id
              AND NOT EXISTS (
                  SELECT 1 FROM canonical_benchmarks cb2
                  WHERE cb2.id = cb.parent_benchmark_id
              )
        )
        SELECT
            ps.stem,
            ARRAY_AGG(cb.display_name ORDER BY cb.id)
                FILTER (WHERE cb.display_name IS NOT NULL) AS member_names,
            ARRAY_AGG(cb.tags ORDER BY cb.id)
                FILTER (WHERE cb.tags IS NOT NULL)         AS member_tags
        FROM phantom_stems ps
        JOIN canonical_benchmarks cb ON cb.parent_benchmark_id = ps.stem
        GROUP BY ps.stem
        """
    ).fetchall()
    if not rows:
        return 0

    # Late import to avoid a hard dep on sidecars from stages.
    from eval_card_backend.canonicalise.sidecars import (
        _common_prefix,
        _title_case_stem,
    )

    insert_rows: list[tuple[str, str, str | None]] = []
    for stem, names, tag_jsons in rows:
        names = names or []
        display = ""
        if len(names) >= 2:
            display = _common_prefix(names) or ""
        if not display or len(display) < 2:
            display = _title_case_stem(stem)
        # Union of tags across slices. Each slice's tags column is a
        # JSON array string; parse, union, re-serialise.
        merged: set[str] = set()
        for tj in (tag_jsons or []):
            try:
                import json as _j
                items = _j.loads(tj) if tj else []
                if isinstance(items, list):
                    merged.update(str(x) for x in items)
            except Exception:
                continue
        tags_json = None
        if merged:
            import json as _j
            tags_json = _j.dumps(sorted(merged))
        insert_rows.append((stem, display, tags_json))

    con.executemany(
        "INSERT INTO benchmark_catalog (id, display_name, tags) "
        "VALUES (?, ?, ?)",
        insert_rows,
    )
    log.info(
        "Stage G: synthesised %d phantom-stem benchmark(s) for siblings "
        "missing a bare-stem canonical row.", len(insert_rows),
    )
    return len(insert_rows)


def _build_family_membership_all(con) -> None:
    """Create `family_membership_all`: the curated `family_membership` plus
    a singleton family for every other *root* benchmark in the catalog.

    A singleton family is `{family_id == benchmark_id, display_name ==
    benchmark.display_name}`. The curated YAML only carries multi-
    benchmark families; this helper fills in the long tail.

    Slice rows (parent_benchmark_id != id) are excluded — their family
    comes from the root benchmark, looked up at dim materialisation
    time. Without the filter, slice ids like `gaia-level-1` would land
    as their own singleton families and clutter the families[] index.

    Only Stage G reads the table and it drops it when done.
    `family_membership` belongs to Stage A's cache and is not written to.
    """
    con.execute(
        """
        CREATE OR REPLACE TABLE family_membership_all AS
        SELECT family_id, family_display_name, benchmark_id
        FROM family_membership
        UNION ALL
        SELECT cb.id, COALESCE(cb.display_name, cb.id), cb.id
        FROM benchmark_catalog cb
        WHERE cb.id IS NOT NULL
          AND (cb.parent_benchmark_id IS NULL OR cb.parent_benchmark_id = cb.id)
          AND cb.id NOT IN (SELECT benchmark_id FROM family_membership)
        """
    )


def stage_g_materialise_dim_tables(con, snapshot_id: str) -> None:
    """Materialise four dim tables:
      - `benchmarks` keyed on (composite_slug, benchmark_id) — one row per
        (composite, benchmark) appearance, plus is_slice rows for slice
        cuts (gaia-level-1 etc.).
      - `composites` — one row per composite_slug with display name +
        config list.
      - `families` — one row per family_id with display name + member
        list.
      - `models` — unchanged from the legacy shape.
    """
    sid = snapshot_id_to_sql(snapshot_id)

    _build_benchmark_catalog(con)
    _build_family_membership_all(con)

    # ---- benchmarks dim ---------------------------------------------------
    # Per-(composite_slug, benchmark_id). Card columns and registry meta
    # are per-benchmark (independent of composite) so they're duplicated
    # across each (composite, benchmark) row. Slice rows materialise inline
    # with is_slice=TRUE; for slices `benchmark_id` is the slice's own id
    # and `parent_benchmark_id` points at the root (e.g. gaia-level-1
    # carries parent_benchmark_id='gaia').
    con.execute(
        f"""
        CREATE TABLE benchmarks AS
        WITH cards_json AS (
            SELECT card_key, benchmark_id, benchmark_card_source_path,
                   to_json(card) AS card_j FROM cards_raw
        ),
        card_missing_per_benchmark AS (
            SELECT
                benchmark_key                              AS benchmark_id,
                MAX(len(list_filter(
                    completeness_missing_required_fields,
                    x -> starts_with(x, 'autobenchmarkcard.')
                ))) AS card_missing_count
            FROM fact_results
            WHERE benchmark_key IS NOT NULL
            GROUP BY benchmark_key
        ),
        base_pairs AS (
            -- Distinct (composite, benchmark_key) pairs from fact_results.
            -- Keying on `benchmark_key` (canonical-or-raw) keeps
            -- unresolved benchmarks from being silently dropped at the
            -- dim layer; the LEFT JOIN to benchmark_catalog below
            -- harmlessly produces NULLs for raw-only entries and the
            -- SELECT falls back to the raw string for display.
            SELECT DISTINCT composite_slug, benchmark_key AS benchmark_id
            FROM fact_results
            WHERE composite_slug IS NOT NULL
              AND benchmark_key  IS NOT NULL
        ),
        composite_displays AS (
            -- Most-frequent display name per composite, tie-broken
            -- lexicographically. Multi-record composites (hle) carry
            -- several names; ANY_VALUE flipped between them run-to-run.
            SELECT composite_slug, composite_display_name
            FROM (
                SELECT composite_slug, composite_display_name,
                       ROW_NUMBER() OVER (
                           PARTITION BY composite_slug
                           ORDER BY COUNT(*) DESC, composite_display_name ASC
                       ) AS _rk
                FROM fact_results
                WHERE composite_slug IS NOT NULL
                  AND composite_display_name IS NOT NULL
                GROUP BY composite_slug, composite_display_name
            )
            WHERE _rk = 1
        ),
        phantom_root_pairs AS (
            -- Phantom stems (e.g. arc-agi, caparena) referenced as
            -- parent_benchmark_id by ≥2 children but with no own fact
            -- rows. They have a row in benchmark_catalog
            -- (see _build_benchmark_catalog),
            -- but they don't appear in `base_pairs` because they have
            -- no fact rows themselves. Without this UNION the children
            -- would be orphan slices in the hierarchy (no root).
            SELECT DISTINCT bp.composite_slug, cb.parent_benchmark_id AS benchmark_id
            FROM base_pairs bp
            JOIN benchmark_catalog cb ON cb.id = bp.benchmark_id
            WHERE cb.parent_benchmark_id IS NOT NULL
              AND cb.parent_benchmark_id != cb.id
              AND NOT EXISTS (
                  SELECT 1 FROM base_pairs bp2
                  WHERE bp2.composite_slug = bp.composite_slug
                    AND bp2.benchmark_id = cb.parent_benchmark_id
              )
        ),
        composite_benchmark_pairs AS (
            SELECT
                ap.composite_slug,
                cd.composite_display_name,
                ap.benchmark_id
            FROM (
                SELECT * FROM base_pairs
                UNION
                SELECT * FROM phantom_root_pairs
            ) ap
            LEFT JOIN composite_displays cd USING (composite_slug)
        ),
        is_slice_flag AS (
            -- A canonical id is a slice when its parent points at a
            -- *different* benchmark id. Self-parented bare stems (e.g.
            -- gaia → gaia) stay non-slices: they're the root benchmark
            -- with a phantom-or-explicit stem reference.
            SELECT
                cb.id AS benchmark_id,
                (cb.parent_benchmark_id IS NOT NULL
                 AND cb.parent_benchmark_id != cb.id) AS is_slice
            FROM benchmark_catalog cb
        ),
        family_lookup AS (
            -- For non-slice rows, look up family directly. For slice
            -- rows (parent != self), inherit the root's family so
            -- gaia-level-1 lands in the same family as gaia. The
            -- COALESCE picks the slice's parent if set; otherwise the
            -- benchmark's own id (which family_membership_all has a
            -- singleton entry for).
            SELECT
                cb.id AS benchmark_id,
                COALESCE(fm.family_id,         cb.id)                AS family_id,
                COALESCE(fm.family_display_name,
                         cb.display_name, cb.id)                     AS family_display_name
            FROM benchmark_catalog cb
            LEFT JOIN family_membership_all fm
              ON fm.benchmark_id = CASE
                  WHEN cb.parent_benchmark_id IS NOT NULL
                       AND cb.parent_benchmark_id != cb.id
                  THEN cb.parent_benchmark_id
                  ELSE cb.id
                 END
        )
        SELECT
            TIMESTAMP '{sid}' AS snapshot_id,
            cbp.composite_slug,
            cbp.composite_display_name,
            cbp.benchmark_id,

            COALESCE(cb.display_name, cbp.benchmark_id)          AS display_name,
            COALESCE(cb.display_name, cbp.benchmark_id)          AS benchmark_display_name,
            cb.description,
            cb.dataset_repo,
            cb.parent_benchmark_id,
            fl.family_id,
            fl.family_display_name,
            COALESCE(isf.is_slice, FALSE)                        AS is_slice,
            TRY_CAST(from_json(cb.tags, '["VARCHAR"]') AS VARCHAR[]) AS registry_tags,
            TRY_CAST(cb.metadata AS JSON) AS registry_metadata,
            cb.review_status,

            c.benchmark_card_source_path,
            json_extract_string(c.card_j, '$.benchmark_details.name')      AS card_name,
            json_extract_string(c.card_j, '$.benchmark_details.overview')  AS overview,
            json_extract_string(c.card_j, '$.benchmark_details.data_type') AS data_type,
            TRY_CAST(from_json(json_extract(c.card_j, '$.benchmark_details.domains'),     '["VARCHAR"]') AS VARCHAR[]) AS domains,
            TRY_CAST(from_json(json_extract(c.card_j, '$.benchmark_details.languages'),   '["VARCHAR"]') AS VARCHAR[]) AS languages,
            TRY_CAST(from_json(json_extract(c.card_j, '$.benchmark_details.similar_benchmarks'), '["VARCHAR"]') AS VARCHAR[]) AS similar_benchmarks,
            TRY_CAST(from_json(json_extract(c.card_j, '$.benchmark_details.resources'),   '["VARCHAR"]') AS VARCHAR[]) AS resources,

            json_extract_string(c.card_j, '$.purpose_and_intended_users.goal')       AS goal,
            TRY_CAST(from_json(json_extract(c.card_j, '$.purpose_and_intended_users.audience'), '["VARCHAR"]') AS VARCHAR[]) AS audience,
            TRY_CAST(from_json(json_extract(c.card_j, '$.purpose_and_intended_users.tasks'),    '["VARCHAR"]') AS VARCHAR[]) AS tasks,
            json_extract_string(c.card_j, '$.purpose_and_intended_users.limitations') AS limitations,
            TRY_CAST(from_json(json_extract(c.card_j, '$.purpose_and_intended_users.out_of_scope_uses'), '["VARCHAR"]') AS VARCHAR[]) AS out_of_scope_uses,

            json_extract_string(c.card_j, '$.data.source')     AS data_source,
            json_extract_string(c.card_j, '$.data.size')       AS data_size,
            json_extract_string(c.card_j, '$.data.format')     AS data_format,
            json_extract_string(c.card_j, '$.data.annotation') AS data_annotation,

            TRY_CAST(from_json(json_extract(c.card_j, '$.methodology.methods'), '["VARCHAR"]') AS VARCHAR[]) AS methods,
            TRY_CAST(from_json(json_extract(c.card_j, '$.methodology.metrics'), '["VARCHAR"]') AS VARCHAR[]) AS card_metrics,
            json_extract_string(c.card_j, '$.methodology.calculation')      AS calculation,
            json_extract_string(c.card_j, '$.methodology.interpretation')   AS interpretation,
            json_extract_string(c.card_j, '$.methodology.baseline_results') AS baseline_results,
            json_extract_string(c.card_j, '$.methodology.validation')       AS validation,

            json_extract_string(c.card_j, '$.ethical_and_legal_considerations.privacy_and_anonymity')        AS privacy_and_anonymity,
            json_extract_string(c.card_j, '$.ethical_and_legal_considerations.data_licensing')               AS data_licensing,
            json_extract_string(c.card_j, '$.ethical_and_legal_considerations.consent_procedures')           AS consent_procedures,
            json_extract_string(c.card_j, '$.ethical_and_legal_considerations.compliance_with_regulations')  AS compliance_with_regulations,

            -- possible_risks: typed STRUCT array. Upstream cards populate
            -- only category, description, url; description is always a LIST
            -- of strings, never a scalar. TRY_CAST returns NULL when the
            -- card omits the field entirely.
            TRY_CAST(from_json(
                json_extract(c.card_j, '$.possible_risks'),
                '[{{"category": "VARCHAR", "description": "VARCHAR[]", "url": "VARCHAR"}}]'
            ) AS STRUCT(category VARCHAR, description VARCHAR[], url VARCHAR)[]) AS possible_risks,
            json_extract(c.card_j, '$.flagged_fields') AS flagged_fields,

            (c.card_j IS NOT NULL) AS card_present,
            json_extract_string(c.card_j, '$._generated_by') AS card_generated_by,
            COALESCE(len(json_keys(json_extract(c.card_j, '$.flagged_fields'))), 0) AS card_flagged_count,
            cmpb.card_missing_count

        FROM composite_benchmark_pairs cbp
        LEFT JOIN benchmark_catalog cb         ON cb.id = cbp.benchmark_id
        LEFT JOIN cards_json c                    ON c.benchmark_id = cbp.benchmark_id
        LEFT JOIN card_missing_per_benchmark cmpb ON cmpb.benchmark_id = cbp.benchmark_id
        LEFT JOIN family_lookup fl                ON fl.benchmark_id = cbp.benchmark_id
        LEFT JOIN is_slice_flag isf               ON isf.benchmark_id = cbp.benchmark_id
        """
    )

    # ---- composites dim --------------------------------------------------
    # One row per composite_slug that has at least one resolved
    # benchmark in the benchmarks dim. Composites whose fact rows are
    # entirely unresolved (registry resolver gap) are excluded so the
    # frontend doesn't render hollow tiles. configs[] is the list of EEE
    # source_configs that funnel into this composite. evals_count = sum
    # of distinct (benchmark, metric) triples across the composite.
    con.execute(
        f"""
        CREATE TABLE composites AS
        WITH display_pick AS (
            -- Most-frequent display name per composite (lexicographic
            -- tie-break) — multi-record composites carry several names
            -- and ANY_VALUE flipped between runs.
            SELECT composite_slug, composite_display_name
            FROM (
                SELECT composite_slug, composite_display_name,
                       ROW_NUMBER() OVER (
                           PARTITION BY composite_slug
                           ORDER BY COUNT(*) DESC, composite_display_name ASC
                       ) AS _rk
                FROM fact_results
                WHERE composite_slug IS NOT NULL
                  AND composite_display_name IS NOT NULL
                GROUP BY composite_slug, composite_display_name
            )
            WHERE _rk = 1
        ),
        composite_configs AS (
            SELECT
                fr.composite_slug,
                MAX(dp.composite_display_name)       AS composite_display_name,
                ARRAY_AGG(DISTINCT fr.source_config ORDER BY fr.source_config)
                    FILTER (WHERE fr.source_config IS NOT NULL) AS source_configs,
                COUNT(DISTINCT (fr.benchmark_key, fr.metric_key))
                    FILTER (WHERE fr.benchmark_key IS NOT NULL
                            AND fr.metric_key      IS NOT NULL) AS evals_count
            FROM fact_results fr
            LEFT JOIN display_pick dp USING (composite_slug)
            WHERE fr.composite_slug IS NOT NULL
            GROUP BY fr.composite_slug
        ),
        live_composites AS (
            SELECT DISTINCT composite_slug FROM benchmarks
        )
        SELECT
            TIMESTAMP '{sid}' AS snapshot_id,
            cc.composite_slug,
            cc.composite_display_name,
            cc.source_configs,
            cc.evals_count
        FROM composite_configs cc
        JOIN live_composites lc USING (composite_slug)
        ORDER BY cc.composite_slug
        """
    )

    # ---- families dim ----------------------------------------------------
    # One row per family_id (curated multi-benchmark families + singleton
    # default families). member_benchmark_keys lists every benchmark id in
    # the family that's actually represented in fact_results for this
    # snapshot — a curated family member that hasn't shown up yet drops
    # off the list rather than appearing with zero data behind it.
    con.execute(
        f"""
        CREATE TABLE families AS
        WITH used_benchmarks AS (
            SELECT DISTINCT benchmark_id FROM fact_results
            WHERE benchmark_id IS NOT NULL
        ),
        family_members AS (
            SELECT
                fm.family_id,
                ANY_VALUE(fm.family_display_name) AS family_display_name,
                ARRAY_AGG(DISTINCT fm.benchmark_id ORDER BY fm.benchmark_id)
                    AS member_benchmark_keys
            FROM family_membership_all fm
            JOIN used_benchmarks ub ON ub.benchmark_id = fm.benchmark_id
            GROUP BY fm.family_id
        )
        SELECT
            TIMESTAMP '{sid}' AS snapshot_id,
            family_id,
            family_display_name,
            member_benchmark_keys
        FROM family_members
        ORDER BY family_id
        """
    )
    con.execute("DROP TABLE family_membership_all")

    # Stage G models-dim: precompute the MODEL DEVELOPER name-pattern CASE
    # so the SQL stays readable. See module-scope MODEL_DEVELOPER_NAME_PATTERNS.
    dev_pattern_case = _model_developer_pattern_case_sql("um.model_key")

    # models.parquet — root grain. One row per `model_aggregation_key`
    # (= transitive variant root for resolved rows, raw string for
    # unresolved). Variants of the same identity collapse into one row;
    # `raw_model_ids` and `variant_keys` expose the per-variant strings
    # and ids that fed into it. `model_id` is the root canonical id (or
    # NULL when unresolved). Registry display fields are looked up by
    # joining canonical_models on the root id; `display_name` falls back
    # to a raw source name; `review_status` is 'unresolved' for rows
    # that don't match canonical so consumers can flag them.
    con.execute(
        f"""
        CREATE TABLE models AS
        WITH used_models AS (
            SELECT
                model_aggregation_key                             AS model_key,
                ANY_VALUE(model_raw)                              AS model_raw_sample,
                ARRAY_AGG(DISTINCT model_raw ORDER BY model_raw)
                    FILTER (WHERE model_raw IS NOT NULL)          AS raw_model_ids,
                ARRAY_AGG(DISTINCT model_key ORDER BY model_key)
                    FILTER (WHERE model_key IS NOT NULL)          AS variant_keys,
                ARRAY_AGG(DISTINCT model_id ORDER BY model_id)
                    FILTER (WHERE model_id IS NOT NULL)           AS leaf_model_ids,
                ARRAY_AGG(DISTINCT model_leaf_id ORDER BY model_leaf_id)
                    FILTER (WHERE model_leaf_id IS NOT NULL)      AS resolved_leaf_ids,
                -- Whether any record states a developer for the model.
                BOOL_OR(model_developer_raw IS NOT NULL)          AS states_developer
            FROM fact_results
            WHERE model_aggregation_key IS NOT NULL
            GROUP BY model_aggregation_key
        ),
        -- Earliest snapshot release_date across the resolved leaves
        -- that aggregate into this model_key. Lets Stage J's view
        -- surface a per-snapshot release date even when the family
        -- pointer canonical's `release_date` is NULL — the common
        -- shape post-Gap-A where dated snapshots become first-class
        -- canonicals with their own `release_date` and the family
        -- pointer is a moving label without one. MIN picks the
        -- model's earliest known snapshot, which is "when the family
        -- first shipped."
        --
        -- Guarded against cutoff-shaped leaf dates: a few registry
        -- drafts were synced with the family's KNOWLEDGE CUTOFF in
        -- `release_date` (`openai/gpt-5-chat` carried GPT-5's
        -- 2024-09-30 cutoff), and because this is a MIN, one such leaf
        -- backdates the whole family — GPT-5 shipped 2025-08-07 but
        -- every card read "2024-09-30". A leaf date that merely echoes
        -- a cutoff the family canonical itself declares is not
        -- evidence of a release, so drop it before aggregating. When
        -- that leaves nothing, the COALESCE below falls through to the
        -- family canonical's own date, which is the curated value.
        family_cutoffs AS (
            SELECT DISTINCT
                um.model_key,
                UNNEST(TRY_CAST(
                    from_json(
                        json_extract(fam.metadata, '$.knowledge_cutoffs'),
                        '["VARCHAR"]'
                    ) AS VARCHAR[]
                )) AS cutoff
            FROM used_models um
            JOIN canonical_models fam ON fam.id = um.model_key
            WHERE json_extract(fam.metadata, '$.knowledge_cutoffs') IS NOT NULL
        ),
        -- Split out of `leaf_release` so the cutoff anti-join is not a
        -- non-inner join against the lateral UNNEST, which DuckDB
        -- rejects as a correlated join.
        leaf_dates AS (
            SELECT
                um.model_key,
                leaf_cm.release_date AS leaf_release_date,
                leaf_cm.params_billions AS leaf_params_billions
            FROM used_models um,
                 UNNEST(um.resolved_leaf_ids) AS t(leaf_id)
            LEFT JOIN canonical_models leaf_cm ON leaf_cm.id = t.leaf_id
        ),
        leaf_release AS (
            SELECT
                ld.model_key,
                MIN(ld.leaf_release_date) FILTER (
                    WHERE fc.cutoff IS NULL
                ) AS leaf_release_date,
                -- The leaves' size when they agree, at the precision they
                -- agree on (235.67 and 235.68 publish 235.7); no size when
                -- they disagree at one decimal.
                CASE
                    WHEN COUNT(DISTINCT ld.leaf_params_billions)
                         FILTER (WHERE ld.leaf_params_billions > 0) = 1
                    THEN MIN(ld.leaf_params_billions) FILTER (WHERE ld.leaf_params_billions > 0)
                    WHEN COUNT(DISTINCT ROUND(ld.leaf_params_billions, 2))
                         FILTER (WHERE ld.leaf_params_billions > 0) = 1
                    THEN ROUND(MIN(ld.leaf_params_billions) FILTER (WHERE ld.leaf_params_billions > 0), 2)
                    WHEN COUNT(DISTINCT ROUND(ld.leaf_params_billions, 1))
                         FILTER (WHERE ld.leaf_params_billions > 0) = 1
                    THEN ROUND(MIN(ld.leaf_params_billions) FILTER (WHERE ld.leaf_params_billions > 0), 1)
                END AS leaf_params_billions
            FROM leaf_dates ld
            LEFT JOIN family_cutoffs fc
                   ON fc.model_key = ld.model_key
                  AND fc.cutoff = ld.leaf_release_date
            GROUP BY ld.model_key
        )
        SELECT
            TIMESTAMP '{sid}' AS snapshot_id,
            um.model_key,
            cm.id                                            AS model_id,
            um.raw_model_ids,
            um.variant_keys,
            um.leaf_model_ids,
            um.resolved_leaf_ids,

            COALESCE(
                cm.display_name,
                -- For unresolved HF-shaped raws (`org/name`), drop the
                -- org prefix so display matches the resolved-row
                -- convention: name carries the model, developer carries
                -- the org separately. The full raw id is preserved in
                -- `raw_model_ids` / `model_key` for callers needing the
                -- original string.
                CASE
                    WHEN um.model_raw_sample LIKE '%/%'
                         AND length(split_part(um.model_raw_sample, '/', 2)) > 0
                    THEN split_part(um.model_raw_sample, '/', 2)
                    ELSE um.model_raw_sample
                END
            )                                                AS display_name,
            cm.developer,
            cm.org_id,
            cm.family,
            cm.architecture,
            COALESCE(cm.params_billions, lr.leaf_params_billions) AS params_billions,
            cm.parent_model_id,
            -- Model-resolution-rework end-state names (registry-side, in
            -- place): `root_model_id` -> `model_group_id` (the always-present
            -- group key; self at root), `model_family_id` is the STRUCTURAL
            -- family-release id (the M3 family walk), `lineage_origin_org_id`
            -- -> `lineage_origin_model_org_id`. Emit the new canonical names
            -- plus the legacy `root_model_id` alias for back-compat.
            cm.model_group_id,
            cm.model_group_id                                AS root_model_id,
            cm.model_family_id                               AS model_family_id,
            cm.lineage_origin_model_id,
            cm.lineage_origin_model_org_id,
            cm.lineage_origin_model_org_id                   AS lineage_origin_org_id,
            cm.resolution_source,
            cm.resolution_granularity,
            cm.open_weights,
            -- Prefer the leaf-aggregated date over the family pointer's
            -- own release_date. NULL on both sides yields NULL, which
            -- the frontend renders as "—" via formatDateShort.
            COALESCE(lr.leaf_release_date, cm.release_date)  AS release_date,
            -- Modalities surfaced as VARCHAR[] for the views; on `models`
            -- dim we keep the JSON-encoded form to round-trip cleanly via
            -- parquet readers that don't support nested arrays in joins.
            TRY_CAST(from_json(cm.input_modalities, '["VARCHAR"]') AS VARCHAR[])  AS input_modalities,
            TRY_CAST(from_json(cm.output_modalities, '["VARCHAR"]') AS VARCHAR[]) AS output_modalities,
            cm.parents                                       AS lineage_parents,
            TRY_CAST(from_json(cm.tags, '["VARCHAR"]') AS VARCHAR[]) AS registry_tags,
            TRY_CAST(cm.metadata AS JSON)                    AS registry_metadata,
            COALESCE(cm.review_status, 'unresolved')         AS review_status,

            -- Developer/org backfill priority. "Model developer" includes
            -- individuals (HF community uploaders) — not just labs — so the
            -- raw slug prefix is a legitimate developer identity even when
            -- the registry has no canonical org for it.
            --   1. canonical_models.org_id → co.*  (registry-truthful)
            --   2. canonical_models.lineage_origin_model_org_id → co_lineage.*
            --      (registry hit but org_id missing, e.g. xiaomi/mimo-v2)
            --   3. split_part(model_key, '/', 1) → co_slug.*
            --      (registry miss, slug carries an org we know — e.g.
            --       `openai/gpt-5-...` matches canonical orgs.id='openai',
            --       so we render polished "OpenAI" rather than the slug).
            --      The slug resolves through the registry's org aliases,
            --      so `meta-llama/...` reads Meta as a resolved Meta model does.
            --   4. name-pattern → co_pattern.*
            --      Orgless display names like `chatgpt-4o-latest`,
            --      `claude-3-5-opus`, `Qwen2-72B-Instruct` map to a
            --      canonical org via MODEL_DEVELOPER_NAME_PATTERNS.
            --   5. raw slug prefix as-is — `jaspionjader/Llama-…-merged` etc.
            --      Filters the literal `unknown` placeholder so it isn't
            --      treated as a developer, and needs a record that states a
            --      developer for the model: a namespace no record stands
            --      behind (the datafix overlay withdraws one cut from the
            --      model's own name) is not a developer. Casing reflects what
            --      the source uploaded (slug-style for community, polished
            --      for known orgs via step 3).
            COALESCE(
                co.display_name,
                co_lineage.display_name,
                co_slug.display_name,
                co_pattern.display_name,
                CASE
                    WHEN um.model_key LIKE '%/%'
                         AND length(split_part(um.model_key, '/', 1)) > 0
                         AND split_part(um.model_key, '/', 1) != 'unknown'
                         AND um.states_developer
                    THEN split_part(um.model_key, '/', 1)
                END
            )                                                                            AS org_display_name,
            COALESCE(co.website,       co_lineage.website,       co_slug.website,       co_pattern.website)       AS org_website,
            COALESCE(co.hf_org,        co_lineage.hf_org,        co_slug.hf_org,        co_pattern.hf_org)        AS org_hf_org,
            COALESCE(co.kind,          co_lineage.kind,          co_slug.kind,          co_pattern.kind)          AS org_kind,
            COALESCE(co.parent_org_id, co_lineage.parent_org_id, co_slug.parent_org_id, co_pattern.parent_org_id) AS org_parent_id

        FROM used_models um
        LEFT JOIN canonical_models cm ON cm.id = um.model_key
        LEFT JOIN leaf_release lr     ON lr.model_key = um.model_key
        LEFT JOIN canonical_orgs co         ON co.id         = cm.org_id
        LEFT JOIN canonical_orgs co_lineage ON co_lineage.id = cm.lineage_origin_model_org_id
        LEFT JOIN canonical_orgs co_slug    ON co_slug.id    = COALESCE(
            CASE WHEN um.model_key LIKE '%/%' THEN resolve_canonical_id(
                split_part(um.model_key, '/', 1), 'developer_org', NULL) END,
            split_part(um.model_key, '/', 1))
        LEFT JOIN canonical_orgs co_pattern ON co_pattern.id = ({dev_pattern_case})
        """
    )

    # Surface registry-staleness signals on the models dim. A model_key
    # that didn't match `canonical_models.id` indicates either (a) the
    # registry hasn't synced this model yet — operator must run
    # `eval-entity-registry sync` and push to entity-registry-data — or
    # (b) the producer's join key (model_aggregation_key) carries the
    # raw HF id rather than the registry slug. Either way the row
    # surfaces with NULL metadata in the warehouse, so consumers
    # deserve a heads-up; HF-shaped misses are particularly noteworthy
    # because the registry's auto-create path would normally have
    # populated those.
    # When the canonical lookup misses, `model_aggregation_key` falls
    # back to the raw `model_raw` (the Stage E COALESCE), so on
    # the `models` dim that raw value lands in `model_key` itself —
    # detecting HF-shape there avoids a re-join to fact_results.
    miss_total, miss_hf_shaped = con.execute(
        """
        SELECT
            COUNT(*) FILTER (WHERE model_id IS NULL),
            COUNT(*) FILTER (
                WHERE model_id IS NULL
                  AND model_key LIKE '%/%'
                  AND length(split_part(model_key, '/', 1)) > 0
            )
        FROM models
        """
    ).fetchone() or (0, 0)
    if miss_total:
        log.warning(
            "Stage G: %d models row(s) had no canonical_models match "
            "(%d look like HF ids — stale registry snapshot, or new "
            "upstream models not yet seeded in the registry). "
            "Consumers will see NULL metadata for these models; "
            "view-layer falls developer back to the raw org prefix.",
            miss_total, miss_hf_shaped,
        )

    # Developer coverage on the models dim. "Model developer" is intentionally
    # broad — labs, academic groups, and individual HF uploaders all count.
    # The breakdown distinguishes registry-rich (canonical org) from raw-slug
    # fallback (community uploaders) so operators can see both kinds of
    # coverage and decide which gaps are worth investing in (canonicalising
    # a high-traffic uploader vs adding a name-pattern rule).
    cov_pattern_case = _model_developer_pattern_case_sql("m.model_key")
    cov = con.execute(
        f"""
        SELECT
            COUNT(*)                                                AS total,
            -- Rich resolution: registry knew the org, the slug prefix
            -- matched a canonical org, or a name pattern matched.
            COUNT(*) FILTER (
                WHERE COALESCE(
                    co_match.id, co_lineage_match.id,
                    co_slug_match.id, co_pattern_match.id
                ) IS NOT NULL
            )                                                       AS resolved_canonical,
            -- Raw-slug fallback: developer is the HF user/org slug because
            -- no canonical_orgs row matched. Each distinct prefix here is a
            -- candidate for promotion to seed/orgs.yaml if it's a real lab.
            COUNT(*) FILTER (
                WHERE org_display_name IS NOT NULL
                  AND COALESCE(
                      co_match.id, co_lineage_match.id,
                      co_slug_match.id, co_pattern_match.id
                  ) IS NULL
            )                                                       AS resolved_raw_slug,
            -- Orgless display names that didn't match any pattern. These
            -- are Fix-2 candidates: extend MODEL_DEVELOPER_NAME_PATTERNS
            -- once a pattern is identified.
            COUNT(*) FILTER (WHERE org_display_name IS NULL)        AS unresolved_orgless
        FROM models m
        LEFT JOIN canonical_models cm_match ON cm_match.id = m.model_key
        LEFT JOIN canonical_orgs co_match
            ON co_match.id = cm_match.org_id
        LEFT JOIN canonical_orgs co_lineage_match
            ON co_lineage_match.id = cm_match.lineage_origin_model_org_id
        LEFT JOIN canonical_orgs co_slug_match
            ON co_slug_match.id = split_part(m.model_key, '/', 1)
        LEFT JOIN canonical_orgs co_pattern_match
            ON co_pattern_match.id = ({cov_pattern_case})
        """
    ).fetchone() or (0, 0, 0, 0)
    cov_total, cov_canonical, cov_raw_slug, cov_orgless = cov
    cov_distinct_devs = con.execute(
        "SELECT COUNT(DISTINCT org_display_name) FROM models WHERE org_display_name IS NOT NULL"
    ).fetchone()[0]
    cov_rate = ((cov_canonical + cov_raw_slug) / cov_total) if cov_total else 0.0
    log.info(
        "Stage G developer coverage: %d/%d models (%.1f%%) have a developer; "
        "%d distinct developers in total. Breakdown — %d via canonical org "
        "(registry/slug match), %d via raw slug fallback (community "
        "uploaders), %d orgless display names (needs name→org pattern "
        "table).",
        cov_canonical + cov_raw_slug, cov_total, cov_rate * 100,
        cov_distinct_devs, cov_canonical, cov_raw_slug, cov_orgless,
    )


# ---------------------------------------------------------------------------
# Stage H removed — completeness is per-row, computed in Stage E.
# Stage G derives benchmarks.card_missing_count inline from fact_results.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Stage I — emit Parquet
# ---------------------------------------------------------------------------


# fact_id makes the sort total — the five-column prefix ties for
# multi-slice/multi-record triples and left row order (and thus the emitted
# bytes) run-to-run unstable. Clustered on the EFFECTIVE metric identity
# (metric_key), which is what every consumer groups and filters by. Shared
# with Stage J's re-emit so the two writes agree on physical order.
FACT_RESULTS_SORT_KEY = (
    "(composite_slug, model_key, benchmark_id, metric_key, slice_key, fact_id)"
)


def _page_metric_order_sql(*, base_metric: str, preferred_metric: str,
                           metadata: str, models: str, rows: str,
                           metric: str) -> str:
    """ORDER BY terms that put a page's default metric first.

    The registry's preferred metric, then a metric that measures the task
    ahead of one that only describes the run (`metadata.role = diagnostic`),
    then widest distinct-model coverage, most rows, metric id. One definition,
    because the page's default metric and the metric a model's headline run
    condition is chosen on have to be the same metric."""
    return (
        f"COALESCE({base_metric} = {preferred_metric}, FALSE) DESC, "
        f"{_diagnostic_role_sql(metadata)} ASC, "
        # Older versions often cover more models than the current index.
        f"{aa_index.version_sql(metric)} DESC NULLS LAST, "
        f"{models} DESC, {rows} DESC, {metric} ASC"
    )


def _headline_protocol_order_sql(alias: str) -> str | None:
    """ORDER BY term preferring curated `headline_protocol` arms when declared.

    Returns None when no curated collection declares `headline_protocol`,
    keeping the arm ordering SQL unchanged for collections without one.
    """
    clauses: list[str] = []
    for cid, entry in sorted(collections_src.load_curated().items()):
        hp = entry.get("headline_protocol")
        if not isinstance(hp, dict) or not hp:
            continue
        cid_q = cid.replace("'", "''")
        mismatch_terms: list[str] = []
        match_terms: list[str] = []
        for key, val in sorted(hp.items()):
            key_q = str(key).replace("'", "''")
            val_str = ("true" if val else "false") if isinstance(val, bool) else str(val)
            val_q = val_str.replace("'", "''")
            extracted = f"json_extract_string({alias}.protocol_condition, '$.{key_q}')"
            mismatch_terms.append(
                f"CASE WHEN {extracted} IS NOT NULL AND {extracted} <> '{val_q}' "
                f"THEN 1 ELSE 0 END"
            )
            match_terms.append(
                f"CASE WHEN {extracted} = '{val_q}' THEN 1 ELSE 0 END"
            )
        mismatches = " + ".join(mismatch_terms)
        matches = " + ".join(match_terms)
        clauses.append(
            f"WHEN {alias}.collection_id = '{cid_q}' AND ({mismatches}) = 0 "
            f"AND ({matches}) > 0 THEN 0 "
            f"WHEN {alias}.collection_id = '{cid_q}' AND ({mismatches}) > 0 THEN 2"
        )
    if not clauses:
        return None
    return "CASE " + " ".join(clauses) + " ELSE 1 END ASC"


def _arm_order_sql(alias: str, first: str) -> str:
    """ORDER BY terms that rank a model's protocol arms over `_erv_page_arms`
    rows, with `first` (the caller's own leading term) slotted in after the
    rules nothing overrides.

    An arm whose feedback could not be read sorts after a known-clean one,
    whatever else recommends it. Then any curated `headline_protocol` arm
    preference for that collection. Then `first`. Then the best-scoring arm,
    and the condition's name so the order is total over arms. Answer-feedback
    arms never reach this order: `_erv_page_arms` leaves them out, and it
    never holds a reported and a derived row for one cell, so no term here
    chooses between the two. One definition, because the run condition and
    the headline row have to rank arms the same way or the run condition
    names a row that does not win."""
    terms = [
        f"CASE WHEN COALESCE(json_extract_string({alias}.protocol_condition, "
        f"'$.feedback'), 'none') = 'unknown' THEN 1 ELSE 0 END ASC",
    ]
    hp_term = _headline_protocol_order_sql(alias)
    if hp_term is not None:
        terms.append(hp_term)
    terms.extend([
        first,
        f"{alias}._arm_best DESC NULLS LAST",
        f"COALESCE({alias}.protocol_condition, '') ASC",
    ])
    return ", ".join(terms)


def _diagnostic_role_sql(metadata_expr: str) -> str:
    """1 when the registry marks this metric's role `diagnostic`, else 0.

    A diagnostic metric describes how a run went — cost, latency, response
    length, degeneration, invalid-rate, rank, uncertainty — rather than how
    well the model did the task. Ordering on this demotes them when a page's
    headline metric is chosen automatically."""
    return (
        "CASE WHEN json_extract_string("
        f"{metadata_expr}, '$.role') = 'diagnostic' THEN 1 ELSE 0 END"
    )


def _pooled_value_aggregates_sql(col: str, prefix: str) -> str:
    """Pooled median for one score column over a cell's value rows.

    Computed for both layers — first-party value rows and all value rows — so
    the outer SELECT can prefer first-party when it scored and fall through
    otherwise. Complete suite rollups (`derived`, unweighted mean) are built
    separately in `_build_slice_parent_candidates`.
    """
    parts: list[str] = []
    for tag, flt in (
        (
            "fp",
            f"_is_value_row AND evaluator_relationship = 'first_party' "
            f"AND {col} IS NOT NULL",
        ),
        ("all", f"_is_value_row AND {col} IS NOT NULL"),
    ):
        parts.append(f"MEDIAN({col}) FILTER (WHERE {flt}) AS {prefix}_median_{tag}")
    return ",\n                ".join(parts)


def _pooled_value_pick_sql(prefix: str, alias: str = "ta") -> str:
    """The pooled cell value out of `_pooled_value_aggregates_sql`, preferring
    the first-party layer when it produced a score."""
    return f"COALESCE({alias}.{prefix}_median_fp, {alias}.{prefix}_median_all)"


def _pooled_aggregation_pick_sql(alias: str = "ta") -> str:
    """How a pooled cell's number was computed, for `value_aggregation`. NULL
    when only one row went in — nothing was aggregated."""
    return f"CASE WHEN {alias}._n_value_rows <= 1 THEN NULL ELSE '{AGG_MEDIAN}' END"


def _qualify_sort_key(sort_key: str, alias: str) -> str:
    """Prefix every bare column in a sort key with a table alias, for the
    emit that joins fact_results to the headline map."""
    return re.sub(r"(?<![\w.])(\w+)", rf"{alias}.\1", sort_key)


def stage_i_emit_warehouse_parquets(con, out_dir: Path, snapshot_id: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = snapshot_id_to_sql(snapshot_id)
    for table, sort_key in [
        ("fact_results", FACT_RESULTS_SORT_KEY),
        ("benchmarks", "(composite_slug, benchmark_id)"),
        ("composites", "(composite_slug)"),
        ("families", "(family_id)"),
        ("models", "(model_key)"),
    ]:
        path = out_dir / f"{table}.parquet"
        con.execute(
            f"""
            COPY (SELECT {explicit_projection_sql(con, table)} FROM {table}
                  ORDER BY {sort_key} NULLS LAST)
            TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

    # canonical_metrics is COPYed straight from the registry; inject
    # snapshot_id so it satisfies the append-only contract every other
    # warehouse table follows.
    path = out_dir / "canonical_metrics.parquet"
    con.execute(
        f"""
        COPY (
            SELECT TIMESTAMP '{sid}' AS snapshot_id, *
            FROM canonical_metrics
            ORDER BY id NULLS LAST
        )
        TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # collection_trajectories.parquet: vendored trajectories joined
    # to resolved ids — the collection dashboard's data source. Only emitted
    # when a collection adapter actually loaded trajectories this run.
    collections_src.create_collection_tables(con)
    n_traj = con.execute(
        "SELECT count(*) FROM collection_trajectories_raw"
    ).fetchone()[0]
    if n_traj:
        path = out_dir / "collection_trajectories.parquet"
        # Tie-break digest over the row's own columns, in declared order and
        # NULL-safe. `CAST(t AS VARCHAR)` would digest DuckDB's struct
        # serialisation, an implementation detail that can respell between
        # versions and silently reorder the file for identical data.
        traj_digest = "md5(" + " || ".join(
            f'md5(COALESCE(CAST(t."{c}" AS VARCHAR), \'\'))'
            for c in (r[0] for r in con.execute(
                "DESCRIBE SELECT * FROM collection_trajectories_raw").fetchall())
        ) + ")"
        con.execute(
            f"""
            COPY (
                SELECT
                    TIMESTAMP '{sid}' AS snapshot_id,
                    t.*,
                    ids.model_id,
                    ids.benchmark_id,
                    -- canonical-or-raw keys, same convention as the rest
                    -- of the warehouse: never NULL, fall back to the raw
                    -- string when the registry has no canonical entry.
                    COALESCE(ids.model_key, t.model_raw)         AS model_key,
                    COALESCE(ids.benchmark_key, t.benchmark_raw) AS benchmark_key
                FROM collection_trajectories_raw t
                LEFT JOIN (
                    -- (collection, model_raw, config) → resolved ids, read
                    -- off the collection's synthetic fact rows so the
                    -- trajectories inherit exactly the resolution the
                    -- warehouse shipped. benchmark_raw on trajectories is
                    -- the benchmark config name by extractor contract.
                    SELECT collection_id, model_raw, source_config,
                           MAX(model_id)      AS model_id,
                           MAX(benchmark_id)  AS benchmark_id,
                           MAX(model_key)     AS model_key,
                           MAX(benchmark_key) AS benchmark_key
                    FROM fact_results
                    WHERE evaluation_id IN
                          (SELECT evaluation_id FROM collection_member_ids)
                    GROUP BY 1, 2, 3
                ) ids
                  ON ids.collection_id = t.collection_id
                 AND ids.model_raw     = t.model_raw
                 AND ids.source_config = t.benchmark_raw
                -- Total order: the natural key is not unique (a task can
                -- carry several unstitched pieces under one trajectory_idx,
                -- and idx is NULL for some extractors), so the whole row is
                -- the final tie-break. Without it two identical runs emit
                -- the same rows in a different order.
                ORDER BY t.collection_id, t.benchmark_raw, t.model_raw,
                         t.protocol_condition, t.task_id,
                         t.trajectory_idx NULLS LAST,
                         t.source_record_uuids, {traj_digest}
            )
            TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        log.info("Stage I: emitted collection_trajectories.parquet (%d rows)", n_traj)
    else:
        (out_dir / "collection_trajectories.parquet").unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Stage J — view-layer materialisation
# ---------------------------------------------------------------------------


def _ensure_merged_view_inputs(con) -> None:
    """Stage J can run on a connection rebuilt from emitted parquets
    (tests' view-materialise helpers, `--from-stage J` over a pre-fold
    cache) that lacks the Stage A registry tables the fold/merged logic
    reads, or the Stage G catalog built from them. Create empty stand-ins:
    folds simply don't apply and the merged view degrades to empty rather
    than raising CatalogException.
    """
    for table, shape in (
        ("benchmark_metric_folds", "benchmark_metric_folds"),
        ("benchmark_catalog", "canonical_benchmarks"),
    ):
        ddl = ", ".join(f"{c} {t}" for c, t in _DIM_SCHEMAS[shape])
        con.execute(f"CREATE TABLE IF NOT EXISTS {table} ({ddl})")
    cols = {
        r[0] for r in con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'fact_results'"
        ).fetchall()
    }
    if cols and "score_details_json" not in cols:
        con.execute("ALTER TABLE fact_results ADD COLUMN score_details_json VARCHAR")


def stage_j_eval_results_view(
    con,
    snapshot_id: str,
    eee_revision: str | None = None,
    unlinked_collections: frozenset[str] = frozenset(),
) -> None:
    """Materialise `eval_results_view` — one row per (composite, benchmark,
    metric, model, protocol condition, judge condition, split). Foundation
    view: models_view + evals_view fan out from this.

    The view is denormalised so the frontend's `ModelResultForBenchmark`
    cast is a no-op spread. JOINs onto `models`, `benchmarks`, and
    `canonical_metrics` happen here so the read side never JOINs.

    **Representative score rule** — a triple may have multiple fact rows
    (different orgs, setup variants). The view collapses to one row per
    triple. Score is the median over fact rows, layered: prefer first-party
    scores when any exist; else all rows. NULL when every row's score is
    NULL. Per-row context (timestamps, source metadata, instance pointer,
    eval library) comes from a representative row chosen by:
    `(score IS NOT NULL DESC, evaluator_relationship='first_party' DESC,
      evaluation_id ASC)`.

    **Position / total / percentile** — per `(benchmark_id, metric_id)`
    partition, HEADLINE rows are ranked honouring `lower_is_better`.
    Non-headline rows (extra judge conditions, extra protocol arms) and
    NULL-score rows survive in the view for coverage purposes but are
    excluded from `position` / `total`. `percentile` =
    `1 - (position-1) / (total-1)`.

    **Unlinked collections**: rows whose representative collection_id is in
    `unlinked_collections` were derived from a processed private extract and
    get NULL `eee_record_url` and `instance_file_url`. A synthetic cell is not
    necessarily represented by a public member record, and its retained raw
    sample pointer must not become a public link. Other rows are unaffected.

    **Headline** — `fact_headline` (materialised here) maps every fact row
    to the one condition row that represents its (composite, benchmark,
    metric, model) cell. Every page-level rollup, here and in the sidecars,
    filters on it.
    """
    from eval_card_backend.canonicalise import resolution_hotfixes

    sid = snapshot_id_to_sql(snapshot_id)
    _ensure_merged_view_inputs(con)
    # One categorisation per benchmark; every view, aggregate and sidecar
    # reads this table.
    evalcard_tags.build_benchmark_categories(con)

    # Repo + revision for building eee_record_url deep-links back to the
    # raw EEE source records. `main` is a safe default — records are
    # addressed by a stable repo-relative file path, so /resolve/main/<path>
    # resolves without pinning. Pass the resolved commit SHA in for
    # immutable links.
    eee_repo = EEE_DATASET_REPO
    eee_rev = eee_revision or "main"

    unlinked_case = ""
    if unlinked_collections:
        quoted = ", ".join(
            "'" + c.replace("'", "''") + "'" for c in sorted(unlinked_collections)
        )
        unlinked_case = f"WHEN rep_collection_id IN ({quoted}) THEN NULL"

    eval_annotation_struct_type = (
        "STRUCT("
        f"reproducibility_gap {_REPRODUCIBILITY_GAP_STRUCT},"
        "provenance STRUCT("
        "  source_type VARCHAR,"
        "  evaluator_relationship VARCHAR,"
        "  organization_name VARCHAR"
        "),"
        # `comparability_status` is the group-level verdict behind both
        # divergence blocks; `has_divergence` is NULL whenever it is not
        # `ok`, and NULL there means "not assessable", never "no divergence".
        "comparability_status VARCHAR,"
        "variant_divergence STRUCT("
        "  has_divergence BOOLEAN,"
        "  magnitude DOUBLE,"
        "  threshold DOUBLE,"
        "  basis VARCHAR,"
        '  differing_fields STRUCT(field VARCHAR, "values" JSON)[]'
        "),"
        "cross_party_divergence STRUCT("
        "  has_divergence BOOLEAN,"
        "  magnitude DOUBLE,"
        "  threshold DOUBLE,"
        "  basis VARCHAR,"
        '  differing_fields STRUCT(field VARCHAR, "values" JSON)[],'
        "  organization_count INTEGER"
        ")"
        ")"
    )

    aggregate_components_type = (
        "STRUCT("
        "evaluation_id VARCHAR,"
        "composite_slug VARCHAR,"
        "composite_display_name VARCHAR,"
        "score DOUBLE,"
        "normalized_score DOUBLE,"
        "evaluation_timestamp TIMESTAMP,"
        "source_name VARCHAR,"
        "source_type VARCHAR,"
        "source_organization_name VARCHAR,"
        "evaluator_relationship VARCHAR,"
        "model_id VARCHAR,"
        "model_display_name VARCHAR,"
        "model_raw VARCHAR,"
        "inference_platform VARCHAR"
        ")[]"
    )

    # D6 scale-copy dedupe. A source that publishes one measurement twice —
    # its own scale and an already-rescaled copy — leaves two fact rows that
    # are one number. They collapse only when every other thing about the
    # measurement matches (same source record, identity, slice, protocol,
    # judge set, response count) and the converted copy lands on the
    # unconverted one within 1e-6; the row that needed no conversion is the
    # survivor. Anything looser would delete independent runs that merely
    # agree (1023-vs-1024 responses, 509-vs-1024).
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _erv_scale_copies AS
        WITH cand AS (
            SELECT fact_id, source_record_path, composite_slug, benchmark_key,
                   metric_key, model_aggregation_key, slice_key,
                   protocol_condition, split, scale_conversion, score_canonical,
                   -- the judge SET, not the condition: the two copies carry
                   -- the source's two labels for the same judged run
                   CAST(json_extract(judge_condition, '$.judges') AS VARCHAR)
                       AS _judges,
                   json_extract_string(metric_additional_details,
                                       '$.response_count') AS _responses
            FROM fact_results
            WHERE source_record_path IS NOT NULL
              AND score_canonical IS NOT NULL
              AND scale_conversion IN ('curated', 'none')
        )
        SELECT DISTINCT c.fact_id
        FROM cand c
        JOIN cand k
          ON k.source_record_path    = c.source_record_path
         AND k.composite_slug        = c.composite_slug
         AND k.benchmark_key         = c.benchmark_key
         AND k.metric_key            = c.metric_key
         AND k.model_aggregation_key = c.model_aggregation_key
         AND k.slice_key             IS NOT DISTINCT FROM c.slice_key
         AND k.protocol_condition    IS NOT DISTINCT FROM c.protocol_condition
         AND k.split                 IS NOT DISTINCT FROM c.split
         AND k._judges               IS NOT DISTINCT FROM c._judges
         -- both absent = one measurement reported twice; exactly one
         -- absent = we cannot tell the runs apart, so keep both
         AND k._responses            IS NOT DISTINCT FROM c._responses
         AND k.scale_conversion = 'none'
         AND c.scale_conversion = 'curated'
         AND abs(k.score_canonical - c.score_canonical) <= 1e-6
        """
    )
    n_scale_copies = con.execute(
        "SELECT count(*) FROM _erv_scale_copies"
    ).fetchone()[0]
    if n_scale_copies:
        log.info(
            "stage J: dedupe dropped %d converted scale-copy fact row(s) in "
            "favour of the source's own canonical-scale row", n_scale_copies,
        )

    # Condition-grain rows — one per (composite, model, benchmark, metric,
    # protocol condition, judge condition, split), with the representative fact
    # row attached. Its own table so the headline mapping below and the
    # view itself read exactly the same rows.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _erv_tri AS
        WITH
        tris AS (
            -- Triples are at root grain: keyed on
            -- (composite_slug, model_aggregation_key, benchmark_key,
            -- metric_key). Variants of the same identity collapse into
            -- one triple; rows whose model, benchmark, or metric failed
            -- to resolve still flow through via the raw fallback baked
            -- into each `*_key`. `fact_results.org_display` carries the
            -- de-aliased eval-provider name (canonical when registered,
            -- raw otherwise — see Stage D's `joined` CTE).
            -- `_leaf_display_name` is the registry's name for the fact's own
            -- model id, which `aggregate_components` lists per reading.
            SELECT fr.*, leaf_cm.display_name AS _leaf_display_name
            FROM fact_results fr
            LEFT JOIN canonical_models leaf_cm ON leaf_cm.id = fr.model_id
            WHERE fact_id NOT IN (SELECT fact_id FROM _erv_scale_copies)
              AND model_aggregation_key IS NOT NULL
              AND benchmark_key         IS NOT NULL
              AND metric_key            IS NOT NULL
              AND composite_slug        IS NOT NULL
            QUALIFY {kaggle_boards.drop_unscored_parts_sql()}
        ),
        cell_level AS (
            -- Which submitted aggregation level speaks for this cell.
            --
            -- A page shows one number per (model, benchmark, metric,
            -- conditions), and until now that number was a median over every
            -- fact in the cell. Where a source publishes its own benchmark
            -- total alongside the per-subject rows it was computed from, that
            -- median is a number nobody reported: MMLU's three answer-
            -- extraction totals plus 183 subject rows medianed to 0.750 where
            -- the publisher reported 0.704.
            --
            -- The cell takes its WHOLE observations if it has any: rows that
            -- measured the benchmark itself rather than a part of it. Several
            -- of them are repeated measurements of one quantity — reruns,
            -- repeated leaderboard records, MMLU's three answer-extraction
            -- filters, MATH's two lm-eval tasks, GPQA's few-shot and
            -- zero-shot arms — and pool by median.
            --
            -- Parts NEVER enter a whole's value. That is the defect this rule
            -- exists for: MMLU's 183 subject rows used to median in with its
            -- three totals and publish 0.750 where the source reported 0.704.
            --
            -- With no whole at all, the parts can still make one, but only
            -- when the registry says what the benchmark consists of and every
            -- one of those atomic children has a value here — then the suite
            -- value is their mean (`_build_slice_parent_candidates`).
            -- Otherwise the rows pool as the pipeline always pooled them,
            -- labelled `pooled_parts` so the page says the number is a
            -- pooling of parts rather than anything the source published, and
            -- the cell is named in the log.
            --
            -- `whole` is the LABEL, and it is claimed only where resolution
            -- verified one: `observation_role = 'whole'`, not merely
            -- `NOT is_part`. Most of HELM is neither — a flat or spaced name
            -- the structured path declines to read resolves through the plain
            -- alias index, which says nothing about what the row measured.
            -- Those cells pool exactly as they always have and are labelled
            -- `pooled` (or `single`, for a cell holding one row), so the page
            -- stops asserting that 34 subjects are 34 readings of the whole.
            --
            -- `split` is part of the cell: a run on `test` and a run on
            -- `validation` are two measurements, so they never pool. Stage D
            -- has already given a bare total the split its own parts state,
            -- so a source's total and the parts it was computed from land in
            -- one cell; NULL (unstated) groups as one value like the other
            -- condition columns.
            SELECT composite_slug, model_aggregation_key, benchmark_key,
                   metric_key, protocol_condition, judge_condition, split,
                   CASE
                       WHEN BOOL_OR(observation_role = 'whole'
                                    AND score IS NOT NULL)
                            THEN 'whole'
                       {_cell_level_tail_sql()}
                   END AS _value_level
            FROM tris
            GROUP BY 1, 2, 3, 4, 5, 6, 7
        ),
        tris_levelled AS (
            SELECT t.*, cl._value_level,
                   CASE cl._value_level
                       -- the whole observations speak; the parts stay out
                       WHEN 'whole'        THEN NOT t.is_part
                       -- one row, which is its own value
                       WHEN 'single'       THEN TRUE
                       -- Nothing verified, so nothing is preferred: the
                       -- unread rows pool as they always did. Parts stay out
                       -- for the same reason they stay out of a whole — a
                       -- subject row is known to be narrower than the rows
                       -- beside it even when those rows are unread.
                       WHEN 'pooled'       THEN NOT t.is_part
                       -- no whole: every row pools, or none does
                       WHEN 'pooled_parts' THEN TRUE
                       ELSE FALSE
                   END AS _is_value_row
            FROM tris t
            JOIN cell_level cl
              ON cl.composite_slug        = t.composite_slug
             AND cl.model_aggregation_key = t.model_aggregation_key
             AND cl.benchmark_key         = t.benchmark_key
             AND cl.metric_key            = t.metric_key
             AND cl.protocol_condition    IS NOT DISTINCT FROM t.protocol_condition
             AND cl.judge_condition       IS NOT DISTINCT FROM t.judge_condition
             AND cl.split                 IS NOT DISTINCT FROM t.split
        ),
        tri_agg AS (
            -- protocol_condition, judge_condition and split join the
            -- grouping key: one view row per (protocol point, judge
            -- condition, dataset split). NULL-condition rows (all ordinary
            -- sources) group exactly as before — DuckDB GROUP BY treats
            -- NULLs as one group. Reruns carrying the identical condition
            -- still pool (median below).
            SELECT
                composite_slug, model_aggregation_key, benchmark_key, metric_key,
                protocol_condition, judge_condition, split,
                -- Functionally determined by metric_key; carried so every
                -- registry lookup downstream (bounds, display name, the
                -- benchmark's preferred metric) reads the un-qualified id.
                MAX(metric_base_key) AS metric_base_key,
                MAX(metric_qualifier) AS metric_qualifier,
                -- How many facts are in the cell at all, kept for the
                -- diagnostic log; the view publishes the number of facts the
                -- VALUE came from (see `_value_input_count`), which is what
                -- `aggregate_components` lists.
                CAST(COUNT(*) AS INTEGER) AS cell_fact_count,
                _value_level,
                -- How many facts the shown value was computed from, and
                -- whether it is one fact's own number. Per-fact context
                -- (uncertainty, generation config, record pointer) is only
                -- true of the cell when it is: a median over several runs has
                -- no single standard error or temperature.
                CAST(COALESCE(
                    COUNT(*) FILTER (
                        WHERE _is_value_row
                          AND evaluator_relationship = 'first_party'
                          AND score IS NOT NULL
                    ),
                    0
                ) AS INTEGER) AS _n_value_first_party,
                CAST(COUNT(*) FILTER (
                    WHERE _is_value_row AND score IS NOT NULL
                ) AS INTEGER) AS _n_value_rows,
                -- The item counts the value's facts state, over the same
                -- rows and first-party preference as the value.
                MIN(n_items_min) FILTER (
                    WHERE _is_value_row
                      AND evaluator_relationship = 'first_party'
                      AND score IS NOT NULL
                ) AS _n_items_min_fp,
                MIN(n_items_min) FILTER (
                    WHERE _is_value_row AND score IS NOT NULL
                ) AS _n_items_min_all,
                MAX(n_items_max) FILTER (
                    WHERE _is_value_row
                      AND evaluator_relationship = 'first_party'
                      AND score IS NOT NULL
                ) AS _n_items_max_fp,
                MAX(n_items_max) FILTER (
                    WHERE _is_value_row AND score IS NOT NULL
                ) AS _n_items_max_all,
                -- Pooled statistics over the value rows, on the PUBLISHED
                -- scale. Only meaningful when every value row is on the same
                -- scale — see `_n_value_scale_classes` below and the
                -- `rep_score` that the outer SELECT derives from the two.
                {_pooled_value_aggregates_sql("score", "_pub")},
                -- How many conversion classes the value rows span. A win rate
                -- published as 1 by one source and as 100 by another is one
                -- measurement on two scales: their published median (50.5) is
                -- a number on no scale at all. More than one class here means
                -- the cell has no single published scale, and the canonical
                -- one is the only scale its rows share.
                -- Counted over the same rows the value came from, so the
                -- first-party preference below applies to the scale question
                -- too: 0 first-party rows means the fallback set decides.
                COALESCE(
                    NULLIF(CAST(COUNT(DISTINCT scale_conversion) FILTER (
                        WHERE _is_value_row
                          AND evaluator_relationship = 'first_party'
                          AND score IS NOT NULL
                    ) AS INTEGER), 0),
                    CAST(COUNT(DISTINCT scale_conversion) FILTER (
                        WHERE _is_value_row AND score IS NOT NULL
                    ) AS INTEGER)
                ) AS _n_value_scale_classes,
                -- Canonical-scale twin, pooled the same way. Stage D already
                -- placed every row on the renamed metric's registry scale, so
                -- this view never re-derives a conversion.
                {_pooled_value_aggregates_sql("score_canonical", "_can")},
                -- The source's own label for the shown number, and how many
                -- distinct labels went into it. A median over rows the source
                -- named differently has no one label, so the view shows none.
                arg_min(metric_source_label, fact_id)
                    FILTER (WHERE _is_value_row AND metric_source_label IS NOT NULL)
                                                         AS _value_metric_source_label,
                CAST(COUNT(DISTINCT metric_source_label) FILTER (
                    WHERE _is_value_row AND metric_source_label IS NOT NULL
                ) AS INTEGER)                            AS _n_value_metric_source_labels,
                -- The facts behind a derived value, for the row's
                -- `aggregate_components`. Ordered by fact_id so the emitted
                -- parquet is byte-stable.
                ARRAY_AGG(struct_pack(
                    evaluation_id          := evaluation_id,
                    composite_slug         := composite_slug,
                    composite_display_name := composite_display_name,
                    score                  := score,
                    normalized_score       := CAST(NULL AS DOUBLE),
                    evaluation_timestamp   := {ts_cast_sql("evaluation_timestamp")},
                    source_name            := org_display,
                    source_type            := source_type,
                    source_organization_name := org_raw,
                    evaluator_relationship := evaluator_relationship,
                    model_id               := model_id,
                    model_display_name     := _leaf_display_name,
                    model_raw              := model_raw,
                    inference_platform     := inference_platform
                ) ORDER BY fact_id)
                    FILTER (WHERE _is_value_row AND score IS NOT NULL)
                                                         AS _value_components,
                -- The triple's conversion class: the class the value rows
                -- actually converted under, preferring a converted row over a
                -- flagged one; arg_min on fact_id keeps the pick stable. The
                -- first-party layer comes first for the same reason the value
                -- prefers it — the label has to describe the number shown.
                COALESCE(
                    arg_min(scale_conversion, fact_id) FILTER (
                        WHERE _is_value_row
                          AND evaluator_relationship = 'first_party'
                          AND score_canonical IS NOT NULL),
                    arg_min(scale_conversion, fact_id)
                        FILTER (WHERE _is_value_row AND score_canonical IS NOT NULL),
                    arg_min(scale_conversion, fact_id)
                        FILTER (WHERE _is_value_row AND score IS NOT NULL),
                    arg_min(scale_conversion, fact_id)
                ) AS _scale_conversion_rep,
                BOOL_OR(evaluator_relationship = 'first_party') AS has_first_party,
                BOOL_OR(evaluator_relationship = 'third_party') AS has_third_party,
                -- ORDER BY the distinct expr so the array element order is
                -- run-to-run stable (set content is already deterministic;
                -- only the ordering varied under unordered aggregation).
                ARRAY_AGG(DISTINCT evaluator_relationship ORDER BY evaluator_relationship)
                    FILTER (WHERE evaluator_relationship IS NOT NULL)
                    AS evaluator_relationships,
                ARRAY_AGG(DISTINCT org_display ORDER BY org_display)
                    FILTER (WHERE org_display IS NOT NULL)
                    AS reporting_orgs,
                -- Provenance signals (`is_multi_source`, `first_party_only`)
                -- are computed at the (model, benchmark) level in Stage F.1
                -- and so are constant across all (slice, metric) rows in this
                -- triple — ANY_VALUE is exact.
                --
                -- Comparability signals (variant + cross-party divergence)
                -- are computed at (model, benchmark, slice, metric) in
                -- Stage F.2, so different slices on the same metric carry
                -- different values. The triple-level rollup uses BOOL_OR
                -- for booleans ("does any slice diverge?") and MAX for
                -- magnitudes / org counts ("worst slice"). Threshold + basis
                -- are derived from per-metric metric_config and stay
                -- constant; differing_fields and scores_by_organization
                -- vary per-slice, so the representative is pinned to the
                -- lowest fact_id (arg_min) — ANY_VALUE made the pick
                -- run-to-run unstable and the emitted parquet
                -- byte-nondeterministic. AVG is rounded to 12 decimals to
                -- squash float summation-order noise (~1e-16 flips).
                arg_min(scores_by_organization, fact_id)
                    FILTER (WHERE scores_by_organization IS NOT NULL)
                                                         AS scores_by_organization,
                MAX(is_multi_source)                     AS is_multi_source,
                MAX(first_party_only)                    AS first_party_only,
                -- A triple can span several comparability groups (slices,
                -- which are not part of this grain).
                -- Precedence mixed_scale > no_bounds > ok: the triple is
                -- only as comparable as its least comparable group.
                CASE
                    WHEN BOOL_OR(comparability_status = 'mixed_scale') THEN 'mixed_scale'
                    WHEN BOOL_OR(comparability_status = 'no_bounds')   THEN 'no_bounds'
                    WHEN BOOL_OR(comparability_status = 'ok')          THEN 'ok'
                END                                      AS comparability_status,
                -- BOOL_OR alone drops NULLs, so a group that could not be
                -- assessed next to one that agreed would read FALSE — "we
                -- compared and they agree" about rows nobody compared. A
                -- real divergence still wins; otherwise any non-`ok`
                -- contributor collapses the rollup to NULL.
                {_divergence_rollup_sql("has_variant_divergence")}
                                                         AS has_variant_divergence,
                {_divergence_rollup_sql("has_cross_party_divergence")}
                                                         AS has_cross_party_divergence,
                MAX(variant_divergence_magnitude)        AS variant_divergence_magnitude,
                MAX(variant_divergence_threshold)        AS variant_divergence_threshold,
                MAX(variant_threshold_basis)             AS variant_threshold_basis,
                arg_min(variant_differing_fields, fact_id)
                    FILTER (WHERE variant_differing_fields IS NOT NULL)
                                                         AS variant_differing_fields,
                MAX(cross_party_divergence_magnitude)    AS cross_party_divergence_magnitude,
                MAX(cross_party_divergence_threshold)    AS cross_party_divergence_threshold,
                MAX(cross_party_threshold_basis)         AS cross_party_threshold_basis,
                arg_min(cross_party_differing_fields, fact_id)
                    FILTER (WHERE cross_party_differing_fields IS NOT NULL)
                                                         AS cross_party_differing_fields,
                MAX(cross_party_org_count)                  AS cross_party_org_count,
                ROUND({order_free_avg_sql("completeness_score")}, 12)
                                                         AS triple_avg_completeness
            FROM tris_levelled
            GROUP BY composite_slug, model_aggregation_key, benchmark_key,
                     metric_key, protocol_condition, judge_condition, split,
                     _value_level
        ),
        tri_rep_ranked AS (
            -- Pick one representative fact row per triple.
            -- Order: scored rows first → first-party first → lowest
            -- evaluation_id → lowest fact_id. fact_id is the final total
            -- tiebreak: a triple can hold several fact rows sharing the
            -- same evaluation_id (different result_idx) or several
            -- first-party scored rows, leaving evaluation_id ASC tied and
            -- the representative — which sources rep_score and every other
            -- rep_* scalar surfaced on eval_results_view — arbitrary and
            -- run-to-run unstable. fact_id is unique per fact row.
            SELECT *,
                ROW_NUMBER() OVER (
                    PARTITION BY composite_slug, model_aggregation_key,
                                 benchmark_key, metric_key, protocol_condition,
                                 judge_condition, split
                    ORDER BY
                        -- A row that did not contribute to the shown value
                        -- cannot represent it; a cell with no value at all
                        -- still keeps a representative for coverage.
                        CASE WHEN _is_value_row THEN 0 ELSE 1 END ASC,
                        CASE WHEN score IS NULL THEN 1 ELSE 0 END ASC,
                        CASE WHEN evaluator_relationship = 'first_party' THEN 0 ELSE 1 END ASC,
                        evaluation_id ASC,
                        fact_id ASC
                ) AS _rep_rank
            FROM tris_levelled
        ),
        tri_rep AS (
            SELECT * FROM tri_rep_ranked WHERE _rep_rank = 1
        )
        SELECT
                ta.*,
                {_pooled_value_pick_sql("_can")} AS _score_canonical,
                {_pooled_aggregation_pick_sql()} AS _value_aggregation,
                -- The shown number and the scale it is on, decided together.
                -- With one conversion class the cell publishes the source's
                -- own number, as it always has. With several, no published
                -- scale is shared by the rows, so the cell publishes the
                -- canonical-scale value and says `mixed`; `score_published`
                -- goes NULL further down, because no single number was ever
                -- published for this cell.
                CASE WHEN ta._n_value_scale_classes > 1
                     THEN {_pooled_value_pick_sql("_can")}
                     ELSE {_pooled_value_pick_sql("_pub")}
                END                           AS rep_score,
                CASE WHEN ta._n_value_scale_classes > 1
                     THEN 'mixed'
                     ELSE ta._scale_conversion_rep
                END                           AS scale_conversion,
                -- How many facts the shown value came from, after the
                -- first-party preference inside the winning level.
                CASE WHEN ta._n_value_first_party > 0
                     THEN ta._n_value_first_party
                     ELSE ta._n_value_rows
                END                           AS fact_row_count,
                CASE WHEN ta._n_value_first_party > 0
                     THEN ta._n_items_min_fp
                     ELSE ta._n_items_min_all
                END                           AS _n_items_min,
                CASE WHEN ta._n_value_first_party > 0
                     THEN ta._n_items_max_fp
                     ELSE ta._n_items_max_all
                END                           AS _n_items_max,
                (CASE WHEN ta._n_value_first_party > 0
                      THEN ta._n_value_first_party
                      ELSE ta._n_value_rows
                 END) = 1                     AS _value_single_fact,
                tr.collection_id              AS rep_collection_id,
                tr.evaluation_id              AS rep_evaluation_id,
                tr.fact_id                    AS rep_fact_id,
                tr.retrieved_timestamp        AS rep_retrieved_timestamp,
                tr.evaluation_timestamp       AS rep_evaluation_timestamp,
                tr.benchmark_updated          AS rep_benchmark_updated,
                tr.evaluator_relationship     AS rep_evaluator_relationship,
                tr.is_verified_evaluator      AS rep_is_verified_evaluator,
                tr.provenance_source_type     AS rep_provenance_source_type,
                tr.org_raw                    AS rep_org_raw,
                -- De-aliased evaluator org per row (same name space as
                -- evaluator_names). Consumed by evals_view to build
                -- verified_evaluator_names; surfaced on the view as an
                -- intermediate provenance column.
                tr.org_display                AS rep_org_display,
                tr.source_type                AS rep_source_type,
                tr.source_organization_url    AS rep_source_org_url,
                tr.eval_library_name          AS rep_eval_library_name,
                tr.eval_library_version       AS rep_eval_library_version,
                tr.score_se                   AS rep_score_se,
                tr.score_sd                   AS rep_score_sd,
                tr.score_ci_lower             AS rep_ci_lower,
                tr.score_ci_upper             AS rep_ci_upper,
                tr.score_ci_level             AS rep_ci_level,
                -- Uncertainty on the canonical scale (Stage D): CI endpoints
                -- take the affine conversion, SE and SD its magnitude.
                tr.score_se_canonical         AS rep_score_se_canonical,
                tr.score_sd_canonical         AS rep_score_sd_canonical,
                tr.score_ci_lower_canonical   AS rep_ci_lower_canonical,
                tr.score_ci_upper_canonical   AS rep_ci_upper_canonical,
                -- Source label of the representative published number. Kept
                -- at row grain on purpose: one renamed metric can carry
                -- several source labels, and there is no page-level answer.
                tr.metric_source_label        AS rep_metric_source_label,
                tr.n_samples                  AS rep_n_samples,
                tr.score_details_json         AS rep_score_details_json,
                tr.lower_is_better            AS rep_lower_is_better,
                tr.lower_is_better_source     AS rep_lower_is_better_source,
                tr.metric_unit                AS rep_metric_unit,
                tr.parent_benchmark_id        AS rep_parent_benchmark_id,
                tr.model_raw                  AS rep_model_raw,
                -- Model-resolution-rework per-row provenance from the
                -- representative fact row (resolver output, Stage C).
                tr.inference_platform         AS rep_inference_platform,
                tr.resolution_source          AS rep_resolution_source,
                tr.resolution_granularity     AS rep_resolution_granularity,
                tr.instance_file_path         AS rep_instance_file_path,
                tr.instance_file_format       AS rep_instance_file_format,
                tr.instance_rows              AS rep_instance_rows,
                tr.source_record_path         AS rep_source_record_path,
                -- Generation config from the representative fact row.
                -- Re-assembled into a STRUCT below to round-trip the shape
                -- the EEE source carried + the frontend's GenerationConfig
                -- TS interface expects.
                tr.temperature                AS rep_temperature,
                tr.top_p                      AS rep_top_p,
                tr.top_k                      AS rep_top_k,
                tr.max_tokens                 AS rep_max_tokens,
                tr.prompt_template            AS rep_prompt_template,
                tr.reasoning                  AS rep_reasoning,
                tr.generation_additional_details AS rep_generation_additional_details
            FROM tri_agg ta
            -- Explicit ON (not USING): protocol_condition is NULL for all
            -- ordinary rows and USING-equality would drop them; IS NOT
            -- DISTINCT FROM matches NULLs.
            JOIN tri_rep tr
              ON tr.composite_slug        = ta.composite_slug
             AND tr.model_aggregation_key = ta.model_aggregation_key
             AND tr.benchmark_key         = ta.benchmark_key
             AND tr.metric_key            = ta.metric_key
             AND tr.protocol_condition    IS NOT DISTINCT FROM ta.protocol_condition
             AND tr.judge_condition       IS NOT DISTINCT FROM ta.judge_condition
             AND tr.split                 IS NOT DISTINCT FROM ta.split
        """
    )

    _log_cells_without_aggregate(con)

    # The view's rows for the cells the sources reported, complete except for
    # the headline flag and the rank it gates. Those two wait for the headline
    # pick, and the pick reads the suite rows derived from these rows, so the
    # order is: cells, derived suite rows, one headline pick over both, view.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _erv_cells AS
        WITH joined AS (
            SELECT
                ta.*,
                m.model_id                    AS m_model_id,
                m.display_name                AS m_display_name,
                m.developer                   AS m_developer,
                m.org_display_name            AS m_org_display_name,
                m.architecture                AS m_architecture,
                m.params_billions             AS m_params_billions,
                m.release_date                AS m_release_date,
                m.open_weights                AS m_open_weights,
                m.input_modalities            AS m_input_modalities,
                m.output_modalities           AS m_output_modalities,
                m.registry_metadata           AS m_registry_metadata,
                m.resolution_source           AS m_resolution_source,
                -- The variant tail joins the display name too, so three
                -- readings of one metric are distinguishable on the page.
                cmet.display_name
                    || COALESCE(' (' || ta.metric_qualifier || ')', '')
                                              AS metric_display_name,
                -- Registry bounds behind the view's min_score / max_score /
                -- score_normalized. An infinite side (the registry's
                -- "unbounded by definition") is folded to NULL here so
                -- those columns read exactly as they did for a NULL bound
                -- ([0, 1] defaults) instead of a 0/inf range that would
                -- normalise every score to 0.
                CASE WHEN isinf(cmet.min_score) THEN NULL ELSE cmet.min_score END AS cmet_min_score,
                CASE WHEN isinf(cmet.max_score) THEN NULL ELSE cmet.max_score END AS cmet_max_score,
                b.parent_benchmark_id         AS b_parent_benchmark_id,
                b.composite_display_name      AS b_composite_display_name,
                b.family_id                   AS b_family_id,
                b.family_display_name         AS b_family_display_name,
                b.is_slice                    AS b_is_slice,
                bt.derived_tags                AS b_derived_tags,
                -- Pulled through so eval_results_view.source_data uses the
                -- same fill rule as evals_view.source_data (was previously
                -- hard-coded NULL on this view, causing schema drift).
                b.display_name                AS b_display_name,
                b.dataset_repo                AS b_dataset_repo,
                b.data_format                 AS b_data_format,
                b.resources                   AS b_resources,
                -- Parent benchmark's display name (dim self-join below).
                pb.display_name               AS pb_display_name
            FROM _erv_tri ta
            -- Join keys are root-grain. `models.model_key` is the
            -- transitive root id; `benchmarks.benchmark_id` and
            -- `canonical_metrics.id` are canonical ids — the LEFT JOIN
            -- harmlessly returns NULLs for raw-only rows that have no
            -- canonical dim entry, and per-row display falls back to
            -- the raw string baked into the key.
            LEFT JOIN models m              ON m.model_key    = ta.model_aggregation_key
            LEFT JOIN benchmarks b          ON b.composite_slug = ta.composite_slug
                                            AND b.benchmark_id  = ta.benchmark_key
            LEFT JOIN benchmark_categories bt ON bt.benchmark_id = b.benchmark_id
            -- Self-join the benchmarks dim on the row's parent so slice
            -- rows can surface the parent's actual display name (the dim
            -- already carries the parent row per composite — phantom
            -- roots included).
            LEFT JOIN benchmarks pb         ON pb.composite_slug = ta.composite_slug
                                            AND pb.benchmark_id  = b.parent_benchmark_id
            -- `metric_key` is already the renamed identity (Stage C/D), so
            -- this IS the effective metric's registry row — no fold
            -- re-derivation, and no second metrics join.
            LEFT JOIN canonical_metrics cmet ON cmet.id       = ta.metric_base_key
        ),
        contexted AS (
            -- Per-fact context only survives when the cell's value IS one
            -- fact's number. A median over MMLU's three extraction filters
            -- has no single standard error, no one temperature and no one
            -- source record: showing the representative fact's would present
            -- one run's setup as the setup behind a pooled figure. Those
            -- fields go NULL and `aggregate_components` lists the inputs
            -- instead. The label follows the same rule with one relaxation:
            -- a pool whose facts all carry the SAME source label keeps it.
            SELECT * REPLACE (
                CASE WHEN _value_single_fact THEN rep_score_se END
                    AS rep_score_se,
                CASE WHEN _value_single_fact THEN rep_score_sd END
                    AS rep_score_sd,
                CASE WHEN _value_single_fact THEN rep_ci_lower END
                    AS rep_ci_lower,
                CASE WHEN _value_single_fact THEN rep_ci_upper END
                    AS rep_ci_upper,
                CASE WHEN _value_single_fact THEN rep_ci_level END
                    AS rep_ci_level,
                CASE WHEN _value_single_fact THEN rep_score_se_canonical END
                    AS rep_score_se_canonical,
                CASE WHEN _value_single_fact THEN rep_score_sd_canonical END
                    AS rep_score_sd_canonical,
                CASE WHEN _value_single_fact THEN rep_ci_lower_canonical END
                    AS rep_ci_lower_canonical,
                CASE WHEN _value_single_fact THEN rep_ci_upper_canonical END
                    AS rep_ci_upper_canonical,
                CASE WHEN _value_single_fact THEN rep_n_samples END
                    AS rep_n_samples,
                CASE WHEN _value_single_fact THEN rep_score_details_json END
                    AS rep_score_details_json,
                CASE WHEN _value_single_fact THEN rep_temperature END
                    AS rep_temperature,
                CASE WHEN _value_single_fact THEN rep_top_p END
                    AS rep_top_p,
                CASE WHEN _value_single_fact THEN rep_top_k END
                    AS rep_top_k,
                CASE WHEN _value_single_fact THEN rep_max_tokens END
                    AS rep_max_tokens,
                CASE WHEN _value_single_fact THEN rep_prompt_template END
                    AS rep_prompt_template,
                CASE WHEN _value_single_fact THEN rep_reasoning END
                    AS rep_reasoning,
                CASE WHEN _value_single_fact
                     THEN rep_generation_additional_details END
                    AS rep_generation_additional_details,
                CASE WHEN _value_single_fact THEN rep_source_record_path END
                    AS rep_source_record_path,
                CASE WHEN _value_single_fact THEN rep_instance_file_path END
                    AS rep_instance_file_path,
                CASE WHEN _value_single_fact THEN rep_instance_file_format END
                    AS rep_instance_file_format,
                CASE WHEN _value_single_fact THEN rep_instance_rows END
                    AS rep_instance_rows,
                CASE WHEN _n_value_metric_source_labels = 1
                     THEN _value_metric_source_label END
                    AS rep_metric_source_label
            )
            FROM joined
        )
        SELECT
            TIMESTAMP '{sid}' AS snapshot_id,
            url_encode_udf(composite_slug || '/' || benchmark_key) AS evaluation_id,
            metric_summary_id_udf(benchmark_key, metric_key)       AS metric_summary_id,
            composite_slug,
            b_composite_display_name                             AS composite_display_name,
            benchmark_key                                        AS benchmark_id,
            b_family_id                                          AS family_id,
            b_family_display_name                                AS family_display_name,
            COALESCE(b_is_slice, FALSE)                          AS is_slice,
            -- parent_benchmark_id mirrors the contract on
            -- the comparison-index sidecar:
            -- null for roots, the parent benchmark id for slices.
            -- The dim sometimes stores parent_benchmark_id == benchmark_id
            -- for roots, so gate on is_slice rather than trusting the raw
            -- column value.
            CASE WHEN COALESCE(b_is_slice, FALSE)
                 THEN b_parent_benchmark_id
                 ELSE NULL END                                   AS parent_benchmark_id,
            -- The parent benchmark's own display name (NOT the composite
            -- label) — slice-fold titles read this so cross-benchmark
            -- suites don't title groups with the suite name. Same
            -- fallback-to-id rule as the dim's display_name.
            CASE WHEN COALESCE(b_is_slice, FALSE)
                 THEN COALESCE(pb_display_name, b_parent_benchmark_id)
                 ELSE NULL END                                   AS parent_benchmark_display_name,
            metric_key                                           AS metric_id,
            -- The registry id behind `metric_id` once a scoring-variant tail
            -- is appended, plus the tail itself. Equal to `metric_id` /
            -- NULL on every row that carries no qualifier.
            metric_base_key                                      AS metric_base_id,
            metric_qualifier,
            -- Which submitted aggregation level produced this row's value:
            -- `root` the source's own benchmark total, `subgroup` its group
            -- rollups, `single` a lone observation, `derived` a rollup this
            -- pipeline computed from slice children, `none` a cell left
            -- without a value because only task-level rows exist.
            _value_level                                         AS value_level,
            -- How the shown number was computed from its inputs, and — on a
            -- suite row rolled up from registry task children — how much of
            -- the expected task set went into it. NULL on an ordinary row:
            -- there is no task set to be complete about.
            _value_aggregation                                   AS value_aggregation,
            CAST(NULL AS INTEGER)                                AS children_present,
            CAST(NULL AS INTEGER)                                AS children_expected,
            model_aggregation_key                                AS model_key,
            m_model_id                                           AS model_id,
            url_encode_udf(model_aggregation_key)                AS model_route_id,

            -- model_info: denormalised display context. `id` reflects the
            -- canonical id when known and falls back to the raw source name
            -- so unresolved models still expose a stable identifier.
            -- `developer` falls through canonical org → free-text developer
            -- → raw HF id prefix. The third tier fires only for a model whose
            -- key has no namespace while its raw id has one; a namespaced
            -- key's developer is decided once, in Stage G.
            -- `review_status='unresolved'` on `models` still distinguishes
            -- these from canonically-resolved rows.
            CAST({{
                'name':              COALESCE(m_display_name, rep_model_raw),
                'id':                COALESCE(model_id, rep_model_raw),
                'developer':         COALESCE(
                    m_org_display_name,
                    m_developer,
                    CASE
                        WHEN rep_model_raw LIKE '%/%'
                             AND model_aggregation_key NOT LIKE '%/%'
                             AND length(split_part(rep_model_raw, '/', 1)) > 0
                        THEN split_part(rep_model_raw, '/', 1)
                        ELSE NULL
                    END
                ),
                -- Per-run serving platform from the resolver output
                -- (model-resolution-rework). NULL when the resolution
                -- carried no platform signal.
                'inference_platform': rep_inference_platform,
                'inference_engine':   NULL,
                'model_version':     NULL,
                'architecture':      m_architecture,
                -- parameter_count: prefer the canonical's params, else
                -- best-effort regex from the raw HF id (e.g.
                -- 'Llama-3-OffsetBias-RM-8B' → '8B', 'Mixtral-8x7B' →
                -- '8x7B'). Anchored to delimiters so digits inside
                -- other tokens don't match. `K` is excluded to avoid
                -- context-length false positives ('phi-3-mini-4k').
                'parameter_count':   COALESCE(
                    CASE WHEN m_params_billions IS NOT NULL
                         THEN CAST(m_params_billions AS VARCHAR) || 'B'
                         ELSE NULL END,
                    CASE WHEN NOT {resolution_hotfixes.stacked_system_size_unknown_sql("model_aggregation_key")}
                    THEN NULLIF(upper(regexp_extract(
                        rep_model_raw,
                        '(?:^|[/_\\- ])((?:\\d+x)?\\d+(?:\\.\\d+)?[BbMm])(?:[/_\\- ]|$)',
                        1
                    )), '') END
                ),
                -- release_date: prefer the canonical's date, else
                -- best-effort regex on the raw HF id's snapshot suffix.
                --   trailing `-YYYY-MM-DD`            → that date
                --   trailing `-YYYYMMDD` (compact)    → reformat as YYYY-MM-DD
                --   trailing `-YYYY-MM`               → year-month
                -- Bare 4-digit MMDD codes ('kimi-k2-0905') are skipped —
                -- no year context to ground them. Only fires when the
                -- canonical date is NULL, never overrides registry data.
                'release_date':      COALESCE(
                    m_release_date,
                    CASE
                        WHEN regexp_matches(rep_model_raw, '-20\\d{{2}}-\\d{{2}}-\\d{{2}}$')
                            THEN regexp_extract(rep_model_raw, '-(20\\d{{2}}-\\d{{2}}-\\d{{2}})$', 1)
                        WHEN regexp_matches(rep_model_raw, '-20\\d{{6}}$')
                            THEN regexp_replace(
                                rep_model_raw,
                                '.*-(20\\d{{2}})(\\d{{2}})(\\d{{2}})$',
                                '\\1-\\2-\\3'
                            )
                        WHEN regexp_matches(rep_model_raw, '-20\\d{{2}}-\\d{{2}}$')
                            THEN regexp_extract(rep_model_raw, '-(20\\d{{2}}-\\d{{2}})$', 1)
                        ELSE NULL
                    END
                ),
                'model_url':         {_model_url_sql("m_registry_metadata", "m_resolution_source", "m_model_id")},
                'open_weights':      m_open_weights,
                'modalities':        {{
                    'input':  m_input_modalities,
                    'output': m_output_modalities
                }}
            }} AS STRUCT(
                name VARCHAR, id VARCHAR, developer VARCHAR,
                inference_platform VARCHAR, inference_engine VARCHAR,
                model_version VARCHAR, architecture VARCHAR,
                parameter_count VARCHAR, release_date VARCHAR,
                model_url VARCHAR,
                open_weights BOOLEAN,
                modalities STRUCT(input VARCHAR[], output VARCHAR[])
            )) AS model_info,

            -- generation_config: re-assembled from the representative fact
            -- row's exploded fields. Mirrors `lib/benchmark-schema.ts`'s
            -- `GenerationConfig` interface — `generation_args` carries the
            -- decoder knobs (temperature/top_p/top_k/max_tokens/reasoning),
            -- `prompt_template` is the surface form, `additional_details`
            -- is the EEE catch-all JSON. `num_few_shot` isn't tracked in
            -- the producer's flattening (Stage D drops it); reserved as
            -- NULL until upstream EEE rows surface it.
            CAST({{
                'num_few_shot':       NULL,
                'generation_args':    {{
                    'temperature': rep_temperature,
                    'top_p':       rep_top_p,
                    'top_k':       rep_top_k,
                    'max_tokens':  rep_max_tokens,
                    'reasoning':   rep_reasoning
                }},
                'additional_details': rep_generation_additional_details,
                'prompt_template':    rep_prompt_template
            }} AS STRUCT(
                num_few_shot       INTEGER,
                generation_args    STRUCT(
                    temperature DOUBLE,
                    top_p       DOUBLE,
                    top_k       DOUBLE,
                    max_tokens  INTEGER,
                    reasoning   BOOLEAN
                ),
                additional_details VARCHAR,
                prompt_template    VARCHAR
            )) AS generation_config,

            metric_display_name,
            rep_metric_unit                                       AS metric_unit,
            rep_lower_is_better                                   AS lower_is_better,
            rep_lower_is_better_source                            AS lower_is_better_source,
            b_derived_tags                                        AS derived_tags,
            COALESCE(cmet_min_score, 0)                           AS min_score,
            COALESCE(cmet_max_score, 1)                           AS max_score,
            -- Normalised against the renamed metric's registry bounds, on
            -- the CANONICAL score: normalising a published 1-10 WildBench
            -- number against [0, 1] would clamp every model to 1.
            CASE
                -- A cell with no value has no normalised value either. Without
                -- this guard the clamp turns a NULL score into 1.0 — a cell the
                -- pipeline declined to score would read as a perfect one.
                WHEN _score_canonical IS NULL THEN NULL
                -- No registry bounds (absent, or infinite by definition) means
                -- no scale to normalise against, and there is no default one:
                -- clamping an Arena Elo of 945-1620 into [0, 1] reported every
                -- Arena model as a perfect 1.0. NULL says "not normalisable",
                -- and AVG skips it, so the page average covers only the rows
                -- that really have a scale.
                WHEN cmet_min_score IS NULL OR cmet_max_score IS NULL THEN NULL
                WHEN rep_lower_is_better IS NULL THEN NULL
                WHEN (cmet_max_score - cmet_min_score) <= 0 THEN 0
                WHEN rep_lower_is_better
                    THEN GREATEST(0, LEAST(1,
                        1.0 - (_score_canonical - cmet_min_score)
                              / (cmet_max_score - cmet_min_score)))
                ELSE GREATEST(0, LEAST(1,
                    (_score_canonical - cmet_min_score)
                    / (cmet_max_score - cmet_min_score)))
            END                                                   AS score_normalized,
            regexp_replace(
                regexp_replace(metric_summary_id_udf(benchmark_key, metric_key),
                    '_(stderr|std_err|standard_error)$', '', 'i'),
                '_(acc|accuracy|score|value|result)$', '', 'i'
            )                                                     AS metric_pair_key,

            -- Displayed score. A `curated` conversion is a registry-stated
            -- fact about the source's scale (WildBench's 1-10 rating IS
            -- wb-score on [0, 1]), so the canonical number is the one to
            -- show and the published one moves to `score_published`. Every
            -- other class — including a detected div100/mul100 — keeps
            -- publishing the source's own number, as it always has.
            -- Uncertainty follows the same rule, from the canonical columns.
            -- A `mixed` cell already carries the canonical value in
            -- `rep_score` (its rows share no published scale), so `score` is
            -- that value and `score_published` is NULL — there is no one
            -- number the sources published for this cell.
            CASE WHEN scale_conversion = 'curated'
                 THEN _score_canonical ELSE rep_score END       AS score,
            CASE WHEN scale_conversion = 'mixed'
                 THEN NULL ELSE rep_score END                   AS score_published,
            CAST({{
                'score':             CASE WHEN scale_conversion = 'curated'
                                          THEN _score_canonical ELSE rep_score END,
                'standard_error':    CASE WHEN scale_conversion = 'curated'
                                          THEN rep_score_se_canonical
                                          ELSE rep_score_se END,
                'standard_deviation': CASE WHEN scale_conversion = 'curated'
                                          THEN rep_score_sd_canonical
                                          ELSE rep_score_sd END,
                'sample_size':       rep_n_samples,
                'confidence_interval': {{
                    'lower':             CASE WHEN scale_conversion = 'curated'
                                              THEN rep_ci_lower_canonical
                                              ELSE rep_ci_lower END,
                    'upper':             CASE WHEN scale_conversion = 'curated'
                                              THEN rep_ci_upper_canonical
                                              ELSE rep_ci_upper END,
                    'confidence_level':  rep_ci_level
                }},
                'population': CASE
                    WHEN rep_score_details_json IS NOT NULL
                     AND (
                         json_extract_string(rep_score_details_json, '$.conditioning_label') IS NOT NULL
                         OR json_extract_string(rep_score_details_json, '$.conditioned_on') IS NOT NULL
                         OR json_extract_string(rep_score_details_json, '$.n_engaged') IS NOT NULL
                         OR json_extract_string(rep_score_details_json, '$.n_scored') IS NOT NULL
                         OR json_extract_string(rep_score_details_json, '$.n_total') IS NOT NULL
                         OR json_extract_string(rep_score_details_json, '$.cluster_unit') IS NOT NULL
                         OR json_extract_string(rep_score_details_json, '$.n_clusters') IS NOT NULL
                     )
                    THEN {{
                        'n_scored': TRY_CAST(COALESCE(
                            json_extract_string(rep_score_details_json, '$.n_scored'),
                            json_extract_string(rep_score_details_json, '$.n_engaged')
                        ) AS INTEGER),
                        'n_engaged': TRY_CAST(
                            json_extract_string(rep_score_details_json, '$.n_engaged')
                        AS INTEGER),
                        'n_total': TRY_CAST(
                            json_extract_string(rep_score_details_json, '$.n_total')
                        AS INTEGER),
                        'n_clusters': TRY_CAST(
                            json_extract_string(rep_score_details_json, '$.n_clusters')
                        AS INTEGER),
                        'cluster_unit': json_extract_string(rep_score_details_json, '$.cluster_unit'),
                        'conditioned_on': json_extract_string(rep_score_details_json, '$.conditioned_on'),
                        'conditioning_label': json_extract_string(rep_score_details_json, '$.conditioning_label')
                    }}
                    ELSE NULL
                END
            }} AS STRUCT(
                score DOUBLE, standard_error DOUBLE, standard_deviation DOUBLE,
                sample_size INTEGER,
                confidence_interval STRUCT(
                    lower DOUBLE, upper DOUBLE, confidence_level DOUBLE
                ),
                population STRUCT(
                    n_scored INTEGER, n_engaged INTEGER, n_total INTEGER,
                    n_clusters INTEGER, cluster_unit VARCHAR,
                    conditioned_on VARCHAR, conditioning_label VARCHAR
                )
            )) AS score_details,
            fact_row_count,
            -- The fewest and most items the value's facts were scored on, as
            -- their records state them (`stated_items_sql`); equal when the
            -- statements agree, NULL when none states a count. A suite row
            -- this pipeline derives from its children states none.
            _n_items_min                                          AS n_items_min,
            _n_items_max                                          AS n_items_max,

            -- Rank columns, in the place they hold on the view. The rank is
            -- over headline rows, so the values are written where the view
            -- is assembled (`_assemble_eval_results_view`).
            CAST(NULL AS INTEGER) AS position,
            CAST(NULL AS INTEGER) AS total,
            CAST(NULL AS DOUBLE)  AS percentile,

            -- evaluation_timestamp is the actual eval-run time
            -- (sourced from EEE evaluation_timestamp, NOT
            -- retrieved_timestamp which is just our scrape time).
            -- ts_cast_sql handles both ISO date-time strings and
            -- Unix-epoch numerics — upstream EEE sources emit both
            -- forms. NULL when the source carries no eval-run timestamp.
            {ts_cast_sql("rep_evaluation_timestamp")}             AS evaluation_timestamp,
            -- benchmark_updated: when the source last refreshed the
            -- benchmark itself (vs when this specific eval ran).
            -- Carried on a subset of EEE records; NULL elsewhere.
            {ts_cast_sql("rep_benchmark_updated")}                AS benchmark_updated,
            -- retrieved_timestamp preserved for diagnostics — when the
            -- snapshot pipeline scraped this record. Frontend should
            -- prefer evaluation_timestamp for "Updated"/eval-date UX.
            {ts_cast_sql("rep_retrieved_timestamp")}              AS retrieved_timestamp,

            CAST({{
                'source_name':              rep_org_raw,
                'source_type':              rep_source_type,
                'source_organization_name': rep_org_raw,
                'source_organization_url':  rep_source_org_url,
                'evaluator_relationship':   rep_evaluator_relationship,
                'source_url':               NULL,
                'publication_date':         NULL
            }} AS STRUCT(
                source_name VARCHAR, source_type VARCHAR,
                source_organization_name VARCHAR, source_organization_url VARCHAR,
                evaluator_relationship VARCHAR, source_url VARCHAR,
                publication_date DATE
            )) AS source_metadata,

            -- source_data: populated from the benchmark dim (same fill
            -- rule as evals_view.source_data). Was previously hard-coded
            -- NULL here, which was schema drift across the two views.
            -- The per-row EEE evaluation_results[].source_data isn't yet
            -- threaded through fact_results, so we surface the
            -- benchmark-level dataset metadata as a substitute.
            CAST({{
                'dataset_name':    b_display_name,
                'source_type':     b_data_format,
                'hf_repo':         b_dataset_repo,
                'hf_split':        NULL,
                'samples_number':  NULL,
                'url':             b_resources,
                'dataset_url':     NULL,
                'dataset_version': NULL
            }} AS STRUCT(
                dataset_name VARCHAR, source_type VARCHAR, hf_repo VARCHAR,
                hf_split VARCHAR, samples_number INTEGER, url VARCHAR[],
                dataset_url VARCHAR, dataset_version VARCHAR
            )) AS source_data,

            -- Legacy slot: under v1 this pointed at a processed
            -- card_backend record JSON. v2 emits Parquet, not per-row
            -- JSON, so there is no such artifact — left NULL. The raw
            -- upstream record is surfaced as eee_record_url below.
            CAST(NULL AS VARCHAR) AS source_record_url,

            -- Deep-link back to the raw EEE source record this triple's
            -- representative row was derived from. Built from the
            -- repo-relative path carried since Stage A; NULL when the
            -- representative row has no recorded path.
            CASE
                {unlinked_case}
                WHEN rep_source_record_path IS NOT NULL
                THEN 'https://huggingface.co/datasets/{eee_repo}/resolve/{eee_rev}/'
                     || rep_source_record_path
                ELSE NULL
            END AS eee_record_url,

            CAST({{
                'name':    rep_eval_library_name,
                'version': rep_eval_library_version,
                'fork':    NULL
            }} AS STRUCT(name VARCHAR, version VARCHAR, fork VARCHAR)) AS eval_library,

            evaluator_relationships,
            has_first_party,
            has_third_party,
            -- Curated badge flag for this triple's displayed (representative)
            -- row: was the evaluation submitted by the org that ran it. Carried
            -- from fact_results via the representative fact row.
            rep_is_verified_evaluator AS is_verified_evaluator,
            -- Per-row de-aliased evaluator org; building block for
            -- evals_view.verified_evaluator_names (not read directly by the UI).
            rep_org_display AS evaluator_display_name,
            CASE
                WHEN has_first_party AND has_third_party THEN 'both'
                WHEN has_first_party                     THEN 'self'
                ELSE                                          'third'
            END AS coverage_cell,
            reporting_orgs,
            scores_by_organization,

            is_summary_score_udf(metric_id, rep_parent_benchmark_id, benchmark_id)
                AS is_summary_score,
            rep_parent_benchmark_id AS summary_score_for,
            -- The facts the shown value was computed from, listed whenever it
            -- is a median over more than one of them. A one-fact value needs
            -- no component list: the row's own context IS the fact's.
            CASE WHEN _value_single_fact
                 THEN CAST(NULL AS {aggregate_components_type})
                 ELSE CAST(_value_components AS {aggregate_components_type})
            END AS aggregate_components,

            -- Set by `stage_j_reproducibility`, which needs `scoring_mode`.
            CAST(NULL AS BOOLEAN)       AS has_reproducibility_gap,
            triple_avg_completeness     AS completeness_score,
            is_multi_source,
            first_party_only,
            comparability_status,
            has_variant_divergence,
            has_cross_party_divergence,

            CAST({{
                'reproducibility_gap': NULL,
                'provenance': {{
                    'source_type':            rep_provenance_source_type,
                    'evaluator_relationship': rep_evaluator_relationship,
                    'organization_name':      rep_org_raw
                }},
                'comparability_status': comparability_status,
                'variant_divergence': {{
                    'has_divergence':   has_variant_divergence,
                    'magnitude':        variant_divergence_magnitude,
                    'threshold':        variant_divergence_threshold,
                    'basis':            variant_threshold_basis,
                    'differing_fields': variant_differing_fields
                }},
                'cross_party_divergence': {{
                    'has_divergence':     has_cross_party_divergence,
                    'magnitude':          cross_party_divergence_magnitude,
                    'threshold':          cross_party_divergence_threshold,
                    'basis':              cross_party_threshold_basis,
                    'differing_fields':   cross_party_differing_fields,
                    'organization_count': cross_party_org_count
                }}
            }} AS {eval_annotation_struct_type}) AS evalcards_annotations,

            rep_instance_file_path   AS instance_file_path,
            rep_instance_file_format AS instance_file_format,
            rep_instance_rows        AS instance_rows,

            -- Fetchable URL for the per-instance sample file, built from the
            -- repo-relative path Stage A normalised. Same repo + revision the
            -- `eee_record_url` deep-link uses, so a snapshot's record links
            -- and its sample links always address the same upstream state.
            CASE
                {unlinked_case}
                WHEN rep_instance_file_path IS NOT NULL
                THEN 'https://huggingface.co/datasets/{eee_repo}/resolve/{eee_rev}/'
                     || rep_instance_file_path
                ELSE NULL
            END AS instance_file_url,

            -- Merged-view columns (spec P2/P3). `score_canonical` is on the
            -- renamed metric's registry scale; raw `score` is never
            -- overwritten. Flagged rows get NULL (never guessed);
            -- no_bounds rows pass through unconverted.
            -- `metric_id_effective` is retained as an alias of the view's
            -- `metric_id`: rename-at-resolution made them one identity.
            metric_key               AS metric_id_effective,
            scale_conversion,
            _score_canonical         AS score_canonical,
            rep_score_se_canonical   AS score_se_canonical,
            rep_score_sd_canonical   AS score_sd_canonical,
            rep_ci_lower_canonical   AS score_ci_lower_canonical,
            rep_ci_upper_canonical   AS score_ci_upper_canonical,
            -- The source's own label for the representative published
            -- number, and the LLM-judge identity behind it. Both are row
            -- grain: a renamed metric can carry several of each.
            rep_metric_source_label  AS metric_source_label,
            judge_condition,
            -- Summary eligibility: exactly one TRUE per (composite,
            -- benchmark, metric_id, model). Non-headline rows keep NULL
            -- position/total/percentile and are excluded from every
            -- page-level rollup; they stay in the view so a judge or
            -- protocol arm is still readable next to the headline reading.
            -- Written where the view is assembled, like the rank columns.
            FALSE                    AS is_headline,

            -- Collections (collections spec): submission-channel tag
            -- (representative fact row's; never NULL on fact rows) and this
            -- row's protocol point — NULL for ordinary rows, canonical
            -- sorted-key JSON for collection-adapter rows. One view row per
            -- protocol point.
            rep_collection_id        AS collection_id,
            protocol_condition,
            -- The dataset split this row's facts scored (Stage D, stated or
            -- inherited from the record's parts); the third condition column
            -- of the row grain. NULL when no fact in the cell stated one.
            split,
            -- What the assembly needs and the view does not publish: the
            -- fact row that carries this row's headline flag, and whether
            -- the row can be ranked at all (scored, and on a scale that
            -- could be placed).
            rep_fact_id              AS _rep_fact_id,
            (rep_score IS NOT NULL
             AND scale_conversion IS DISTINCT FROM 'flagged'
             AND rep_lower_is_better IS NOT NULL) AS _rankable
        FROM contexted
        """
    )

    # Each working table goes as soon as its last reader has run.
    def drop(*tables: str) -> None:
        for table in tables:
            con.execute(f"DROP TABLE {table}")

    _build_slice_parent_candidates(con)
    _materialise_headline_pick(con)
    drop("_erv_tri", "_erv_scale_copies", "_erv_page_arms",
         "_erv_page_metric_rank", "_erv_run_condition")
    _assemble_eval_results_view(con)
    drop("_erv_cells")
    _insert_slice_parent_rows(con, snapshot_id, aggregate_components_type)
    drop("_erv_headline_pick", "_erv_parent_candidates", "_erv_parent_rows")


def _materialise_headline_pick(con) -> None:
    """Choose the one headline row of every (composite, benchmark, metric,
    model) cell, for the rows the sources reported and the suite rows derived
    from children alike, and write `fact_headline` from it.

    Everything is decided over one population, `_erv_page_arms`: the rows a
    page publishes that may head it. That is every condition row a source
    reported (`_erv_tri`), and, for a cell no source reported under any
    condition, every derived suite row whose task set is complete
    (`_erv_parent_candidates`), minus answer-feedback arms. A cell with a
    reported row is headed by a reported row, so `fact_headline` names a
    fact for it and it stays in every fact-grain rollup; the derived rows
    beside it stay readable, unranked. What the reported and derived rows
    of a page share is the page's metric order and the model's run
    condition. Three results are read off the population, each once:

    - `_erv_page_metric_rank`: the page's metrics in the order its default
      metric is chosen (`evals_view.primary_metric_id` is rank 1).
    - `_erv_run_condition`: a headline is one run of the model, and the
      protocol condition is how the model was run, so it is chosen once per
      (page, model): the arm that heads the first of the page's metrics the
      model has a clean scored arm on.
    - `_erv_headline_pick`: the winning row of every cell. A metric follows
      the model's run condition when it has a row under it and falls back to
      its own best arm when it does not; the judge condition is chosen per
      metric, inside the winning arm.

    The caller drops the tables.
    """
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _erv_page_arms AS
        WITH published AS (
            -- Unscored rows stay in: a cell whose only rows are unscored
            -- still needs one representative row so coverage counts keep
            -- seeing it. The arm contest is decided by comparing scores, so
            -- it is decided on the canonical scale, sign-flipped for a
            -- lower-is-better metric; `_unscored` only says WHETHER a row
            -- was scored (one whose scale could not be placed still counts
            -- as read, it just cannot be ranked).
            SELECT composite_slug, benchmark_key, metric_key, metric_base_key,
                   model_aggregation_key AS model_key,
                   protocol_condition, judge_condition, split,
                   rep_collection_id AS collection_id,
                   FALSE AS _derived,
                   rep_score IS NULL AS _unscored,
                   CASE WHEN rep_lower_is_better IS NULL THEN NULL
                        WHEN rep_lower_is_better
                        THEN -_score_canonical ELSE _score_canonical
                   END AS _signed_score,
                   scale_conversion, rep_fact_id,
                   -- 0 for an undisclosed judge. Only the panel/non-panel
                   -- split is ordered on (see the pick below); a single
                   -- disclosed judge and an undisclosed row tie here.
                   COALESCE(json_array_length(
                       json_extract(judge_condition, '$.judges')), 0) AS _judge_n,
                   -- The judges alone, without the source's label for them.
                   -- Two labels over one judge set are one judge's coverage
                   -- of the page, not two; counting the label with it lets a
                   -- raw channel outvote the source's own rescaled copy of
                   -- itself.
                   CAST(json_extract(judge_condition, '$.judges') AS VARCHAR)
                       AS _judge_set
            FROM _erv_tri
            UNION ALL
            -- A derived row that covers part of the suite is never
            -- published, so it has no say in the page's metric order, in a
            -- model's run condition or in a cell's headline. Neither has a
            -- derived row in a cell the parent reports itself under ANY
            -- condition, answer-feedback and unscored rows included: that
            -- cell is the source's to head.
            --
            -- The judge rules of the pick weigh what a source reported: its
            -- panel, how many models its judge read, whether its number was
            -- on the registry scale. A derived row has none of that (its
            -- scale label is its first child's), so it enters as a row with
            -- no panel, no coverage and nothing converted, and derived rows
            -- under several judges fall to the first by name.
            SELECT r.composite_slug, r.parent_benchmark_id, r.metric_id,
                   r.metric_base_id, r.model_key,
                   r.protocol_condition, r.judge_condition, r.split,
                   r.collection_id,
                   TRUE, r.score IS NULL,
                   CASE WHEN r.lower_is_better IS NULL THEN NULL
                        WHEN r.lower_is_better
                        THEN -r.score_canonical ELSE r.score_canonical END,
                   'none', CAST(NULL AS VARCHAR), 0, CAST(NULL AS VARCHAR)
            FROM _erv_parent_candidates r
            WHERE r.children_present = r.children_expected
              AND NOT EXISTS (
                  SELECT 1 FROM _erv_tri t
                  WHERE t.composite_slug        = r.composite_slug
                    AND t.benchmark_key         = r.parent_benchmark_id
                    AND t.metric_key            = r.metric_id
                    AND t.model_aggregation_key = r.model_key
              )
        ),
        eligible AS (
            SELECT *
            FROM published
            -- Answer-feedback protocol arms are never headline.
            WHERE {protocol_exclusion_sql("protocol_condition")}
        ),
        coverage AS (
            -- How many distinct models each judge SET has a reported score
            -- for on this page.
            SELECT composite_slug, benchmark_key, metric_key, _judge_set,
                   CAST(COUNT(DISTINCT model_key) AS INTEGER) AS _judge_models
            FROM eligible
            WHERE NOT _unscored AND NOT _derived
            GROUP BY 1, 2, 3, 4
        )
        SELECT e.*, c._judge_models,
            -- The protocol axis is settled per ARM, not per row: a model's
            -- protocol points are ranked by score, and the judge rules then
            -- choose inside the winning arm. Comparing raw rows would let
            -- the highest-scoring judge silently win the protocol contest.
            MAX(e._signed_score) OVER (
                PARTITION BY e.composite_slug, e.benchmark_key, e.metric_key,
                             e.model_key, e.protocol_condition
            ) AS _arm_best
        FROM eligible e
        LEFT JOIN coverage c
               ON NOT e._derived
              AND c.composite_slug = e.composite_slug
              AND c.benchmark_key  = e.benchmark_key
              AND c.metric_key     = e.metric_key
              AND c._judge_set     IS NOT DISTINCT FROM e._judge_set
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _erv_page_metric_rank AS
        -- Every model cell holds exactly one headline row, so a metric's
        -- distinct models here are its headline rows on the page.
        SELECT pm.composite_slug, pm.benchmark_key, pm.metric_key,
            ROW_NUMBER() OVER (
                PARTITION BY pm.composite_slug, pm.benchmark_key
                ORDER BY {_page_metric_order_sql(
                    base_metric="pm.metric_base_key",
                    preferred_metric="cb.preferred_metric_id",
                    metadata="cmet.metadata",
                    models="pm._models", rows="pm._models",
                    metric="pm.metric_key")}
            ) AS _metric_rank
        FROM (
            SELECT composite_slug, benchmark_key, metric_key,
                   MAX(metric_base_key) AS metric_base_key,
                   COUNT(DISTINCT model_key) AS _models
            FROM _erv_page_arms
            GROUP BY 1, 2, 3
        ) pm
        LEFT JOIN benchmark_catalog cb ON cb.id = pm.benchmark_key
        LEFT JOIN canonical_metrics cmet  ON cmet.id = pm.metric_base_key
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _erv_run_condition AS
        -- Clean arms are looked at before the metric order: a model whose
        -- only arm on the default metric could not be read takes its run
        -- condition from the next metric that has a clean one, so its other
        -- metrics still show one run.
        SELECT composite_slug, benchmark_key, model_key, protocol_condition
        FROM (
            SELECT a.composite_slug, a.benchmark_key, a.model_key,
                   a.protocol_condition,
                ROW_NUMBER() OVER (
                    PARTITION BY a.composite_slug, a.benchmark_key, a.model_key
                    ORDER BY {_arm_order_sql("a", "mr._metric_rank ASC")}
                ) AS _run_rank
            FROM _erv_page_arms a
            JOIN _erv_page_metric_rank mr
              ON mr.composite_slug = a.composite_slug
             AND mr.benchmark_key  = a.benchmark_key
             AND mr.metric_key     = a.metric_key
            WHERE NOT a._unscored
        )
        WHERE _run_rank = 1
        """
    )
    # (1a) below: a metric the model never reported under its run condition
    # falls through to its own best arm.
    follows_run = (
        "CASE WHEN rc.composite_slug IS NOT NULL "
        "AND a.protocol_condition IS NOT DISTINCT FROM rc.protocol_condition "
        "THEN 0 ELSE 1 END ASC"
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _erv_headline_pick AS
        SELECT composite_slug, benchmark_key, metric_key, model_key,
               protocol_condition, judge_condition, split, _derived
        FROM (
            SELECT a.*,
                ROW_NUMBER() OVER (
                    PARTITION BY a.composite_slug, a.benchmark_key,
                                 a.metric_key, a.model_key
                    ORDER BY
                        -- (0) a scored row always represents the cell
                        a._unscored ASC,
                        -- (1) protocol axis: unread arms last, (1a) the
                        -- model's run condition on this page, (1b) the
                        -- best-scoring arm.
                        {_arm_order_sql("a", follows_run)},
                        -- (2) judge cardinality is a preference for PANELS
                        -- only: a disclosed panel beats its members. A single
                        -- disclosed judge and an undisclosed condition are
                        -- equal here, so (3) coverage decides between them.
                        CASE WHEN a._judge_n > 1 THEN 0 ELSE 1 END ASC,
                        CASE WHEN a._judge_n > 1 THEN a._judge_n ELSE 0 END DESC,
                        -- (3) widest distinct-model coverage on the page,
                        -- per judge set
                        a._judge_models DESC,
                        -- (4) the source's own canonical-scale number over a
                        -- converted one
                        CASE WHEN a.scale_conversion = 'none' THEN 0 ELSE 1 END ASC,
                        -- (5) / (6) deterministic finishers. Split has no
                        -- preference of its own: two cells that differ only
                        -- in split are two measurements, and which one heads
                        -- the page is settled here, deterministically
                        -- (unstated first), not by score.
                        COALESCE(a.judge_condition, '') ASC,
                        COALESCE(a.split, '') ASC,
                        a.rep_fact_id ASC
                ) AS _hl_rank
            FROM _erv_page_arms a
            -- A model with no scored row on the page has no run condition.
            LEFT JOIN _erv_run_condition rc
                   ON rc.composite_slug = a.composite_slug
                  AND rc.benchmark_key  = a.benchmark_key
                  AND rc.model_key      = a.model_key
        )
        WHERE _hl_rank = 1
        """
    )
    # The pick at fact grain, so every direct-fact consumer (subtasks,
    # hierarchy slices, collection context, benchmark dominant conversion,
    # peer ranks) reads it instead of re-deriving it. A derived row has no
    # fact of its own, and heads only cells that have no fact either.
    con.execute(
        """
        CREATE OR REPLACE TABLE fact_headline AS
        SELECT
            f.fact_id,
            CAST(w.composite_slug IS NOT NULL AND d.fact_id IS NULL AS BOOLEAN)
                AS is_headline
        FROM fact_results f
        LEFT JOIN _erv_scale_copies d ON d.fact_id = f.fact_id
        LEFT JOIN _erv_headline_pick w
               ON NOT w._derived
              AND w.composite_slug     = f.composite_slug
              AND w.benchmark_key      = f.benchmark_key
              AND w.metric_key         = f.metric_key
              AND w.model_key          = f.model_aggregation_key
              AND w.protocol_condition IS NOT DISTINCT FROM f.protocol_condition
              AND w.judge_condition    IS NOT DISTINCT FROM f.judge_condition
              AND w.split              IS NOT DISTINCT FROM f.split
        """
    )


def _assemble_eval_results_view(con) -> None:
    """`eval_results_view` for the cells the sources reported: `_erv_cells`
    with the headline flag and the rank over headline rows written in."""
    # The rank pool: headline rows that are scored and whose scale could be
    # placed. `is_headline` already carries the answer-feedback exclusion and
    # the one-row-per-model pick across both condition axes.
    pool = "(is_headline AND _rankable)"
    con.execute(
        f"""
        CREATE TABLE eval_results_view AS
        WITH headlined AS (
            -- The headline pick is constant across a condition row's fact
            -- rows, so the representative row's flag IS the row's flag.
            SELECT c.* REPLACE (COALESCE(fh.is_headline, FALSE) AS is_headline)
            FROM _erv_cells c
            LEFT JOIN fact_headline fh ON fh.fact_id = c._rep_fact_id
        ),
        ranked AS (
            -- Rank the pool within (composite_slug, benchmark, metric),
            -- honouring lower_is_better, ON THE CANONICAL SCALE: sources
            -- within one partition can publish mixed units (Scale SEAL hle
            -- percents next to AISI fractions) and a raw-score rank would
            -- order a 0.625 below a 2.72(%). Rows outside the pool get
            -- position=NULL; `total` counts pool rows only.
            SELECT * REPLACE (
                CASE
                    WHEN NOT {pool} THEN NULL
                    ELSE CAST(ROW_NUMBER() OVER (
                        PARTITION BY composite_slug, benchmark_id, metric_id,
                                     {pool}
                        ORDER BY
                            CASE WHEN score_canonical IS NULL THEN 1 ELSE 0 END ASC,
                            CASE WHEN COALESCE(lower_is_better, FALSE)
                                 THEN score_canonical
                                 ELSE -score_canonical
                            END ASC,
                            model_key ASC
                    ) AS INTEGER)
                END AS position,
                CASE
                    WHEN lower_is_better IS NULL THEN NULL
                    ELSE CAST(SUM(CASE WHEN {pool} THEN 1 ELSE 0 END) OVER (
                        PARTITION BY composite_slug, benchmark_id, metric_id
                    ) AS INTEGER)
                END AS total
            )
            FROM headlined
        )
        SELECT * EXCLUDE (_rep_fact_id, _rankable) REPLACE (
            CASE
                WHEN total IS NULL OR total <= 1 OR position IS NULL THEN NULL
                ELSE 1.0 - (position - 1.0) / (total - 1.0)
            END AS percentile
        )
        FROM ranked
        ORDER BY metric_summary_id, model_key, protocol_condition,
                 judge_condition, split, is_headline DESC, _rep_fact_id
        """
    )


def _build_slice_parent_candidates(con) -> None:
    """Give a benchmark whose task variants are registry slice children a
    row of its own, averaged over those children — but only when they are all
    there.

    When the registry models a suite's variants as separate canonical
    benchmarks carrying `parent_benchmark_id` (BFCL-v3's 14 categories,
    RealGuardrails' three sub-benchmarks), every fact resolves to a child and
    the parent has none. `evals_view` drops fact-less shells, so the suite
    disappears from the product entirely — 14 category pages and no BFCL-v3.

    What makes a suite number sayable here, and not for a loose pile of task
    rows, is that the registry states the expected task set: the parent's
    children ARE the benchmark. So the row is emitted per (composite, model,
    metric, protocol condition, judge condition) only when EVERY registry
    child of that parent has a value in that cell. `children_expected` and
    `children_present` are published on the row so a reader sees the
    denominator, and a cell that falls short is logged as partial coverage and
    gets no row: a mean over 13 of 14 categories is a different quantity from
    BFCL-v3, and nothing on the page would say so.

    The value is an unweighted MEAN, not a median. These are the parts of one
    benchmark being combined into a whole, not repeated readings of one
    quantity, and an equal-weight mean across parts keeps the formula uniform
    across models and sources regardless of whether sample sizes are reported.
    `value_aggregation` is `'mean'`, `aggregate_components` lists the children,
    `fact_row_count` is how many there were, and every per-fact context field
    is NULL: no fact of the parent's own exists to describe.

    A parent that DOES publish this cell itself keeps its own number and gains
    nothing here (TruthfulQA-multilingual submits a multilingual total next to
    its 31 language children), so no child is ever counted twice into a number
    the source already reported. That suppression is per condition — a parent
    row under one judge says nothing about the same cell under another.

    This builds the candidates from `_erv_cells`, with the coverage counts on
    every row. Which of them head a page is `_materialise_headline_pick`'s
    business, and `_insert_slice_parent_rows` publishes the complete ones.
    """
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _erv_parent_candidates AS
        WITH child_of AS (
            -- The expected task set, straight from the registry: every direct
            -- child of the parent, whether or not this composite happens to
            -- carry data for it. Reading the composite-scoped `benchmarks`
            -- dim instead would make the denominator whatever arrived, which
            -- is exactly the question the coverage gate asks.
            --
            -- Membership role. A child the registry marks
            -- `metadata.role = "aggregate"` is not a part of the benchmark —
            -- it is the source's own rollup OVER other children, so averaging
            -- it with them counts those results twice. BFCL-v3 is the case:
            -- `bfcl-v3-single-turn` is Swiss AI's aggregate over the 13
            -- single-turn categories, published next to them. It keeps its
            -- own child row and its own page; it just does not enter the
            -- parent's expected set, its coverage, or its mean. A
            -- `diagnostic` child is excluded for the opposite reason: it
            -- measures a different quantity under the parent's name (BFCL's
            -- format-sensitivity spread), so averaging it with the parts
            -- would mix units.
            SELECT id            AS child_benchmark_id,
                   parent_benchmark_id
            FROM benchmark_catalog
            WHERE parent_benchmark_id IS NOT NULL
              AND parent_benchmark_id <> id
              AND COALESCE(json_extract_string(metadata, '$.role'), '')
                  NOT IN ('aggregate', 'diagnostic')
        ),
        expected AS (
            SELECT parent_benchmark_id,
                   CAST(COUNT(*) AS INTEGER) AS children_expected
            FROM child_of
            GROUP BY 1
        ),
        parent_direction AS (
            -- The parent benchmark's own direction for a metric: registry
            -- fold rows carrying `lower_is_better`, benchmark-wide
            -- (source_config NULL) or for one source.
            SELECT benchmark_id, to_metric_id, source_config,
                   BOOL_OR(lower_is_better) AS lower_is_better
            FROM benchmark_metric_folds
            WHERE lower_is_better IS NOT NULL
            GROUP BY 1, 2, 3
        ),
        child_cells AS (
            SELECT erv.composite_slug, c.parent_benchmark_id,
                   -- What the parent's own rule says for this child's source:
                   -- the row scoped to the source config the child's facts
                   -- came from wins over the benchmark-wide one, as in Stage
                   -- D. The config is read off the cell's representative
                   -- fact: a composite slug is a different identifier
                   -- (`terminal-bench-2.1` publishes as `terminal-bench-2-1`).
                   COALESCE(ds.lower_is_better, du.lower_is_better)
                                                  AS _parent_override,
                   erv.model_key, erv.metric_id, erv.metric_base_id,
                   erv.metric_qualifier,
                   erv.protocol_condition, erv.judge_condition, erv.split,
                   erv.benchmark_id, erv.evaluation_id, erv.model_info,
                   erv.score, erv.score_canonical, erv.score_normalized,
                   erv.lower_is_better, erv.lower_is_better_source,
                   erv.metric_unit, erv.metric_display_name,
                   erv.min_score, erv.max_score, erv.scale_conversion,
                   erv.composite_display_name, erv.evaluation_timestamp,
                   erv.evaluator_relationships, erv.has_first_party,
                   erv.has_third_party, erv.reporting_orgs,
                   erv.evaluator_display_name, erv.is_verified_evaluator,
                   erv.collection_id, erv.source_metadata
            FROM _erv_cells erv
            JOIN child_of c
              ON c.child_benchmark_id = erv.benchmark_id
            LEFT JOIN fact_results rf ON rf.fact_id = erv._rep_fact_id
            LEFT JOIN parent_direction ds
                   ON ds.benchmark_id  = c.parent_benchmark_id
                  AND ds.to_metric_id  = erv.metric_base_id
                  AND ds.source_config = rf.source_config
            LEFT JOIN parent_direction du
                   ON du.benchmark_id  = c.parent_benchmark_id
                  AND du.to_metric_id  = erv.metric_base_id
                  AND du.source_config IS NULL
            -- Every condition row of the child, not only its headline one:
            -- the parent is built per condition, so the children that count
            -- towards a judge are the ones that published under that judge.
            WHERE erv.score IS NOT NULL
        ),
        rolled AS (
            -- One parent row per (composite, model, metric, protocol
            -- condition, judge condition, split) — the same grain every other
            -- row on this view has. The conditions are part of the
            -- measurement, not decoration: MT-Bench's children judged by
            -- three different judges are three readings, and medianing them
            -- into one row under a blank judge presents a number no judge
            -- produced and feeds it to the merged best-result and the
            -- comparison index as though it were comparable. Children run on
            -- different splits likewise never average into one suite value.
            SELECT
                composite_slug, parent_benchmark_id, model_key, metric_id,
                protocol_condition, judge_condition, split,
                MAX(metric_base_id)       AS metric_base_id,
                MAX(metric_qualifier)     AS metric_qualifier,
                -- Same scale rule as the cell rollup: children published on
                -- different scales share only the canonical one, and an
                -- average over their published numbers lands on no scale.
                CAST(COUNT(DISTINCT scale_conversion) AS INTEGER)
                                          AS _n_scale_classes,
                -- The suite value: consistent unweighted mean across parts.
                {order_free_avg_sql("score")}
                                          AS _score_published_mean,
                {order_free_avg_sql("score_canonical")}
                                          AS _score_canonical_mean,
                {order_free_avg_sql("score_normalized")}
                                          AS _score_normalized_mean,
                CAST(COUNT(DISTINCT benchmark_id) AS INTEGER) AS children_present,
                CAST(COUNT(*) AS INTEGER) AS fact_row_count,
                -- Children that disagree on direction make no parent (the
                -- HAVING below), so every child states `_children_lower`.
                -- The parent benchmark's own direction for the metric wins
                -- over it, the same precedence Stage D gives a fact; the
                -- HAVING also refuses a parent whose contributing sources
                -- resolve different directions. The layer that decided is
                -- `benchmark` under an override, else named only when the
                -- children all share it.
                CASE WHEN BOOL_OR(lower_is_better IS NULL) THEN NULL
                     ELSE BOOL_OR(lower_is_better)
                END AS _children_lower,
                CASE WHEN COUNT(_parent_override) > 0 THEN BOOL_OR(_parent_override)
                     WHEN BOOL_OR(lower_is_better IS NULL) THEN NULL
                     ELSE BOOL_OR(lower_is_better)
                END AS lower_is_better,
                CASE WHEN COUNT(_parent_override) > 0 THEN 'benchmark'
                     WHEN COUNT(DISTINCT lower_is_better_source) > 1 THEN 'mixed'
                     ELSE MIN(lower_is_better_source)
                END AS lower_is_better_source,
                MAX(metric_unit)          AS metric_unit,
                MAX(metric_display_name)  AS metric_display_name,
                MAX(min_score)            AS min_score,
                MAX(max_score)            AS max_score,
                MAX(composite_display_name) AS composite_display_name,
                arg_min(model_info, benchmark_id)       AS model_info,
                arg_min(scale_conversion, benchmark_id) AS _scale_conversion_rep,
                arg_min(evaluation_timestamp, benchmark_id) AS evaluation_timestamp,
                arg_min(evaluator_relationships, benchmark_id) AS evaluator_relationships,
                arg_min(reporting_orgs, benchmark_id) AS reporting_orgs,
                BOOL_OR(has_first_party)  AS has_first_party,
                BOOL_OR(has_third_party)  AS has_third_party,
                arg_min(evaluator_display_name, benchmark_id) AS evaluator_display_name,
                BOOL_OR(is_verified_evaluator) AS is_verified_evaluator,
                arg_min(collection_id, benchmark_id) AS collection_id,
                arg_min(source_metadata, benchmark_id) AS source_metadata,
                ARRAY_AGG(struct_pack(
                    evaluation_id          := evaluation_id,
                    composite_slug         := composite_slug,
                    composite_display_name := composite_display_name,
                    score                  := score,
                    normalized_score       := score_normalized,
                    evaluation_timestamp   := evaluation_timestamp,
                    source_name            := evaluator_display_name,
                    source_type            := source_metadata.source_type,
                    source_organization_name := source_metadata.source_organization_name,
                    evaluator_relationship := source_metadata.evaluator_relationship,
                    model_id               := CAST(NULL AS VARCHAR),
                    model_display_name     := CAST(NULL AS VARCHAR),
                    model_raw              := CAST(NULL AS VARCHAR),
                    inference_platform     := CAST(NULL AS VARCHAR)
                ) ORDER BY benchmark_id) AS aggregate_components
            FROM child_cells
            GROUP BY 1, 2, 3, 4, 5, 6, 7
            -- A mean of a higher-is-better part and a lower-is-better part
            -- has no direction, so no parent value is synthesized from them.
            HAVING COUNT(*) > 0
               AND COUNT(DISTINCT CASE WHEN lower_is_better IS NULL THEN 'NULL'
                                       ELSE CAST(lower_is_better AS VARCHAR)
                                  END) = 1
               AND COUNT(DISTINCT CASE WHEN COALESCE(_parent_override, lower_is_better) IS NULL
                                       THEN 'NULL'
                                       ELSE CAST(COALESCE(_parent_override, lower_is_better) AS VARCHAR)
                                  END) = 1
        ),
        candidates AS (
            -- A parent that reports this cell itself keeps its own number —
            -- but only for the condition it published it under. A parent row
            -- under one judge says nothing about the same cell under another,
            -- so the suppression is per condition, with NULL-safe equality so
            -- ordinary condition-less rows still match each other.
            --
            -- Split is the one condition where NULL is weaker than a value:
            -- an unstated split on the source's own total is no evidence that
            -- the total and its children ran on different data (TruthfulQA-
            -- multilingual's total sits in its own record, its 31 language
            -- rows in theirs, all stamped `val`), and a derived mean beside
            -- it would count the same results twice. So a bare total
            -- suppresses the derived row under every split; a total that
            -- STATES a split suppresses only its own.
            SELECT r.*, e.children_expected
            FROM rolled r
            JOIN expected e ON e.parent_benchmark_id = r.parent_benchmark_id
            WHERE NOT EXISTS (
                SELECT 1 FROM _erv_cells erv
                WHERE erv.composite_slug = r.composite_slug
                  AND erv.benchmark_id   = r.parent_benchmark_id
                  AND erv.model_key      = r.model_key
                  AND erv.metric_id      = r.metric_id
                  AND erv.protocol_condition IS NOT DISTINCT FROM r.protocol_condition
                  AND erv.judge_condition    IS NOT DISTINCT FROM r.judge_condition
                  AND (erv.split IS NULL OR erv.split IS NOT DISTINCT FROM r.split)
            )
        )
        SELECT r.* EXCLUDE (_score_published_mean,
                            _score_canonical_mean,
                            _score_normalized_mean,
                            _n_scale_classes, _scale_conversion_rep,
                            _children_lower),
            '{AGG_MEAN}' AS value_aggregation,
            r._score_canonical_mean AS score_canonical,
            -- The children's normalised scores face the children's direction;
            -- under a parent direction that reverses it, so does the twin.
            (CASE WHEN r.lower_is_better IS DISTINCT FROM r._children_lower
                  THEN 1 - r._score_normalized_mean
                  ELSE r._score_normalized_mean
             END) AS score_normalized,
            CASE WHEN r._n_scale_classes > 1
                 THEN r._score_canonical_mean
                 ELSE r._score_published_mean
            END AS score,
            CASE WHEN r._n_scale_classes > 1
                 THEN 'mixed' ELSE r._scale_conversion_rep
            END AS scale_conversion
        FROM candidates r
        """
    )


def _insert_slice_parent_rows(
    con, snapshot_id: str, aggregate_components_type: str
) -> None:
    """Publish the suite rows whose task set is complete, each carrying the
    headline flag `_materialise_headline_pick` gave it."""
    sid = snapshot_id_to_sql(snapshot_id)
    # The coverage gate. A mean over 13 of BFCL-v3's 14 categories is a
    # different quantity from BFCL-v3, and nothing on the page would say so,
    # so the short cell gets no row at all — and a line naming it, because a
    # missing category is usually a data or seed question worth answering.
    _log_partial_parent_coverage(con)
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _erv_parent_rows AS
        SELECT r.* EXCLUDE (children_present, children_expected),
               r.children_present, r.children_expected,
               -- The rows left unflagged stay readable next to the headline
               -- one, unranked, like any other condition row.
               (w.composite_slug IS NOT NULL) AS _is_headline
        FROM _erv_parent_candidates r
        LEFT JOIN _erv_headline_pick w
               ON w._derived
              AND w.composite_slug     = r.composite_slug
              AND w.benchmark_key      = r.parent_benchmark_id
              AND w.metric_key         = r.metric_id
              AND w.model_key          = r.model_key
              AND w.protocol_condition IS NOT DISTINCT FROM r.protocol_condition
              AND w.judge_condition    IS NOT DISTINCT FROM r.judge_condition
              AND w.split              IS NOT DISTINCT FROM r.split
        WHERE r.children_present = r.children_expected
        """
    )
    n_parent = con.execute("SELECT count(*) FROM _erv_parent_rows").fetchone()[0]
    if not n_parent:
        return
    con.execute(
        f"""
        INSERT INTO eval_results_view BY NAME
        SELECT
            TIMESTAMP '{sid}' AS snapshot_id,
            url_encode_udf(r.composite_slug || '/' || r.parent_benchmark_id)
                                                        AS evaluation_id,
            metric_summary_id_udf(r.parent_benchmark_id, r.metric_id)
                                                        AS metric_summary_id,
            r.composite_slug,
            r.composite_display_name,
            r.parent_benchmark_id                       AS benchmark_id,
            b.family_id, b.family_display_name,
            FALSE                                       AS is_slice,
            CAST(NULL AS VARCHAR)                       AS parent_benchmark_id,
            CAST(NULL AS VARCHAR)                       AS parent_benchmark_display_name,
            r.metric_id,
            r.metric_base_id,
            r.metric_qualifier,
            'derived'                                   AS value_level,
            r.model_key,
            r.model_info.id                             AS model_id,
            url_encode_udf(r.model_key)                 AS model_route_id,
            r.model_info,
            r.metric_display_name,
            r.metric_unit,
            r.lower_is_better,
            r.lower_is_better_source,
            bcat.derived_tags                           AS derived_tags,
            r.min_score, r.max_score,
            r.score_normalized,
            regexp_replace(
                regexp_replace(
                    metric_summary_id_udf(r.parent_benchmark_id, r.metric_id),
                    '_(stderr|std_err|standard_error)$', '', 'i'),
                '_(acc|accuracy|score|value|result)$', '', 'i'
            )                                           AS metric_pair_key,
            r.score,
            CASE WHEN r.scale_conversion = 'mixed'
                 THEN NULL ELSE r.score END             AS score_published,
            CAST({{
                'score':             r.score,
                'standard_error':    NULL,
                'standard_deviation': NULL,
                'sample_size':       NULL,
                'confidence_interval': {{
                    'lower': NULL, 'upper': NULL, 'confidence_level': NULL
                }},
                'population':        NULL
            }} AS STRUCT(
                score DOUBLE, standard_error DOUBLE, standard_deviation DOUBLE,
                sample_size INTEGER,
                confidence_interval STRUCT(
                    lower DOUBLE, upper DOUBLE, confidence_level DOUBLE
                ),
                population STRUCT(
                    n_scored INTEGER, n_engaged INTEGER, n_total INTEGER,
                    n_clusters INTEGER, cluster_unit VARCHAR,
                    conditioned_on VARCHAR, conditioning_label VARCHAR
                )
            ))                                          AS score_details,
            r.fact_row_count,
            r.evaluation_timestamp,
            r.source_metadata,
            CAST({{
                'dataset_name':    b.display_name,
                'source_type':     b.data_format,
                'hf_repo':         b.dataset_repo,
                'hf_split':        NULL,
                'samples_number':  NULL,
                'url':             b.resources,
                'dataset_url':     NULL,
                'dataset_version': NULL
            }} AS STRUCT(
                dataset_name VARCHAR, source_type VARCHAR, hf_repo VARCHAR,
                hf_split VARCHAR, samples_number INTEGER, url VARCHAR[],
                dataset_url VARCHAR, dataset_version VARCHAR
            ))                                          AS source_data,
            r.evaluator_relationships,
            r.has_first_party,
            r.has_third_party,
            r.is_verified_evaluator,
            r.evaluator_display_name,
            CASE
                WHEN r.has_first_party AND r.has_third_party THEN 'both'
                WHEN r.has_first_party                       THEN 'self'
                ELSE                                              'third'
            END                                         AS coverage_cell,
            r.reporting_orgs,
            FALSE                                       AS is_summary_score,
            CAST(r.aggregate_components AS {aggregate_components_type})
                                                        AS aggregate_components,
            r.metric_id                                 AS metric_id_effective,
            r.value_aggregation,
            r.children_present,
            r.children_expected,
            r.scale_conversion,
            r.score_canonical,
            CAST(NULL AS VARCHAR)                       AS metric_source_label,
            r.judge_condition,
            r._is_headline                              AS is_headline,
            r.collection_id,
            r.protocol_condition,
            r.split
        FROM _erv_parent_rows r
        LEFT JOIN benchmarks b ON b.composite_slug = r.composite_slug
                              AND b.benchmark_id   = r.parent_benchmark_id
        LEFT JOIN benchmark_categories bcat ON bcat.benchmark_id = b.benchmark_id
        """
    )
    log.info(
        "stage J: materialised %d slice-parent row(s) as the unweighted MEAN of "
        "their registry children's cell values, complete task sets only",
        n_parent,
    )


def _log_partial_parent_coverage(con, top_n: int = 20) -> None:
    """WARN for every suite cell that was dropped because some of the
    parent's registry children had no value in it.

    A partial mean is a different quantity from the benchmark it is named
    after, so no row is emitted. What a reader of this log decides is whether
    the child really has no data or whether the registry's child set is wrong
    — an over-broad parent makes every cell partial, and a set that omits a
    real task makes the means that DO pass too narrow."""
    rows = con.execute(
        """
        SELECT composite_slug, parent_benchmark_id, metric_id,
               COUNT(*) AS n_cells,
               MIN(children_present) AS min_present,
               MAX(children_present) AS max_present,
               MAX(children_expected) AS expected
        FROM _erv_parent_candidates
        -- Candidates the parent already reports itself were dropped by the
        -- own-row anti-join, not by the coverage gate: the page has its
        -- number and nothing is missing from it.
        WHERE children_present < children_expected
        GROUP BY 1, 2, 3
        ORDER BY n_cells DESC, 1, 2, 3
        """
    ).fetchall()
    if not rows:
        return
    total = sum(r[3] for r in rows)
    log.warning(
        "stage J: %d suite cell(s) across %d (composite, benchmark, metric) "
        "group(s) cover only part of the parent's registry task set — no "
        "derived row emitted (a mean over some of the tasks is not the "
        "benchmark)", total, len(rows),
    )
    for slug, parent, metric, n_cells, lo, hi, expected in rows[:top_n]:
        span = f"{lo}" if lo == hi else f"{lo}-{hi}"
        log.warning(
            "  partial coverage %s/%d: %s / %s / %s — %d model cell(s)",
            span, expected, slug, parent, metric, n_cells,
        )
    if len(rows) > top_n:
        log.warning("  ... and %d more group(s)", len(rows) - top_n)


def _log_cells_without_aggregate(con, top_n: int = 20) -> None:
    """WARN for every cell that holds only PART observations — no row that
    measured the benchmark itself, and no complete registry task set.

    These are not errors in the data: they are benchmarks where the source
    reported per-task numbers only. What the cell then shows is
    `AGGREGATE_LESS_CELL_LEVEL`'s business — no value at all (`none`) or a
    pipeline-derived mean (`derived`) — but either way a reviewer wants them
    named, to decide whether the source really has no aggregate or whether its
    whole row simply failed to resolve as one. Cells that have a whole
    observation never appear here."""
    rows = con.execute(
        f"""
        SELECT composite_slug, benchmark_key, metric_key,
               COUNT(*) AS n_cells, MAX(cell_fact_count) AS max_facts
        FROM _erv_tri
        WHERE _value_level = '{AGGREGATE_LESS_CELL_LEVEL}'
        GROUP BY 1, 2, 3
        ORDER BY n_cells DESC, 1, 2, 3
        """
    ).fetchall()
    if not rows:
        return
    total = sum(r[3] for r in rows)
    log.warning(
        "stage J: %d cell(s) across %d (composite, benchmark, metric) group(s) "
        "hold only PART observations with no whole and no complete registry "
        "task set — value is %s",
        total, len(rows),
        "a pooling of those parts, labelled `pooled_parts`"
        if AGGREGATE_LESS_CELL_LEVEL == "pooled_parts"
        else "left NULL",
    )
    for composite_slug, benchmark_key, metric_key, n_cells, max_facts in rows[:top_n]:
        log.warning(
            "  parts-only cell: %s / %s / %s — %d model cell(s), "
            "up to %d fact(s) each",
            composite_slug, benchmark_key, metric_key, n_cells, max_facts,
        )
    if len(rows) > top_n:
        log.warning("  ... and %d more group(s)", len(rows) - top_n)


def _drop_ambiguous_scoring_mode_keys(con) -> None:
    """Remove any (source, benchmark) the mapping answers twice.

    The loader already refuses a file that does this, so nothing should reach
    here. It is dropped rather than picked between because the fallback is a
    scalar lookup: two answers make it raise, and an optional side table has
    no business ending a bake.
    """
    ambiguous = con.execute(
        """
        DELETE FROM scoring_mode_map
        WHERE (composite_slug, benchmark_id) IN (
            SELECT composite_slug, benchmark_id FROM scoring_mode_map
            GROUP BY 1, 2 HAVING count(*) > 1
        )
        RETURNING composite_slug, benchmark_id
        """
    ).fetchall()
    for composite_slug, benchmark_id in sorted(set(ambiguous)):
        log.warning(
            "stage J: scoring mode mapping answers %s/%s more than once; "
            "those rows stay unknown",
            composite_slug, benchmark_id,
        )


def _log_unrecognised_output_types(con, reported: str) -> None:
    """Name every `output_type` we could not read, once each.

    A harness that renames its output types leaves those rows unknown, and
    silence about it is how a mapping becomes folklore. One line per distinct
    value, not per row: a rename hits tens of thousands of rows at once.
    """
    rows = con.execute(
        f"""
        SELECT {reported} AS reported, count(*) AS n
        FROM eval_results_view erv
        WHERE {reported} <> ''
          AND scoring_mode IS NULL
        GROUP BY 1 ORDER BY n DESC, 1
        """
    ).fetchall()
    for reported_value, n in rows:
        log.warning(
            "stage J: output_type %r is not one of %s; %d row(s) stay unknown",
            reported_value, sorted(OUTPUT_TYPE_MODES), n,
        )


def stage_j_scoring_mode(con) -> None:
    """Add `scoring_mode` to `eval_results_view`: generative or log_prob.

    This decides which setup fields can exist for a run at all. A log-prob
    result scores the model's likelihood over fixed answer choices — nothing
    is sampled and nothing is generated — so temperature and max_tokens are
    not undisclosed, they are ABSENT. Roughly a quarter of the corpus is
    scored this way, and without this column every one of those rows reads as
    a source that failed to document its setup.

    Resolution order, strongest evidence first:

      1. the record's own `output_type`, wherever the source reports it
      2. `scoring_modes.yaml`, keyed by (composite_slug, benchmark_id), for
         harnesses that keep it outside the record — HF Open LLM v2 carries it
         only in the leaderboard's result dumps
      3. NULL, meaning "cannot say"

    A record that reports `output_type` at all is answered by that field and
    by nothing else. When the value is one we do not recognise the row stays
    NULL instead of dropping to step 2: the source has taken the mapping's
    job back, and a benchmark-wide table that no longer describes the row
    must not answer for it. Only an absent or blank field reaches step 2.

    NULL is a real answer here and consumers must keep it distinct from
    "generative". Guessing the mode from a benchmark's name is not available
    as a fallback: helm_* runs multiple choice by GENERATING the answer
    letter, so the name says nothing.

    Runs as a post-step rather than a column inside the view's SELECT: the
    mapping is a small side table joined on two keys, and threading it
    through that statement would bury it.
    """
    entries = load_scoring_modes()

    con.execute(
        """
        CREATE OR REPLACE TABLE scoring_mode_map(
            composite_slug VARCHAR, benchmark_id VARCHAR, mode VARCHAR
        )
        """
    )
    if entries:
        con.executemany(
            "INSERT INTO scoring_mode_map VALUES (?, ?, ?)", entries
        )
        _drop_ambiguous_scoring_mode_keys(con)

    con.execute("ALTER TABLE eval_results_view ADD COLUMN scoring_mode VARCHAR")

    output_type_cases = " ".join(
        f"WHEN '{raw}' THEN '{mode}'" for raw, mode in sorted(OUTPUT_TYPE_MODES.items())
    )
    reported = (
        "lower(trim(COALESCE("
        "json_extract_string(erv.generation_config.additional_details, '$.output_type')"
        ", '')))"
    )
    con.execute(
        f"""
        UPDATE eval_results_view AS erv
        SET scoring_mode = CASE
            -- (1) the source said so itself, and that is the whole answer:
            -- a value we cannot read leaves the row NULL rather than
            -- letting the benchmark-wide table overrule the record.
            WHEN {reported} <> ''
                THEN CASE {reported} {output_type_cases} ELSE NULL END
            -- (2) the harness-derived fallback, for records that are silent
            ELSE (
                SELECT m.mode FROM scoring_mode_map m
                WHERE m.composite_slug = erv.composite_slug
                  AND m.benchmark_id   = erv.benchmark_id
            )
        END
        """
    )

    _log_unrecognised_output_types(con, reported)

    counts = con.execute(
        """
        SELECT COALESCE(scoring_mode, 'unknown') AS mode, count(*) AS n
        FROM eval_results_view GROUP BY 1 ORDER BY n DESC
        """
    ).fetchall()
    log.info(
        "stage J: scoring_mode resolved — %s",
        ", ".join(f"{mode}={n}" for mode, n in counts),
    )


# The JSON object each evidence namespace of a setup-item path names on an
# `eval_results_view` row; a path is `<namespace>.<key>`.
_REPRO_NAMESPACES = (
    "generation_args", "generation_config.additional_details", "protocol",
    "limits", "score", "agent", "row",
)
# What JavaScript's String.prototype.trim strips: the paper's scorer
# compared placeholders and output types after it.
_REPRO_WHITESPACE = (
    " \t\n\x0b\x0c\r\u00a0\u1680"
    + "".join(chr(c) for c in range(0x2000, 0x200B))
    + "\u2028\u2029\u202f\u205f\u3000\ufeff"
)


def _sql_str(value: str | None) -> str:
    return "NULL" if value is None else "'" + value.replace("'", "''") + "'"


def _sql_list(values: Iterable[str]) -> str:
    return ", ".join(_sql_str(v) for v in values)


def _repro_paths_sql() -> str:
    """Every evidence path the rule reads, as rows of (path, role, item,
    pos): an item's accepted fields in order, the reasoning and agentic
    markers, and the output-type paths in order."""
    rows = []
    for item, _, paths in reproducibility.SETUP_ITEMS:
        rows += [(path, "item", item, pos) for pos, path in enumerate(paths, 1)]
    for role, paths in (
        ("reasoning_marker", reproducibility.REASONING_MARKERS),
        ("agentic_marker", reproducibility.AGENTIC_MARKERS),
        ("output_type", reproducibility.OUTPUT_TYPE_PATHS),
    ):
        rows += [(path, role, None, pos) for pos, path in enumerate(paths, 1)]
    for path, *_ in rows:
        # A path is one key of one namespace; the cells hold top-level keys.
        if not any(
            path.startswith(ns + ".") and "." not in path[len(ns) + 1:]
            for ns in _REPRO_NAMESPACES
        ):
            raise ValueError(f"setup-item path {path!r} is not <namespace>.<key>")
    values = ", ".join(
        f"({_sql_str(path)}, {_sql_str(role)}, {_sql_str(item)}, {pos})"
        for path, role, item, pos in rows
    )
    return f"SELECT * FROM (VALUES {values}) AS t(path, role, item, pos)"


_REPRO_APPLICABILITY = (
    "always", "sampling_controlled", "generative_run", "reasoning_run", "agentic_run",
)


def _repro_items_sql() -> str:
    """The setup items as rows of (item, item_pos, applicability)."""
    for item, rule, _ in reproducibility.SETUP_ITEMS:
        if rule not in _REPRO_APPLICABILITY:
            raise ValueError(f"setup item {item!r}: unknown applicability {rule!r}")
    values = ", ".join(
        f"({_sql_str(item)}, {pos}, {_sql_str(rule)})"
        for pos, (item, rule, _) in enumerate(reproducibility.SETUP_ITEMS, 1)
    )
    return f"SELECT * FROM (VALUES {values}) AS t(item, item_pos, applicability)"


def _repro_namespaces_sql() -> str:
    """Each `eval_results_view` row's evidence namespaces as JSON objects.
    Free-text JSON that does not parse to an object reads as absent; the
    agentic blocks and limits are read from `additional_details`, the only
    place the view carries them."""
    details = "TRY(json(generation_config.additional_details))"
    limits_text = "json_extract_string(_limits, '$')"
    return f"""
        SELECT _rid, scoring_mode, [
            {{'ns': 'generation_args',
              'obj': to_json(generation_config.generation_args)}},
            {{'ns': 'generation_config.additional_details', 'obj': _details}},
            {{'ns': 'protocol', 'obj': _protocol}},
            {{'ns': 'limits',
              'obj': CASE WHEN json_type(_limits) = 'OBJECT' THEN _limits
                          WHEN json_type(_limits) = 'VARCHAR'
                           AND json_type(TRY(json({limits_text}))) = 'OBJECT'
                              THEN TRY(json({limits_text}))
                     END}},
            {{'ns': 'score', 'obj': to_json(score_details)}},
            {{'ns': 'agent',
              'obj': json_object(
                  'eval_plan', json_extract(_details, '$.eval_plan'),
                  'agentic_eval_config', json_extract(_details, '$.agentic_eval_config'))}},
            {{'ns': 'row',
              'obj': json_object(
                  'eval_library', eval_library.name,
                  'eval_library_version', eval_library.version,
                  'split', split)}}
        ] AS namespaces
        FROM (
            SELECT *, json_extract(_details, '$.eval_limits') AS _limits
            FROM (
                SELECT rowid AS _rid, scoring_mode, generation_config,
                    score_details, eval_library, split,
                    CASE WHEN json_type({details}) = 'OBJECT' THEN {details} END
                        AS _details,
                    CASE WHEN json_type(TRY(json(protocol_condition))) = 'OBJECT'
                         THEN TRY(json(protocol_condition)) END AS _protocol
                FROM eval_results_view
            )
        )
    """


def stage_j_reproducibility(con) -> None:
    """Score every `eval_results_view` row against the setup items.

    The rule is evaluated as data: each row's evidence is unpacked once
    into (row, path, value) cells for the paths the rule reads, each value
    is tested once (disclosed, affirmative), and the item and marker tables
    are joined against the cells. Per item: not applicable when the row is
    scored from log-probabilities and the item needs sampling or
    generation; disclosed when any accepted field is (the first in order is
    reported); unknown when the item needs a reasoning or agentic marker
    that no field affirms; missing otherwise.

    Sets `has_reproducibility_gap`, the `reproducibility_gap` annotation
    (see `_REPRODUCIBILITY_GAP_STRUCT`; it is what page payloads carry),
    `reproducibility_evidence`: the field and value (JSON text) behind each
    disclosed item, read one row at a time. Every rollup of the gap reads these, so this runs after
    `stage_j_scoring_mode` and before the models and evals views.
    """
    placeholders = _sql_list(reproducibility.PLACEHOLDER_VALUES)
    negatives = _sql_list(reproducibility.NEGATIVE_VALUES)
    log_prob = _sql_list(reproducibility.LOG_PROB_OUTPUT_TYPES)
    generative = _sql_list(reproducibility.GENERATIVE_OUTPUT_TYPES)
    con.execute(f"CREATE OR REPLACE TEMP TABLE _repro_paths AS {_repro_paths_sql()}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE _repro_items AS {_repro_items_sql()}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE _repro_rows AS {_repro_namespaces_sql()}")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _repro_cells AS
        WITH cells AS (
            SELECT r._rid, n.ns || '.' || k AS path,
                json_extract(n.obj, '$."' || k || '"') AS v
            FROM _repro_rows r,
                 UNNEST(r.namespaces) AS t(n),
                 UNNEST(json_keys(n.obj)) AS u(k)
            WHERE n.ns || '.' || k IN (SELECT path FROM _repro_paths)
        ),
        typed AS (
            SELECT *, json_type(v) AS t,
                lower(trim(json_extract_string(v, '$'), '{_REPRO_WHITESPACE}')) AS text
            FROM cells
        )
        SELECT _rid, path, text,
            -- JSON text, so a string stays a string on display.
            CAST(v AS VARCHAR) AS value_text,
            -- Disclosed unless absent, empty or a placeholder string;
            -- `false` and `0` are disclosures.
            CASE t WHEN 'VARCHAR' THEN text NOT IN ({placeholders})
                   WHEN 'ARRAY'   THEN json_array_length(v) > 0
                   WHEN 'OBJECT'  THEN len(json_keys(v)) > 0
                   WHEN 'NULL'    THEN FALSE
                   ELSE v IS NOT NULL END AS disclosed,
            -- Affirmative: disclosed, and saying the thing happened.
            CASE t WHEN 'BOOLEAN' THEN json_extract_string(v, '$') = 'true'
                   WHEN 'VARCHAR' THEN text NOT IN ({negatives})
                   ELSE TRUE END AS _says_yes
        FROM typed
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _repro_item_states AS
        WITH marked AS (
            SELECT c.*, p.role, p.item, p.pos
            FROM _repro_cells c JOIN _repro_paths p USING (path)
        ),
        flags AS (
            -- The first output-type path that classifies the row, and
            -- whether a reasoning or agentic marker is affirmative.
            SELECT _rid,
                arg_min(CASE WHEN text IN ({log_prob}) THEN TRUE
                             WHEN text IN ({generative}) THEN FALSE END, pos)
                    FILTER (WHERE role = 'output_type'
                              AND (text IN ({log_prob}) OR text IN ({generative})))
                    AS output_type_log_prob,
                bool_or(disclosed AND _says_yes) FILTER (WHERE role = 'reasoning_marker')
                    AS reasoning_run,
                bool_or(disclosed AND _says_yes) FILTER (WHERE role = 'agentic_marker')
                    AS agentic_run
            FROM marked
            GROUP BY _rid
        ),
        rows AS (
            SELECT r._rid,
                CASE r.scoring_mode WHEN 'log_prob' THEN TRUE
                                    WHEN 'generative' THEN FALSE
                     ELSE COALESCE(f.output_type_log_prob, FALSE) END AS is_log_prob,
                CASE WHEN f.reasoning_run THEN TRUE END AS reasoning_run,
                CASE WHEN f.agentic_run THEN TRUE END AS agentic_run
            FROM _repro_rows r LEFT JOIN flags f USING (_rid)
        ),
        disclosures AS (
            SELECT _rid, item,
                arg_min(path, pos) AS field,
                arg_min(value_text, pos) AS value
            FROM marked
            WHERE role = 'item' AND disclosed
            GROUP BY _rid, item
        ),
        applied AS (
            SELECT r._rid, i.item, i.item_pos, d.field, d.value,
                CASE i.applicability
                    WHEN 'always'              THEN TRUE
                    WHEN 'sampling_controlled' THEN NOT r.is_log_prob
                    WHEN 'generative_run'      THEN NOT r.is_log_prob
                    WHEN 'reasoning_run'       THEN r.reasoning_run
                    WHEN 'agentic_run'         THEN r.agentic_run
                END AS applies
            FROM rows r CROSS JOIN _repro_items i
            LEFT JOIN disclosures d USING (_rid, item)
        )
        SELECT _rid, item, item_pos, field, value,
            CASE WHEN applies = FALSE    THEN 'n'
                 WHEN field IS NOT NULL  THEN 'd'
                 WHEN applies IS NULL    THEN 'u'
                 ELSE 'm' END AS state
        FROM applied
        """
    )
    con.execute(
        "ALTER TABLE eval_results_view ADD COLUMN reproducibility_evidence "
        "STRUCT(item VARCHAR, field VARCHAR, value VARCHAR)[]"
    )
    con.execute(
        f"""
        UPDATE eval_results_view AS erv
        SET has_reproducibility_gap = r.n_missing > 0,
            reproducibility_evidence = r.evidence,
            -- A derived row has no other annotation; this gives it one
            -- whose other members stay NULL.
            evalcards_annotations = struct_update(erv.evalcards_annotations,
                reproducibility_gap := CAST({{
                    'has_reproducibility_gap': r.n_missing > 0,
                    'missing_fields':          r.missing,
                    'populated_count':         r.n_disclosed,
                    'required_count':          r.n_disclosed + r.n_missing,
                    'item_states':             r.item_states
                }} AS {_REPRODUCIBILITY_GAP_STRUCT}))
        FROM (
            SELECT _rid,
                string_agg(state, '' ORDER BY item_pos) AS item_states,
                COALESCE(list(item ORDER BY item_pos) FILTER (WHERE state = 'm'), [])
                    AS missing,
                count(*) FILTER (WHERE state = 'm') AS n_missing,
                count(*) FILTER (WHERE state = 'd') AS n_disclosed,
                COALESCE(list({{'item': item, 'field': field, 'value': value}}
                              ORDER BY item_pos) FILTER (WHERE state = 'd'), [])
                    AS evidence
            FROM _repro_item_states
            GROUP BY _rid
        ) r
        WHERE erv.rowid = r._rid
        """
    )
    for table in ("_repro_paths", "_repro_items", "_repro_rows", "_repro_cells",
                  "_repro_item_states"):
        con.execute(f"DROP TABLE {table}")
    n_rows, n_gap = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE has_reproducibility_gap) "
        "FROM eval_results_view"
    ).fetchone()
    log.info("stage J: reproducibility — %d of %d result(s) with a gap", n_gap, n_rows)


# The reproducibility band: the gap rate over all of the model's cells.
_REPRO_BAND_SQL = """
            CASE
                WHEN ta.gap_rate IS NULL THEN NULL
                WHEN ta.gap_rate = 0     THEN 'complete'
                WHEN ta.gap_rate = 1     THEN 'missing'
                ELSE                          'partial'
            END"""


def stage_j_models_view(con, snapshot_id: str) -> None:
    """Materialise `models_view` — one row per model.

    Aggregates the model's fact rows (evidence_count, variant_count,
    timestamps, evaluator/source breakdowns) and per-triple data from
    `eval_results_view` (evaluations_count, signal rollups, category
    breakdown, top scores). Joins onto `models` for display fields.

    Depends on `eval_results_view` already being materialised on the
    connection by `stage_j_eval_results_view`.

    `variants[]` is single-self for v1 (one entry per row, the row's own
    model). Family-scoped variant rollup is a follow-up — today's
    registry doesn't carry the variant metadata (qualifier/version_date)
    that would let us populate other family members usefully.
    """
    from eval_card_backend.canonicalise import resolution_hotfixes

    sid = snapshot_id_to_sql(snapshot_id)

    con.execute(
        f"""
        CREATE TABLE models_view AS
        WITH fact_aggs AS (
            -- Per-fact-row rollups at root grain: evidence_count,
            -- variant_count_setup, generation-config gaps, latest
            -- timestamp, evaluator names. Aggregating by
            -- `model_aggregation_key` collapses variants of the same
            -- identity into one row and matches the grain of
            -- `triple_aggs` (which reads from eval_results_view).
            SELECT
                model_aggregation_key                            AS model_key,
                CAST(COUNT(*) AS BIGINT)                    AS evidence_count,
                CAST(COUNT(DISTINCT variant_key) AS INTEGER) AS variant_count,
                CAST(COUNT(*) FILTER (
                    WHERE NOT (has_temperature AND has_top_p AND has_max_tokens)
                ) AS INTEGER)                                AS missing_generation_config_count,
                -- latest_timestamp = latest of the model's actual
                -- eval-run timestamps (NOT scrape times). NULL when
                -- none of this model's evaluations carry timestamps.
                MAX({ts_cast_sql("evaluation_timestamp")}) AS latest_timestamp,
                arg_max(org_raw,
                        struct_pack(t := {ts_cast_sql("evaluation_timestamp")}, n := org_raw))
                    FILTER (WHERE org_raw IS NOT NULL)        AS latest_source_name,
                -- evaluator_count uses the de-aliased identity (`org_display`)
                -- so models evaluated by both `Ai2` and `Allen Institute for
                -- AI` rows count as one evaluator, and unresolved-org rows
                -- still contribute (counting raw string identity) instead
                -- of being filtered out by an `org_id IS NOT NULL` predicate.
                CAST(COUNT(DISTINCT org_display) FILTER (WHERE org_display IS NOT NULL) AS BIGINT)
                                                              AS evaluator_count,
                ARRAY_AGG(DISTINCT org_display ORDER BY org_display)
                    FILTER (WHERE org_display IS NOT NULL)    AS evaluator_names,
                CAST(COUNT(DISTINCT provenance_source_type)
                     FILTER (WHERE provenance_source_type IS NOT NULL) AS INTEGER)
                                                              AS source_type_count,
                ARRAY_AGG(DISTINCT provenance_source_type ORDER BY provenance_source_type)
                    FILTER (WHERE provenance_source_type IS NOT NULL) AS source_types,
                ARRAY_AGG(DISTINCT model_raw ORDER BY model_raw)
                    FILTER (WHERE model_raw IS NOT NULL)      AS raw_model_ids,
                ARRAY_AGG(DISTINCT struct_pack(
                    "name"    := eval_library_name,
                    "version" := eval_library_version,
                    fork      := CAST(NULL AS VARCHAR)
                ) ORDER BY struct_pack(
                    "name"    := eval_library_name,
                    "version" := eval_library_version,
                    fork      := CAST(NULL AS VARCHAR)
                )) FILTER (
                    WHERE eval_library_name IS NOT NULL
                       OR eval_library_version IS NOT NULL
                )                                             AS eval_libraries
            FROM fact_results
            WHERE model_aggregation_key IS NOT NULL
            GROUP BY 1
        ),
        triple_aggs AS (
            -- Per-triple rollups read from eval_results_view (one row per
            -- triple already). Counts of (benchmark_id, metric_id) cells,
            -- third-party coverage, signal flags, score summary, category
            -- breakdown. LEFT JOINs benchmarks dim only to read is_slice;
            -- the join is 1:1 on (composite_slug, benchmark_id) so the
            -- other counts are unaffected. benchmarks_count excludes slice
            -- rows so the per-model count matches the snapshot-level
            -- benchmark_count denominator (both parents-only).
            SELECT
                erv.model_key,
                CAST(COUNT(*) AS BIGINT)                                  AS evaluations_count,
                CAST(COUNT(DISTINCT erv.benchmark_id)
                    FILTER (WHERE NOT COALESCE(b.is_slice, FALSE)) AS BIGINT)
                                                                          AS benchmarks_count,
                CAST(COUNT(*) FILTER (WHERE coverage_cell IN ('third', 'both')) AS BIGINT)
                                                                          AS third_party_eval_count,
                ROUND(AVG(CASE WHEN has_reproducibility_gap THEN 1.0 ELSE 0.0 END), 12)
                                                                          AS gap_rate,
                CAST(SUM(CASE WHEN has_reproducibility_gap THEN 1 ELSE 0 END) AS INTEGER)
                                                                          AS gap_count,
                ROUND({order_free_avg_sql("completeness_score")}, 12)
                                                                          AS completeness_avg,
                list_sort(list_distinct(flatten(
                    list(from_json(derived_tags, '["VARCHAR"]'))
                    FILTER (WHERE derived_tags IS NOT NULL)
                )))                                                       AS derived_tags_union,
                -- answer-feedback rows are excluded from the score
                -- aggregates only (FILTER, not a pool-level WHERE — counts
                -- and signal rates still see every row).
                --
                -- On `score_canonical`, like every other arithmetic in the
                -- warehouse. A model's summary spans every benchmark it was
                -- run on, so its rows are guaranteed to disagree about scale:
                -- summarising published numbers reported `aristotle/aristotle`
                -- as min = max = avg 86.0 for a metric bounded at 1. The
                -- count goes with them — a row with no canonical value has
                -- no place on the scale these three describe, and counting
                -- it would put a denominator under numbers it never entered.
                CAST(COUNT(score_canonical) FILTER (
                    WHERE {protocol_exclusion_sql("erv.protocol_condition")}
                ) AS INTEGER)                                             AS score_count,
                MIN(score_canonical) FILTER (
                    WHERE {protocol_exclusion_sql("erv.protocol_condition")}
                )                                                         AS score_min,
                MAX(score_canonical) FILTER (
                    WHERE {protocol_exclusion_sql("erv.protocol_condition")}
                )                                                         AS score_max,
                ROUND({order_free_avg_sql(
                    "score_canonical",
                    protocol_exclusion_sql("erv.protocol_condition"),
                )}, 12)                                                   AS score_avg,
                CAST(SUM(CASE WHEN is_multi_source THEN 1 ELSE 0 END) AS INTEGER)
                                                                          AS multi_source_groups,
                CAST(SUM(CASE WHEN first_party_only THEN 1 ELSE 0 END) AS INTEGER)
                                                                          AS first_party_only_groups,
                {_source_type_distribution_sql("erv")}
            FROM eval_results_view erv
            LEFT JOIN benchmarks b
              ON b.composite_slug = erv.composite_slug
             AND b.benchmark_id   = erv.benchmark_id
            -- One row per (benchmark, metric) cell: the headline reading.
            -- Extra judge conditions and protocol arms would otherwise
            -- count the same cell several times.
            WHERE erv.is_headline
            GROUP BY 1
        ),
        model_comparability AS (
            -- Divergence is a comparability-GROUP signal at the slice-aware
            -- grain (comparability_group_id includes slice_key), so it cannot
            -- be counted off eval_results_view (which collapses slices). We
            -- source it from fact_results, counting each comparability_group_id
            -- once per model (the flag is constant within a group).
            -- See sensitivity/docs/divergence-count-grain.md.
            SELECT
                model_aggregation_key,
                CAST(COUNT(DISTINCT comparability_group_id)
                     FILTER (WHERE has_variant_divergence) AS INTEGER)
                                                                          AS variant_divergent_count,
                CAST(COUNT(DISTINCT comparability_group_id)
                     FILTER (WHERE has_cross_party_divergence) AS INTEGER)
                                                                          AS cross_party_divergent_count,
                CAST(COUNT(DISTINCT comparability_group_id)
                     FILTER (WHERE has_variant_divergence IS NOT NULL) AS INTEGER)
                                                                          AS groups_with_variant_check,
                CAST(COUNT(DISTINCT comparability_group_id)
                     FILTER (WHERE has_cross_party_divergence IS NOT NULL) AS INTEGER)
                                                                          AS groups_with_cross_party_check
            FROM fact_results
            WHERE comparability_group_id IS NOT NULL
            GROUP BY model_aggregation_key
        ),
        benchmark_names AS (
            -- Excludes slice display names so the array length matches the
            -- per-model `benchmarks_count` (parents-only). Downstream
            -- consumers: developer rollup in headline.json, search filter
            -- on /models, "X benchmarks" tags on model cards.
            SELECT
                erv.model_key,
                ARRAY_AGG(DISTINCT b.display_name ORDER BY b.display_name)
                    FILTER (WHERE b.display_name IS NOT NULL
                            AND NOT COALESCE(b.is_slice, FALSE)) AS benchmark_names
            FROM eval_results_view erv
            LEFT JOIN benchmarks b
              ON b.composite_slug = erv.composite_slug
             AND b.benchmark_id   = erv.benchmark_id
            WHERE erv.is_headline
            GROUP BY 1
        ),
        erv_with_display AS (
            SELECT
                erv.model_key,
                erv.derived_tags,
                erv.benchmark_id                               AS raw_benchmark_id,
                COALESCE(b.display_name, erv.benchmark_id)     AS benchmark_display,
                erv.evaluation_id                              AS benchmark_key,
                -- The canonical number, ranked on and shown: a model's "top
                -- score per tag" pool spans benchmarks and therefore spans
                -- scales, so a published-score rank puts a 100.0 percent
                -- above every fraction on the page and then prints it.
                erv.score_canonical                            AS score,
                erv.metric_display_name,
                erv.lower_is_better
            FROM eval_results_view erv
            LEFT JOIN benchmarks b
              ON b.composite_slug = erv.composite_slug
             AND b.benchmark_id   = erv.benchmark_id
            WHERE erv.score_canonical IS NOT NULL
              AND erv.lower_is_better IS NOT NULL
              AND erv.derived_tags IS NOT NULL
              -- best-style rollup: only the cell's headline reading, and
              -- (redundantly, since answer-feedback rows are never
              -- headline) never an answer-feedback row
              AND erv.is_headline
              AND {protocol_exclusion_sql("erv.protocol_condition")}
        ),
        ranked_for_top AS (
            SELECT
                e.model_key,
                tag.t                                          AS tag,
                e.benchmark_display,
                e.benchmark_key,
                e.score,
                e.metric_display_name,
                ROW_NUMBER() OVER (
                    PARTITION BY e.model_key, tag.t
                    ORDER BY
                        benchmark_priority_udf(e.raw_benchmark_id) DESC,
                        CASE WHEN COALESCE(e.lower_is_better, FALSE)
                             THEN e.score ELSE -e.score
                        END ASC,
                        e.benchmark_key ASC,
                        -- Final total tiebreak: one (model_key, tag) can hold
                        -- several metrics on the same benchmark_key (same
                        -- benchmark, different metric) with equal scores,
                        -- leaving benchmark_key ASC tied. metric_display_name
                        -- pins which metric's row becomes the tag's top score.
                        e.metric_display_name ASC
                ) AS _rk
            FROM erv_with_display e,
                 UNNEST(from_json(e.derived_tags, '["VARCHAR"]')) AS tag(t)
        ),
        top_scores AS (
            SELECT
                model_key,
                ARRAY_AGG(struct_pack(
                    benchmark    := benchmark_display,
                    benchmarkKey := benchmark_key,
                    score        := score,
                    metric       := metric_display_name,
                    tag          := tag
                ) ORDER BY tag) AS top_scores
            FROM ranked_for_top
            WHERE _rk = 1
            GROUP BY 1
        ),
        link_rollups AS (
            SELECT
                model_key,
                ARRAY_AGG(DISTINCT source_metadata.source_organization_url
                          ORDER BY source_metadata.source_organization_url)
                    FILTER (WHERE source_metadata.source_organization_url IS NOT NULL)
                    AS source_urls
            FROM eval_results_view
            GROUP BY 1
        ),
        tag_counts AS (
            SELECT
                erv.model_key,
                tag.t                                          AS tag,
                CAST(COUNT(*) AS INTEGER)                      AS cnt
            FROM eval_results_view erv,
                 UNNEST(from_json(erv.derived_tags, '["VARCHAR"]')) AS tag(t)
            WHERE erv.is_headline
            GROUP BY 1, 2
        ),
        tag_stats_agg AS (
            SELECT
                model_key,
                to_json(MAP(LIST(tag ORDER BY tag), LIST(cnt ORDER BY tag))) AS tag_stats
            FROM tag_counts
            GROUP BY 1
        )
        SELECT
            TIMESTAMP '{sid}' AS snapshot_id,
            m.model_key,
            m.model_id,
            m.model_key                                 AS id,
            url_encode_udf(m.model_key)                 AS route_id,
            url_encode_udf(m.model_key)                 AS model_route_id,
            -- model_group_id is the always-present GROUP key (the
            -- model_aggregation_key). Because `models.model_key` already
            -- collapses to the group root via Stage A's
            -- `_derive_model_root_id`, the group key is simply `model_key`
            -- here — non-null for every model (self at root), no parent-walk
            -- needed. `model_route_id` (above) is url_encode of this key.
            m.model_key                                 AS model_group_id,

            m.display_name                              AS model_name,
            m.display_name                              AS canonical_model_name,
            m.family                                    AS model_family_name,
            COALESCE(m.org_display_name, m.developer)   AS developer,

            m.release_date                              AS release_date,
            {_model_url_sql("m.registry_metadata", "m.resolution_source", "m.model_id")}
                                                        AS model_url,
            {_model_hf_repo_id_sql("m.registry_metadata", "m.resolution_source", "m.model_id")}
                                                        AS hf_repo_id,
            m.architecture,
            CAST(NULL AS VARCHAR)                       AS params,
            COALESCE(
                m.params_billions,
                CASE WHEN NOT {resolution_hotfixes.stacked_system_size_unknown_sql("m.model_key")} THEN COALESCE(
                    extract_params_billions_udf(m.display_name),
                    extract_params_billions_udf(m.model_id)
                ) END
            )                                           AS params_billions,
            m.open_weights                              AS open_weights,
            -- Modalities pulled through from canonical_models. NULL when
            -- registry has no data; frontend treats NULL the same as []
            -- (no modality affordance shown).
            m.input_modalities                          AS input_modalities,
            m.output_modalities                         AS output_modalities,
            -- Model-resolution-rework end-state names. `model_group_id`
            -- (the always-present GROUP key) is emitted ONCE above as
            -- `m.model_key AS model_group_id` — `model_route_id` is its
            -- url_encode. `model_family_id` here is the registry's STRUCTURAL
            -- family-release id (the M3 family walk; nullable, distinct
            -- concept from the group key). `root_model_id` is the legacy
            -- back-compat alias of the group key.
            m.model_group_id                            AS root_model_id,
            m.model_family_id                           AS model_family_id,
            m.lineage_origin_model_id                   AS lineage_origin_model_id,
            m.lineage_origin_model_org_id               AS lineage_origin_model_org_id,
            m.lineage_origin_model_org_id               AS lineage_origin_org_id,
            m.resolution_source                         AS resolution_source,
            m.resolution_granularity                    AS resolution_granularity,
            CAST(NULL AS VARCHAR)                       AS inference_engine,
            -- inference_platform is a PER-RUN fact (a model can be served by
            -- many platforms), so it's populated per-row on
            -- eval_results_view.model_info, not at this model-grain view.
            CAST(NULL AS VARCHAR)                       AS inference_platform,

            COALESCE(ta.evaluations_count, 0)           AS evaluations_count,
            COALESCE(ta.benchmarks_count,  0)           AS benchmarks_count,
            COALESCE(ta.benchmarks_count,  0)           AS benchmark_coverage_count,
            COALESCE(fa.variant_count,     0)           AS variant_count,
            COALESCE(fa.evaluator_count,   0)           AS evaluator_count,
            fa.evaluator_names,
            COALESCE(fa.source_type_count, 0)           AS source_type_count,
            fa.source_types,
            COALESCE(ta.third_party_eval_count, 0)      AS third_party_eval_count,
            CASE
                WHEN COALESCE(ta.evaluations_count, 0) > 0
                THEN CAST(ta.third_party_eval_count AS DOUBLE) / ta.evaluations_count
                ELSE NULL
            END                                          AS independent_verification_ratio,
            COALESCE(fa.evidence_count, 0)               AS evidence_count,
            COALESCE(fa.missing_generation_config_count, 0) AS missing_generation_config_count,
            fa.latest_timestamp,
            fa.latest_source_name,
            bn.benchmark_names,

            ta.derived_tags_union                        AS derived_tags,
            tsa.tag_stats,

            -- reproducibility band rule (legacy: 0/1/0<x<1 → complete/missing/partial)
            {_REPRO_BAND_SQL}                                          AS reproducibility_status,
            CAST({{
                'results_total':                CAST(COALESCE(ta.evaluations_count, 0) AS INTEGER),
                'has_reproducibility_gap_count': COALESCE(ta.gap_count, 0),
                'populated_ratio_avg':           ta.completeness_avg
            }} AS {_REPRODUCIBILITY_SUMMARY_STRUCT}) AS reproducibility_summary,

            CAST({{
                'total_results':           CAST(COALESCE(fa.evidence_count, 0) AS INTEGER),
                'total_groups':            CAST(COALESCE(ta.evaluations_count, 0) AS INTEGER),
                'multi_source_groups':     COALESCE(ta.multi_source_groups, 0),
                'first_party_only_groups': COALESCE(ta.first_party_only_groups, 0),
                'source_type_distribution': {{
                    'first_party':   COALESCE(ta.pst_first_party,   0),
                    'third_party':   COALESCE(ta.pst_third_party,   0),
                    'collaborative': COALESCE(ta.pst_collaborative, 0),
                    'unspecified':   COALESCE(ta.pst_unspecified,   0)
                }}
            }} AS {_PROVENANCE_SUMMARY_STRUCT}) AS provenance_summary,

            CAST({{
                'total_groups':                  CAST(COALESCE(ta.evaluations_count, 0) AS INTEGER),
                'groups_with_variant_check':     COALESCE(mc.groups_with_variant_check, 0),
                'groups_with_cross_party_check': COALESCE(mc.groups_with_cross_party_check, 0),
                'variant_divergent_count':       COALESCE(mc.variant_divergent_count, 0),
                'cross_party_divergent_count':   COALESCE(mc.cross_party_divergent_count, 0)
            }} AS {_COMPARABILITY_SUMMARY_STRUCT}) AS comparability_summary,

            fa.eval_libraries,

            CAST({{
                'count':   COALESCE(ta.score_count, 0),
                'min':     ta.score_min,
                'max':     ta.score_max,
                'average': ta.score_avg
            }} AS STRUCT(
                "count" INTEGER, "min" DOUBLE, "max" DOUBLE, average DOUBLE
            )) AS score_summary,

            ts.top_scores,

            lr.source_urls,
            CAST([] AS VARCHAR[])                        AS detail_urls,

            -- variants[]: single self-entry for v1 — see function docstring.
            [CAST({{
                'variant_id':           m.model_key,
                'variant_key':          url_encode_udf(m.model_key),
                'variant_label':        m.display_name,
                'variant_display_name': m.display_name,
                'raw_model_ids':        fa.raw_model_ids,
                'family_id':            m.model_key,
                'family_name':          m.family,
                'version_date':         CAST(NULL AS VARCHAR),
                'version_qualifier':    CAST(NULL AS VARCHAR),
                'total_evaluations':    CAST(COALESCE(ta.evaluations_count, 0) AS INTEGER),
                'last_updated':         fa.latest_timestamp,
                'tags_covered':         ta.derived_tags_union
            }} AS STRUCT(
                variant_id VARCHAR, variant_key VARCHAR,
                variant_label VARCHAR, variant_display_name VARCHAR,
                raw_model_ids VARCHAR[], family_id VARCHAR, family_name VARCHAR,
                version_date VARCHAR, version_qualifier VARCHAR,
                total_evaluations INTEGER, last_updated TIMESTAMP,
                tags_covered VARCHAR[]
            ))]                                          AS variants,

            fa.raw_model_ids
        FROM models m
        LEFT JOIN fact_aggs    fa ON fa.model_key = m.model_key
        LEFT JOIN triple_aggs  ta ON ta.model_key = m.model_key
        LEFT JOIN model_comparability mc ON mc.model_aggregation_key = m.model_key
        LEFT JOIN benchmark_names bn ON bn.model_key = m.model_key
        LEFT JOIN top_scores   ts ON ts.model_key = m.model_key
        LEFT JOIN link_rollups lr ON lr.model_key = m.model_key
        LEFT JOIN tag_stats_agg tsa ON tsa.model_key = m.model_key
        ORDER BY m.model_key
        """
    )


def stage_j_evals_view(con, snapshot_id: str) -> None:
    """Materialise `evals_view` — one row per benchmark.

    Carries the primary metric's config + scalars plus the multi-metric
    pre-pivoted leaderboard (`leaderboard_metrics[]` columns, one
    `leaderboard_rows[]` entry per model with a `values` MAP keyed by
    metric `column_key`). The frontend's eval detail page renders multi-
    metric directly off these arrays — no per-page GROUP BY.

    `primary_metric_id`: the registry's preferred metric when it has a
    headline row on this page, else the metric covering the most distinct
    models, then the most headline rows, then metric_id ASC — the same rule
    the merged page and the hierarchy apply. The benchmark-level scalars
    (`avg_score`, `top_score`, `best_model`) are scoped to that primary
    metric.

    Depends on `eval_results_view` already being materialised on the
    connection.

    `subtasks[]` rolls up per-slice metric aggregations from
    `fact_results` directly (eval_results_view's triple-grouping doesn't
    carry slice_key — see Stage C `_apply_slice_key`). One subtask per
    distinct `(benchmark_id, slice_key)` with non-null slice_key; each
    subtask's `metrics[]` mirrors the root benchmark's `root_metrics[]`
    shape (display, models_count, top_score, etc.) so the frontend's
    subtask breakdown panel renders the same way as the root listing.

    `aggregate_sources[]` (suite rollup) is not yet tracked, and
    `is_aggregated` is always false.
    """
    sid = snapshot_id_to_sql(snapshot_id)

    benchmark_card_struct_type = (
        "STRUCT("
        "benchmark_details STRUCT("
        '  "name" VARCHAR, overview VARCHAR, data_type VARCHAR,'
        "  domains VARCHAR[], languages VARCHAR[],"
        "  similar_benchmarks VARCHAR[], resources VARCHAR[]"
        "),"
        "purpose_and_intended_users STRUCT("
        "  goal VARCHAR, audience VARCHAR[], tasks VARCHAR[],"
        "  limitations VARCHAR, out_of_scope_uses VARCHAR[]"
        "),"
        "data STRUCT(source VARCHAR, size VARCHAR, format VARCHAR, annotation VARCHAR),"
        "methodology STRUCT("
        "  methods VARCHAR[], metrics VARCHAR[], calculation VARCHAR,"
        "  interpretation VARCHAR, baseline_results VARCHAR, validation VARCHAR"
        "),"
        "ethical_and_legal_considerations STRUCT("
        "  privacy_and_anonymity VARCHAR, data_licensing VARCHAR,"
        "  consent_procedures VARCHAR, compliance_with_regulations VARCHAR"
        "),"
        "possible_risks STRUCT(category VARCHAR, description VARCHAR[], url VARCHAR)[],"
        "flagged_fields JSON,"
        "missing_fields VARCHAR[],"
        "card_info STRUCT(created_at VARCHAR, llm VARCHAR)"
        ")"
    )

    leaderboard_metric_struct_type = (
        "STRUCT("
        "column_key VARCHAR, metric_summary_id VARCHAR,"
        "metric_id VARCHAR, metric_name VARCHAR, display_name VARCHAR,"
        "canonical_display_name VARCHAR, lower_is_better BOOLEAN,"
        "unit VARCHAR, scope VARCHAR, subtask_key VARCHAR, subtask_name VARCHAR"
        ")"
    )

    source_data_struct_type = (
        "STRUCT("
        "dataset_name VARCHAR, source_type VARCHAR, hf_repo VARCHAR,"
        "hf_split VARCHAR, samples_number INTEGER, url VARCHAR[],"
        "dataset_url VARCHAR, dataset_version VARCHAR"
        ")"
    )

    con.execute(
        f"""
        CREATE TABLE evals_view AS
        WITH per_metric AS (
            -- One row per (composite_slug, benchmark_id, metric_id).
            -- Carries metric meta + counts + lower_is_better-aware top
            -- score in a single scan of eval_results_view.
            SELECT
                erv.composite_slug,
                erv.benchmark_id,
                erv.metric_id,
                ANY_VALUE(erv.metric_base_id)      AS metric_base_id,
                ANY_VALUE(erv.metric_display_name) AS metric_display_name,
                ANY_VALUE(erv.metric_unit)         AS metric_unit,
                ANY_VALUE(erv.lower_is_better)     AS lower_is_better,
                COUNT(DISTINCT erv.model_key)      AS metric_models_count,
                CAST(COUNT(*) AS BIGINT)           AS metric_rows_count,
                -- top_score is a best-style rollup: answer-feedback rows
                -- are excluded from the score aggregate only.
                --
                -- On score_canonical, like every other comparison on this
                -- view. `score` is what each source published, and one page
                -- can hold fractions beside percentages (a detected div100
                -- row publishes 88.5 where its canonical twin is 0.885, and a
                -- `mixed` cell publishes the canonical number outright), so a
                -- max over it returns whichever row happened to be on the
                -- larger scale.
                CASE WHEN ANY_VALUE(erv.lower_is_better) IS NULL THEN NULL
                     WHEN ANY_VALUE(erv.lower_is_better)
                     THEN MIN(erv.score_canonical) FILTER (
                         WHERE {protocol_exclusion_sql("erv.protocol_condition")})
                     ELSE MAX(erv.score_canonical) FILTER (
                         WHERE {protocol_exclusion_sql("erv.protocol_condition")})
                END AS top_score
            FROM eval_results_view erv
            -- One row per (benchmark, metric, model) cell: the headline
            -- reading. A metric's coverage is how many models it reads for,
            -- not how many judge channels published it.
            WHERE erv.is_headline
            GROUP BY 1, 2, 3
        ),
        primary_metric AS (
            -- Default metric, the same rule the merged page applies:
            -- the registry's preferred metric when it has at least one
            -- headline row here; else a metric that MEASURES the thing the
            -- benchmark is for, ahead of one that only describes the run;
            -- then widest distinct-model coverage, most headline rows,
            -- metric_id.
            --
            -- The diagnostic step exists because the coverage/alphabetical
            -- tiebreak was headlining cost per task, response length,
            -- degeneration and invalid-rate — every model on the page
            -- publishes those, so they win on coverage, and `average-word-count`
            -- sorts before `length-controlled-win-rate`. The registry marks
            -- such metrics `metadata.role = diagnostic`; they stay on the
            -- page, they just no longer speak for it. A page whose metrics
            -- are ALL diagnostic still headlines one, because the ordering
            -- only demotes.
            SELECT composite_slug, benchmark_id, metric_id, metric_base_id,
                   metric_display_name, metric_unit, lower_is_better, top_score
            FROM (
                SELECT pm.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY pm.composite_slug, pm.benchmark_id
                           ORDER BY {_page_metric_order_sql(
                               base_metric="pm.metric_base_id",
                               preferred_metric="cb.preferred_metric_id",
                               metadata="cmet.metadata",
                               models="pm.metric_models_count",
                               rows="pm.metric_rows_count",
                               metric="pm.metric_id")}
                       ) AS _rk
                FROM per_metric pm
                LEFT JOIN benchmark_catalog cb ON cb.id = pm.benchmark_id
                LEFT JOIN canonical_metrics cmet  ON cmet.id = pm.metric_base_id
            )
            WHERE _rk = 1
        ),
        primary_triples AS (
            -- One row per triple on the primary metric. The
            -- `scoring_score` flips sign for lower-is-better metrics so
            -- arg_max/arg_min pick the right model in primary_facts.
            --
            -- SCORE CONTRACT: every average, extremum, rank and sort on this
            -- view reads `score_canonical`, the one scale all of a page's
            -- rows share. `score` and `score_published` are display and
            -- provenance — they carry the source's own number, which is a
            -- fraction on one row and a percentage on the next, so comparing
            -- or adding them across models is arithmetic on mixed units.
            SELECT
                erv.*,
                CASE WHEN pm.lower_is_better IS NULL THEN NULL
                     WHEN pm.lower_is_better
                     THEN -erv.score_canonical ELSE erv.score_canonical
                END AS scoring_score
            FROM eval_results_view erv
            JOIN primary_metric pm
              ON pm.composite_slug = erv.composite_slug
             AND pm.benchmark_id   = erv.benchmark_id
             AND pm.metric_id      = erv.metric_id
            WHERE erv.is_headline
        ),
        evaluator_names_agg AS (
            -- Distinct org names across primary-metric triples for this
            -- (composite, benchmark). Done in a separate CTE so the
            -- unnest doesn't inflate the per-triple aggregations.
            SELECT pt.composite_slug, pt.benchmark_id,
                   ARRAY_AGG(DISTINCT u ORDER BY u) FILTER (WHERE u IS NOT NULL) AS evaluator_names,
                   -- The subset of evaluators that are validated submitters
                   -- (de-aliased, same name space as evaluator_names) — powers
                   -- the verified badge on the /evals list "Reported by" row.
                   -- DISTINCT collapses the unnest-inflated rows.
                   ARRAY_AGG(DISTINCT pt.evaluator_display_name
                             ORDER BY pt.evaluator_display_name)
                       FILTER (WHERE pt.is_verified_evaluator
                               AND pt.evaluator_display_name IS NOT NULL)
                       AS verified_evaluator_names
            FROM primary_triples pt,
                 UNNEST(COALESCE(pt.reporting_orgs, [])) AS u_t(u)
            GROUP BY 1, 2
        ),
        source_types_agg AS (
            SELECT pt.composite_slug, pt.benchmark_id,
                   ARRAY_AGG(DISTINCT t ORDER BY t) FILTER (WHERE t IS NOT NULL) AS source_types
            FROM primary_triples pt,
                 UNNEST(COALESCE(pt.evaluator_relationships, [])) AS t_t(t)
            GROUP BY 1, 2
        ),
        primary_facts AS (
            -- Per-(composite, benchmark) scalars over the primary
            -- metric's triples. One row per triple — no cross-join
            -- unnest here, so SUMs and COUNTs are accurate.
            SELECT
                pt.composite_slug, pt.benchmark_id,
                CAST(COUNT(DISTINCT pt.model_key) AS BIGINT)           AS models_count,
                arg_max(pt.source_metadata.source_organization_name,
                        struct_pack(t := pt.evaluation_timestamp,
                                    n := pt.source_metadata.source_organization_name))
                                                                       AS latest_source_name,
                ROUND(AVG(CASE WHEN pt.coverage_cell IN ('third', 'both')
                         THEN 1.0 ELSE 0.0 END), 12)                   AS third_party_ratio,
                CAST(SUM(CASE
                    WHEN pt.evalcards_annotations.reproducibility_gap.populated_count
                       < pt.evalcards_annotations.reproducibility_gap.required_count
                    THEN 1 ELSE 0 END) AS INTEGER)                     AS missing_generation_config_count,
                -- exclusion predicate as FILTER on the score
                -- aggregates only — NOT a pool-level WHERE, which would
                -- also change models_count / evaluator_names / gap rates.
                ROUND({order_free_avg_sql(
                    "pt.score_canonical",
                    protocol_exclusion_sql("pt.protocol_condition"),
                )}, 12)                                                AS avg_score,
                -- The denominator behind that average. `models_count` is
                -- every model with a headline cell on the primary metric,
                -- scored or not; AVG silently skips the unscored ones, so a
                -- page could report 317 models over a mean of 216. This says
                -- how many actually contributed.
                CAST(COUNT(DISTINCT pt.model_key) FILTER (
                    WHERE pt.score_canonical IS NOT NULL
                      AND {protocol_exclusion_sql("pt.protocol_condition")}
                ) AS BIGINT)                                           AS scored_models_count,
                -- The list card's normalised figure is the mean of the
                -- per-model normalised scores this page already shows, not a
                -- second normalisation of `avg_score`. Deriving it again from
                -- the average published number skipped the canonical-scale
                -- conversion and the lower-is-better inversion, so the list
                -- card and the result rows disagreed: SQuAD read 22.22 on the
                -- card and 0.33 on the rows, HarmBench 0.26 against 0.74.
                ROUND({order_free_avg_sql(
                    "pt.score_normalized",
                    protocol_exclusion_sql("pt.protocol_condition"),
                )}, 12)                                                AS avg_score_normalized,
                MIN(pt.score_canonical) FILTER (
                    WHERE {protocol_exclusion_sql("pt.protocol_condition")}
                )                                                      AS min_score_seen,
                MAX(pt.score_canonical) FILTER (
                    WHERE {protocol_exclusion_sql("pt.protocol_condition")}
                )                                                      AS max_score_seen,
                -- top/bottom are addressable identifiers — use model_key so
                -- unresolved models can also occupy these slots and the
                -- downstream JOIN to `models` resolves their display name.
                -- The ordering value is a (score, model_key) struct so score
                -- ties break deterministically on model_key (rather than
                -- arg_max/arg_min picking an arbitrary tied row, which
                -- varied run-to-run); the primary key stays scoring_score.
                arg_max(pt.model_key,
                        struct_pack(s := pt.scoring_score, k := pt.model_key))
                    FILTER (WHERE pt.scoring_score IS NOT NULL
                              AND {protocol_exclusion_sql("pt.protocol_condition")})
                                                                       AS top_model_id,
                arg_min(pt.model_key,
                        struct_pack(s := pt.scoring_score, k := pt.model_key))
                    FILTER (WHERE pt.scoring_score IS NOT NULL
                              AND {protocol_exclusion_sql("pt.protocol_condition")})
                                                                       AS bottom_model_id,
                ROUND(AVG(CASE WHEN pt.has_reproducibility_gap THEN 1.0 ELSE 0.0 END), 12)
                                                                       AS gap_rate,
                CAST(SUM(CASE WHEN pt.has_reproducibility_gap THEN 1 ELSE 0 END) AS INTEGER)
                                                                       AS gap_count,
                ROUND({order_free_avg_sql("pt.completeness_score")}, 12)
                                                                       AS completeness_avg,
                CAST(COUNT(*) AS INTEGER)                              AS gprov_total_groups,
                CAST(SUM(CASE WHEN pt.is_multi_source THEN 1 ELSE 0 END) AS INTEGER)
                                                                       AS multi_source_groups,
                CAST(SUM(CASE WHEN pt.first_party_only THEN 1 ELSE 0 END) AS INTEGER)
                                                                       AS first_party_only_groups,
                {_source_type_distribution_sql("pt")}
            FROM primary_triples pt
            GROUP BY pt.composite_slug, pt.benchmark_id
        ),
        primary_comparability AS (
            -- Divergence is a comparability-GROUP signal at the slice-aware
            -- grain (comparability_group_id includes slice_key), so it cannot
            -- be counted off primary_triples (erv.*, which collapses slices).
            -- We source it from fact_results restricted to the primary metric
            -- (JOIN primary_metric on composite_slug, benchmark, metric),
            -- counting each comparability_group_id once per (composite,
            -- benchmark). See sensitivity/docs/divergence-count-grain.md.
            SELECT
                fr.composite_slug,
                fr.benchmark_key                                       AS benchmark_id,
                CAST(COUNT(DISTINCT fr.comparability_group_id)
                     FILTER (WHERE fr.has_variant_divergence) AS INTEGER)
                                                                       AS variant_divergent_count,
                CAST(COUNT(DISTINCT fr.comparability_group_id)
                     FILTER (WHERE fr.has_cross_party_divergence) AS INTEGER)
                                                                       AS cross_party_divergent_count,
                CAST(COUNT(DISTINCT fr.comparability_group_id)
                     FILTER (WHERE fr.has_variant_divergence IS NOT NULL) AS INTEGER)
                                                                       AS groups_with_variant_check,
                CAST(COUNT(DISTINCT fr.comparability_group_id)
                     FILTER (WHERE fr.has_cross_party_divergence IS NOT NULL) AS INTEGER)
                                                                       AS groups_with_cross_party_check
            FROM fact_results fr
            JOIN primary_metric pm
              ON pm.composite_slug = fr.composite_slug
             AND pm.benchmark_id   = fr.benchmark_key
             AND pm.metric_id      = fr.metric_key
            WHERE fr.comparability_group_id IS NOT NULL
            GROUP BY fr.composite_slug, fr.benchmark_key
        ),
        leaderboard_metrics_agg AS (
            SELECT
                pm.composite_slug,
                pm.benchmark_id,
                CAST(COUNT(*) AS INTEGER) AS metrics_count,
                ARRAY_AGG(pm.metric_display_name ORDER BY pm.metric_id)
                    AS metric_names,
                ARRAY_AGG(struct_pack(
                    column_key             := pm.metric_id,
                    metric_summary_id      := metric_summary_id_udf(
                                                  pm.benchmark_id, pm.metric_id),
                    metric_id              := pm.metric_id,
                    metric_name            := pm.metric_display_name,
                    display_name           := pm.metric_display_name,
                    canonical_display_name := pm.metric_display_name,
                    lower_is_better        := pm.lower_is_better,
                    unit                   := pm.metric_unit,
                    scope                  := 'root',
                    subtask_key            := CAST(NULL AS VARCHAR),
                    subtask_name           := CAST(NULL AS VARCHAR)
                ) ORDER BY pm.metric_id) AS leaderboard_metrics,
                ARRAY_AGG(struct_pack(
                    metric_summary_id      := metric_summary_id_udf(
                                                  pm.benchmark_id, pm.metric_id),
                    metric_name            := pm.metric_display_name,
                    display_name           := pm.metric_display_name,
                    canonical_display_name := pm.metric_display_name,
                    metric_key             := pm.metric_id,
                    lower_is_better        := pm.lower_is_better,
                    models_count           := CAST(pm.metric_models_count AS INTEGER),
                    top_score              := pm.top_score,
                    unit                   := pm.metric_unit
                ) ORDER BY pm.metric_id) AS root_metrics
            FROM per_metric pm
            GROUP BY pm.composite_slug, pm.benchmark_id
        ),
        leaderboard_one_per_metric AS (
            -- Collapse condition points to one row per (composite,
            -- benchmark, model, metric) for the pre-pivoted leaderboard:
            -- the values MAP is keyed by metric_id and would raise on
            -- duplicate keys. Headline rows only, like every other
            -- page-level rollup — a cell whose rows are all answer-feedback
            -- arms has no headline and contributes nothing, rather than
            -- publishing a score that is excluded from the rankings,
            -- summaries and comparison index it sits beside.
            SELECT erv.* FROM eval_results_view erv WHERE erv.is_headline
        ),
        leaderboard_per_model AS (
            -- One row per (composite_slug, benchmark_id, model_key)
            -- carrying its values map across all metrics on that
            -- (composite, benchmark) pair.
            SELECT
                erv.composite_slug,
                erv.benchmark_id,
                erv.model_key,
                -- arg_min not ANY_VALUE: a model scored on several metrics
                -- contributes one row per metric to this group, and those
                -- rows can disagree on these columns (per-metric records
                -- carrying different upload timestamps or reporting orgs).
                -- ANY_VALUE returned whichever row the hash aggregate saw
                -- first, so the emitted leaderboard struct flipped
                -- run-to-run. metric_id is unique within the group (the
                -- CTE above keeps one row per metric), so it is a total
                -- order; FILTER keeps ANY_VALUE's "first non-null" reach.
                arg_min(erv.model_route_id, erv.metric_id)
                    FILTER (WHERE erv.model_route_id IS NOT NULL)
                                                               AS model_route_id,
                arg_min(erv.model_info, erv.metric_id)
                    FILTER (WHERE erv.model_info IS NOT NULL)  AS model_info,
                arg_min(erv.evaluation_timestamp, erv.metric_id)
                    FILTER (WHERE erv.evaluation_timestamp IS NOT NULL)
                                                               AS evaluation_timestamp,
                arg_min(erv.source_metadata, erv.metric_id)
                    FILTER (WHERE erv.source_metadata IS NOT NULL)
                                                               AS source_metadata,
                arg_min(erv.source_data, erv.metric_id)
                    FILTER (WHERE erv.source_data IS NOT NULL) AS source_data,
                MAP(
                    ARRAY_AGG(erv.metric_id ORDER BY erv.metric_id),
                    ARRAY_AGG(erv.score     ORDER BY erv.metric_id)
                )                                              AS values_map,
                CAST(COUNT(erv.score) AS INTEGER)              AS metrics_present
            FROM leaderboard_one_per_metric erv
            GROUP BY 1, 2, 3
        ),
        leaderboard_rows_agg AS (
            SELECT
                composite_slug,
                benchmark_id,
                ARRAY_AGG(struct_pack(
                    model_info           := model_info,
                    model_route_id       := model_route_id,
                    evaluation_timestamp := evaluation_timestamp,
                    source_metadata      := source_metadata,
                    source_data          := source_data,
                    "values"             := values_map,
                    metrics_present      := metrics_present
                ) ORDER BY model_key) AS leaderboard_rows
            FROM leaderboard_per_model
            GROUP BY 1, 2
        ),
        instance_summary AS (
            SELECT
                erv.composite_slug,
                erv.benchmark_id,
                CAST(COUNT(DISTINCT erv.instance_file_url)
                     FILTER (WHERE erv.instance_file_url IS NOT NULL) AS BIGINT)
                    AS url_count,
                -- `instance_data.sample_urls` is consumed as a link list,
                -- so aggregate the fetchable URL rather than the
                -- repo-relative path it is built from.
                ARRAY_AGG(DISTINCT erv.instance_file_url
                          ORDER BY erv.instance_file_url)
                    FILTER (WHERE erv.instance_file_url IS NOT NULL)
                    AS sample_urls_full,
                CAST(COUNT(DISTINCT erv.model_key)
                     FILTER (WHERE erv.instance_file_url IS NOT NULL) AS INTEGER)
                    AS models_with_loaded_instances
            FROM eval_results_view erv
            GROUP BY 1, 2
        ),
        per_slice_metric AS (
            -- One row per (composite_slug, benchmark_key, slice_key,
            -- metric_key). Reads from fact_results because
            -- eval_results_view collapses to one row per (composite,
            -- model, benchmark, metric) and doesn't carry slice_key.
            -- Keys (canonical-or-raw) are used so unresolved benchmarks
            -- and metrics still surface their slices, mirroring the
            -- root listing's `root_metrics` field-for-field.
            -- `metric_models_count` is at root grain so it matches
            -- root_metrics, which sources from eval_results_view (also
            -- root grain).
            SELECT
                fr.composite_slug,
                fr.benchmark_key                   AS benchmark_id,
                fr.slice_key,
                fr.metric_key                      AS metric_id,
                MIN(fr.slice_name)                 AS slice_name_rep,
                -- MAX not ANY_VALUE: rows within a slice-metric group can
                -- disagree on these (mixed source metadata) and ANY_VALUE
                -- made the emitted structs run-to-run unstable.
                MAX(cmet.display_name)             AS metric_display_name,
                MAX(fr.metric_unit)                AS metric_unit,
                MAX(fr.lower_is_better)            AS lower_is_better,
                CAST(COUNT(DISTINCT fr.model_aggregation_key) AS INTEGER)
                                                   AS metric_models_count,
                -- The subtask's best reading, on `score_canonical`. This is a
                -- MIN/MAX across models, which is arithmetic over a set of
                -- rows that need not share a published scale, and the
                -- carve-out for `curated` only covered the one class the
                -- registry had restated: LiveBench's Zebra Puzzle reported a
                -- top of 100.0 under a metric the same row declares to be a
                -- proportion. The canonical scale is the only one every row
                -- here shares, so the extreme is taken on it.
                CASE WHEN MAX(fr.lower_is_better) IS NULL THEN NULL
                     WHEN MAX(fr.lower_is_better)
                     THEN MIN(fr.score_canonical)
                     ELSE MAX(fr.score_canonical)
                END AS top_score
            FROM fact_results fr
            LEFT JOIN canonical_metrics cmet ON cmet.id = fr.metric_base_key
            -- Headline fact rows only: the condition grain sits above the
            -- slice grain, so this drops the losing judge/protocol
            -- conditions without dropping any slice.
            WHERE fr.fact_id IN (SELECT fact_id FROM fact_headline
                                 WHERE is_headline)
              AND fr.composite_slug         IS NOT NULL
              AND fr.benchmark_key          IS NOT NULL
              AND fr.slice_key              IS NOT NULL
              AND fr.metric_key             IS NOT NULL
              AND fr.model_aggregation_key  IS NOT NULL
            GROUP BY 1, 2, 3, 4
        ),
        slice_metrics_agg AS (
            -- One row per (composite_slug, benchmark_id, slice_key) —
            -- metrics rolled into a struct array. Deterministic
            -- ordering by metric_id.
            SELECT
                composite_slug,
                benchmark_id,
                slice_key,
                MIN(slice_name_rep) AS slice_name_rep,
                ARRAY_AGG(struct_pack(
                    metric_summary_id      := metric_summary_id_udf(
                                                  benchmark_id, metric_id),
                    metric_name            := metric_display_name,
                    display_name           := metric_display_name,
                    canonical_display_name := metric_display_name,
                    metric_key             := metric_id,
                    lower_is_better        := lower_is_better,
                    models_count           := metric_models_count,
                    top_score              := top_score,
                    unit                   := metric_unit
                ) ORDER BY metric_id) AS metrics
            FROM per_slice_metric
            GROUP BY composite_slug, benchmark_id, slice_key
        ),
        subtasks_agg AS (
            -- One row per (composite_slug, benchmark_id) — slices rolled
            -- into a struct array.
            SELECT
                composite_slug,
                benchmark_id,
                ARRAY_AGG(struct_pack(
                    subtask_key            := slice_key,
                    subtask_name           := slice_name_rep,
                    display_name           := slice_name_rep,
                    canonical_display_name := slice_name_rep,
                    metrics                := metrics
                ) ORDER BY slice_key) AS subtasks,
                CAST(COUNT(*) AS INTEGER) AS subtasks_count
            FROM slice_metrics_agg
            GROUP BY composite_slug, benchmark_id
        )
        SELECT
            TIMESTAMP '{sid}' AS snapshot_id,
            url_encode_udf(b.composite_slug || '/' || b.benchmark_id) AS evaluation_id,
            b.composite_slug,
            b.composite_display_name,
            b.benchmark_id,
            b.family_id,
            b.family_display_name,
            b.is_slice,
            -- parent_benchmark_id mirrors the contract on
            -- the comparison-index sidecar:
            -- null for roots, the parent benchmark id for slices.
            -- The dim sometimes stores parent_benchmark_id == benchmark_id
            -- for roots, so gate on is_slice rather than trusting the raw
            -- column value.
            CASE WHEN b.is_slice THEN b.parent_benchmark_id ELSE NULL END
                                                        AS parent_benchmark_id,
            -- The parent benchmark's own display name (NOT the composite
            -- label) — slice-fold titles read this so cross-benchmark
            -- suites don't title groups with the suite name. Same
            -- fallback-to-id rule as the dim's display_name.
            CASE WHEN b.is_slice
                 THEN COALESCE(pb.display_name, b.parent_benchmark_id)
                 ELSE NULL END                          AS parent_benchmark_display_name,
            pm.metric_id                                AS primary_metric_id,

            b.display_name                              AS evaluation_name,
            b.display_name                              AS canonical_display_name,
            bcat.derived_tags                           AS derived_tags,
            -- How the tags were decided (evalcard_tags.BASES) and the tag
            -- the benchmark is filed under.
            bcat.tags_basis                             AS tags_basis,
            bcat.primary_category                       AS primary_category,
            lookup_known_issues_udf(b.benchmark_id, b.display_name)  AS known_issues,

            CAST(struct_pack(
                evaluation_description := pm.metric_display_name,
                lower_is_better        := pm.lower_is_better,
                score_type             := CAST(NULL AS VARCHAR),
                min_score              := cmet.min_score,
                max_score              := cmet.max_score,
                unit                   := pm.metric_unit
            ) AS STRUCT(
                evaluation_description VARCHAR, lower_is_better BOOLEAN,
                score_type VARCHAR, min_score DOUBLE, max_score DOUBLE,
                unit VARCHAR
            )) AS metric_config,

            COALESCE(pf.models_count, 0)                AS models_count,
            -- How many of those models the page average actually covers.
            COALESCE(pf.scored_models_count, 0)         AS scored_models_count,
            ena.evaluator_names,
            ena.verified_evaluator_names,
            sta.source_types,
            pf.latest_source_name,
            pf.third_party_ratio,
            pf.missing_generation_config_count,
            CASE WHEN pm.lower_is_better IS NULL THEN NULL
                 ELSE CAST(struct_pack(
                     "name" := COALESCE(top_m.display_name, pf.top_model_id),
                     score  := pm.top_score
                 ) AS STRUCT("name" VARCHAR, score DOUBLE))
            END AS best_model,
            CASE WHEN pm.lower_is_better IS NULL THEN NULL
                 ELSE CAST(struct_pack(
                     "name" := COALESCE(bot_m.display_name, pf.bottom_model_id),
                     score  := CASE WHEN pm.lower_is_better
                                    THEN pf.max_score_seen ELSE pf.min_score_seen END
                 ) AS STRUCT("name" VARCHAR, score DOUBLE))
            END AS worst_model,
            pf.avg_score,
            pf.avg_score_normalized                      AS avg_score_norm,
            pm.top_score                                 AS top_score,

            COALESCE(b.card_present, FALSE)              AS has_card,
            b.benchmark_card_source_path,
            -- All VARCHAR[] fields normalise NULL → [] at the boundary so the
            -- consumer-facing TS contract (`string[]`, non-nullable) holds.
            -- Upstream JSON extraction returns NULL when the source omits a
            -- field; without these COALESCE shims a missing `methodology.metrics`
            -- crashes `methodology.metrics.length` in the frontend.
            CAST(struct_pack(
                benchmark_details := struct_pack(
                    "name"    := b.card_name,
                    overview  := b.overview,
                    data_type := b.data_type,
                    domains            := COALESCE(b.domains,            CAST([] AS VARCHAR[])),
                    languages          := COALESCE(b.languages,          CAST([] AS VARCHAR[])),
                    similar_benchmarks := COALESCE(b.similar_benchmarks, CAST([] AS VARCHAR[])),
                    resources          := COALESCE(b.resources,          CAST([] AS VARCHAR[]))
                ),
                purpose_and_intended_users := struct_pack(
                    goal              := b.goal,
                    audience          := COALESCE(b.audience,          CAST([] AS VARCHAR[])),
                    tasks             := COALESCE(b.tasks,             CAST([] AS VARCHAR[])),
                    limitations       := b.limitations,
                    out_of_scope_uses := COALESCE(b.out_of_scope_uses, CAST([] AS VARCHAR[]))
                ),
                data := struct_pack(
                    source     := b.data_source,
                    size       := b.data_size,
                    format     := b.data_format,
                    annotation := b.data_annotation
                ),
                methodology := struct_pack(
                    methods          := COALESCE(b.methods,      CAST([] AS VARCHAR[])),
                    metrics          := COALESCE(b.card_metrics, CAST([] AS VARCHAR[])),
                    calculation      := b.calculation,
                    interpretation   := b.interpretation,
                    baseline_results := b.baseline_results,
                    validation       := b.validation
                ),
                ethical_and_legal_considerations := struct_pack(
                    privacy_and_anonymity        := b.privacy_and_anonymity,
                    data_licensing               := b.data_licensing,
                    consent_procedures           := b.consent_procedures,
                    compliance_with_regulations  := b.compliance_with_regulations
                ),
                possible_risks := COALESCE(
                    b.possible_risks,
                    CAST([] AS STRUCT(category VARCHAR, description VARCHAR[], url VARCHAR)[])
                ),
                flagged_fields := b.flagged_fields,
                missing_fields := CAST([] AS VARCHAR[]),
                card_info := struct_pack(
                    created_at := CAST(NULL AS VARCHAR),
                    llm        := b.card_generated_by
                )
            ) AS {benchmark_card_struct_type})            AS benchmark_card,

            FALSE                                         AS is_aggregated,
            CAST(NULL AS STRUCT(
                evaluation_id VARCHAR,
                composite_slug VARCHAR,
                composite_display_name VARCHAR,
                models_count INTEGER,
                avg_score_norm DOUBLE
            )[])                                          AS aggregate_sources,
            is_summary_score_udf(
                pm.metric_id, b.parent_benchmark_id, b.benchmark_id
            )                                             AS is_summary_score,

            CAST(struct_pack(
                domains   := b.domains,
                languages := b.languages,
                tasks     := b.tasks
            ) AS STRUCT(
                domains VARCHAR[], languages VARCHAR[], tasks VARCHAR[]
            )) AS tags,
            CAST(struct_pack(
                dataset_name    := b.display_name,
                source_type     := b.data_format,
                hf_repo         := b.dataset_repo,
                hf_split        := CAST(NULL AS VARCHAR),
                samples_number  := CAST(NULL AS INTEGER),
                url             := b.resources,
                dataset_url     := CAST(NULL AS VARCHAR),
                dataset_version := CAST(NULL AS VARCHAR)
            ) AS {source_data_struct_type})              AS source_data,

            CAST(struct_pack(
                results_total                := COALESCE(pf.gprov_total_groups, 0),
                has_reproducibility_gap_count := COALESCE(pf.gap_count, 0),
                populated_ratio_avg          := pf.completeness_avg
            ) AS {_REPRODUCIBILITY_SUMMARY_STRUCT}) AS reproducibility_summary,

            CAST(struct_pack(
                total_results            := COALESCE(pf.gprov_total_groups, 0),
                total_groups             := COALESCE(pf.gprov_total_groups, 0),
                multi_source_groups      := COALESCE(pf.multi_source_groups, 0),
                first_party_only_groups  := COALESCE(pf.first_party_only_groups, 0),
                source_type_distribution := struct_pack(
                    first_party   := COALESCE(pf.pst_first_party, 0),
                    third_party   := COALESCE(pf.pst_third_party, 0),
                    collaborative := COALESCE(pf.pst_collaborative, 0),
                    unspecified   := COALESCE(pf.pst_unspecified, 0)
                )
            ) AS {_PROVENANCE_SUMMARY_STRUCT}) AS provenance_summary,

            CAST(struct_pack(
                total_groups                  := COALESCE(pf.gprov_total_groups, 0),
                groups_with_variant_check     := COALESCE(pcmp.groups_with_variant_check, 0),
                groups_with_cross_party_check := COALESCE(pcmp.groups_with_cross_party_check, 0),
                variant_divergent_count       := COALESCE(pcmp.variant_divergent_count, 0),
                cross_party_divergent_count   := COALESCE(pcmp.cross_party_divergent_count, 0)
            ) AS {_COMPARABILITY_SUMMARY_STRUCT}) AS comparability_summary,

            CAST(struct_pack(
                available                    := COALESCE(ins.url_count, 0) > 0,
                url_count                    := COALESCE(ins.url_count, 0),
                sample_urls                  := COALESCE(ins.sample_urls_full[1:5],
                                                          CAST([] AS VARCHAR[])),
                models_with_loaded_instances := COALESCE(ins.models_with_loaded_instances, 0)
            ) AS STRUCT(
                available BOOLEAN, url_count BIGINT,
                sample_urls VARCHAR[], models_with_loaded_instances INTEGER
            )) AS instance_data,

            COALESCE(lma.metrics_count, 0)               AS metrics_count,
            lma.metric_names,
            CAST(COALESCE(
                lma.leaderboard_metrics,
                CAST([] AS {leaderboard_metric_struct_type}[])
            ) AS {leaderboard_metric_struct_type}[]) AS leaderboard_metrics,
            lra.leaderboard_rows,

            lma.root_metrics,

            CAST(COALESCE(
                sub.subtasks,
                CAST([] AS STRUCT(
                    subtask_key VARCHAR, subtask_name VARCHAR, display_name VARCHAR,
                    canonical_display_name VARCHAR,
                    metrics STRUCT(
                        metric_summary_id VARCHAR, metric_name VARCHAR,
                        display_name VARCHAR, canonical_display_name VARCHAR,
                        metric_key VARCHAR, lower_is_better BOOLEAN,
                        models_count INTEGER, top_score DOUBLE, unit VARCHAR
                    )[]
                )[])
            ) AS STRUCT(
                subtask_key VARCHAR, subtask_name VARCHAR, display_name VARCHAR,
                canonical_display_name VARCHAR,
                metrics STRUCT(
                    metric_summary_id VARCHAR, metric_name VARCHAR,
                    display_name VARCHAR, canonical_display_name VARCHAR,
                    metric_key VARCHAR, lower_is_better BOOLEAN,
                    models_count INTEGER, top_score DOUBLE, unit VARCHAR
                )[]
            )[])                                         AS subtasks,
            COALESCE(sub.subtasks_count, 0)              AS subtasks_count
        FROM benchmarks b
        -- Self-join the dim on the row's parent so slice rows can surface
        -- the parent's actual display name (the dim already carries the
        -- parent row per composite — phantom roots included).
        LEFT JOIN benchmarks pb         ON pb.composite_slug = b.composite_slug
                                        AND pb.benchmark_id  = b.parent_benchmark_id
        LEFT JOIN benchmark_categories bcat ON bcat.benchmark_id = b.benchmark_id
        LEFT JOIN primary_metric pm     ON pm.composite_slug = b.composite_slug
                                        AND pm.benchmark_id  = b.benchmark_id
        LEFT JOIN canonical_metrics cmet ON cmet.id = pm.metric_base_id
        LEFT JOIN primary_facts pf      ON pf.composite_slug = b.composite_slug
                                        AND pf.benchmark_id  = b.benchmark_id
        LEFT JOIN primary_comparability pcmp ON pcmp.composite_slug = b.composite_slug
                                             AND pcmp.benchmark_id  = b.benchmark_id
        LEFT JOIN evaluator_names_agg ena ON ena.composite_slug = b.composite_slug
                                          AND ena.benchmark_id  = b.benchmark_id
        LEFT JOIN source_types_agg    sta ON sta.composite_slug = b.composite_slug
                                          AND sta.benchmark_id  = b.benchmark_id
        LEFT JOIN models top_m          ON top_m.model_key = pf.top_model_id
        LEFT JOIN models bot_m          ON bot_m.model_key = pf.bottom_model_id
        LEFT JOIN leaderboard_metrics_agg lma ON lma.composite_slug = b.composite_slug
                                              AND lma.benchmark_id  = b.benchmark_id
        LEFT JOIN leaderboard_rows_agg    lra ON lra.composite_slug = b.composite_slug
                                              AND lra.benchmark_id  = b.benchmark_id
        LEFT JOIN instance_summary        ins ON ins.composite_slug = b.composite_slug
                                              AND ins.benchmark_id  = b.benchmark_id
        LEFT JOIN subtasks_agg            sub ON sub.composite_slug = b.composite_slug
                                              AND sub.benchmark_id  = b.benchmark_id
        -- Drop fact-less parent shells. The benchmarks dim deliberately
        -- includes parent benchmarks that have no own fact rows (so the
        -- hierarchy graph is complete — see _build_family_membership_all
        -- and the parent-only DISTINCT branch). But evals_view is the
        -- user-facing eval list: a row that no model has reported on
        -- isn't an eval. Aligning with comparison-index, which is built
        -- from per-(eval, metric) buckets and therefore already excludes
        -- these shells.
        WHERE (EXISTS (
            -- benchmarks dim's `benchmark_id` is the canonical-or-raw
            -- key, so match it against fr.benchmark_key (not the
            -- canonical-only fr.benchmark_id) — otherwise raw-only
            -- benchmark rows in the dim never find their fact rows
            -- and get dropped from evals_view.
            SELECT 1 FROM fact_results fr
            WHERE fr.composite_slug = b.composite_slug
              AND fr.benchmark_key  = b.benchmark_id
        ) OR EXISTS (
            -- A suite whose task variants are registry slice children has
            -- no facts of its own but does have a value, rolled up from
            -- those children in `eval_results_view`. Retaining it on that
            -- basis is what keeps BFCL-v3 and RealGuardrails in the eval
            -- list next to their categories, instead of showing 14 category
            -- pages and no suite.
            SELECT 1 FROM eval_results_view erv
            WHERE erv.composite_slug = b.composite_slug
              AND erv.benchmark_id   = b.benchmark_id
        ))
        -- Drop leaderboard rollup metrics that EEE ships as if they
        -- were benchmark names. HELM family ("Mean win rate", "Mean
        -- score"), BFCL ("overall"), facts-grounding ("score"), etc.
        -- These are composite-level aggregate scores; surfacing them
        -- as standalone evals is misleading. The hierarchy build
        -- surfaces them as composite rollup metrics in hierarchy.json.
        -- Match case-insensitively because EEE's
        -- casing is inconsistent ("Mean win rate" vs "Mean score").
        AND LOWER(b.benchmark_id) NOT IN (
            'mean win rate', 'mean score', 'overall', 'overall score',
            'score', 'aggregate', 'aggregate score', 'mean', 'total',
            'total score', 'all', 'rank', 'elo', 'average'
        )
        ORDER BY b.composite_slug, b.benchmark_id
        """
    )


def stage_j_merged_evals_view(con, snapshot_id: str) -> None:
    """One summary row per resolved canonical benchmark for the merged
    all-sources detail page (merged-benchmark-view spec P5).

    Separate artifact by design — NOT rows in `evals_view` (the frontend
    eval list, evaluator grouping, and `benchmark_index` writer have no
    `is_aggregated` filters, and a dormant legacy branch would route
    aggregated rows to the composite-card page). The reserved
    `is_aggregated`/`aggregate_sources` columns in `evals_view` stay
    untouched.

    Grain rules (spec design pt 7): a benchmark with >=1 top-level
    observation gets a benchmark-grain row; a canonical benchmark whose
    only observations are slice-level gets a slice-grain row (slice
    selector; same query at slice grain). Sources reporting only
    slice-level data for a benchmark-grain page are disclosed in
    `aggregate_sources` with `slice_only = TRUE`, never silently omitted.

    `evaluation_id = url_encode(benchmark_id)` is single-segment and
    cannot collide with per-source ids (those all contain %2F; the
    registry seed guard keeps '/' out of benchmark ids).

    The default metric is the registry `preferred_metric_id` when at
    least one source reports it (post-fold), else the fallback: widest
    distinct-model coverage, ties by observation count then lexicographic.
    Coverage leads because a metric five sources publish for two models
    describes the page worse than one three sources publish for three.
    `best_result` follows Q10: directional on the effective metric,
    flagged rows excluded; when the default metric has no registry
    bounds (generic `score` pages) the unconverted pool is used as a
    fallback rather than surfacing no best result at all.

    No result rows are duplicated — the merged leaderboard remains a
    query over `eval_results_view` by `benchmark_id` + `metric_id_effective`.
    """
    sid = snapshot_id_to_sql(snapshot_id)
    _ensure_merged_view_inputs(con)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE merged_evals_view AS
        WITH tl AS (
            -- Each protocol point is its own observation row: rows
            -- arrive pre-split from eval_results_view's protocol grain and
            -- carry protocol_condition through for the best_result pool.
            SELECT r.benchmark_id, r.evaluation_id, r.composite_slug,
                   r.composite_display_name, r.family_id, r.family_display_name,
                   r.metric_id_effective, r.metric_base_id,
                   r.metric_display_name,
                   r.model_key, r.model_info,
                   r.score, r.score_canonical, r.scale_conversion,
                   r.protocol_condition, r.lower_is_better,
                   CAST(NULL AS VARCHAR) AS slice_id,
                   CAST(NULL AS VARCHAR) AS slice_display_name
            FROM eval_results_view r
            JOIN benchmark_catalog cb ON cb.id = r.benchmark_id
            -- Headline rows only: one observation per (source, model) cell.
            WHERE NOT r.is_slice AND r.score IS NOT NULL AND r.is_headline
        ),
        sl AS (
            SELECT r.parent_benchmark_id AS benchmark_id,
                   CAST(NULL AS VARCHAR) AS evaluation_id,
                   r.composite_slug, r.composite_display_name,
                   r.family_id, r.family_display_name,
                   r.metric_id_effective, r.metric_base_id,
                   r.metric_display_name,
                   r.model_key, r.model_info,
                   r.score, r.score_canonical, r.scale_conversion,
                   r.protocol_condition, r.lower_is_better,
                   r.benchmark_id AS slice_id,
                   COALESCE(cbs.display_name, r.benchmark_id)
                       AS slice_display_name
            FROM eval_results_view r
            JOIN benchmark_catalog cb ON cb.id = r.parent_benchmark_id
            LEFT JOIN benchmark_catalog cbs ON cbs.id = r.benchmark_id
            WHERE r.is_slice AND r.score IS NOT NULL AND r.is_headline
        ),
        universe AS (
            SELECT benchmark_id, 'benchmark' AS grain
            FROM tl GROUP BY benchmark_id
            UNION ALL
            SELECT benchmark_id, 'slice' AS grain
            FROM sl
            WHERE benchmark_id NOT IN (SELECT DISTINCT benchmark_id FROM tl)
            GROUP BY benchmark_id
        ),
        page_rows AS (
            SELECT u.grain, t.* FROM universe u JOIN tl t USING (benchmark_id)
            WHERE u.grain = 'benchmark'
            UNION ALL
            SELECT u.grain, s.* FROM universe u JOIN sl s USING (benchmark_id)
            WHERE u.grain = 'slice'
        ),
        metric_stats AS (
            SELECT benchmark_id, metric_id_effective,
                   MAX(metric_base_id)             AS metric_base_id,
                   -- eval_results_view's name, qualifier included
                   -- ("Artificial Analysis Index (AA v5)"): the registry
                   -- name of the base metric alone is the same for every
                   -- qualified variant, so the page could not tell them
                   -- apart. MAX keeps the build deterministic.
                   MAX(metric_display_name)        AS metric_display_name,
                   -- The direction the merged cells themselves resolved to
                   -- (benchmark override, registry, record), not the
                   -- registry default for the metric. NULL when the cells
                   -- disagree: the page then states no direction.
                   CASE WHEN BOOL_OR(lower_is_better IS NULL) THEN NULL
                        WHEN COUNT(DISTINCT lower_is_better) = 1
                        THEN BOOL_OR(lower_is_better)
                   END                             AS lower_is_better,
                   COUNT(*)                        AS results_count,
                   COUNT(DISTINCT model_key)       AS models_count,
                   -- the denominator behind any average over this metric:
                   -- models whose cell actually carries a value
                   COUNT(DISTINCT model_key) FILTER (
                       WHERE score_canonical IS NOT NULL) AS scored_models_count,
                   COUNT(DISTINCT composite_slug)  AS sources_count
            FROM page_rows
            GROUP BY 1, 2
        ),
        chosen AS (
            -- Same ordering as the per-source page: registry preference
            -- first, then a metric that measures the task ahead of one that
            -- only describes the run (registry `metadata.role = diagnostic`),
            -- then coverage, row count, id.
            SELECT ms.*,
                   (ms.metric_base_id = cb.preferred_metric_id) AS is_registry_preferred,
                   ROW_NUMBER() OVER (
                       PARTITION BY ms.benchmark_id
                       ORDER BY {_page_metric_order_sql(
                           base_metric="ms.metric_base_id",
                           preferred_metric="cb.preferred_metric_id",
                           metadata="cmet.metadata",
                           models="ms.models_count",
                           rows="ms.results_count",
                           metric="ms.metric_id_effective")}
                   ) AS rk
            FROM metric_stats ms
            LEFT JOIN benchmark_catalog cb ON cb.id = ms.benchmark_id
            LEFT JOIN canonical_metrics cmet  ON cmet.id = ms.metric_base_id
        ),
        default_metric AS (
            SELECT benchmark_id,
                   metric_id_effective AS default_metric_id,
                   -- the registry id behind it, for the metric-meta joins
                   metric_base_id      AS default_metric_base_id,
                   metric_display_name AS default_metric_display_name,
                   COALESCE(is_registry_preferred, FALSE) AS preferred_from_registry,
                   lower_is_better,
                   results_count, models_count, scored_models_count, sources_count
            FROM chosen WHERE rk = 1
        ),
        best AS (
            SELECT p.benchmark_id,
                   ROW_NUMBER() OVER (
                       PARTITION BY p.benchmark_id
                       ORDER BY
                           -- converted pool first; unconverted no_bounds
                           -- pool as fallback; flagged rows are excluded
                           CASE WHEN p.scale_conversion = 'no_bounds' THEN 1 ELSE 0 END ASC,
                           CASE WHEN dm.lower_is_better
                                THEN p.score_canonical
                                ELSE -p.score_canonical
                           END ASC,
                           -- full tiebreak: same (score, model) can appear
                           -- under two composites (exgentic pairs) — without
                           -- the composite term the winning source flips
                           -- with input order between builds
                           p.model_key ASC,
                           p.composite_slug ASC,
                           COALESCE(p.protocol_condition, '') ASC
                   ) AS rk,
                   p.model_info."name" AS model_name,
                   p.model_key, p.score, p.score_canonical,
                   p.composite_slug, p.evaluation_id
            FROM page_rows p
            JOIN default_metric dm
              ON dm.benchmark_id = p.benchmark_id
             AND p.metric_id_effective = dm.default_metric_id
            WHERE p.scale_conversion != 'flagged'
              -- cells that disagree on direction have no best result
              AND dm.lower_is_better IS NOT NULL
              -- slice-grain pages get NO best_result: a best across
              -- different slices compares incomparables (same rule as the
              -- comparison-index merged entries)
              AND p.grain = 'benchmark'
              -- answer-feedback rows never win best_result
              AND {protocol_exclusion_sql("p.protocol_condition")}
        ),
        src_page AS (
            -- MAX not ANY_VALUE: upstream carries per-row variance in
            -- display names (multi-record composites), and ANY_VALUE
            -- would make this view build-nondeterministic on top of it.
            SELECT p.benchmark_id, p.composite_slug,
                   MAX(p.composite_display_name)       AS composite_display_name,
                   MAX(p.evaluation_id)                AS evaluation_id,
                   COUNT(*)                            AS results_count,
                   COUNT(DISTINCT p.model_key)         AS models_count,
                   BOOL_OR(p.metric_id_effective = dm.default_metric_id)
                                                       AS reports_preferred,
                   FALSE                               AS slice_only
            FROM page_rows p
            JOIN default_metric dm ON dm.benchmark_id = p.benchmark_id
            GROUP BY 1, 2
        ),
        src_slice_only AS (
            -- 7(a) disclosure: sources with ONLY slice-level data for a
            -- benchmark-grain page.
            SELECT s.benchmark_id, s.composite_slug,
                   MAX(s.composite_display_name)       AS composite_display_name,
                   CAST(NULL AS VARCHAR)               AS evaluation_id,
                   COUNT(*)                            AS results_count,
                   COUNT(DISTINCT s.model_key)         AS models_count,
                   FALSE                               AS reports_preferred,
                   TRUE                                AS slice_only
            FROM sl s
            JOIN universe u ON u.benchmark_id = s.benchmark_id AND u.grain = 'benchmark'
            WHERE (s.benchmark_id, s.composite_slug) NOT IN (
                SELECT benchmark_id, composite_slug FROM tl
            )
            GROUP BY 1, 2
        ),
        sources AS (
            SELECT benchmark_id,
                   LIST({{
                       'evaluation_id': evaluation_id,
                       'composite_slug': composite_slug,
                       'composite_display_name': composite_display_name,
                       'models_count': CAST(models_count AS INTEGER),
                       'results_count': CAST(results_count AS INTEGER),
                       'reports_preferred': reports_preferred,
                       'slice_only': slice_only
                   }} ORDER BY slice_only ASC, results_count DESC, composite_slug ASC)
                       AS aggregate_sources,
                   COUNT(*) AS all_sources_count
            FROM (SELECT * FROM src_page UNION ALL SELECT * FROM src_slice_only)
            GROUP BY benchmark_id
        ),
        metrics_list AS (
            SELECT ms.benchmark_id,
                   LIST({{
                       'metric_id': ms.metric_id_effective,
                       'display_name': COALESCE(ms.metric_display_name,
                                                cm.display_name,
                                                ms.metric_id_effective),
                       'results_count': CAST(ms.results_count AS INTEGER),
                       'models_count': CAST(ms.models_count AS INTEGER),
                       'sources_count': CAST(ms.sources_count AS INTEGER),
                       'lower_is_better': ms.lower_is_better
                   }} ORDER BY ms.results_count DESC, ms.metric_id_effective ASC)
                       AS metrics
            FROM metric_stats ms
            LEFT JOIN canonical_metrics cm ON cm.id = ms.metric_base_id
            GROUP BY ms.benchmark_id
        ),
        slices_list AS (
            SELECT benchmark_id,
                   LIST({{
                       'slice_id': slice_id,
                       'display_name': slice_display_name
                   }} ORDER BY slice_id) AS slices
            FROM (
                SELECT DISTINCT s.benchmark_id, s.slice_id, s.slice_display_name
                FROM sl s
                JOIN universe u ON u.benchmark_id = s.benchmark_id
                              AND u.grain = 'slice'
            )
            GROUP BY benchmark_id
        )
        SELECT
            TIMESTAMP '{sid}'                       AS snapshot_id,
            url_encode_udf(u.benchmark_id)          AS evaluation_id,
            u.benchmark_id,
            COALESCE(cb.display_name, u.benchmark_id) AS display_name,
            fam.family_id,
            fam.family_display_name,
            u.grain,
            dm.default_metric_id                    AS preferred_metric_id,
            COALESCE(dm.default_metric_display_name, cm.display_name,
                     dm.default_metric_id)
                                                    AS preferred_metric_display_name,
            dm.preferred_from_registry,
            dm.lower_is_better                      AS lower_is_better,
            CAST(dm.sources_count  AS INTEGER)      AS sources_count,
            CAST(so.all_sources_count AS INTEGER)   AS all_sources_count,
            CAST(dm.results_count  AS INTEGER)      AS results_count,
            CAST(dm.models_count   AS INTEGER)      AS models_count,
            CAST(dm.scored_models_count AS INTEGER) AS scored_models_count,
            CAST({{
                'model_name':     b.model_name,
                'model_key':      b.model_key,
                'score':          b.score,
                'score_canonical': b.score_canonical,
                'composite_slug': b.composite_slug,
                'evaluation_id':  b.evaluation_id
            }} AS STRUCT(
                model_name VARCHAR, model_key VARCHAR, score DOUBLE,
                score_canonical DOUBLE, composite_slug VARCHAR,
                evaluation_id VARCHAR
            ))                                      AS best_result,
            so.aggregate_sources,
            ml.metrics,
            sll.slices
        FROM universe u
        LEFT JOIN benchmark_catalog cb ON cb.id = u.benchmark_id
        LEFT JOIN default_metric dm       ON dm.benchmark_id = u.benchmark_id
        LEFT JOIN canonical_metrics cm    ON cm.id = dm.default_metric_base_id
        LEFT JOIN best b                  ON b.benchmark_id = u.benchmark_id AND b.rk = 1
        LEFT JOIN sources so              ON so.benchmark_id = u.benchmark_id
        LEFT JOIN metrics_list ml         ON ml.benchmark_id = u.benchmark_id
        LEFT JOIN slices_list sll         ON sll.benchmark_id = u.benchmark_id
        LEFT JOIN (
            SELECT benchmark_id,
                   MAX(family_id) AS family_id,
                   MAX(family_display_name) AS family_display_name
            FROM page_rows GROUP BY benchmark_id
        ) fam ON fam.benchmark_id = u.benchmark_id
        ORDER BY u.benchmark_id
        """
    )
    n = con.execute("SELECT count(*) FROM merged_evals_view").fetchone()[0]
    n_slice = con.execute(
        "SELECT count(*) FROM merged_evals_view WHERE grain = 'slice'"
    ).fetchone()[0]
    log.info(
        "stage J: merged_evals_view — %d merged benchmark row(s), %d slice-grain",
        n, n_slice,
    )


_SATURATION_POOL_KEYS = ("grain", "scope_id", "evaluator", "metric_id")


def stage_j_saturation(con) -> None:
    """The saturation index at every grain a page shows it, in one table.

    `saturation_values` holds one row per pool: `grain` is `evaluation`
    (one evaluation's rows on a `metric_id`), `benchmark` (every source's
    rows of a benchmark on a `metric_id_effective`) or
    `benchmark_evaluator` (one reporting org's evaluations of a benchmark,
    on that org's lead metric only). `is_lead` marks the metric a scope
    shows by default: an evaluation's primary metric; a benchmark's merged
    default metric, else the primary metric of its evaluation with the most
    models; for an org, that same rule over the org's own evaluations.
    `evals_view` and `merged_evals_view` gain `saturation` (the default
    metric) and `saturation_by_metric`; the sidecars read the rest.

    A pool counts headline rows with a canonical reading, outside
    answer-feedback arms, placed on 0 to 1 by `score_normalized`. Each
    model contributes its best observation (a best-observed reading across
    sources); the test-set size comes from the observations of the five
    models used. A row states one size when its records' counts agree
    (`n_items_min` = `n_items_max`); a row whose counts disagree, or whose
    value pools parts of the benchmark (`pooled_parts`, `derived`), has no
    one size (`n_conflict`). Rows aggregate per pool and per model on narrow
    columns; the formula and the reason codes live in `signals.saturation`.
    """
    from eval_card_backend.signals import saturation as sat

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _saturation_rows AS
        SELECT r.evaluation_id, r.benchmark_id, r.is_slice, r.metric_id,
               r.metric_id_effective,
               COALESCE(r.model_route_id, r.model_key) AS model,
               r.score_canonical AS reading,
               r.score_normalized AS fraction,
               r.min_score, r.max_score, r.lower_is_better,
               CASE WHEN r.n_items_min = r.n_items_max THEN r.n_items_min END AS n,
               r.value_level IN ('pooled_parts', 'derived')
                   OR r.n_items_min IS DISTINCT FROM r.n_items_max AS n_conflict,
               {_diagnostic_role_sql("cm.metadata")} = 1 AS diagnostic
        FROM eval_results_view r
        LEFT JOIN canonical_metrics cm ON cm.id = r.metric_base_id
        WHERE r.is_headline
          AND r.score IS NOT NULL
          AND r.score_canonical IS NOT NULL
          AND COALESCE(json_extract_string(r.protocol_condition, '$.feedback'),
                       'none') <> 'answer_feedback'
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _saturation_leads AS
        WITH bench AS (
            SELECT e.benchmark_id,
                   COALESCE(any_value(m.preferred_metric_id),
                            first(e.primary_metric_id
                                  ORDER BY e.models_count DESC, e.evaluation_id))
                       AS metric_id
            FROM evals_view e
            LEFT JOIN merged_evals_view m ON m.benchmark_id = e.benchmark_id
            WHERE e.benchmark_id IS NOT NULL
            GROUP BY 1
        ),
        org AS (
            SELECT benchmark_id, evaluator,
                   first(primary_metric_id
                         ORDER BY models_count DESC, evaluation_id) AS metric_id
            FROM (SELECT benchmark_id, primary_metric_id, models_count,
                         evaluation_id, unnest(evaluator_names) AS evaluator
                  FROM evals_view WHERE benchmark_id IS NOT NULL)
            GROUP BY 1, 2
        )
        SELECT 'evaluation' AS grain, evaluation_id AS scope_id,
               CAST(NULL AS VARCHAR) AS evaluator, primary_metric_id AS metric_id
        FROM evals_view
        UNION ALL
        SELECT 'benchmark', benchmark_id, NULL, metric_id FROM bench
        UNION ALL
        SELECT 'benchmark_evaluator', benchmark_id, evaluator, metric_id FROM org
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _saturation_scoped AS
        SELECT 'evaluation' AS grain, evaluation_id AS scope_id,
               CAST(NULL AS VARCHAR) AS evaluator, metric_id,
               evaluation_id, benchmark_id, is_slice, model, reading, fraction,
               min_score, max_score, lower_is_better, n, n_conflict, diagnostic
        FROM _saturation_rows
        UNION ALL
        SELECT 'benchmark', benchmark_id, NULL, metric_id_effective,
               evaluation_id, benchmark_id, is_slice, model, reading, fraction,
               min_score, max_score, lower_is_better, n, n_conflict, diagnostic
        FROM _saturation_rows
        UNION ALL
        SELECT 'benchmark_evaluator', s.benchmark_id, o.evaluator,
               s.metric_id_effective, s.evaluation_id, s.benchmark_id,
               s.is_slice, s.model,
               s.reading, s.fraction, s.min_score, s.max_score,
               s.lower_is_better, s.n, s.n_conflict, s.diagnostic
        FROM _saturation_rows s
        JOIN (SELECT evaluation_id, unnest(evaluator_names) AS evaluator
              FROM evals_view) o ON o.evaluation_id = s.evaluation_id
        JOIN _saturation_leads l
          ON l.grain = 'benchmark_evaluator' AND l.scope_id = s.benchmark_id
         AND l.evaluator = o.evaluator AND l.metric_id = s.metric_id_effective
        """
    )
    keys = ", ".join(_SATURATION_POOL_KEYS)
    joined = " AND ".join(
        f"p.{k} IS NOT DISTINCT FROM {{t}}.{k}" for k in _SATURATION_POOL_KEYS
    )
    pools = con.execute(
        f"""
        WITH pool AS (
            SELECT {keys},
                   any_value(benchmark_id) AS benchmark_id,
                   bool_or(is_slice) AS is_slice,
                   COUNT(DISTINCT model) AS models_count,
                   bool_or(fraction IS NULL AND lower_is_better IS NOT NULL)
                       AS any_unbounded,
                   bool_or(fraction IS NOT NULL
                           AND (reading < min_score - {sat.BOUNDS_TOLERANCE}
                                OR reading > max_score + {sat.BOUNDS_TOLERANCE}))
                       AS any_outside,
                   bool_or(lower_is_better IS NULL) AS any_undirected,
                   bool_or(diagnostic) AS diagnostic,
                   -- `min_score` / `max_score` fall back to 0 and 1 where the
                   -- registry states no bounds; only a row with a
                   -- normalised score carries the registry's own.
                   CASE WHEN bool_and(fraction IS NOT NULL)
                         AND MIN(min_score) = MAX(min_score)
                        THEN MIN(min_score) END AS scale_min,
                   CASE WHEN bool_and(fraction IS NOT NULL)
                         AND MIN(max_score) = MAX(max_score)
                        THEN MIN(max_score) END AS scale_max,
                   CASE WHEN COUNT(lower_is_better) = COUNT(*)
                         AND COUNT(DISTINCT lower_is_better) = 1
                        THEN bool_and(lower_is_better) END AS lower_is_better
            FROM _saturation_scoped
            GROUP BY ALL
        ),
        per_model AS (
            -- The model's best observation; equal scores resolve by
            -- evaluation_id, then the smaller recorded size, then a row
            -- with one size before one without. Bounded aggregates keep one
            -- candidate per model and five per pool.
            SELECT {keys}, model,
                   arg_min({{'fraction': fraction, 'reading': reading, 'n': n,
                             'n_conflict': n_conflict}},
                           create_sort_key(fraction, 'DESC NULLS LAST',
                                           reading, 'DESC NULLS LAST',
                                           evaluation_id, 'ASC NULLS LAST',
                                           n, 'ASC NULLS LAST',
                                           n_conflict, 'ASC NULLS LAST')) AS best
            FROM _saturation_scoped
            GROUP BY ALL
        ),
        top AS (
            SELECT {keys},
                   arg_min(best, create_sort_key(best.fraction, 'DESC NULLS LAST',
                                                 model, 'ASC NULLS LAST'),
                           {sat.TOP_N}) AS top
            FROM per_model
            GROUP BY ALL
        )
        SELECT p.*, t.top
        FROM pool p
        LEFT JOIN top t ON {joined.format(t="t")}
        ORDER BY p.grain, p.scope_id, p.evaluator NULLS FIRST, p.metric_id NULLS FIRST
        """
    ).to_arrow_table().to_pylist()

    card_sizes: dict[str, float] = {}
    for bid, breakdown in con.execute(
        """
        SELECT benchmark_id,
               json_extract(to_json(card), '$.data.size_breakdown')
        FROM cards_raw
        WHERE benchmark_id IS NOT NULL
        """
    ).fetchall():
        n = sat.card_test_set_size(json.loads(breakdown) if breakdown else None)
        if n is not None:
            card_sizes[bid] = n
    scope_benchmark = dict(con.execute(
        "SELECT evaluation_id, benchmark_id FROM evals_view"
    ).fetchall())
    slice_ids = {
        r[0] for r in con.execute(
            "SELECT DISTINCT benchmark_id FROM evals_view WHERE is_slice"
        ).fetchall()
    }

    leads = {
        tuple(r): True for r in con.execute(
            f"SELECT {keys} FROM _saturation_leads"
        ).fetchall()
    }
    seen: set[tuple] = set()
    out_rows: list[dict] = []

    def _slice_of(grain: str, scope_id: str) -> str | None:
        bid = scope_benchmark.get(scope_id) if grain == "evaluation" else scope_id
        return bid if bid in slice_ids else None

    for pool in pools:
        key = tuple(pool[k] for k in _SATURATION_POOL_KEYS)
        seen.add(key)
        bid = pool["benchmark_id"]
        value = sat.assess_pool({
            **pool,
            "slice_id": _slice_of(pool["grain"], pool["scope_id"]),
            "card_size": card_sizes.get(bid),
        })
        out_rows.append({
            **dict(zip(_SATURATION_POOL_KEYS, key)),
            "is_lead": key in leads,
            "saturation": value,
        })
    # A default metric with no counted row still publishes its reason.
    for key in sorted(set(leads) - seen, key=lambda k: tuple("" if v is None else v for v in k)):
        grain, scope_id, _evaluator, metric_id = key
        out_rows.append({
            **dict(zip(_SATURATION_POOL_KEYS, key)),
            "is_lead": True,
            "saturation": sat.empty_saturation(metric_id, _slice_of(grain, scope_id)),
        })

    struct_type = sat.SATURATION_STRUCT_SQL
    con.execute(
        f"""
        CREATE OR REPLACE TABLE saturation_values (
            grain VARCHAR, scope_id VARCHAR, evaluator VARCHAR,
            metric_id VARCHAR, is_lead BOOLEAN, saturation {struct_type}
        )
        """
    )
    if out_rows:
        arrow = pa.Table.from_pylist(out_rows)
        con.register("_saturation_arrow", arrow)
        try:
            con.execute(
                f"""
                INSERT INTO saturation_values
                SELECT grain, scope_id, evaluator, metric_id, is_lead,
                       CAST(saturation AS {struct_type})
                FROM _saturation_arrow
                ORDER BY grain, scope_id, evaluator NULLS FIRST, metric_id NULLS FIRST
                """
            )
        finally:
            con.unregister("_saturation_arrow")
    for tmp in ("_saturation_rows", "_saturation_scoped", "_saturation_leads"):
        con.execute(f"DROP TABLE IF EXISTS {tmp}")

    # Per-source page: the eval's own pools, default metric first.
    con.execute(
        f"""
        CREATE OR REPLACE TABLE evals_view AS
        SELECT {explicit_projection_sql(con, "evals_view", "e")},
               d.saturation,
               COALESCE(b.saturation_by_metric, []) AS saturation_by_metric
        FROM evals_view e
        LEFT JOIN saturation_values d
               ON d.grain = 'evaluation' AND d.scope_id = e.evaluation_id
              AND d.is_lead
        LEFT JOIN (
            SELECT scope_id,
                   list(saturation ORDER BY metric_id NULLS FIRST)
                       AS saturation_by_metric
            FROM saturation_values
            WHERE grain = 'evaluation' AND metric_id IS NOT NULL
            GROUP BY 1
        ) b ON b.scope_id = e.evaluation_id
        """
    )
    # Merged page: a benchmark-grain row reads its own pools; a slice-grain
    # row reads each slice's, in `slices[]` order, the first slice being
    # the page's default.
    con.execute(
        f"""
        CREATE OR REPLACE TABLE merged_evals_view AS
        WITH targets AS (
            SELECT m.benchmark_id, 0 AS slice_pos, m.benchmark_id AS scope_id
            FROM merged_evals_view m WHERE m.grain <> 'slice'
            UNION ALL
            SELECT m.benchmark_id, s.pos, s.slice.slice_id
            FROM merged_evals_view m,
                 (SELECT unnest(COALESCE(m.slices, [])) AS slice,
                         generate_subscripts(COALESCE(m.slices, []), 1) AS pos) s
            WHERE m.grain = 'slice'
        ),
        metric_order AS (
            SELECT m.benchmark_id, mt.metric.metric_id AS metric_id, mt.pos
            FROM merged_evals_view m,
                 (SELECT unnest(COALESCE(m.metrics, [])) AS metric,
                         generate_subscripts(COALESCE(m.metrics, []), 1) AS pos) mt
        ),
        by_metric AS (
            SELECT t.benchmark_id,
                   list(COALESCE(v.saturation, CAST({{
                       'metric_id': mo.metric_id,
                       'slice_id': CASE WHEN t.scope_id <> t.benchmark_id
                                        THEN t.scope_id END,
                       'reason': 'no_scores', 'models_count': 0,
                       'top_n': {sat.TOP_N}
                   }} AS {struct_type}))
                        ORDER BY t.slice_pos, mo.pos) AS saturation_by_metric
            FROM targets t
            JOIN metric_order mo ON mo.benchmark_id = t.benchmark_id
            LEFT JOIN saturation_values v
                   ON v.grain = 'benchmark' AND v.scope_id = t.scope_id
                  AND v.metric_id = mo.metric_id
            GROUP BY 1
        ),
        default_scope AS (
            SELECT benchmark_id, arg_min(scope_id, slice_pos) AS scope_id
            FROM targets GROUP BY 1
        )
        SELECT {explicit_projection_sql(con, "merged_evals_view", "m")},
               COALESCE(v.saturation, CAST({{
                   'metric_id': m.preferred_metric_id,
                   'slice_id': CASE WHEN ds.scope_id <> m.benchmark_id
                                    THEN ds.scope_id END,
                   'reason': 'no_scores', 'models_count': 0,
                   'top_n': {sat.TOP_N}
               }} AS {struct_type})) AS saturation,
               COALESCE(bm.saturation_by_metric, []) AS saturation_by_metric
        FROM merged_evals_view m
        LEFT JOIN default_scope ds ON ds.benchmark_id = m.benchmark_id
        LEFT JOIN saturation_values v
               ON v.grain = 'benchmark' AND v.scope_id = ds.scope_id
              AND v.metric_id = m.preferred_metric_id
        LEFT JOIN by_metric bm ON bm.benchmark_id = m.benchmark_id
        ORDER BY m.benchmark_id
        """
    )
    counts = con.execute(
        "SELECT grain, COUNT(*), COUNT(saturation.index) FROM saturation_values "
        "GROUP BY 1 ORDER BY 1"
    ).fetchall()
    log.info("stage J: saturation_values %s", counts)


def stage_j_emit_view_parquets(con, out_dir: Path, snapshot_id: str) -> None:
    """Emit the view-layer parquets to the warehouse snapshot dir.

    Companion to `stage_i_emit_warehouse_parquets`. Stage J creates the
    view tables on the connection (via the per-view materialiser
    functions); this function writes them to disk.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for table, sort_key in [
        # protocol_condition, judge_condition and split complete the sort:
        # one view row per (protocol point, judge condition, split) means
        # (composite, metric, model) alone is no longer total.
        ("eval_results_view",
         "(composite_slug, metric_summary_id, model_key, protocol_condition, "
         "judge_condition, split)"),
        ("models_view",       "(model_key)"),
        ("evals_view",        "(evaluation_id)"),
        ("merged_evals_view", "(evaluation_id)"),
    ]:
        path = out_dir / f"{table}.parquet"
        con.execute(
            f"""
            COPY (SELECT {explicit_projection_sql(con, table)} FROM {table}
                  ORDER BY {sort_key} NULLS LAST)
            TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

    # Re-emit fact_results with the headline flag attached. Stage I writes the
    # facts before the mapping exists, and a consumer reading the facts
    # directly (the frontend's build-time matrix) has no way to re-derive the
    # pick. `fact_headline` stays the cached source of truth; this is a
    # denormalised copy of it on the grain the consumer already reads.
    path = out_dir / "fact_results.parquet"
    con.execute(
        f"""
        COPY (
            SELECT {explicit_projection_sql(con, "fact_results", "f")},
                   CAST(COALESCE(h.is_headline, FALSE) AS BOOLEAN) AS is_headline
            FROM fact_results f
            LEFT JOIN fact_headline h ON h.fact_id = f.fact_id
            ORDER BY {_qualify_sort_key(FACT_RESULTS_SORT_KEY, "f")} NULLS LAST
        )
        TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
