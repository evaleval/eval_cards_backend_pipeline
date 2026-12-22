"""Stage J — sidecars for the view layer.

Documents the frontend reads alongside the view parquets:

- `manifest.json` — corpus-level scalars (model_count, eval_count, …).
- `headline.json` — corpus signal aggregates with stratified by-tag
  blocks. Drives the home-page corpus signal strip.
- `hierarchy.json` — six-level rollout tree (families → composites →
  benchmarks → metrics). Drives the home-page rollout strip + family
  detail page.
- the comparison index — per-(eval, metric) leaderboards plus an inverse
  model→peer index. Backs the model-detail grid view; without it the grid
  renders empty regardless of how many cells the model has. Written as the
  three `comparison_*.parquet` tables (see `comparison_tables`), not as JSON.
- `benchmark_index.json` — per-benchmark cross-composite appearance index.
  For each canonical `benchmark_id`, lists every composite reporting it
  with the primary-metric aggregate stats (avg/top score, models_count).
  Lets a benchmark-detail page render "HELM/MMLU avg=X across N models,
  Open LLM v2/MMLU avg=Y across M models" without scanning the full
  hierarchy tree.

The JSON documents are emitted by Python serialisation rather than DuckDB
COPY because they're scalar/JSON-shaped, not columnar, and the frontend
reads them as JSON. Stage cache integration deliberately skips them — sidecars are
cheap to re-derive from the cached canonical + view parquets.
"""
from __future__ import annotations

import json
import math
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from eval_card_backend import metric_meta_hotfix
from eval_card_backend.canonicalise import (
    aa_index, comparison_tables, evalcard_tags, hierarchy_dedup, hierarchy_hotfixes,
)
from eval_card_backend.config import IGNORED_CONFIGS
from eval_card_backend.signals.reproducibility import SETUP_ITEMS
from eval_card_backend.slugs import url_encode

log = logging.getLogger(__name__)

CONFIG_VERSION = 2
SIGNAL_VERSION = "2.0"

# Warehouse contract version, carried on manifest.json. 2 = judge conditions,
# rename-at-resolution `metric_key`, fact-level canonical scores.
SCHEMA_VERSION = 2


def write_manifest(con, out_dir: Path, snapshot_meta: dict) -> Path:
    """Tiny scalar manifest. Loaded once per process by the consumer."""
    counts = con.execute(
        """
        SELECT
            -- Root-grain model count (variants of one identity collapse
            -- to one model). `model_aggregation_key` falls back to the
            -- raw source name when canonical resolution failed, so
            -- unresolved models still count toward the headline.
            COUNT(DISTINCT model_aggregation_key)
                FILTER (WHERE model_aggregation_key IS NOT NULL)
                AS model_count,
            COUNT(DISTINCT (composite_slug, benchmark_key))
                FILTER (WHERE composite_slug IS NOT NULL
                        AND   benchmark_key  IS NOT NULL)
                AS eval_count,
            COUNT(DISTINCT (model_aggregation_key, composite_slug,
                            benchmark_key, metric_key))
                FILTER (WHERE model_aggregation_key IS NOT NULL
                        AND   composite_slug         IS NOT NULL
                        AND   benchmark_key          IS NOT NULL
                        AND   metric_key             IS NOT NULL)
                AS metric_eval_count
        FROM fact_results
        """
    ).fetchone()
    model_count, eval_count, metric_eval_count = counts
    # Read composite_count from the composites dim — that's the
    # filtered "live" set the frontend renders. Counting from
    # fact_results would double-count fully-unresolved composites
    # which never make it into the dim or hierarchy.json.
    composite_count = con.execute(
        "SELECT COUNT(*) FROM composites"
    ).fetchone()[0]

    skipped = sorted(IGNORED_CONFIGS)
    payload = {
        "generated_at":          snapshot_meta["snapshot_id"],
        "schema_version":        SCHEMA_VERSION,
        "config_version":        CONFIG_VERSION,
        "skipped_configs":       skipped,
        "model_count":           int(model_count or 0),
        "eval_count":            int(eval_count or 0),
        "metric_eval_count":     int(metric_eval_count or 0),
        "composite_count":       int(composite_count or 0),
        "source_config_count":   len(snapshot_meta.get("configs") or []),
        "skipped_config_count":  len(skipped),
        # Upstream-input pins — answer "is this snapshot reading stale
        # registry/EEE data?" without a follow-up HF query. Each entry
        # is `{repo_id, sha, last_modified}`; values are None on lookup
        # failure (best-effort, never fatal — see _hf_dataset_snapshot).
        "upstream_pins":         snapshot_meta.get("upstream_pins") or {},
        "collection_adapter_accounting": (
            snapshot_meta.get("collection_adapter_accounting") or {}
        ),
        # raw_verified coverage — drives the 1st/3rd-party classification
        # for llm-stats rows. Tracking coverage
        # makes it visible when upstream EEE starts populating the field
        # consistently.
        "raw_verified_coverage": _raw_verified_coverage(con),
        "summary_artifacts": {
            "corpus_aggregates": "headline.json",
            "eval_hierarchy":    "hierarchy.json",
            "benchmark_index":   "benchmark_index.json",
            "organizations":     "organizations.json",
            "collections":       "collections.json",
            # Only written when ≥1 (collection, benchmark) pair clears the
            # context gates; consumers degrade to {} on a 404.
            "collection_context": "collection_context.json",
            # Only written when ≥1 collection extract supplies panels.json;
            # consumers degrade to absent on a 404.
            "collection_panels":  "collection_panels.json",
        },
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(_json_finite(payload), indent=2))
    return path


def _raw_verified_coverage(con) -> dict:
    """Tally `metric_config.additional_details.raw_verified` presence
    across the corpus, broken out by whether the row's source is the
    llm-stats aggregator (where the field actually drives the
    first/third-party label per the reference's party_label rule).

    Returns a dict the manifest emits verbatim:
      {
        total_rows: int,
        llm_stats: {total: int, raw_verified_true: int,
                    raw_verified_false: int, raw_verified_null: int},
        non_llm_stats: {total: int, raw_verified_true: int,
                        raw_verified_false: int, raw_verified_null: int},
      }

    `raw_verified` is `additional_details.raw_verified` — a string
    'true'/'false' in EEE today, sometimes missing. Read defensively;
    treat anything not in {'true', 'false'} as missing.
    """
    row = con.execute(
        """
        WITH rv AS (
            SELECT
                fr.source_config = 'llm-stats' AS is_llm_stats,
                -- metric_additional_details is a JSON-encoded VARCHAR;
                -- json_extract_string returns NULL when the key is
                -- absent or the value isn't a string. Lowercase to
                -- normalise 'True'/'TRUE'/'true' variants.
                LOWER(COALESCE(
                    json_extract_string(fr.metric_additional_details, '$.raw_verified'),
                    ''
                )) AS rv
            FROM fact_results fr
        )
        SELECT
            COUNT(*)                                                AS total,
            COUNT(*) FILTER (WHERE is_llm_stats)                     AS ls_total,
            COUNT(*) FILTER (WHERE is_llm_stats AND rv = 'true')     AS ls_true,
            COUNT(*) FILTER (WHERE is_llm_stats AND rv = 'false')    AS ls_false,
            COUNT(*) FILTER (WHERE is_llm_stats
                             AND rv NOT IN ('true', 'false'))        AS ls_null,
            COUNT(*) FILTER (WHERE NOT is_llm_stats)                 AS nls_total,
            COUNT(*) FILTER (WHERE NOT is_llm_stats AND rv = 'true') AS nls_true,
            COUNT(*) FILTER (WHERE NOT is_llm_stats AND rv = 'false') AS nls_false,
            COUNT(*) FILTER (WHERE NOT is_llm_stats
                             AND rv NOT IN ('true', 'false'))        AS nls_null
        FROM rv
        """
    ).fetchone()
    return {
        "total_rows":    int(row[0] or 0),
        "llm_stats": {
            "total":              int(row[1] or 0),
            "raw_verified_true":  int(row[2] or 0),
            "raw_verified_false": int(row[3] or 0),
            "raw_verified_null":  int(row[4] or 0),
        },
        "non_llm_stats": {
            "total":              int(row[5] or 0),
            "raw_verified_true":  int(row[6] or 0),
            "raw_verified_false": int(row[7] or 0),
            "raw_verified_null":  int(row[8] or 0),
        },
    }


# ---------------------------------------------------------------------------
# headline.json
# ---------------------------------------------------------------------------


def _tag_filter_clause(tag: str | None, alias: str = "erv") -> str:
    """Return a WHERE fragment filtering to rows whose derived_tags
    JSON array contains `tag` (or empty when None)."""
    if tag is None:
        return ""
    safe = tag.replace("'", "''")
    return (
        f"AND list_contains("
        f"from_json({alias}.derived_tags, '[\"VARCHAR\"]'), '{safe}')"
    )


def reproducibility_rollup(con, tag: str | None) -> dict:
    """Reproducibility over (model, benchmark, split, metric) tuples.

    A tuple has a gap when any of its scored results leaves an applicable
    setup item undisclosed, and an item is undisclosed for the tuple when
    any of its results leaves it so. Every rate is over all tuples.
    """
    tag_clause = _tag_filter_clause(tag)
    items = [item for item, _, _ in SETUP_ITEMS]
    item_flags = ",\n                ".join(
        f"BOOL_OR(list_contains("
        f"erv.evalcards_annotations.reproducibility_gap.missing_fields, '{item}')) "
        f"AS missing_{item}"
        for item in items
    )
    item_counts = ", ".join(
        f"COUNT(*) FILTER (WHERE missing_{item}) AS n_missing_{item}" for item in items
    )
    row = con.execute(
        f"""
        WITH tuples AS (
            SELECT
                BOOL_OR(erv.has_reproducibility_gap) AS has_gap,
                {item_flags}
            FROM eval_results_view erv
            WHERE erv.score IS NOT NULL
              {tag_clause}
            GROUP BY erv.model_key, erv.benchmark_id, erv.split, erv.metric_id
        )
        SELECT COUNT(*) AS total, COUNT(*) FILTER (WHERE has_gap) AS gaps, {item_counts}
        FROM tuples
        """
    ).fetchone()
    total, gaps, *missing = (int(v or 0) for v in row)
    return {
        "total_triples":                    total,
        "triples_with_reproducibility_gap": gaps,
        "reproducibility_gap_rate":         (gaps / total) if total else None,
        "per_field_missingness": {
            item: {
                "missing_count":     n,
                "missing_rate":      (n / total) if total else None,
                "denominator":       "all_triples",
                "denominator_count": total,
            }
            for item, n in zip(items, missing)
        },
    }


def _completeness_block(con, tag: str | None) -> dict:
    """Triple-level completeness rollup.

    A triple's completeness is the AVG of its fact rows' completeness
    scores; the corpus-level rate is AVG over triples (not over rows).
    """
    tag_clause = _tag_filter_clause(tag)
    row = con.execute(
        f"""
        WITH triple_rollups AS (
            SELECT
                erv.model_key, erv.benchmark_id, erv.metric_id,
                erv.completeness_score AS triple_avg_completeness
            FROM eval_results_view erv
            -- One row per (benchmark, metric, model) cell: the headline
            -- reading. Extra judge/protocol rows are the same cell.
            WHERE erv.is_headline {tag_clause}
        )
        SELECT
            COUNT(*)                                AS total_triples,
            -- Exact decimal mean: a double SUM's rounding depends on the
            -- order partial sums combine in, which the storage layout can
            -- change between runs; the warehouse promise is byte-identical.
            CAST(AVG(CAST(triple_avg_completeness AS DECIMAL(38, 18)))
                 AS DOUBLE)                         AS completeness_avg,
            MIN(triple_avg_completeness)            AS completeness_min,
            MAX(triple_avg_completeness)            AS completeness_max
        FROM triple_rollups
        """
    ).fetchone()
    total, avg, mn, mx = row
    return {
        "total_triples":   int(total or 0),
        "completeness_avg": avg,
        "completeness_min": mn,
        "completeness_max": mx,
    }


def _provenance_block(con, tag: str | None) -> dict:
    """Per-triple provenance rollup. coverage_cell + has_third_party drive
    the 4-way source-type distribution."""
    tag_clause = _tag_filter_clause(tag)
    row = con.execute(
        f"""
        SELECT
            COUNT(*)                                            AS total_triples,
            SUM(CASE WHEN erv.is_multi_source THEN 1 ELSE 0 END)     AS multi_source_triples,
            SUM(CASE WHEN erv.first_party_only THEN 1 ELSE 0 END)    AS first_party_only_triples,
            SUM(CASE WHEN erv.coverage_cell = 'self'                          THEN 1 ELSE 0 END) AS pst_first_party,
            SUM(CASE WHEN erv.coverage_cell = 'third' AND erv.has_third_party THEN 1 ELSE 0 END) AS pst_third_party,
            SUM(CASE WHEN erv.coverage_cell = 'both'                          THEN 1 ELSE 0 END) AS pst_collaborative,
            SUM(CASE WHEN erv.coverage_cell = 'third' AND NOT erv.has_third_party THEN 1 ELSE 0 END) AS pst_unspecified
        FROM eval_results_view erv
        WHERE erv.is_headline {tag_clause}
        """
    ).fetchone()
    (total, multi, first_only, pst_fp, pst_tp, pst_co, pst_un) = row
    return {
        "total_triples":            int(total or 0),
        "multi_source_triples":     int(multi or 0),
        "first_party_only_triples": int(first_only or 0),
        "source_type_distribution": {
            "first_party":   int(pst_fp or 0),
            "third_party":   int(pst_tp or 0),
            "collaborative": int(pst_co or 0),
            "unspecified":   int(pst_un or 0),
        },
    }


def _comparability_block(con, tag: str | None) -> dict:
    tag_clause = _tag_filter_clause(tag)
    row = con.execute(
        f"""
        -- Divergence is a comparability-GROUP signal. The comparability group
        -- grain is slice-aware (comparability_group_id includes slice_key), so
        -- it cannot be counted off eval_results_view, which collapses slices to
        -- one triple row. We source the counts from fact_results, counting each
        -- comparability_group_id once (the flag is constant within a group).
        -- The by_tag filter still works via a deduped derived_tags lookup joined
        -- on the (model, benchmark, metric) triple (tags are benchmark-level,
        -- constant across a triple's slices). total_triples is now the count of
        -- distinct comparability groups. See sensitivity/docs/divergence-count-grain.md.
        SELECT
            COUNT(DISTINCT fr.comparability_group_id)                 AS total_triples,
            COUNT(DISTINCT fr.comparability_group_id)
                FILTER (WHERE fr.comparability_status = 'ok')         AS assessable,
            COUNT(DISTINCT fr.comparability_group_id)
                FILTER (WHERE fr.comparability_status = 'mixed_scale') AS mixed_scale,
            COUNT(DISTINCT fr.comparability_group_id)
                FILTER (WHERE fr.comparability_status = 'no_bounds')   AS no_bounds,
            COUNT(DISTINCT fr.comparability_group_id)
                FILTER (WHERE fr.has_variant_divergence)              AS variant_divergent,
            COUNT(DISTINCT fr.comparability_group_id)
                FILTER (WHERE fr.has_cross_party_divergence)          AS cross_party_divergent,
            COUNT(DISTINCT fr.comparability_group_id)
                FILTER (WHERE fr.has_variant_divergence IS NOT NULL)  AS variant_eligible,
            COUNT(DISTINCT fr.comparability_group_id)
                FILTER (WHERE fr.has_cross_party_divergence IS NOT NULL) AS cross_party_eligible
        FROM fact_results fr
        LEFT JOIN (
            SELECT DISTINCT model_key, benchmark_id, metric_id, derived_tags
            FROM eval_results_view
        ) erv
          ON erv.model_key    = fr.model_aggregation_key
         AND erv.benchmark_id = fr.benchmark_key
         AND erv.metric_id    = fr.metric_key
        WHERE fr.comparability_group_id IS NOT NULL {tag_clause}
        """
    ).fetchone()
    (total, assessable, mixed, unbounded,
     var_div, cross_div, var_elig, cross_elig) = row
    return {
        "total_triples":               int(total or 0),
        # Assessability is the group's comparability_status: an `ok` group was
        # compared on one agreed scale, the other two could not be compared at
        # all and carry NULL — never FALSE — divergence flags.
        "assessable_groups":           int(assessable or 0),
        "mixed_scale_groups":          int(mixed or 0),
        "no_bounds_groups":            int(unbounded or 0),
        "variant_divergent_count":     int(var_div or 0),
        "cross_party_divergent_count": int(cross_div or 0),
        "groups_with_variant_check":     int(var_elig or 0),
        "groups_with_cross_party_check": int(cross_elig or 0),
    }


def _developers_list(con) -> list[dict]:
    # `aliases`: the developer values a record states and the namespaces of
    # model page keys that the registry resolves, through the org lookup
    # Stage G applies to a namespace, to the org this developer names. A
    # value that is itself a published developer is that developer's own
    # address and no alias. An address built from an alias,
    # `/developers/<url_encode(alias)>`, names this developer. A developer the
    # datafix withdraws is NULL in `model_developer_raw`, so a name cut is
    # only a candidate through a page key, and only the registry can make it
    # an alias.
    rows = con.execute(
        """
        WITH observed AS (
            SELECT DISTINCT model_developer_raw AS val
            FROM fact_results
            WHERE model_developer_raw IS NOT NULL AND model_developer_raw <> ''
            UNION
            SELECT DISTINCT split_part(model_key, '/', 1)
            FROM models_view
            WHERE model_key LIKE '%/%'
        ),
        published AS (
            SELECT DISTINCT developer FROM models_view WHERE developer IS NOT NULL
        ),
        alias_of AS (
            SELECT o.val, co.display_name AS developer
            FROM observed o
            JOIN canonical_orgs co ON co.id = COALESCE(
                resolve_canonical_id(o.val, 'developer_org', NULL), o.val)
            WHERE co.display_name IN (SELECT developer FROM published)
              AND o.val NOT IN (SELECT developer FROM published)
        ),
        aliases AS (
            SELECT developer, list(val ORDER BY val) AS aliases
            FROM alias_of
            GROUP BY developer
        ),
        counts AS (
            SELECT
                developer,
                COUNT(DISTINCT model_key)                                    AS model_count,
                COUNT(DISTINCT benchmark_id) FILTER (WHERE benchmark_id IS NOT NULL) AS benchmark_count,
                COUNT(*)                                                     AS evaluation_count
            FROM models_view
            LEFT JOIN UNNEST(benchmark_names) b(benchmark_id) ON TRUE
            WHERE developer IS NOT NULL
            GROUP BY developer
        )
        SELECT c.*, COALESCE(a.aliases, []::VARCHAR[]) AS aliases
        FROM counts c LEFT JOIN aliases a ON a.developer = c.developer
        ORDER BY c.evaluation_count DESC, c.developer ASC
        """
    ).fetchall()
    cols = [d[0] for d in con.description]
    out: list[dict] = []
    for r in rows:
        rec = dict(zip(cols, r))
        out.append({
            "developer":        rec["developer"],
            "route_id":         url_encode(rec["developer"]),
            "model_count":      int(rec["model_count"] or 0),
            "benchmark_count":  int(rec["benchmark_count"] or 0),
            "evaluation_count": int(rec["evaluation_count"] or 0),
            "popular_evals":    [],   # placeholder — frontend tolerates empty
            "aliases":          list(rec["aliases"]),
        })
    return out


def _model_families_list(con) -> list[dict]:
    """Per-model-group rollup (developer + variant lineage groupings
    derived from `models_view.model_group_id`, the always-present GROUP
    key). Distinct from the benchmark-family hierarchy under `families`
    in hierarchy.json — name kept distinct to avoid the historical
    conflation. The emitted `family_key` JSON field is left unchanged
    (frontend contract); it carries the group key, as it always has.
    """
    rows = con.execute(
        """
        SELECT
            model_group_id   AS family_key,
            ANY_VALUE(model_family_name) AS display_name,
            COUNT(DISTINCT model_key)    AS model_count,
            SUM(evaluations_count)       AS eval_count
        FROM models_view
        WHERE model_group_id IS NOT NULL
        GROUP BY model_group_id
        ORDER BY eval_count DESC NULLS LAST, family_key ASC
        """
    ).fetchall()
    return [
        {
            "family_key":   r[0],
            "display_name": r[1] or r[0],
            "model_count":  int(r[2] or 0),
            "eval_count":   int(r[3] or 0),
        }
        for r in rows
    ]


def _composites_list(con) -> list[dict]:
    """Per-composite rollup. Counts of distinct benchmarks + models +
    triples per composite_slug. Drives the homepage composite strip.
    """
    rows = con.execute(
        """
        SELECT
            composite_slug,
            ANY_VALUE(composite_display_name)            AS display_name,
            COUNT(DISTINCT benchmark_id)                 AS benchmark_count,
            COUNT(DISTINCT model_key)                    AS model_count,
            COUNT(*)                                     AS evaluation_count
        FROM eval_results_view
        WHERE composite_slug IS NOT NULL
          -- headline rows only: evaluation_count is cells, not conditions
          AND is_headline
        GROUP BY composite_slug
        ORDER BY evaluation_count DESC, composite_slug ASC
        """
    ).fetchall()
    return [
        {
            "composite_slug":   r[0],
            "display_name":     r[1] or r[0],
            "benchmark_count":  int(r[2] or 0),
            "model_count":      int(r[3] or 0),
            "evaluation_count": int(r[4] or 0),
        }
        for r in rows
    ]


def _tags_list(con) -> list[dict]:
    rows = con.execute(
        """
        SELECT
            tag.t                                       AS tag,
            COUNT(DISTINCT erv.model_key)               AS model_count,
            COUNT(DISTINCT (erv.benchmark_id, erv.metric_id)) AS eval_count
        FROM eval_results_view erv,
             UNNEST(from_json(erv.derived_tags, '["VARCHAR"]')) AS tag(t)
        GROUP BY 1
        ORDER BY eval_count DESC, tag ASC
        """
    ).fetchall()
    return [
        {"tag": r[0], "model_count": int(r[1] or 0), "eval_count": int(r[2] or 0)}
        for r in rows
    ]


def _reporting_org_count(con) -> int:
    """Distinct eval-provider identities in the corpus.

    Reads the de-aliased `reporting_orgs` arrays from `eval_results_view`
    (canonical_orgs.display_name when registered, raw upstream string
    otherwise — see the `tris` CTE in stage_j_eval_results_view), unnests,
    and counts distinct. Precomputed here so the frontend doesn't have to
    scan parquet at request time for the home-page headline tile.
    """
    row = con.execute(
        """
        SELECT COUNT(DISTINCT u)
        FROM eval_results_view erv,
             UNNEST(COALESCE(erv.reporting_orgs, [])) AS u_t(u)
        WHERE u IS NOT NULL
        """
    ).fetchone()
    return int(row[0] or 0)


def _total_benchmarks(con) -> int:
    # Denominator for per-model "Benchmarks" / "Coverage" on the listing.
    # Reads `benchmarks` (the canonical dim) so this matches the home-page
    # `hierarchy.stats.benchmark_count`. Excludes slice rows (e.g.
    # gaia-level-1) so the user-facing count reflects distinct evaluation
    # frameworks, not framework × subset cells. Numerator
    # (models_view.benchmarks_count = COUNT(DISTINCT benchmark_id) over
    # eval_results_view) is still a subset since any benchmark with model
    # rows in the view also exists in the dim.
    row = con.execute(
        """
        SELECT COUNT(DISTINCT benchmark_id)
        FROM benchmarks
        WHERE benchmark_id IS NOT NULL
          AND NOT is_slice
        """
    ).fetchone()
    return int(row[0] or 0)


def write_headline(con, out_dir: Path, snapshot_meta: dict) -> Path:
    from eval_card_backend.canonicalise.evalcard_tags import VALID_TAGS

    def _stratified(builder):
        return {
            "overall":  builder(con, None),
            "by_tag":   {t: builder(con, t) for t in sorted(VALID_TAGS)},
        }

    payload = {
        "generated_at":              snapshot_meta["snapshot_id"],
        "signal_version":            SIGNAL_VERSION,
        "stratification_dimensions": ["tag"],
        "reproducibility": _stratified(reproducibility_rollup),
        # The fields that disclose each setup item, in item order.
        "setup_items": [
            {"id": item, "accepted_fields": list(paths)} for item, _, paths in SETUP_ITEMS
        ],
        "completeness":    _stratified(_completeness_block),
        "provenance":      _stratified(_provenance_block),
        "comparability":   _stratified(_comparability_block),
        "saturation":      _saturation_block(con),
        "reporting_org_count": _reporting_org_count(con),
        "total_benchmarks":   _total_benchmarks(con),
        "developers":      _developers_list(con),
        "model_families":  _model_families_list(con),
        "composites":      _composites_list(con),
        "tags":            _tags_list(con),
    }
    path = out_dir / "headline.json"
    path.write_text(json.dumps(_json_finite(payload), indent=2, default=_json_default))
    return path


# ---------------------------------------------------------------------------
# organizations.json
# ---------------------------------------------------------------------------

def _normalize_org_key(name: str) -> str:
    """Lower-case + collapse whitespace so the sidecar key matches the
    frontend's normalizeOrgKey(evaluator_name). Keep in sync with
    general-eval-card/lib/evaluator-logo.ts."""
    return " ".join(name.strip().lower().split())


def write_organizations(con, out_dir: Path, snapshot_meta: dict) -> Path:
    """organizations.json — per-evaluator-org metadata (homepage URL + logo
    pointer) sourced from the registry's `canonical_orgs` dim.

    Keyed by the NORMALISED org display name so the frontend can look an
    evaluator up directly from the `evaluator_names` string it already holds
    (those names are the de-aliased canonical display names — see
    `_reporting_org_count`). Every reporting org that resolves to a registry
    entity is emitted carrying its canonical `id` (even with no url/logo): the
    frontend slugs evaluator URLs from that STABLE id, so renaming an org's
    display name never changes its /evaluators/<slug> URL. `url` / `logo` are
    included when present; absent ones simply yield a monogram + no link.
    Unresolved raw orgs (no canonical row) are omitted — they keep their
    display-name slug, which is as stable as the raw string itself.

    The registry is the source of truth: `url` is `canonical_orgs.website`,
    `logo` is `canonical_orgs.logo_url` (a frontend-relative path or absolute
    URL — bytes are served by the frontend).
    """
    from eval_card_backend.sources import collections as collections_src

    curated = collections_src.load_curated()
    referenced_org_ids = sorted({
        item["org_id"]
        for entry in curated.values()
        for item in (entry.get("organizations") or [])
        if isinstance(item, dict) and item.get("org_id")
    })

    if referenced_org_ids:
        rows = con.execute(
            """
            WITH reporting AS (
                SELECT DISTINCT u AS display_name
                FROM eval_results_view erv,
                     UNNEST(COALESCE(erv.reporting_orgs, [])) AS u_t(u)
                WHERE u IS NOT NULL
            ),
            matched AS (
                SELECT r.display_name AS display_name,
                       co.id          AS org_id,
                       co.website     AS url,
                       co.logo_url    AS logo
                FROM reporting r
                JOIN canonical_orgs co ON co.display_name = r.display_name
                UNION
                SELECT co.display_name AS display_name,
                       co.id           AS org_id,
                       co.website      AS url,
                       co.logo_url     AS logo
                FROM canonical_orgs co
                WHERE co.id IN (SELECT UNNEST(?))
            )
            SELECT display_name, org_id, url, logo
            FROM matched
            ORDER BY display_name, org_id
            """,
            [referenced_org_ids],
        ).fetchall()
    else:
        rows = con.execute(
            """
            WITH reporting AS (
                SELECT DISTINCT u AS display_name
                FROM eval_results_view erv,
                     UNNEST(COALESCE(erv.reporting_orgs, [])) AS u_t(u)
                WHERE u IS NOT NULL
            )
            SELECT r.display_name AS display_name,
                   co.id          AS org_id,
                   co.website     AS url,
                   co.logo_url    AS logo
            FROM reporting r
            JOIN canonical_orgs co ON co.display_name = r.display_name
            ORDER BY r.display_name
            """
        ).fetchall()

    orgs: dict[str, dict] = {}
    for display_name, org_id, url, logo in rows:
        if not display_name:
            continue
        entry: dict[str, str] = {"name": display_name}
        if org_id:
            entry["id"] = org_id
        if url:
            entry["url"] = url
        if logo:
            entry["logo"] = logo
        orgs[_normalize_org_key(display_name)] = entry

    payload = {
        "generated_at": snapshot_meta["snapshot_id"],
        "orgs": orgs,
    }
    path = out_dir / "organizations.json"
    path.write_text(json.dumps(_json_finite(payload), indent=2, default=_json_default))
    return path


# ---------------------------------------------------------------------------
# collections.json
# ---------------------------------------------------------------------------


_COLLECTION_INTERNAL_KEYS = frozenset({
    "private_source",
    "datastore_source",
    "model_context_flagships",
    "context_benchmarks",
})


def _load_collection_panels_map(con) -> dict[str, dict]:
    if not _table_exists(con, "collection_panels_raw"):
        return {}
    rows = con.execute(
        "SELECT collection_id, panels_json FROM collection_panels_raw "
        "ORDER BY collection_id"
    ).fetchall()
    out: dict[str, dict] = {}
    for cid, raw in rows:
        if cid and raw:
            out[cid] = json.loads(raw)
    return out


def _build_collection_model_context(
    con,
    collection_id: str,
    entry: dict,
    snapshot_meta: dict,
) -> dict | None:
    """Deterministically bake cross-corpus AA-II, API list-price, and prior
    capability/safety coverage context for a curated collection's evaluated
    models and declared same-lab sibling flagships."""
    if not _table_exists(con, "eval_results_view"):
        return None
    flagship_cfg = entry.get("model_context_flagships")
    if not isinstance(flagship_cfg, dict):
        return None

    eval_model_keys = [
        r[0]
        for r in con.execute(
            "SELECT DISTINCT model_key FROM eval_results_view "
            "WHERE collection_id = ? AND model_key IS NOT NULL "
            "ORDER BY model_key",
            [collection_id],
        ).fetchall()
    ]
    overview_models = entry.get("overview_models")
    if isinstance(overview_models, list) and overview_models:
        allowed_overview = {m for m in overview_models if isinstance(m, str)}
        filtered_keys = [mk for mk in eval_model_keys if mk in allowed_overview]
        if filtered_keys:
            eval_model_keys = filtered_keys
    if not eval_model_keys:
        return None

    sibling_specs = [
        spec
        for spec in (flagship_cfg.get("sibling_flagships") or [])
        if isinstance(spec, dict) and spec.get("model_key")
    ]
    sibling_keys = sorted({spec["model_key"] for spec in sibling_specs})
    target_keys = sorted(set(eval_model_keys) | set(sibling_keys))

    # Context percentiles must use one scale across the entire cohort.
    aa_rows = con.execute(
        f"""
        SELECT model_key, score
        FROM eval_results_view
        WHERE benchmark_id = 'artificial-analysis-intelligence-index'
          AND is_headline
          AND score IS NOT NULL
          AND model_key IS NOT NULL
        QUALIFY DENSE_RANK() OVER (
            ORDER BY {aa_index.version_sql("metric_id")} DESC NULLS LAST
        ) = 1 AND ROW_NUMBER() OVER (
            PARTITION BY model_key, metric_id
            ORDER BY evaluation_timestamp DESC NULLS LAST, composite_slug ASC
        ) = 1
        ORDER BY model_key
        """
    ).fetchall()
    aa_by_model = {r[0]: round(float(r[1]), 4) for r in aa_rows}
    corpus_aa_ii = sorted(aa_by_model.values())

    price_by_model: dict[str, float] = {}
    input_price_by_model: dict[str, float] = {}
    output_price_by_model: dict[str, float] = {}
    if _table_exists(con, "fact_results"):
        price_rows = con.execute(
            """
            SELECT model_aggregation_key, metric_source_label, score
            FROM fact_results
            WHERE composite_slug = 'artificial-analysis-llms'
              AND metric_unit = 'usd_per_1m_tokens'
              AND score IS NOT NULL
              AND score > 0
              AND model_aggregation_key IS NOT NULL
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY model_aggregation_key, metric_source_label
                ORDER BY TRY_CAST(retrieved_timestamp AS DOUBLE) DESC NULLS LAST,
                         fact_id ASC
            ) = 1
            ORDER BY model_aggregation_key, metric_source_label NULLS LAST
            """
        ).fetchall()
        for mk, label, sc in price_rows:
            val = round(float(sc), 4)
            lbl = (label or "").lower()
            if "blended" in lbl:
                price_by_model[mk] = val
            elif "input" in lbl:
                input_price_by_model[mk] = val
            elif "output" in lbl:
                output_price_by_model[mk] = val
            elif mk not in price_by_model:
                price_by_model[mk] = val
    corpus_prices = sorted(price_by_model.values())

    prior_rows = con.execute(
        """
        SELECT
            model_key,
            CAST(COUNT(DISTINCT benchmark_id) FILTER (
                WHERE NOT COALESCE(is_slice, FALSE)
            ) AS INTEGER) AS prior_capability_benchmarks,
            CAST(COUNT(DISTINCT benchmark_id) FILTER (
                WHERE NOT COALESCE(is_slice, FALSE)
                  AND derived_tags IS NOT NULL
                  AND derived_tags LIKE '%"safety"%'
            ) AS INTEGER) AS prior_safety_benchmarks
        FROM eval_results_view
        WHERE is_headline
          AND collection_id IS DISTINCT FROM ?
          AND model_key IN (SELECT UNNEST(?))
        GROUP BY model_key
        ORDER BY model_key
        """,
        [collection_id, target_keys],
    ).fetchall()
    prior_by_model = {r[0]: (int(r[1] or 0), int(r[2] or 0)) for r in prior_rows}

    meta_by_model: dict[str, tuple[str | None, str | None, str | None]] = {}
    if _table_exists(con, "models_view"):
        for mk, name, dev, rdate in con.execute(
            "SELECT model_key, model_name, developer, release_date "
            "FROM models_view WHERE model_key IN (SELECT UNNEST(?)) "
            "ORDER BY model_key",
            [target_keys],
        ).fetchall():
            meta_by_model[mk] = (name, dev, str(rdate) if rdate is not None else None)
    elif _table_exists(con, "models"):
        for mk, name, dev, rdate in con.execute(
            "SELECT model_key, display_name, COALESCE(org_display_name, developer), release_date "
            "FROM models WHERE model_key IN (SELECT UNNEST(?)) "
            "ORDER BY model_key",
            [target_keys],
        ).fetchall():
            meta_by_model[mk] = (name, dev, str(rdate) if rdate is not None else None)

    def _model_record(model_key: str, extra: dict | None = None) -> dict:
        name, dev, rdate = meta_by_model.get(model_key, (None, None, None))
        cap_n, saf_n = prior_by_model.get(model_key, (0, 0))
        rec = {
            "model_key": model_key,
            "display_name": (extra or {}).get("display_name") or name or model_key,
            "developer": dev,
            "release_date": rdate,
            "aa_ii": aa_by_model.get(model_key),
            "blended_price_usd_per_1m": price_by_model.get(model_key),
            "input_price_usd_per_1m": input_price_by_model.get(model_key),
            "output_price_usd_per_1m": output_price_by_model.get(model_key),
            "prior_capability_benchmarks": cap_n,
            "prior_safety_benchmarks": saf_n,
        }
        if extra and extra.get("sibling_of"):
            rec["sibling_of"] = extra["sibling_of"]
        return rec

    return {
        "snapshot_id": snapshot_meta["snapshot_id"],
        "harvested_at": snapshot_meta["snapshot_id"],
        "corpus_aa_ii_count": len(corpus_aa_ii),
        "corpus_aa_ii": corpus_aa_ii,
        "corpus_prices_count": len(corpus_prices),
        "corpus_prices": corpus_prices,
        "models": [_model_record(mk) for mk in eval_model_keys],
        "sibling_flagships": [
            _model_record(spec["model_key"], spec)
            for spec in sorted(
                sibling_specs,
                key=lambda s: (s.get("sibling_of") or "", s["model_key"]),
            )
        ],
    }


def write_collections(con, out_dir: Path, snapshot_meta: dict) -> Path:
    """collections.json — the collection registry sidecar (collections-spec
    curated entries from `collections_curated.yaml` plus one
    auto-generated stub per observed raw key that no curated entry absorbs.
    Stubs keep the raw `source_name` as display name (a standing decision — internal-
    only in v1; curation is incremental) and carry `kind: "unknown"` (no
    kind-inference heuristics).

    The payload is the bare id→entry mapping the spec fixes — consumers key
    into it directly with a row's `collection_id`.
    """
    from eval_card_backend.sources import collections as collections_src

    curated = collections_src.load_curated()
    panels_map = _load_collection_panels_map(con)
    payload: dict[str, dict] = {}
    for cid, entry in curated.items():
        clean = {
            k: v for k, v in entry.items()
            if not k.startswith("_") and k not in _COLLECTION_INTERNAL_KEYS
        }
        clean["curated"] = True
        if entry.get("model_context_flagships"):
            model_ctx = _build_collection_model_context(con, cid, entry, snapshot_meta)
            if model_ctx is not None:
                clean["model_context"] = model_ctx
        if "footprint" not in clean and cid in panels_map:
            panel_footprint = panels_map[cid].get("footprint")
            if isinstance(panel_footprint, dict):
                clean["footprint"] = panel_footprint
        payload[cid] = clean

    if _table_exists(con, "collection_keys"):
        rows = con.execute(
            """
            SELECT collection_id, MAX(display_source_name), SUM(n_rows)
            FROM collection_keys
            GROUP BY collection_id
            ORDER BY collection_id
            """
        ).fetchall()
        for cid, display_source_name, _n in rows:
            if cid in payload:
                continue
            payload[cid] = {
                "display_name": display_source_name or cid,
                "kind": "unknown",
                "curated": False,
            }

    path = out_dir / "collections.json"
    path.write_text(
        json.dumps(_json_finite(payload), indent=2, sort_keys=True, default=_json_default)
    )
    return path


# ---------------------------------------------------------------------------
# collection_context.json
# ---------------------------------------------------------------------------

# Source orgs held out of the external side on data quality, not on identity.
# vals-ai publishes identical score quadruples across unrelated models and
# ships slice-shaped 0-100 rows for benchmarks it reports at overall grain, so
# its points can't be placed on a comparable axis.
_CONTEXT_EXCLUDED_ORGS = frozenset({"vals-ai"})

# A provenance-unknown point this close to a scaffold-labelled point for the
# same model is treated as a re-report of that entry rather than a second
# measurement.
_CONTEXT_REREPORT_TOL = 0.0005

# A context mark may cover a different task subset from another mark. Coverage
# is therefore emitted as provenance (`n_tasks` versus `official_task_count`),
# not used as an eligibility gate. The published score must still reproduce
# from the exact selected trajectory cell under the collection's declared
# score rule.
CONTEXT_RECOMPUTE_TOL = 1e-9

# Metric kinds whose values can share one accuracy axis with an external
# leaderboard's headline number. The registry's canonical_metrics doesn't
# populate `metric_kind` yet, so the observed per-row kind (the producer's
# layered metric-meta chain) stands in when the dim is NULL.
_ACCURACY_LIKE_METRIC_KINDS = frozenset(
    {"accuracy", "pass_rate", "success_rate", "solve_rate", "exact_match"}
)

# Only the collection score rule G3 knows how to reproduce.
_CONTEXT_AGGREGATE = "task_mean_score"


def write_collection_context(con, out_dir: Path, snapshot_meta: dict, *,
                             strict: bool = False) -> Path | None:
    """collection_context.json — per (collection, benchmark, model) measurement
    context: the collection's own published cells plus every other EEE
    measurement of the same model on the same benchmark, pre-joined on
    `model_aggregation_key`.

    The external side is every source reporting the benchmark, not just its
    maintainer: an agent scaffold is per-point metadata (often unrecorded, and
    a name alone doesn't pin a configuration), so a point without one is still
    a measurement. Sources are held out only on data quality
    (`_CONTEXT_EXCLUDED_ORGS`).

    Emitted from the Stage J sidecar phase rather than Stage I so the
    external values can reuse `eval_results_view`'s computed
    `scale_conversion` for their (composite, benchmark) group instead of
    re-deriving the group-suspect detection.

    Three routes build entries, and each fails closed:

    - trajectory: a curated collection with `has_trajectories`, on a
      benchmark it declares the `task_mean_score` rule for, whose registry
      benchmark entity carries `official_task_count` (shown as coverage
      context). Its marks are recomputed from the released attempts.
    - same_model: a `context_benchmarks` entry with `context_mode:
      same_model`, for a collection without trajectories. Its mark is the
      collection's own headline row on the context metric, and
      `official_task_count` comes from that config entry. Same shape as the
      trajectory route; see `_context_same_model_entry`.
    - population: a `context_benchmarks` entry with `context_mode:
      population`, comparing other models; its own shape, see
      `_context_population_entry`.

    A same_model benchmark declared in the curated file always yields an
    entry or a WARNING naming the reason; with `strict` (a full run, as the
    curated-entry guards are strict) the reason raises instead. A config
    subset can legitimately lack the rows, so it only warns.

    Returns None (no file) when nothing clears the gates; a file left in
    `out_dir` by an earlier run is then removed.

    Shape of the trajectory and same_model routes —
    `{collection_id: {benchmark_key: {…}}}` where each entry is::

        harvested_at            snapshot id the external side was read at
        metric_id               the canonical metric every mark is on
        official_task_count     curated benchmark size
        context_sources         [{id, display_name}] of the contributing
                                composites, ordered by id
        context_source_display  those display names joined, caption-ready
        models_without_context  display names that cleared the gates but
                                have no external measurement
        models_without_assisted [{display_name, n_tasks}] for rendered models
                                with no assisted mark: n_tasks null when the
                                collection ran no assisted cell, else the cell
                                that missed an integrity gate
        models                  {model_aggregation_key: {display_name, score,
                                score_se, n_tasks, attempts_min,
                                attempts_max, protocol_condition,
                                assisted: {score, score_se, n_tasks,
                                protocol_condition} | null,
                                external: [{scaffold, source, score,
                                score_se, run_date, retrieved_at}]}}
    """
    from eval_card_backend.sources import collections as collections_src

    path = out_dir / "collection_context.json"
    path.unlink(missing_ok=True)
    has_same_model_tables = all(
        _table_exists(con, t)
        for t in (
            "fact_results",
            "eval_results_view",
            "collection_trajectories_raw",
            "benchmarks",
            "benchmark_catalog",
            "canonical_metrics",
        )
    ) and _column_exists(con, "fact_results", "agent_scaffold_raw")
    has_headline_tables = all(
        _table_exists(con, t)
        for t in (
            "fact_results",
            "fact_headline",
            "eval_results_view",
            "benchmark_catalog",
            "canonical_metrics",
        )
    )

    payload: dict[str, dict] = {}
    curated = collections_src.load_curated()
    panels_map = _load_collection_panels_map(con)
    for collection_id in sorted(curated):
        entry = curated[collection_id]
        if entry.get("has_trajectories") and has_same_model_tables:
            for bench in _context_collection_benchmarks(con, collection_id):
                built = _context_benchmark_entry(
                    con, collection_id, entry, bench, snapshot_meta
                )
                if built is not None:
                    payload.setdefault(collection_id, {})[bench["benchmark_key"]] = built
        context_benchmarks = entry.get("context_benchmarks") or {}
        if isinstance(context_benchmarks, dict):
            for bench_key in sorted(context_benchmarks):
                cfg = context_benchmarks[bench_key]
                if not isinstance(cfg, dict):
                    continue
                if cfg.get("context_mode") == "same_model":
                    try:
                        if not has_headline_tables:
                            raise _ContextSkipped(
                                "the headline and view tables are not on the "
                                "connection"
                            )
                        built = _context_same_model_entry(
                            con, collection_id, bench_key, cfg, snapshot_meta
                        )
                    except _ContextSkipped as skipped:
                        message = (
                            f"collection_context(same_model): {collection_id}/"
                            f"{bench_key} is declared but emits no context — "
                            f"{skipped}"
                        )
                        if strict and not isinstance(skipped, _CollectionAbsent):
                            raise RuntimeError(message) from None
                        log.warning("%s", message)
                        continue
                elif (cfg.get("context_mode") == "population"
                        and _table_exists(con, "eval_results_view")):
                    built = _context_population_entry(
                        con,
                        collection_id,
                        bench_key,
                        cfg,
                        panels_map.get(collection_id) or {},
                        snapshot_meta,
                    )
                else:
                    continue
                if built is not None:
                    payload.setdefault(collection_id, {})[bench_key] = built

    if not payload:
        return None
    path.write_text(
        json.dumps(_json_finite(payload), indent=2, sort_keys=True, default=_json_default)
    )
    return path


def _context_population_entry(
    con,
    collection_id: str,
    benchmark_key: str,
    cfg: dict,
    collection_panels: dict,
    snapshot_meta: dict,
) -> dict | None:
    """Build a population-mode context block comparing external EEE models on
    `reference_benchmark` against study marks supplied via `panels.json`."""
    ref_bench = cfg.get("reference_benchmark")
    if not isinstance(ref_bench, str) or not ref_bench:
        return None
    ref_metric = cfg.get("reference_metric")
    fallback_metric = cfg.get("reference_metric_fallback")
    candidate_metrics = [m for m in (ref_metric, fallback_metric) if m]

    if candidate_metrics:
        ext_rows = con.execute(
            """
            SELECT
                erv.model_key,
                erv.model_info."name" AS display_name,
                erv.score_canonical   AS score,
                erv.score_se_canonical AS score_se,
                erv.lower_is_better,
                erv.composite_slug,
                erv.composite_display_name,
                erv.evaluation_timestamp,
                erv.retrieved_timestamp
            FROM eval_results_view erv
            WHERE erv.benchmark_id = ?
              AND erv.is_headline
              AND erv.score_canonical IS NOT NULL
              AND erv.collection_id IS DISTINCT FROM ?
              AND (erv.metric_id_effective IN (SELECT UNNEST(?))
                   OR erv.metric_id IN (SELECT UNNEST(?)))
            ORDER BY erv.model_key, erv.composite_slug
            """,
            [ref_bench, collection_id, candidate_metrics, candidate_metrics],
        ).fetchall()
    else:
        ext_rows = con.execute(
            """
            SELECT
                erv.model_key,
                erv.model_info."name" AS display_name,
                erv.score_canonical   AS score,
                erv.score_se_canonical AS score_se,
                erv.lower_is_better,
                erv.composite_slug,
                erv.composite_display_name,
                erv.evaluation_timestamp,
                erv.retrieved_timestamp
            FROM eval_results_view erv
            WHERE erv.benchmark_id = ?
              AND erv.is_headline
              AND erv.score_canonical IS NOT NULL
              AND erv.collection_id IS DISTINCT FROM ?
            ORDER BY erv.model_key, erv.composite_slug
            """,
            [ref_bench, collection_id],
        ).fetchall()
    if not ext_rows:
        return None

    directions = {r[4] for r in ext_rows if r[4] is not None}
    if len(directions) != 1:
        log.warning(
            "collection_context(population): %s/%s external rows lack a single "
            "lower_is_better direction (%s); skipping",
            collection_id, benchmark_key, sorted(directions),
        )
        return None
    lower_is_better = next(iter(directions))
    if cfg.get("require_lower_is_better") and not lower_is_better:
        log.warning(
            "collection_context(population): %s/%s requires lower_is_better=true "
            "on reference benchmark %s, saw %r; skipping",
            collection_id, benchmark_key, ref_bench, lower_is_better,
        )
        return None

    sources_seen: dict[str, str] = {}
    external_models: list[dict] = []
    for mk, dname, score, se, _lib, comp_slug, comp_name, run_ts, ret_ts in ext_rows:
        if comp_slug:
            sources_seen[comp_slug] = comp_name or comp_slug
        external_models.append({
            "model_key": mk,
            "display_name": dname or mk,
            "score": round(float(score), 6),
            "score_se": None if se is None else round(float(se), 6),
            "source": comp_name or comp_slug,
            "run_date": str(run_ts)[:10] if run_ts is not None else None,
            "retrieved_at": str(ret_ts)[:10] if ret_ts is not None else None,
        })

    context_sources = [
        {"id": cid, "display_name": name}
        for cid, name in sorted(sources_seen.items())
    ]

    panels_key = cfg.get("panels_key")
    study_block = (
        collection_panels.get(panels_key)
        if isinstance(panels_key, str) and isinstance(collection_panels, dict)
        else None
    )
    if not isinstance(study_block, dict):
        study_block = {}

    def _annotate_population_mark(mark: object) -> object:
        if not isinstance(mark, dict):
            return mark
        out = dict(mark)
        if "filter_corrupted" not in out:
            api_filter_n = out.get("api_filter_n")
            n_episodes = out.get("n_episodes")
            if (
                isinstance(api_filter_n, (int, float))
                and isinstance(n_episodes, (int, float))
                and n_episodes > 0
                and api_filter_n / n_episodes >= 0.5
            ):
                out["filter_corrupted"] = True
                if not out.get("filter_note"):
                    pct = round(100 * api_filter_n / n_episodes)
                    out["filter_note"] = (
                        f"{int(api_filter_n)}/{int(n_episodes)} episodes ({pct}%) "
                        "stopped by provider API content_filter"
                    )
        return out

    study_models = [
        _annotate_population_mark(m)
        for m in (study_block.get("overall") or study_block.get("models") or [])
    ]
    study_cats_raw = study_block.get("categories") or {}
    study_cats: dict[str, dict] = {}
    if isinstance(study_cats_raw, dict):
        for k, v in study_cats_raw.items():
            study_cats[str(k).lower()] = v if isinstance(v, dict) else {"study_marks": v}
    elif isinstance(study_cats_raw, list):
        for item in study_cats_raw:
            if isinstance(item, dict) and item.get("category"):
                study_cats[str(item["category"]).lower()] = item

    category_ranges: list[dict] = []
    cat_prefix = cfg.get("category_prefix")
    if isinstance(cat_prefix, str) and cat_prefix:
        cat_rows = con.execute(
            """
            SELECT
                erv.benchmark_id,
                erv.model_key,
                erv.model_info."name" AS display_name,
                erv.score_canonical   AS score
            FROM eval_results_view erv
            WHERE erv.benchmark_id LIKE ?
              AND erv.benchmark_id <> ?
              AND erv.is_headline
              AND erv.score_canonical IS NOT NULL
              AND erv.collection_id IS DISTINCT FROM ?
              AND (
                  erv.metric_id_effective IN (SELECT UNNEST(?))
                  OR erv.metric_id LIKE '%_avg_scores'
              )
            ORDER BY erv.benchmark_id, erv.model_key
            """,
            [f"{cat_prefix}%", benchmark_key, collection_id, candidate_metrics or [""]],
        ).fetchall()
        by_cat: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        for bid, mk, dname, score in cat_rows:
            by_cat[bid].append((mk, dname or mk, float(score)))
        for bid in sorted(by_cat):
            pts = by_cat[bid]
            slug_part = bid[len(cat_prefix):]
            cat_label = slug_part.replace("-", " ").title()
            study_cat = (
                study_cats.get(slug_part.lower())
                or study_cats.get(cat_label.lower())
                or study_cats.get(bid.lower())
                or {}
            )
            scores = [s for _, _, s in pts]
            category_ranges.append({
                "category": study_cat.get("category") or cat_label,
                "benchmark_id": bid,
                "n_items": study_cat.get("n_items"),
                "external_min": round(min(scores), 6),
                "external_max": round(max(scores), 6),
                "external_models": [
                    {"model_key": mk, "display_name": dname, "score": round(s, 6)}
                    for mk, dname, s in pts
                ],
                "study_marks": [
                    _annotate_population_mark(m)
                    for m in (
                        study_cat.get("study_marks") or study_cat.get("models") or []
                    )
                ],
            })

    return {
        "comparison_mode": "population",
        "harvested_at": snapshot_meta["snapshot_id"],
        "reference_benchmark": ref_bench,
        "official_task_count": cfg.get("official_task_count"),
        "lower_is_better": bool(lower_is_better),
        "context_sources": context_sources,
        "context_source_display": ", ".join(s["display_name"] for s in context_sources),
        "protocol_differences": list(cfg.get("protocol_differences") or []),
        "external_models": external_models,
        "study_models": study_models,
        "category_ranges": category_ranges,
    }


# ---------------------------------------------------------------------------
# collection_panels.json
# ---------------------------------------------------------------------------


def write_collection_panels(
    con, out_dir: Path, snapshot_meta: dict
) -> Path | None:
    """collection_panels.json — consolidated versioned pass-through of the
    pre-aggregated panels each loaded collection supplies: an extract's
    `panels.json`, or the committed file a `datastore_source` entry names.

    Unlinks any stale file and returns None when no collection supplied panels.
    """
    path = out_dir / "collection_panels.json"
    path.unlink(missing_ok=True)
    panels_map = _load_collection_panels_map(con)
    if not panels_map:
        return None
    payload = {
        "schema_version": 1,
        "snapshot_id": snapshot_meta["snapshot_id"],
        "harvested_at": snapshot_meta["snapshot_id"],
        "panels": panels_map,
    }
    path.write_text(
        json.dumps(_json_finite(payload), indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
    return path


def _column_exists(con, table: str, column: str) -> bool:
    rows = con.execute(
        "SELECT 1 FROM information_schema.columns "
        "WHERE table_name = ? AND column_name = ?",
        [table, column],
    ).fetchall()
    return bool(rows)


def _context_collection_benchmarks(con, collection_id: str) -> list[dict]:
    """The benchmarks this collection reports on, with the composites it
    reports them under and the EEE source_configs behind them (the key
    `score_semantics` is written against)."""
    rows = con.execute(
        """
        SELECT benchmark_key,
               ARRAY_AGG(DISTINCT composite_slug ORDER BY composite_slug)
                   FILTER (WHERE composite_slug IS NOT NULL) AS composites,
               ARRAY_AGG(DISTINCT source_config ORDER BY source_config)
                   FILTER (WHERE source_config IS NOT NULL)  AS configs
        FROM fact_results
        WHERE collection_id = ? AND benchmark_key IS NOT NULL
        GROUP BY 1
        ORDER BY 1
        """,
        [collection_id],
    ).fetchall()
    return [
        {"benchmark_key": r[0], "composites": list(r[1] or []),
         "configs": list(r[2] or [])}
        for r in rows
    ]


def _context_official_task_count(con, benchmark_key: str) -> int | None:
    """`official_task_count` off the benchmark dimension's `registry_metadata`
    passthrough — the G2 denominator. None when the registry entity doesn't
    carry it, which closes the benchmark's gate."""
    row = con.execute(
        """
        SELECT TRY_CAST(json_extract_string(registry_metadata,
                                            '$.official_task_count') AS INTEGER)
        FROM benchmarks
        WHERE benchmark_id = ? AND registry_metadata IS NOT NULL
        ORDER BY composite_slug
        LIMIT 1
        """,
        [benchmark_key],
    ).fetchone()
    return row[0] if row else None


def _context_metric(con, benchmark_key: str,
                    kind_from_collection: str | None = None) -> str | None:
    """The registry `preferred_metric_id` for the benchmark, when its kind is
    accuracy-like and its bounds are a sane [0, 1]. None otherwise — the
    context strip has no axis to place external points on.

    `kind_from_collection` scopes the observed-kind fallback to that
    collection's own rows, so the kind is what the subject's record says it
    measured. Across every source the most common kind can be a converter's
    generic label instead: on the full corpus `hle`/`accuracy` reads
    `benchmark_score` (Artificial Analysis and LLM Stats, 1,392 rows) over
    `accuracy` (250 rows), though all of them report the same [0, 1]
    fraction of questions answered correctly."""
    row = con.execute(
        """
        SELECT cb.preferred_metric_id, cm.metric_kind,
               cm.min_score, cm.max_score, cm.lower_is_better
        FROM benchmark_catalog cb
        LEFT JOIN canonical_metrics cm ON cm.id = cb.preferred_metric_id
        WHERE cb.id = ?
        """,
        [benchmark_key],
    ).fetchone()
    if row is None or row[0] is None:
        return None
    metric_id, kind, min_score, max_score, lower_is_better = row
    if kind is None:
        scope = "" if kind_from_collection is None else "AND collection_id = ?"
        kind = con.execute(
            f"""
            SELECT metric_kind FROM fact_results
            WHERE benchmark_key = ? AND metric_key = ? AND metric_kind IS NOT NULL
              {scope}
            GROUP BY 1
            ORDER BY count(*) DESC, metric_kind
            LIMIT 1
            """,
            [benchmark_key, metric_id,
             *([] if kind_from_collection is None else [kind_from_collection])],
        ).fetchone()
        kind = kind[0] if kind else None
    if kind not in _ACCURACY_LIKE_METRIC_KINDS:
        return None
    if min_score != 0 or max_score != 1 or lower_is_better:
        return None
    return metric_id


def _context_scale_is_usable(con, composite_slug: str, benchmark_key: str,
                             metric_id: str) -> bool:
    """Whether one (composite, benchmark, metric) group's headline rows sit on
    a single usable canonical scale. False when the group is
    `flagged`/`no_bounds`, unclassified, or classified inconsistently — all
    cases where the external values can't be placed on the canonical scale, so
    the source is dropped.

    Nothing is rescaled here: Stage D writes `score_canonical` and
    `score_se_canonical` per row, and the caller reads those. This is only the
    gate, so it must look at exactly the rows the caller keeps — the HEADLINE
    rows. A losing judge condition carrying a different conversion class would
    otherwise read as inconsistent and drop an entirely valid source.

    Keyed on the effective metric id: an aggregator whose metric renames onto
    the canonical one reports its own raw label, so keying on the raw id finds
    nothing and silently drops the source. Dropping the metric predicate
    altogether is not the answer either — a composite whose other metric
    carries a different scale would then read as inconsistent and be dropped
    (`scale-seal-hle`/`hle`: accuracy is div100, calibration-error is none).
    """
    kinds = [
        r[0] for r in con.execute(
            """
            SELECT DISTINCT scale_conversion
            FROM eval_results_view
            WHERE composite_slug = ? AND benchmark_id = ?
              AND metric_id_effective = ?
              AND is_headline
              AND scale_conversion IS NOT NULL
            ORDER BY 1
            """,
            [composite_slug, benchmark_key, metric_id],
        ).fetchall()
    ]
    usable = [k for k in kinds if k not in ("flagged", "no_bounds")]
    if len(usable) != 1:
        log.warning(
            "collection_context: %s/%s/%s has no single usable Stage J scale "
            "conversion (saw %s); dropping the source",
            composite_slug, benchmark_key, metric_id, kinds or ["<none>"],
        )
        return False
    if usable[0] not in ("none", "div100", "mul100", "curated"):
        log.warning(
            "collection_context: unknown scale_conversion %r on %s/%s/%s; "
            "dropping the source", usable[0], composite_slug, benchmark_key,
            metric_id,
        )
        return False
    return True


def _context_external_points(con, *, collection_id: str, benchmark_key: str,
                             metric_id: str
                             ) -> tuple[list[dict], dict[str, list[dict]]]:
    """Every other EEE measurement of this benchmark, grouped under the
    `model_aggregation_key` they join the collection's models on.

    The source set is derived, not curated: every composite reporting this
    benchmark, minus the collection's own rows and minus the quality holdouts
    in `_CONTEXT_EXCLUDED_ORGS`. The holdout is applied when selecting sources
    AND again per row, because a composite can span orgs (`reward-bench`
    carries both allenai and writer) and a shared slug would otherwise carry a
    held-out org's rows in on a clean org's ticket. Sources are matched on
    `metric_key_effective` so an aggregator whose raw metric folds into the
    canonical one still participates.

    Currency is per (composite, model, scaffold-or-NULL): the latest row for
    each key wins, with NO expiry. These are dated measurements, not a live
    listing, so an entry a board has since delisted stays with the date it was
    last seen (`retrieved_at`) beside the date it was run (`run_date`).
    A stamp that won't parse sorts oldest rather than aborting the bake: it
    never wins the latest slot, and never displaces a row that does parse.
    """
    sources = [
        r[0] for r in con.execute(
            """
            SELECT DISTINCT composite_slug
            FROM fact_results
            WHERE benchmark_key = ?
              AND metric_key_effective = ?
              AND collection_id IS DISTINCT FROM ?
              AND org_id NOT IN (SELECT UNNEST(?))
              AND composite_slug IS NOT NULL
            ORDER BY 1
            """,
            [benchmark_key, metric_id, collection_id,
             sorted(_CONTEXT_EXCLUDED_ORGS)],
        ).fetchall()
    ]

    kept: list[dict] = []
    by_model: dict[str, list[dict]] = defaultdict(list)
    display_names = _context_composite_display_names(con, sources)
    for composite_slug in sources:
        if not _context_scale_is_usable(
            con, composite_slug, benchmark_key, metric_id
        ):
            continue
        rows = con.execute(
            """
            WITH keyed AS (
                SELECT f.model_aggregation_key AS model,
                       f.agent_scaffold_raw    AS scaffold,
                       f.score_canonical       AS score,
                       -- the row's own canonical uncertainty; a source-wide
                       -- multiplier would misconvert a mixed-class group
                       f.score_se_canonical    AS score_se,
                       f.evaluation_timestamp  AS run_date,
                       TRY_CAST(f.retrieved_timestamp AS DOUBLE) AS ts,
                       MAX(TRY_CAST(f.retrieved_timestamp AS DOUBLE)) OVER (
                           PARTITION BY f.model_aggregation_key,
                                        f.agent_scaffold_raw
                       ) AS key_latest_ts
                FROM fact_results f
                -- Headline rows only: a benchmark measured under several
                -- judge conditions would otherwise offer the same (model,
                -- scaffold) key two scores and trip the ambiguity guard.
                WHERE f.fact_id IN (SELECT fact_id FROM fact_headline
                                    WHERE is_headline)
                  AND f.composite_slug = ? AND f.benchmark_key = ?
                  AND f.metric_key_effective = ?
                  AND f.score_canonical IS NOT NULL
                  AND f.model_aggregation_key IS NOT NULL
                  AND f.org_id NOT IN (SELECT UNNEST(?))
            )
            SELECT model, scaffold, score,
                   MIN(score_se) AS score_se,
                   -- Over the raw strings, before `_context_run_date`: within
                   -- one shape this is the earliest stamp (dates and ISO
                   -- stamps sort by time, epoch seconds all have ten integer
                   -- digits). A key mixing shapes takes the epoch stamp,
                   -- which sorts before any year; none in the corpus does.
                   MIN(run_date) AS run_date,
                   MAX(ts)       AS retrieved_ts
            FROM keyed
            -- MAX() skips unparseable stamps, so a key with any parseable row
            -- keeps only those; a key with none keeps its NULL-stamped rows
            -- rather than vanishing.
            WHERE ts IS NOT DISTINCT FROM key_latest_ts
            GROUP BY 1, 2, 3
            ORDER BY 1, 2, 3
            """,
            [composite_slug, benchmark_key, metric_id,
             sorted(_CONTEXT_EXCLUDED_ORGS)],
        ).fetchall()
        if not rows:
            continue
        # A source can list one (model, scaffold) more than once: separate
        # submissions are separate measurements, so every distinct score at
        # the key's latest harvest is kept as its own point.
        kept.append({
            "id": composite_slug,
            "display_name": display_names.get(composite_slug, composite_slug),
        })
        for (model_key, scaffold, score, score_se, run_date,
                retrieved_ts) in rows:
            if not 0.0 <= score <= 1.0:
                raise RuntimeError(
                    f"collection_context: {composite_slug}/{benchmark_key} "
                    f"external point {model_key}/{scaffold} converts to "
                    f"{score!r}, outside [0, 1]"
                )
            by_model[model_key].append({
                "scaffold": scaffold,
                "source": display_names.get(composite_slug, composite_slug),
                "score": round(score, 6),
                "score_se": (
                    None if score_se is None else round(score_se, 6)
                ),
                "run_date": _context_run_date(run_date),
                "retrieved_at": _context_retrieved_date(retrieved_ts),
            })

    for model_key, points in by_model.items():
        by_model[model_key] = _context_drop_rereports(model_key, points)
    return sorted(kept, key=lambda s: s["id"]), dict(by_model)


def _context_retrieved_date(retrieved_ts) -> str | None:
    """Calendar date of a harvest stamp, so the payload carries when a point
    was last seen listed without leaking the raw epoch."""
    if retrieved_ts is None:
        return None
    return datetime.fromtimestamp(
        float(retrieved_ts), tz=timezone.utc
    ).date().isoformat()


# An `evaluation_timestamp` that is a bare number is read as epoch seconds
# only inside [1e9, 2e9) (2001-09-09 to 2033-05-18). Every numeric stamp in
# the corpus sits in [1.687e9, 1.796e9], so none is milliseconds; one outside
# the window has no unit to read it by.
_RUN_DATE_EPOCH_SECONDS = (1e9, 2e9)
_RUN_DATE_NUMBER_RE = re.compile(r"\d+(\.\d+)?")
_RUN_DATE_PREFIX_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _context_run_date(run_date) -> str | None:
    """Calendar date of a source's stated run time, as the payload shows it.

    Epoch seconds become their UTC date. A stamp opening with `YYYY-MM-DD`
    keeps that date as written, whatever time or offset follows. Anything
    else (`YYYY-MM`, a number outside the seconds window) passes through
    unchanged: a coarser or unreadable stamp is still what the source said.
    """
    if run_date is None:
        return None
    text = str(run_date)
    if _RUN_DATE_NUMBER_RE.fullmatch(text):
        value = float(text)
        lo, hi = _RUN_DATE_EPOCH_SECONDS
        if lo <= value < hi:
            return datetime.fromtimestamp(value, tz=timezone.utc).date().isoformat()
        return text
    prefix = _RUN_DATE_PREFIX_RE.match(text)
    return prefix.group(0) if prefix else text


def _context_drop_rereports(model_key: str, points: list[dict]) -> list[dict]:
    """Drop provenance-unknown points that coincide with a scaffold-labelled
    point for the same model: an aggregator restating a board entry is one
    measurement reported twice, not two measurements."""
    labelled = [p["score"] for p in points if p["scaffold"] is not None]
    kept: list[dict] = []
    for point in points:
        if point["scaffold"] is None and any(
            abs(point["score"] - score) <= _CONTEXT_REREPORT_TOL
            for score in labelled
        ):
            log.info(
                "collection_context: dropping %s point for %s at %.6f — "
                "matches a scaffold-labelled point within %.4f (re-report)",
                point["source"], model_key, point["score"],
                _CONTEXT_REREPORT_TOL,
            )
            continue
        kept.append(point)
    kept.sort(key=lambda p: (-p["score"], p["scaffold"] or ""))
    return kept


def _context_composite_display_names(con, composites: list[str]) -> dict[str, str]:
    if not composites or not _table_exists(con, "composites"):
        return {}
    rows = con.execute(
        "SELECT composite_slug, composite_display_name FROM composites "
        "WHERE composite_slug IN (SELECT UNNEST(?))",
        [composites],
    ).fetchall()
    return {r[0]: r[1] for r in rows if r[1]}


def _context_conditions(con, *, collection_id: str, benchmark_key: str,
                        metric_id: str, feedback: str = "none") -> list[dict]:
    """One row per (model, protocol condition) on one feedback arm that the
    collection released trajectories for, already joined to the published fact
    row. Ordered so the caller's first row per model is its fullest cell.

    `unknown`-feedback arms are never selected: an arm we couldn't determine
    must not stand in for a known-clean run. The assisted companion reuses this
    with `feedback="answer_feedback"` so both marks are picked the same way.

    Matched on `metric_key_effective` for the same reason the external side is:
    a collection whose raw key folds into the canonical one would otherwise
    return no rows and surface as the model-bridge error below, blaming the
    dated↔undated join for a metric-key mismatch.
    """
    rows = con.execute(
        """
        SELECT f.model_aggregation_key,
               t.protocol_condition,
               COUNT(DISTINCT t.task_id)                        AS n_tasks,
               COUNT(*)                                         AS n_traj,
               ARRAY_AGG(DISTINCT f.score)                      AS published_scores,
               ARRAY_AGG(DISTINCT f.score_se)                   AS published_ses,
               ARRAY_AGG(DISTINCT t.model_raw ORDER BY t.model_raw) AS model_raws,
               ARRAY_AGG(DISTINCT t.benchmark_raw ORDER BY t.benchmark_raw) AS configs
        FROM collection_trajectories_raw t
        JOIN fact_results f
          ON f.collection_id      = t.collection_id
         AND f.model_raw          = t.model_raw
         AND f.source_config      = t.benchmark_raw
         AND f.protocol_condition = t.protocol_condition
        WHERE t.collection_id = ?
          AND f.benchmark_key = ?
          AND f.metric_key_effective = ?
          AND json_extract_string(t.protocol_condition, '$.feedback') = ?
        GROUP BY 1, 2
        ORDER BY 1, n_tasks DESC, n_traj DESC, 2
        """,
        [collection_id, benchmark_key, metric_id, feedback],
    ).fetchall()
    return [
        {"model_key": r[0], "protocol_condition": r[1], "n_tasks": r[2],
         "n_traj": r[3], "published_scores": list(r[4] or []),
         "published_ses": list(r[5] or []),
         "model_raws": list(r[6] or []), "configs": list(r[7] or [])}
        for r in rows
    ]


def _context_trajectory_pool(con, *, collection_id: str, model_raws: list[str],
                             configs: list[str], protocol_condition: str
                             ) -> list[tuple[str, float, bool]]:
    rows = con.execute(
        """
        SELECT task_id, score, COALESCE(is_correct, score > 0)
        FROM collection_trajectories_raw
        WHERE collection_id = ?
          AND model_raw IN (SELECT UNNEST(?))
          AND benchmark_raw IN (SELECT UNNEST(?))
          AND protocol_condition = ?
          AND score IS NOT NULL
        """,
        [collection_id, model_raws, configs, protocol_condition],
    ).fetchall()
    return [(r[0], float(r[1]), bool(r[2])) for r in rows]


def _task_mean(values_by_task: dict[str, list[float]]) -> float:
    per_task = [sum(v) / len(v) for v in values_by_task.values()]
    return sum(per_task) / len(per_task)


def _context_cell_pool(con, *, collection_id: str, cond: dict
                       ) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """One cell's released attempts, bucketed per task as raw scores and as
    is_correct outcomes."""
    pool = _context_trajectory_pool(
        con, collection_id=collection_id, model_raws=cond["model_raws"],
        configs=cond["configs"], protocol_condition=cond["protocol_condition"],
    )
    scores_by_task: dict[str, list[float]] = defaultdict(list)
    correct_by_task: dict[str, list[float]] = defaultdict(list)
    for task_id, score, is_correct in pool:
        scores_by_task[task_id].append(score)
        correct_by_task[task_id].append(1.0 if is_correct else 0.0)
    return scores_by_task, correct_by_task


def _context_cell_failure(
    cond: dict, cells: tuple[dict, dict]
) -> tuple[int, str] | None:
    """`(log level, reason)` for why this cell can't be rendered, or None when
    it clears every integrity gate. Shared by the no-feedback pick and the
    assisted companion so the two marks are held to the same standard.

    Selection gates log as info (a thin cell is expected); a G3 miss logs as a
    warning, because a published score that won't reproduce from its own
    released attempts is an integrity signal, not a coverage fact.
    """
    if len(cond["published_scores"]) != 1:
        return logging.INFO, (
            f"its fullest condition maps to "
            f"{len(cond['published_scores'])} published scores"
        )
    scores_by_task, _correct_by_task = cells
    if not scores_by_task:
        return logging.INFO, "no released trajectories for the cell"
    published = float(cond["published_scores"][0])
    recomputed = _task_mean(scores_by_task)
    if abs(recomputed - published) >= CONTEXT_RECOMPUTE_TOL:
        return logging.WARNING, (
            f"G3 recompute {recomputed:.12f} vs published {published:.12f}"
        )
    return None


def _context_published_se(cond: dict, model_key: str) -> float | None:
    """The cell's published standard error. None when the source published
    none, or when the cell maps to more than one — the plot draws this as the
    study's own error bar and must not invent a value."""
    ses = [se for se in cond["published_ses"] if se is not None]
    if len(ses) > 1:
        log.info(
            "collection_context: %s carries %d distinct published SEs %s for "
            "one cell; emitting null", model_key, len(ses), sorted(ses),
        )
        return None
    return round(float(ses[0]), 6) if ses else None


def _context_display_names(con, model_keys: list[str]) -> dict[str, str]:
    if not model_keys or not _table_exists(con, "models_view"):
        return {}
    rows = con.execute(
        "SELECT model_key, model_name FROM models_view "
        "WHERE model_key IN (SELECT UNNEST(?))",
        [model_keys],
    ).fetchall()
    return {r[0]: r[1] for r in rows if r[1]}


def _context_view_conditions(con, *, composites: list[str], benchmark_key: str,
                             metric_id: str, model_key: str) -> set[str]:
    """The view's protocol strings for one model, keyed on
    `metric_id_effective` to stay consistent with how the cells were selected —
    keying on the raw id would fail the byte-identity guard below for a
    collection whose metric folds into the canonical one."""
    rows = con.execute(
        """
        SELECT DISTINCT protocol_condition
        FROM eval_results_view
        WHERE composite_slug IN (SELECT UNNEST(?))
          AND benchmark_id = ? AND metric_id_effective = ? AND model_key = ?
        """,
        [composites, benchmark_key, metric_id, model_key],
    ).fetchall()
    return {r[0] for r in rows if r[0] is not None}


def _context_benchmark_entry(con, collection_id: str, entry: dict, bench: dict,
                             snapshot_meta: dict) -> dict | None:
    """Assemble one benchmark's context block, or None when a gate closes."""
    benchmark_key = bench["benchmark_key"]
    semantics = entry.get("score_semantics") or {}
    aggregates = {
        (semantics.get(cfg) or {}).get("aggregate") for cfg in bench["configs"]
    }
    if aggregates != {_CONTEXT_AGGREGATE}:
        return None

    official_task_count = _context_official_task_count(con, benchmark_key)
    if official_task_count is None:
        n_external = con.execute(
            "SELECT count(*) FROM fact_results WHERE benchmark_key = ? "
            "AND collection_id IS DISTINCT FROM ?",
            [benchmark_key, collection_id],
        ).fetchone()[0]
        if n_external:
            log.warning(
                "collection_context: %s reports %s and %d external rows "
                "exist, but the registry benchmark entity is missing "
                "official_task_count — no context emitted",
                collection_id, benchmark_key, n_external,
            )
        return None

    metric_id = _context_metric(con, benchmark_key)
    if metric_id is None:
        return None

    context_sources, external = _context_external_points(
        con, collection_id=collection_id, benchmark_key=benchmark_key,
        metric_id=metric_id,
    )
    if not external:
        return None

    chosen: dict[str, dict] = {}
    for cond in _context_conditions(
        con, collection_id=collection_id, benchmark_key=benchmark_key,
        metric_id=metric_id,
    ):
        chosen.setdefault(cond["model_key"], cond)
    assisted_chosen: dict[str, dict] = {}
    for cond in _context_conditions(
        con, collection_id=collection_id, benchmark_key=benchmark_key,
        metric_id=metric_id, feedback="answer_feedback",
    ):
        assisted_chosen.setdefault(cond["model_key"], cond)

    matched = [key for key in chosen if external.get(key)]
    if len(matched) < 2:
        raise RuntimeError(
            f"collection_context: only {len(matched)} of {collection_id}'s "
            f"models on {benchmark_key} matched an external entry — "
            f"model_aggregation_key is the dated↔undated bridge and a "
            f"near-empty join means it broke"
        )

    models: dict[str, dict] = {}
    without_context: list[str] = []
    without_assisted: list[dict] = []
    display_names = _context_display_names(
        con, sorted(set(chosen) | set(external))
    )
    for model_key in sorted(chosen):
        cond = chosen[model_key]
        cells = _context_cell_pool(
            con, collection_id=collection_id, cond=cond,
        )
        failure = _context_cell_failure(cond, cells)
        if failure is not None:
            level, reason = failure
            log.log(
                level, "collection_context: dropping %s/%s/%s — %s",
                collection_id, benchmark_key, model_key, reason,
            )
            continue
        published = float(cond["published_scores"][0])
        correct_by_task = cells[1]

        points = external.get(model_key)
        if not points:
            without_context.append(display_names.get(model_key, model_key))
            continue

        view_conditions = _context_view_conditions(
            con, composites=bench["composites"], benchmark_key=benchmark_key,
            metric_id=metric_id, model_key=model_key,
        )
        if cond["protocol_condition"] not in view_conditions:
            raise RuntimeError(
                f"collection_context: protocol_condition "
                f"{cond['protocol_condition']!r} for {model_key} on "
                f"{benchmark_key} is absent from eval_results_view — the "
                f"sidecar string must be byte-identical to the view's"
            )

        display_name = display_names.get(model_key, model_key)
        attempts = [len(v) for v in correct_by_task.values()]

        # Assisted companion: the same selection and integrity gates on the
        # answer-feedback arm. A cell that misses them is named in
        # `models_without_assisted` rather than silently absent.
        assisted = None
        assisted_cond = assisted_chosen.get(model_key)
        if assisted_cond is None:
            without_assisted.append(
                {"display_name": display_name, "n_tasks": None}
            )
        else:
            assisted_failure = _context_cell_failure(
                assisted_cond,
                _context_cell_pool(
                    con, collection_id=collection_id, cond=assisted_cond,
                ),
            )
            if assisted_failure is not None:
                level, reason = assisted_failure
                log.log(
                    level, "collection_context: no assisted mark for %s/%s/%s "
                    "— %s", collection_id, benchmark_key, model_key, reason,
                )
                without_assisted.append({
                    "display_name": display_name,
                    "n_tasks": assisted_cond["n_tasks"],
                })
            else:
                if assisted_cond["protocol_condition"] not in view_conditions:
                    raise RuntimeError(
                        f"collection_context: assisted protocol_condition "
                        f"{assisted_cond['protocol_condition']!r} for "
                        f"{model_key} on {benchmark_key} is absent from "
                        f"eval_results_view — the sidecar string must be "
                        f"byte-identical to the view's"
                    )
                assisted = {
                    "score": round(float(assisted_cond["published_scores"][0]), 6),
                    "score_se": _context_published_se(assisted_cond, model_key),
                    "n_tasks": assisted_cond["n_tasks"],
                    "protocol_condition": assisted_cond["protocol_condition"],
                }

        models[model_key] = {
            "display_name": display_name,
            "score": round(published, 6),
            "score_se": _context_published_se(cond, model_key),
            "n_tasks": cond["n_tasks"],
            "attempts_min": min(attempts),
            "attempts_max": max(attempts),
            "protocol_condition": cond["protocol_condition"],
            "assisted": assisted,
            "external": points,
        }

    if not models:
        return None
    return {
        "harvested_at": snapshot_meta["snapshot_id"],
        "metric_id": metric_id,
        "official_task_count": official_task_count,
        "context_sources": context_sources,
        # Caption-ready label for the source side, pre-joined so the reader
        # never resolves composite ids itself. Joined in `context_sources`
        # order on the (so far hypothetical) multi-source case.
        "context_source_display": ", ".join(
            s["display_name"] for s in context_sources
        ),
        "models_without_context": sorted(without_context),
        "models_without_assisted": sorted(
            without_assisted, key=lambda m: m["display_name"]
        ),
        "models": models,
    }


class _ContextSkipped(Exception):
    """A declared context that cannot be built; the message is the reason.
    `write_collection_context` warns with it, or raises on a strict run."""


class _CollectionAbsent(_ContextSkipped):
    """The collection has no rows at all in this run. Whether it may be
    absent is the curated-entry guard's decision (Stage D), so this only
    warns, on strict runs too."""


def _context_same_model_entry(con, collection_id: str, benchmark_key: str,
                              cfg: dict, snapshot_meta: dict) -> dict:
    """One benchmark's context block for a collection without trajectories.
    Same shape and external side as the trajectory route. Raises
    `_ContextSkipped` with the reason when a gate closes.

    The collection's mark per model is its headline cell on the page
    (`eval_results_view` with `is_headline`): the number the page ranks.
    Reruns under one condition pool into that one cell (their median), so a
    model with several runs still has one mark. For a cell pooled from more
    than one fact the view carries no SE (a median over runs has no single
    standard error), so the mark then has none either; a one-fact cell
    carries that fact's own published canonical SE. The external side takes
    every other source's headline reading by the same pick.

    Fields only a trajectory pool can fill carry the values the frontend
    reads as not recorded: `attempts_min`/`attempts_max` 0, `assisted` null,
    and `models_without_assisted` empty, since the collection ran no
    feedback arm for a mark to be missing from.
    """
    # A collection with no rows at all is the curated-entry guard's case:
    # it decides whether the collection may be absent from this run.
    if not con.execute(
        "SELECT count(*) FROM fact_results WHERE collection_id = ?",
        [collection_id],
    ).fetchone()[0]:
        raise _CollectionAbsent("the collection has no rows in this run")
    has_rows = con.execute(
        "SELECT count(*) FROM fact_results "
        "WHERE collection_id = ? AND benchmark_key = ?",
        [collection_id, benchmark_key],
    ).fetchone()[0]
    if not has_rows:
        raise _ContextSkipped("the collection has no rows on the benchmark")

    metric_id = _context_metric(
        con, benchmark_key, kind_from_collection=collection_id
    )
    if metric_id is None:
        raise _ContextSkipped(
            "the benchmark has no accuracy-like preferred metric on [0, 1]"
        )

    own_composites = [
        r[0] for r in con.execute(
            """
            SELECT DISTINCT composite_slug FROM fact_results
            WHERE collection_id = ? AND benchmark_key = ?
              AND metric_key_effective = ? AND composite_slug IS NOT NULL
            ORDER BY 1
            """,
            [collection_id, benchmark_key, metric_id],
        ).fetchall()
    ]
    if not own_composites:
        raise _ContextSkipped(
            f"the collection has no rows on the context metric {metric_id}"
        )
    # The subject's scores are held to the scale gate the external side's
    # are.
    unusable = [
        slug for slug in own_composites
        if not _context_scale_is_usable(con, slug, benchmark_key, metric_id)
    ]
    if unusable:
        raise _ContextSkipped(
            f"no single usable scale conversion on {', '.join(unusable)}"
        )

    context_sources, external = _context_external_points(
        con, collection_id=collection_id, benchmark_key=benchmark_key,
        metric_id=metric_id,
    )
    if not external:
        raise _ContextSkipped(
            f"no other source reports {benchmark_key} on {metric_id}"
        )

    # The view's `model_key` is `model_aggregation_key`, the key the
    # external side groups on, so the cells join without re-deriving them.
    cells = con.execute(
        """
        SELECT model_key, score_canonical, score_se_canonical,
               protocol_condition
        FROM eval_results_view
        WHERE collection_id = ? AND benchmark_id = ?
          AND metric_id_effective = ?
          AND is_headline
          AND score_canonical IS NOT NULL
          AND model_key IS NOT NULL
        ORDER BY 1, 2, 3, 4
        """,
        [collection_id, benchmark_key, metric_id],
    ).fetchall()
    by_model: dict[str, list[tuple]] = defaultdict(list)
    for row in cells:
        by_model[row[0]].append(row)
    if not by_model:
        raise _ContextSkipped(
            f"the collection has no scored headline cell on {metric_id}"
        )

    # `n_samples` is the record's typed `uncertainty.num_samples`, the count
    # the published SE is over. The wider `n_items_*` bounds also read
    # `source_data.samples_number`, which a record may state as the dataset
    # total (INESIA's HLE rows: 100 scored, 2,500 stated) and so is not the
    # count this score was computed on. A cell's count is that of its scored
    # headline facts, the ones the view pools into its value, when every one
    # states the same; otherwise 0, which the frontend reads as not counted.
    counts = {
        model_key: (n_distinct, n_null, n_samples)
        for model_key, n_distinct, n_null, n_samples in con.execute(
            """
            SELECT model_aggregation_key,
                   count(DISTINCT n_samples),
                   count(*) FILTER (WHERE n_samples IS NULL),
                   MIN(n_samples)
            FROM fact_results
            WHERE fact_id IN (SELECT fact_id FROM fact_headline
                              WHERE is_headline)
              AND collection_id = ? AND benchmark_key = ?
              AND metric_key_effective = ?
              AND score_canonical IS NOT NULL
              AND model_aggregation_key IS NOT NULL
            GROUP BY 1
            """,
            [collection_id, benchmark_key, metric_id],
        ).fetchall()
    }

    models: dict[str, dict] = {}
    without_context: list[str] = []
    display_names = _context_display_names(con, sorted(by_model))
    for model_key in sorted(by_model):
        model_cells = by_model[model_key]
        # The view heads one cell per composite, model and metric. More than
        # one here means the headline pick broke or the collection reports
        # the benchmark under several composites; either way one mark would
        # be a guess.
        if len(model_cells) != 1:
            raise RuntimeError(
                f"collection_context(same_model): {collection_id}/"
                f"{benchmark_key}/{model_key} has {len(model_cells)} headline "
                f"cells on {metric_id}; expected exactly one (a broken "
                f"headline pick, or the benchmark under several composites), "
                f"so one mark would be a guess"
            )
        _, score, score_se, protocol_condition = model_cells[0]
        if not 0.0 <= score <= 1.0:
            raise RuntimeError(
                f"collection_context(same_model): {collection_id}/"
                f"{benchmark_key}/{model_key} converts to {score!r}, "
                f"outside [0, 1]"
            )
        n_distinct, n_null, n_samples = counts.get(model_key, (0, 0, None))
        display_name = display_names.get(model_key, model_key)
        points = external.get(model_key)
        if not points:
            without_context.append(display_name)
            continue
        models[model_key] = {
            "display_name": display_name,
            "score": round(score, 6),
            "score_se": None if score_se is None else round(score_se, 6),
            "n_tasks": n_samples if n_distinct == 1 and n_null == 0 else 0,
            "attempts_min": 0,
            "attempts_max": 0,
            "protocol_condition": protocol_condition,
            "assisted": None,
            "external": points,
        }

    if not models:
        raise _ContextSkipped(
            "no other source reports any of its models: "
            + ", ".join(sorted(without_context))
        )
    return {
        "harvested_at": snapshot_meta["snapshot_id"],
        "metric_id": metric_id,
        "official_task_count": cfg["official_task_count"],
        "context_sources": context_sources,
        "context_source_display": ", ".join(
            s["display_name"] for s in context_sources
        ),
        "models_without_context": sorted(without_context),
        "models_without_assisted": [],
        "models": models,
    }


# ---------------------------------------------------------------------------
# hierarchy.json
# ---------------------------------------------------------------------------

_FORCE_LAYOUT: dict[str, str] = {
    "hf-open-llm-v2": "composites",
}


def write_hierarchy(con, out_dir: Path, snapshot_meta: dict) -> Path:
    """Family-rooted hierarchy tree.

    The top-level shape is:

      {
        schema_version: "v3.hierarchy.1",
        generated_at, stats,
        families: [{key, display_name, derivedTags, tags, evals_count,
                    constituent_evaluation_ids, provenance_summary,
                    standalone_benchmarks | benchmarks | composites}],
      }

    Each family chooses ONE of three layouts based on its content:
      - `standalone_benchmarks[]`: single-benchmark family.
      - `benchmarks[]` (flat): multiple benchmarks, no composite layer.
      - `composites[].benchmarks[]`: multiple distinct named groupings
        within the family (e.g. HELM's multiple composites; MMLU-Pro's one).

    Bucketing rules:
      - Composite with `family_id` set in canonical_composites lands
        under that family.
      - Composite without `family_id` becomes its own singleton family
        (family.id == composite.id).
    """
    composites = _hierarchy_composites(con)  # rich per-composite records
    family_records = _hierarchy_families(con, composites)

    # Registry-curated families are exempt from dedup/hotfix removal
    curated_ids: frozenset[str] = frozenset()
    if _table_exists(con, "canonical_families"):
        curated_ids = frozenset(
            r[0] for r in con.execute("SELECT id FROM canonical_families").fetchall()
            if r[0]
        )
        hierarchy_dedup.set_curated_families(curated_ids)

    # A benchmark node's key is its benchmark id until the hot fixes re-key
    # the copies they merge; tags are looked up by the id.
    node_benchmark_ids = {
        id(bench): bench.get("benchmark_id") or bench["key"]
        for fam in family_records for bench in _walk_family_benchmarks(fam)
    }

    # Hot fixes (temporary, clearly separated)
    hierarchy_hotfixes.consolidate_air_bench(family_records)
    hierarchy_hotfixes.dedup_vals_ai_aliases(family_records)
    hierarchy_hotfixes.group_same_bench_across_sources(family_records, curated_ids)

    # The dedup passes below hide an echoed copy from the tree, but its family
    # still claims the eval and benchmark_index.json lists it, so the
    # cross-suite index keeps its appearance: readers fold the copy into the
    # benchmark's row only when the index names it. A family the passes drop
    # entirely takes its appearances with it.
    benchmarks_before_dedup = [
        (fam, list(_walk_family_benchmarks(fam))) for fam in family_records
    ]

    # Systematic dedup (permanent pipeline logic). Both passes collapse a pair only
    # when scores agree within 1e-9 on at least 3 shared models; the first also when
    # the two share an evaluation_id. Independent evaluations are preserved.
    hierarchy_dedup.consolidate_dedicated_home_benchmarks(family_records, con)
    hierarchy_dedup.dedup_aggregator_benchmarks(family_records, con)

    # Tag decoration runs after structural changes, before stats
    evalcard_tags.decorate_hierarchy_tags(
        family_records,
        evalcard_tags.benchmark_tags_by_id(con)
        if _table_exists(con, evalcard_tags.BENCHMARK_CATEGORIES_TABLE) else {},
        node_benchmark_ids,
    )

    surviving_families = {id(fam) for fam in family_records}
    benchmark_index = _hierarchy_benchmark_index(con, [
        {"key": fam["key"], "benchmarks": benches}
        for fam, benches in benchmarks_before_dedup
        if id(fam) in surviving_families
    ])
    # Stats count the cleaned tree.
    stats = _hierarchy_tree_stats(con, family_records)

    payload = {
        "schema_version":  "v3.hierarchy.1",
        "generated_at":    snapshot_meta["snapshot_id"],
        "stats":           stats,
        "families":        family_records,
        "benchmark_index": benchmark_index,
    }
    path = out_dir / "hierarchy.json"
    path.write_text(json.dumps(_json_finite(payload), indent=2, default=_json_default))
    return path


def _hierarchy_benchmark_index(con, families: list[dict]) -> list[dict]:
    """Cross-suite lookup. One entry per canonical benchmark that
    surfaces under 2+ distinct families (e.g. AIME under llm-stats AND
    artificial-analysis).

    Each entry:
      {
        key:          canonical benchmark id,
        display_name: benchmark display,
        appearances: [{family_key, benchmark_key, constituent_evaluation_ids,
                       models_count, is_canonical_home}],
      }

    `is_canonical_home` flags the appearance whose family is the
    benchmark's "natural" home (family_key == benchmark_key, i.e. the
    benchmark IS the family root somewhere). Useful for the frontend
    to render the headline link.

    Per-(model, metric) cross-suite aggregates are deferred — that's
    data analysis, not structure.
    """
    from collections import defaultdict

    # Walk every benchmark across every family layout. Each appearance
    # is one (family, benchmark) pair carrying its constituent_evaluation_ids.
    # We also walk slices: a within-benchmark slice whose `key` is itself
    # a canonical benchmark (e.g. `aime-2024` as a slice of `aime`)
    # surfaces as a cross-suite hit when it appears under multiple
    # families' parent benchmarks.
    appearances_by_bench: dict[str, list[dict]] = defaultdict(list)
    for fam in families:
        bench_streams = [
            *(fam.get("standalone_benchmarks") or []),
            *(fam.get("benchmarks") or []),
            *(b for c in (fam.get("composites") or [])
                for b in (c.get("benchmarks") or [])),
        ]
        for b in bench_streams:
            bench_key = b["key"]
            appearances_by_bench[bench_key].append({
                "family_key":        fam["key"],
                "benchmark_key":     bench_key,
                "constituent_evaluation_ids": list(b.get("constituent_evaluation_ids") or []),
                "is_canonical_home": (fam["key"] == bench_key),
            })
            for s in b.get("slices") or []:
                slice_key = s.get("key")
                if not slice_key or slice_key == bench_key:
                    continue
                appearances_by_bench[slice_key].append({
                    "family_key":        fam["key"],
                    "benchmark_key":     bench_key,
                    "constituent_evaluation_ids": list(b.get("constituent_evaluation_ids") or []),
                    "is_canonical_home": False,
                })

    # Look up display names from the benchmarks dim — one canonical id
    # may have inconsistent display_name across composites; pick the
    # one tied to the canonical_home appearance when possible.
    display_lookup: dict[str, str] = {}
    for fam in families:
        for stream_name in ("standalone_benchmarks", "benchmarks"):
            for b in fam.get(stream_name) or []:
                display_lookup.setdefault(b["key"], b.get("display_name") or b["key"])
        for c in fam.get("composites") or []:
            for b in c.get("benchmarks") or []:
                display_lookup.setdefault(b["key"], b.get("display_name") or b["key"])

    out: list[dict] = []
    for bench_key in sorted(appearances_by_bench):
        appearances = appearances_by_bench[bench_key]
        distinct_families = {a["family_key"] for a in appearances}
        if len(distinct_families) < 2:
            continue
        # Filter family-rollup artifacts: a slice appearing under many
        # different parent benchmarks within one family creates an entry
        # with many distinct benchmark_keys. Real cross-family entries
        # have few (a benchmark in 2-3 families shares <= 3 parent keys).
        distinct_bench_keys = {a["benchmark_key"] for a in appearances}
        if len(distinct_bench_keys) > 3:
            continue
        out.append({
            "key":          bench_key,
            "display_name": display_lookup.get(bench_key, bench_key),
            "appearances":  appearances,
        })
    return out


def _hierarchy_families(con, composites: list[dict]) -> list[dict]:
    """Bucket composites by family_id (from canonical_composites + a
    dim-level join), then for each family choose a layout.

    Reads `canonical_families` and `canonical_composites` from the
    DuckDB connection (Stage A loaded them via taxonomy.py). Composites
    without a curated family_id become singleton families.
    """
    from collections import defaultdict

    # --- Pull family / composite curation from registry tables ---
    # `_load_dim` materialises the full _DIM_SCHEMAS shape, so the column is
    # always present (NULL-padded on a registry snapshot that predates it).
    fam_rows = con.execute(
        "SELECT id, display_name, category, tags, "
        "       benchmark_ids, composite_keys, folder_aliases, "
        "       primary_benchmark_key "
        "  FROM canonical_families"
    ).fetchall() if _table_exists(con, "canonical_families") else []
    families_curated: dict[str, dict] = {}
    for r in fam_rows:
        fid, display, cat, tags, bench_ids, comp_keys, folder_aliases, primary = r
        families_curated[fid] = {
            "display_name":    display or fid,
            "category":        (cat or "other"),
            "tags":            _decode_json_list(tags),
            "benchmark_ids":   _decode_json_list(bench_ids),
            "composite_keys":  _decode_json_list(comp_keys),
            "folder_aliases":  _decode_json_list(folder_aliases),
            # The registry's curated headline benchmark (families.yaml
            # `primary_benchmark_key`); consulted by
            # `_mark_family_primary_benchmark` ahead of the local override map.
            "primary_benchmark_key": primary or None,
        }

    comp_rows = con.execute(
        "SELECT id, family_id FROM canonical_composites"
    ).fetchall() if _table_exists(con, "canonical_composites") else []
    composite_to_family: dict[str, str] = {}
    for cid, fid in comp_rows:
        if fid:
            composite_to_family[cid] = fid

    # When `canonical_families.folder_aliases` is populated, treat every
    # composite that carries rows from that folder (source_config) as
    # belonging to the curated family. Keyed on source_config rather than
    # a reconstructed slug because a multi-org config fans out into
    # several partition-suffixed composites which no string transform
    # of the folder name can reach.
    config_to_slugs: dict[str, set[str]] = defaultdict(set)
    fact_cols = {
        r[1] for r in con.execute("PRAGMA table_info('fact_results')").fetchall()
    }
    if {"source_config", "composite_slug"} <= fact_cols:
        for cfg, comp_slug in con.execute(
            "SELECT DISTINCT source_config, composite_slug FROM fact_results "
            "WHERE source_config IS NOT NULL AND composite_slug IS NOT NULL"
        ).fetchall():
            config_to_slugs[cfg].add(comp_slug)

    # Fallback slug reconstruction for folder aliases naming a config
    # absent from this snapshot (historical aliases stay inert but cheap).
    import re as _re
    def _folder_to_composite_slug(folder: str) -> str:
        s = folder.lower()
        s = _re.sub(r"[_\s]+", "-", s)
        s = _re.sub(r"[^a-z0-9-/.]+", "-", s)
        s = _re.sub(r"-+", "-", s).strip("-")
        return s
    for fid, curated in families_curated.items():
        for folder in curated.get("folder_aliases") or []:
            slugs = config_to_slugs.get(folder)
            if slugs:
                for comp_slug in sorted(slugs):
                    composite_to_family.setdefault(comp_slug, fid)
            else:
                composite_to_family.setdefault(_folder_to_composite_slug(folder), fid)

    # --- Bucket composites by family ---
    # Family-slug aliases map a composite's own slug (what we'd emit when no
    # canonical_composites.family_id is curated) onto the canonical family slug.
    # Set in one place so the rename also applies to per-benchmark family_id below.
    family_slug_aliases = {
        "artificial-analysis-llms": "artificial-analysis",
        "caparena-auto":            "caparena",
        "hfopenllm-v2":             "hf-open-llm-v2",
    }

    by_family: dict[str, list[dict]] = defaultdict(list)
    for comp in composites:
        family_id = composite_to_family.get(comp["key"], comp["key"])
        family_id = family_slug_aliases.get(family_id, family_id)
        by_family[family_id].append(comp)

    # Add curated families that have no composites (rare — covers the
    # case of a families.yaml entry whose member benchmarks landed
    # entirely inside composites that *do* have family_id but the
    # curated entry is the parent grouping). Empty buckets are skipped
    # below.
    for fid in families_curated:
        by_family.setdefault(fid, [])

    # --- Build per-family records ---
    out: list[dict] = []
    composite_driven_keys: set[str] = set()  # tracks families built from composites
    for fid in sorted(by_family):
        family_composites = by_family[fid]
        if not family_composites:
            continue
        composite_driven_keys.add(fid)

        curated = families_curated.get(fid)
        # Display name preference: curated > composite display when
        # singleton > family id. Curated wins so HELM family says
        # "HELM" not "HELM Classic" (the first composite alphabetically).
        if curated:
            display_name = curated["display_name"]
            family_tags = curated["tags"]
        else:
            display_name = family_composites[0]["display_name"]
            family_tags = []

        # Roll up benchmarks across all of this family's composites.
        # Each composite record has benchmarks[] already (rich, with
        # slices/metrics/etc).
        all_benchmarks: list[dict] = []
        all_constituent_evaluation_ids: set[str] = set()
        for comp in family_composites:
            for bench in comp.get("benchmarks", []):
                all_benchmarks.append(bench)
                for eid in bench.get("constituent_evaluation_ids", []) or []:
                    all_constituent_evaluation_ids.add(eid)

        # --- Layout selection ---
        # 1. Multi-composite family → composites[] layout (HELM).
        # 2. Single composite + single benchmark → standalone_benchmarks.
        # 3. Single composite, multiple benchmarks → flat benchmarks[].
        # 4. No benchmarks anywhere (curated family with empty composites)
        #    → skip (continue above already filtered empty buckets).
        family_record: dict = {
            "key":              fid,
            "display_name":     display_name,
            "tags":             _merge_family_tags(family_tags, all_benchmarks),
            "evals_count":      sum(int(c.get("evals_count") or 0)
                                    for c in family_composites),
            "constituent_evaluation_ids": sorted(all_constituent_evaluation_ids),
        }

        # Aggregate signal summaries across the family's benchmarks.
        # Reuses the per-composite aggregators which take a list of
        # benchmark records.
        family_record["reproducibility_summary"] = _aggregate_reproducibility(all_benchmarks)
        family_record["provenance_summary"]      = _aggregate_provenance(all_benchmarks)
        family_record["comparability_summary"]   = _aggregate_comparability(all_benchmarks)

        # Mark the headline benchmark within this family. Sets
        # is_primary on each benchmark row across whatever layout the
        # family ends up using.
        _mark_family_primary_benchmark(
            fid, all_benchmarks,
            preferred=(curated or {}).get("primary_benchmark_key"),
        )

        # The primary composite is the one holding the family's curated
        # headline benchmark when the registry names one (apex -> apex-v1),
        # else the first by key; the same choice serves a forced layout.
        preferred_key = (curated or {}).get("primary_benchmark_key")
        primary_comp = next(
            (c for c in sorted(family_composites, key=lambda c: c["key"])
             if preferred_key and any(
                 b.get("key") == preferred_key for b in c.get("benchmarks", []))),
            None,
        ) or sorted(family_composites, key=lambda c: c["key"])[0]
        force = _FORCE_LAYOUT.get(fid)
        if force == "composites" and family_composites:
            for comp in family_composites:
                comp["is_primary"] = (comp["key"] == primary_comp["key"])
            family_record["composites"] = family_composites
        elif len(family_composites) >= 2:
            for comp in family_composites:
                comp["is_primary"] = (comp["key"] == primary_comp["key"])
            family_record["composites"] = family_composites
        elif len(all_benchmarks) == 1:
            family_record["standalone_benchmarks"] = all_benchmarks
        elif len(all_benchmarks) >= 2:
            family_record["benchmarks"] = all_benchmarks
        else:
            # Curated family with no benchmarks materialised — skip.
            # (Defensive; should be filtered by the empty-bucket check.)
            continue

        out.append(family_record)

    # --- Benchmark-driven families ---------------------------------------
    # Some benchmarks claim a `family_id` that no composite is curated to
    # (e.g. judgebench-coding lives under the `wasp` composite but its
    # canonical_benchmark.family_id="judgebench"). The composite-driven
    # bucketing above places such benchmarks under the wrong family and
    # drops the natural one. Surface them here as additional top-level
    # families. Each benchmark appears in BOTH its composite-driven family
    # and its benchmark-driven family — benchmark_index naturally cross-
    # links the two.
    #
    # We only surface a benchmark-driven family when:
    #   (a) the family_id matches a curated `canonical_families` entry, OR
    #   (b) ≥2 distinct benchmarks across composites share the same
    #       family_id and that family_id isn't already a top-level family.
    # Singleton family_ids that just happen to match a benchmark's own
    # canonical_id (the auto-fallback for unset family_ids) don't qualify.
    benchmark_family_groups: dict[str, dict[str, dict]] = defaultdict(dict)
    for fam_record in list(out):
        for bench in _walk_family_benchmarks(fam_record):
            bfid = bench.get("family_id")
            if not bfid or bfid == fam_record["key"]:
                continue
            if bfid in composite_driven_keys:
                continue
            # Skip the auto-fallback case where family_id was defaulted
            # to the benchmark's own canonical_id by
            # `_hierarchy_composite_benchmark`. Those aren't curated
            # family edges; surfacing them here creates singleton
            # noise-families. (A curated family's ROOT also hits this
            # branch — mmlu in [mmlu, mmlu-pro] — and is pulled back in
            # by the curation-driven pass below.)
            if bfid == bench.get("key"):
                continue
            # Dedupe by benchmark_id: the same canonical can live
            # under multiple composites (cross-suite benchmarks like
            # math-500, mmlu, gpqa). We only want one entry per
            # canonical in the benchmark-driven family.
            benchmark_family_groups[bfid].setdefault(bench["key"], bench)

    # Registry-curation-driven families: a `canonical_families` entry can
    # list `benchmark_ids` directly (e.g. cyse2 → [cyse2_interpreter_abuse,
    # cyse2_prompt_injection, cyse2_vulnerability_exploit]). Pull every
    # listed member in by ID match against everything already rendered.
    # This must run even when the walk above already seeded the group:
    # the walk skips a benchmark whose family_id equals its own key, which
    # is exactly a curated family's root (mmlu -> [mmlu, mmlu-pro],
    # superglue -> [superglue, boolq, ...]). Without this pass the root
    # never renders in its own family and `_mark_family_primary_benchmark`
    # falls back to the alphabetically-first member. `setdefault` keeps
    # the walk's entries and dedupes.
    for fid, curated in families_curated.items():
        if fid in composite_driven_keys:
            continue
        member_ids = set(curated.get("benchmark_ids") or [])
        if not member_ids:
            continue
        for fam_record in out:
            for bench in _walk_family_benchmarks(fam_record):
                if bench.get("key") in member_ids:
                    benchmark_family_groups[fid].setdefault(bench["key"], bench)

    # The inner filter (`bfid != bench.get("key")`) already removed the
    # auto-fallback case, so any remaining group is curated. No further
    # gating required.

    import copy as _copy
    for bfid in sorted(benchmark_family_groups):
        # Clone the benchmark dicts so that `_mark_family_primary_benchmark`
        # below — which mutates `is_primary` — doesn't leak the
        # benchmark-driven family's primary choice back into the
        # composite-driven family that originally owns these benchmarks.
        # Without the clone, a benchmark surfaced under both families
        # ends up with `is_primary=True` set from whichever pass ran
        # last, violating the per-family "at most one primary" invariant.
        benches = [_copy.copy(b) for b in benchmark_family_groups[bfid].values()]
        if not benches:
            continue
        # Reset is_primary on the cloned copies — the benchmark-driven
        # family decides its own primary independently of the
        # composite-driven family's choice.
        for b in benches:
            b["is_primary"] = False
        curated = families_curated.get(bfid)
        display = curated["display_name"] if curated else _prettify_family_slug(bfid)
        family_tags = curated["tags"] if curated else []
        all_constituent_evaluation_ids: set[str] = set()
        for b in benches:
            for eid in b.get("constituent_evaluation_ids", []) or []:
                all_constituent_evaluation_ids.add(eid)
        family_record = {
            "key":              bfid,
            "display_name":     display,
            "tags":             _merge_family_tags(family_tags, benches),
            "evals_count":      len(all_constituent_evaluation_ids),
            "constituent_evaluation_ids": sorted(all_constituent_evaluation_ids),
        }
        family_record["reproducibility_summary"] = _aggregate_reproducibility(benches)
        family_record["provenance_summary"]      = _aggregate_provenance(benches)
        family_record["comparability_summary"]   = _aggregate_comparability(benches)
        _mark_family_primary_benchmark(
            bfid, benches, preferred=(curated or {}).get("primary_benchmark_key"),
        )
        if len(benches) == 1:
            family_record["standalone_benchmarks"] = benches
        else:
            family_record["benchmarks"] = benches
        out.append(family_record)

    return out


def _walk_family_benchmarks(family: dict):
    """Yield every benchmark dict in a family record across all three
    layouts (standalone_benchmarks / benchmarks / composites[].benchmarks).
    """
    for layout in ("standalone_benchmarks", "benchmarks"):
        for b in family.get(layout) or []:
            yield b
    for c in family.get("composites") or []:
        for b in c.get("benchmarks") or []:
            yield b


def _prettify_family_slug(slug: str) -> str:
    """Lightweight display fallback when no curated display_name exists."""
    return slug.replace("-", " ").replace("_", " ").title()


def _hierarchy_tree_stats(con, families: list[dict]) -> dict:
    """Recompute stats from the cleaned hierarchy tree.

    `benchmark_count` and `slice_count` are derived from the post-dedup
    tree so they reflect what the consumer actually sees.
    `metric_count` and `metric_rows_scanned` stay DB-sourced — they
    represent the raw data corpus, not the presentation hierarchy.
    """
    benchmark_count = 0
    slice_count = 0
    for fam in families:
        for b in _walk_family_benchmarks(fam):
            benchmark_count += 1
            slice_count += len(b.get("slices") or [])

    row = con.execute(
        """
        SELECT
            (SELECT COUNT(DISTINCT (composite_slug, benchmark_key, metric_key))
                 FROM fact_results
                 WHERE composite_slug IS NOT NULL
                   AND benchmark_key  IS NOT NULL
                   AND metric_key     IS NOT NULL)                    AS metric_count,
            (SELECT COUNT(*) FROM fact_results)                       AS metric_rows_scanned
        """
    ).fetchone()
    # A composite is a named sub-surface grouping inside a multi-composite
    # family (HELM's 7 surfaces, MMMU's 2 modes, hf-open-llm-v2). Only
    # families using the composites[] layout have them; flat/standalone
    # families have none. Count the actual composite entries — NOT a
    # hybrid that also added 1 per flat family (that inflated the stat).
    composite_count = sum(len(f.get("composites") or []) for f in families)
    return {
        "family_count":         len(families),
        "composite_count":      composite_count,
        "benchmark_count":      benchmark_count,
        "slice_count":          slice_count,
        "metric_count":         int(row[0] or 0),
        "metric_rows_scanned":  int(row[1] or 0),
    }


def _table_exists(con, name: str) -> bool:
    """True when a table or view exists on the connection. The
    canonical_families / canonical_composites tables are loaded from
    the registry parquets via taxonomy.py; if a deployment is on an
    old registry snapshot without them, write_hierarchy degrades to
    a no-curation flat output."""
    rows = con.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_name = ?",
        [name],
    ).fetchall()
    return bool(rows)


def _decode_json_list(value) -> list:
    import json as _json
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    if isinstance(value, str):
        s = value.strip()
        if not s or s in ("[]", "null"):
            return []
        try:
            d = _json.loads(s)
            return list(d) if isinstance(d, list) else []
        except (ValueError, TypeError):
            return []
    return []


def _merge_family_tags(family_tags: list, benchmarks: list[dict]) -> dict:
    """Combine curated family tags (a flat string list) with per-
    benchmark tag dicts ({domains, languages, tasks}). Family-level
    tags get folded into `domains` since the curated family.tags is
    closest to that semantically."""
    domains = set(d for d in family_tags if isinstance(d, str))
    languages: set[str] = set()
    tasks: set[str] = set()
    for b in benchmarks:
        bench_tags = b.get("tags") or {}
        for d in bench_tags.get("domains") or []:
            domains.add(d)
        for lang in bench_tags.get("languages") or []:
            languages.add(lang)
        for t in bench_tags.get("tasks") or []:
            tasks.add(t)
    return {
        "domains":   sorted(domains),
        "languages": sorted(languages),
        "tasks":     sorted(tasks),
    }


def _hierarchy_composites(con) -> list[dict]:
    """Build the composites[] tree from the benchmarks dim + per-
    benchmark detail (metrics, slices, signal summaries from
    evals_view). evals_count comes from the composites dim — sum of
    per-(composite, benchmark, metric) triples — not a sum of
    per-benchmark models_count, which would double-count cross-
    benchmark models.
    """
    composite_evals_count = dict(
        con.execute(
            "SELECT composite_slug, evals_count FROM composites"
        ).fetchall()
    )

    # LEFT JOIN preserves the bare-parent shells (e.g. arc-agi) so their level
    # slices have a root to nest under in the hierarchy tree. Shell rows have
    # NULL evaluation_id (they're absent from evals_view, which drops them) —
    # that null signals "structural anchor only, not navigable" to the frontend.
    rows = con.execute(
        """
        SELECT
            b.composite_slug,
            b.composite_display_name,
            b.benchmark_id,
            b.display_name,
            b.family_id,
            b.is_slice,
            b.parent_benchmark_id,
            b.card_present,
            b.domains, b.languages, b.tasks,
            ev.evaluation_id, ev.evaluation_name, ev.derived_tags,
            ev.models_count,
            ev.reproducibility_summary, ev.provenance_summary,
            ev.comparability_summary
        FROM benchmarks b
        LEFT JOIN evals_view ev
          ON ev.composite_slug = b.composite_slug
         AND ev.benchmark_id   = b.benchmark_id
        ORDER BY b.composite_slug, b.benchmark_id
        """
    ).fetchall()
    cols = [d[0] for d in con.description]
    benchmarks = [dict(zip(cols, r)) for r in rows]

    # Bucket by composite_slug. Within each composite, group rows into
    # root benchmarks (is_slice=FALSE) and slice rows attached to their
    # root via parent_benchmark_id.
    from collections import defaultdict
    by_composite: dict[str, list[dict]] = defaultdict(list)
    for b in benchmarks:
        by_composite[b["composite_slug"]].append(b)

    if not by_composite:
        return []
    lookups = _hierarchy_lookups(con)
    out: list[dict] = []
    for slug in sorted(by_composite):
        members = by_composite[slug]
        display_name = next(
            (m["composite_display_name"] for m in members
             if m["composite_display_name"]),
            slug,
        )
        evals_count = int(composite_evals_count.get(slug) or 0)
        # Group slices under their root benchmark.
        roots = [m for m in members if not m["is_slice"]]
        slices_by_root: dict[str, list[dict]] = defaultdict(list)
        for m in members:
            if m["is_slice"]:
                root_id = m["parent_benchmark_id"] or m["benchmark_id"]
                slices_by_root[root_id].append(m)
            elif (m["parent_benchmark_id"] is not None
                  and m["parent_benchmark_id"] == m["benchmark_id"]):
                # Self-parented bare-stem (e.g. gaia → gaia): include
                # the bare stem as a slice of itself, marked is_bare_stem.
                slices_by_root[m["benchmark_id"]].append({
                    **m, "_is_bare_stem": True,
                })

        # Handle fact-less shell roots (evaluation_id=null).
        # Shells with slices are kept as structural grouping nodes —
        # they aren't navigable but their children carry the data.
        # Shells without slices are truly empty and are dropped.
        navigable_roots = []
        for root in roots:
            if root.get("evaluation_id") is not None:
                navigable_roots.append(root)
            elif root["benchmark_id"] in slices_by_root:
                navigable_roots.append(root)
            # else: truly empty shell with no slices — drop silently
        roots = navigable_roots

        bench_records = [
            _hierarchy_composite_benchmark(
                slug, root, slices_by_root.get(root["benchmark_id"], []), lookups
            )
            for root in roots
        ]
        bench_records.sort(key=lambda r: r["key"])

        # Composite-level rollups: union of tags and counts across roots.
        domains = sorted({t for r in bench_records for t in r["tags"]["domains"]})
        languages = sorted({t for r in bench_records for t in r["tags"]["languages"]})
        tasks = sorted({t for r in bench_records for t in r["tags"]["tasks"]})
        repro = _aggregate_reproducibility(roots)
        prov = _aggregate_provenance(roots)
        comp = _aggregate_comparability(roots)

        out.append({
            "key":          slug,
            "display_name": display_name,
            "tags":         {"domains": domains, "languages": languages, "tasks": tasks},
            "evals_count":  evals_count,
            "benchmarks":   bench_records,
            "reproducibility_summary": repro,
            "provenance_summary":      prov,
            "comparability_summary":   comp,
        })
    return out


# ---------------------------------------------------------------------------
# Display polish: prettify_display + ACRONYMS handling
# ---------------------------------------------------------------------------


# Loaded lazily from `<registry_root>/display_overrides.yaml`. Curators
# add slugs that should render uppercase (e.g. "mmlu" → "MMLU") rather
# than the default title-case ("Mmlu"). Falls back to a hard-coded set
# when the file is unavailable so the producer doesn't degrade silently.
_FALLBACK_ACRONYMS: frozenset[str] = frozenset({
    "gaia", "gpqa", "mmlu", "mmmu", "bfcl", "helm", "ifeval", "bbh",
    "mmlu-pro", "musr", "math", "gsm8k", "arc-agi", "swe-bench",
    "ace", "hle", "aime", "hal", "usaco",
})

_acronyms_cache: frozenset[str] | None = None
_bench_display_names_cache: dict[str, str] | None = None
_registry_root: Path | None = None


def set_registry_root(root: Path | str | None) -> None:
    """Point the display-override loader at the registry snapshot this run
    actually loaded.

    Without this the loader read a hardcoded `.cache/entity_registry/…`
    path relative to the launch directory, so it ignored
    `ENTITY_REGISTRY_LOCAL_DIR` / `--registry-local-dir` entirely and found
    nothing (or the wrong tree) whenever the process wasn't started from the
    repo root. Clears the lazy caches so a second run in the same process
    doesn't serve the previous root's overrides.
    """
    global _registry_root, _acronyms_cache, _bench_display_names_cache
    _registry_root = Path(root) if root is not None else None
    _acronyms_cache = None
    _bench_display_names_cache = None


def _display_overrides_path() -> Path:
    root = _registry_root
    if root is None:
        from eval_card_backend.config import Settings
        root = Path(Settings.from_env().registry_local_dir)
    return root / "display_overrides.yaml"


def _load_display_overrides() -> tuple[frozenset[str], dict[str, str]]:
    """Load both acronyms and benchmark_display_names from display_overrides.yaml."""
    global _acronyms_cache, _bench_display_names_cache
    if _acronyms_cache is not None and _bench_display_names_cache is not None:
        return _acronyms_cache, _bench_display_names_cache
    path = _display_overrides_path()
    if path.exists():
        try:
            import yaml as _yaml
            data = _yaml.safe_load(path.read_text()) or {}
        except (ImportError, OSError, ValueError):
            data = {}
        if isinstance(data, dict):
            items = data.get("acronyms")
            if isinstance(items, list):
                _acronyms_cache = frozenset(str(s).lower() for s in items if s)
            names = data.get("benchmark_display_names")
            if isinstance(names, dict):
                _bench_display_names_cache = {
                    str(k).lower(): str(v) for k, v in names.items()
                }
    if _acronyms_cache is None:
        _acronyms_cache = _FALLBACK_ACRONYMS
    if _bench_display_names_cache is None:
        _bench_display_names_cache = {}
    return _acronyms_cache, _bench_display_names_cache


def _load_acronyms() -> frozenset[str]:
    """Curated acronyms from the registry snapshot, falling back to
    `_FALLBACK_ACRONYMS`. Cached at module level — the seed YAML is small
    and immutable per snapshot."""
    return _load_display_overrides()[0]


def _title_segment(seg: str, acronyms: frozenset[str]) -> str:
    """Title-case one segment of a slug, preserving curated acronyms.
    Numeric / version-like tokens (1m, v1, 2024) stay as-is."""
    if not seg:
        return seg
    if seg.lower() in acronyms:
        return seg.upper()
    if seg.replace(".", "").isdigit() or re.fullmatch(r"v\d+(\.\d+)*", seg):
        return seg
    if seg[0].isalpha() and seg[0].islower():
        return seg[:1].upper() + seg[1:]
    return seg


def prettify_display(name: str | None) -> str:
    """Cleanup an arbitrary slug or eval label into a tidy human title.

    - None / empty → "" (caller can fall back to id).
    - Underscores become spaces.
    - Mixed-case input (already curated, e.g. "MMLU-Pro" or
      "Humanity's Last Exam") is returned unchanged.
    - All-lowercase input is title-cased per hyphen-segment with
      curated acronyms preserved.
    """
    if not name:
        return ""
    _, bench_names = _load_display_overrides()
    override = bench_names.get(name.lower())
    if override:
        return override
    cleaned = name.replace("_", " ").strip()
    if any(c.isupper() for c in cleaned):
        return cleaned
    acronyms = _load_acronyms()
    words = cleaned.split()
    out: list[str] = []
    for w in words:
        if "-" in w:
            out.append("-".join(_title_segment(s, acronyms) for s in w.split("-")))
        else:
            out.append(_title_segment(w, acronyms))
    return " ".join(out)


# Metric-tail detector. When evaluation_name = "{slice} {metric}" without
# an explicit metric_config.metric_name, the producer's slice_key carries
# the slice portion — but rendering may still benefit from peeling the
# trailing metric off display labels.
_METRIC_TAIL_RE = re.compile(
    r"\s+("
    r"(?:mean\s+)?(?:score|accuracy|f1|em|loss)|"
    r"pass@\d+|pass@k|"
    r"standard\s+error|win\s+rate|"
    r"avg(?:\s+(?:attempts|latency(?:_ms)?))?|"
    r"average\s+attempts|"
    r"mean|rank|elo"
    r")$",
    re.IGNORECASE,
)


def peel_metric_tail(label: str | None) -> tuple[str, str | None]:
    """Split a display label into (slice_label, metric_tail) when it
    looks like "X Pass@1" / "Overall Mean Score". When no tail matches,
    returns (label, None). The peeled metric_tail is the trailing
    metric phrase; consumers usually move it from the slice display
    onto the metric label.
    """
    if not label:
        return ("", None)
    m = _METRIC_TAIL_RE.search(label)
    if m and m.start() > 0:
        return (label[: m.start()].rstrip(), label[m.start():].strip())
    return (label, None)


# Explicit overrides for which benchmark is the "primary readout" of a
# family or composite — i.e. the row whose primary metric the frontend
# surfaces as the family's headline number.
# Add entries here when the heuristic (first-with-is_overall, else
# first by sort) picks the wrong row for a family.
_FAMILY_PRIMARY_OVERRIDE: dict[str, str] = {
    "artificial-analysis": "artificial-analysis-intelligence-index",
}


def _mark_family_primary_benchmark(
    family_key: str, benchmarks: list[dict], preferred: str | None = None
) -> None:
    """Mutate `benchmarks` in place: set `is_overall` (this row IS the
    family root) and `is_primary` (this row is the family's headline
    reading).

    `is_overall`: True iff `benchmark.key == family_key`. A multi-bench
    family without a head benchmark of the same name (HAL, BFCL family
    with no `bfcl` benchmark) has no overall row — all False.

    `is_primary` selection:
      1. _FAMILY_PRIMARY_OVERRIDE explicit map (producer-local hotfix).
      2. `preferred`, the registry's curated `primary_benchmark_key`, when
         it names one of these benchmarks.
      3. The benchmark with `is_overall=True` (the family-root row).
      4. The first benchmark by ascending key (stable tie-break).
    """
    if not benchmarks:
        return
    for b in benchmarks:
        b["is_overall"] = (b["key"] == family_key)

    override = _FAMILY_PRIMARY_OVERRIDE.get(family_key)
    keys = {b["key"] for b in benchmarks}
    if override in keys:
        primary_key = override
    elif preferred in keys:
        primary_key = preferred
    else:
        overall = next((b for b in benchmarks if b["is_overall"]), None)
        primary_key = (overall or sorted(benchmarks, key=lambda x: x["key"])[0])["key"]
    for b in benchmarks:
        b["is_primary"] = (b["key"] == primary_key)


def _pick_primary_metric_key(
    metrics: list[dict], preferred: str | None = None
) -> str | None:
    """Return the metric_key of the primary metric for a benchmark, or
    None when the benchmark has no metrics.

    ONE default-metric rule, shared verbatim with `evals_view.primary_metric_id`
    and `merged_evals_view.preferred_metric_id` (`stages.py`, `primary_metric`
    / `chosen`), in the same order:

      1. the registry's `preferred_metric_id`, compared on the metric's BASE
         id — a qualified reading (`accuracy::strict`) is still the preferred
         metric, and comparing the qualified key would silently reject it;
      2. a metric that measures the task ahead of one that only describes the
         run (registry `metadata.role = diagnostic`), which is what stops a
         page headlining cost-per-task or average word count;
      3. newest AA scale, then widest model coverage, most headline rows and
         metric key.

    `metrics` is built from headline rows only, so presence in the list IS
    "has a headline row". Each entry carries `base_key` (its `metric_base_id`)
    and `is_diagnostic`; both default to the safe reading when absent.

    The two artifacts must agree because the frontend reads the hierarchy for
    navigation and the view for the number: a hierarchy node pointing at
    `cost-per-task` while the page headlines `score` is one benchmark with two
    answers.
    """
    if not metrics:
        return None
    best = min(
        metrics,
        key=lambda m: (
            0 if preferred is not None and (m.get("base_key") or m["key"]) == preferred
            else 1,
            1 if m.get("is_diagnostic") else 0,
            aa_index.version_order(m["key"]),
            -int(m.get("models_count") or 0),
            -int(m.get("rows_count") or 0),
            m["key"],
        ),
    )
    return best["key"]


@dataclass
class _HierarchyLookups:
    metrics: dict
    slices: dict
    evaluation_ids: dict
    child_evaluation_ids: dict
    preferred_metrics: dict
    merged_benchmarks: set


def _group_hierarchy_rows(rows) -> dict:
    grouped = defaultdict(list)
    for composite, benchmark, *values in rows:
        grouped[composite, benchmark].append(values)
    return grouped


def _hierarchy_slice_rows(con) -> dict:
    """Index headline cuts by composite and canonical-or-raw benchmark key."""
    return _group_hierarchy_rows(con.execute("""
        WITH per_slice_metric AS (
            SELECT
                fr.composite_slug, fr.benchmark_key, fr.slice_key,
                fr.metric_key                            AS metric_id,
                MIN(fr.slice_name)                       AS slice_name_rep,
                -- A slice is one evaluation_name family, so it sits at one
                -- aggregation level; MAX picks that single value.
                MAX(fr.aggregate_level)                  AS aggregate_level,
                MAX(cmet.display_name)                   AS metric_display,
                ARRAY_AGG(DISTINCT fr.org_raw ORDER BY fr.org_raw)
                    FILTER (WHERE fr.org_raw IS NOT NULL) AS sources
            FROM fact_results fr
            LEFT JOIN canonical_metrics cmet ON cmet.id = fr.metric_base_key
            -- Headline fact rows only (semi-join, never a fan-out).
            WHERE fr.fact_id IN (SELECT fact_id FROM fact_headline
                                 WHERE is_headline)
              AND fr.slice_key IS NOT NULL
              AND fr.metric_key IS NOT NULL
            GROUP BY fr.composite_slug, fr.benchmark_key, fr.slice_key, fr.metric_key
        )
        SELECT
            composite_slug, benchmark_key, slice_key,
            MIN(slice_name_rep) AS slice_display_name,
            MAX(aggregate_level) AS aggregate_level,
            ARRAY_AGG(struct_pack(
                metric_id      := metric_id,
                metric_display := metric_display,
                sources        := sources
            ) ORDER BY metric_id) AS metrics
        FROM per_slice_metric
        GROUP BY composite_slug, benchmark_key, slice_key
        ORDER BY slice_key
    """).fetchall())


def _hierarchy_lookups(con) -> _HierarchyLookups:
    metrics = _group_hierarchy_rows(con.execute("""
        SELECT r.composite_slug, r.benchmark_id, r.metric_id,
               MAX(r.metric_display_name)                  AS display_name,
               ARRAY_AGG(DISTINCT r.source_metadata.source_organization_name
                         ORDER BY r.source_metadata.source_organization_name)
                   FILTER (WHERE r.source_metadata.source_organization_name IS NOT NULL)
                   AS sources,
               COUNT(DISTINCT r.model_key)                 AS models_count,
               COUNT(*)                                    AS rows_count,
               -- The registry identity behind the reading, and its role.
               -- Both feed the shared primary-metric rule; without them this
               -- sidecar re-derived the headline on coverage alone and
               -- disagreed with the view it annotates.
               MAX(r.metric_base_id)                       AS metric_base_id,
               BOOL_OR(json_extract_string(cmet.metadata, '$.role') = 'diagnostic')
                                                           AS is_diagnostic
        FROM eval_results_view r
        LEFT JOIN canonical_metrics cmet ON cmet.id = r.metric_base_id
        WHERE r.is_headline
        GROUP BY r.composite_slug, r.benchmark_id, r.metric_id
        ORDER BY r.metric_id
    """).fetchall())

    def evaluation_ids(key):
        rows = con.execute(f"""
            SELECT composite_slug, {key}, ARRAY_AGG(DISTINCT evaluation_id ORDER BY evaluation_id)
            FROM evals_view WHERE {key} IS NOT NULL
            GROUP BY composite_slug, {key}
        """).fetchall()
        return {(composite, benchmark): ids for composite, benchmark, ids in rows}

    try:
        merged = {row[0] for row in con.execute(
            "SELECT DISTINCT benchmark_id FROM merged_evals_view"
        ).fetchall()}
    except duckdb.CatalogException:
        merged = set()

    return _HierarchyLookups(
        metrics=metrics,
        slices=_hierarchy_slice_rows(con),
        evaluation_ids=evaluation_ids("benchmark_id"),
        child_evaluation_ids=(
            evaluation_ids("parent_benchmark_id")
            if _column_exists(con, "evals_view", "parent_benchmark_id") else {}
        ),
        preferred_metrics=dict(con.execute(
            "SELECT id, preferred_metric_id FROM benchmark_catalog"
        ).fetchall()),
        merged_benchmarks=merged,
    )


def _hierarchy_composite_benchmark(
    composite_slug: str, root: dict, slice_rows: list[dict], lookups: _HierarchyLookups
) -> dict:
    """Build one benchmark sub-record under composites[].benchmarks[].

    Slices are the within-benchmark cuts for this (composite, benchmark)
    pair. Each slice carries its own metric list. The bare-stem slice
    (when one exists, e.g. `gaia` inside the `gaia` benchmark) is
    flagged with is_bare_stem=true so the frontend can render it as
    "Overall" / "Main".

    Also emits:
      - `primary_metric_key`: the canonical readout among this
        benchmark's metrics (see `_pick_primary_metric_key`).
      - `metrics[].is_primary`: True for the metric matching
        `primary_metric_key`.
      - `is_overall`: True when this benchmark IS the family/composite
        root (canonical_id matches the family or composite key).
        is_primary at the family level (across siblings) is added
        later by the family-rollup pass.
    """
    benchmark_id = root["benchmark_id"]
    # Pull metric meta + per-metric model coverage. models_count drives
    # the primary-metric tie-break when no display name matches the
    # preference list.
    key = (composite_slug, benchmark_id)
    metrics_rows = lookups.metrics.get(key, ())
    # Shell roots link to the evaluations published by their children.
    constituent_ids = lookups.evaluation_ids.get(key) or lookups.child_evaluation_ids.get(key, [])
    metrics: list[dict] = [
        {
            "key":           m[0],
            "display_name":  m[1] or m[0],
            "sources":       m[2] or [],
            "models_count":  int(m[3] or 0),
            "rows_count":    int(m[4] or 0),
            "base_key":      m[5],
            "is_diagnostic": bool(m[6]),
        }
        for m in metrics_rows
    ]
    primary_metric_key = _pick_primary_metric_key(metrics, lookups.preferred_metrics.get(benchmark_id))
    for m in metrics:
        m.pop("rows_count", None)
        m.pop("base_key", None)
        m.pop("is_diagnostic", None)
        m["is_primary"] = (m["key"] == primary_metric_key)

    family_id = root.get("family_id") or benchmark_id
    # is_overall is set by the family rollup pass (it's family-relative,
    # not just benchmark-self-relative — a benchmark only IS the family
    # root in the context of the family it gets rendered under). Default
    # to False here; _mark_family_primary_benchmark flips the right one.

    # Display name: curated `display_name` from canonical_benchmarks
    # wins, but only when it actually differs from the slug. The
    # auto-create path sets `display_name = benchmark_id` for unmatched
    # raw strings (e.g. "format_sensitivity" / "memory"); prettify those
    # so the UI doesn't show "format_sensitivity" verbatim.
    raw_display = root.get("display_name")
    if raw_display and raw_display != benchmark_id:
        bench_display = raw_display
    else:
        bench_display = prettify_display(benchmark_id)

    # Additive merged-view link (spec P6): the canonical benchmark id when a
    # merged page exists for it, else None. Set at construction — the
    # hotfix/dedup passes may re-key `key` afterwards, and leaf routing
    # (frontend F2) falls back to the per-source link when this is None.
    # Tolerates a connection without merged_evals_view (older cached runs).
    return {
        "key":          benchmark_id,
        "benchmark_id": benchmark_id if benchmark_id in lookups.merged_benchmarks else None,
        "display_name": bench_display,
        "family_id":    family_id,
        "is_slice":     False,
        "is_overall":   False,
        "primary_metric_key": primary_metric_key,
        "has_card":     bool(root.get("card_present"))
                        if root.get("card_present") is not None else False,
        "tags": {
            "domains":   list(root.get("domains") or []),
            "languages": list(root.get("languages") or []),
            "tasks":     list(root.get("tasks") or []),
        },
        "metrics":   metrics,
        "slices":   _hierarchy_composite_slices(
                        composite_slug, benchmark_id, slice_rows, lookups.metrics, lookups.slices),
        "constituent_evaluation_ids": constituent_ids,
        "reproducibility_summary": root.get("reproducibility_summary"),
        "provenance_summary":      root.get("provenance_summary"),
        "comparability_summary":   root.get("comparability_summary"),
    }


def _hierarchy_composite_slices(
    composite_slug: str, benchmark_id: str, slice_rows: list[dict], metrics: dict, slices: dict
) -> list[dict]:
    """Per-(composite, benchmark) slices[]: within-benchmark cuts.

    Two slice mechanisms are unioned:

      1. **Sibling-benchmark slices** (`slice_rows`) — separate
         canonical benchmarks parented to the same root. GAIA's
         `gaia-level-1/2/3` and the self-parented `gaia` "Overall"
         row, CapArena's `caparena-vs-X`, GPQA's `gpqa-diamond`. These
         are full (composite, benchmark) rows in the dim with their
         own metrics/orgs in `eval_results_view`; the slice key is
         the slice benchmark's id and `is_bare_stem=true` when it
         equals the root.
      2. **slice_key cuts** (within-benchmark) — MMLU subjects style,
         where multiple raw evaluation_names collapse to one
         canonical id and Stage C keeps the raw on each fact row's
         `slice_key`. Read from `fact_results` keyed on `slice_key`.

    The two never collide in practice (a benchmark uses one mechanism
    or the other), but a UNION at the output level is the safe contract.
    """
    out: list[dict] = []

    # (1) Sibling-benchmark slices from the benchmarks dim.
    for sr in slice_rows:
        slice_id = sr["benchmark_id"]
        rows = metrics.get((composite_slug, slice_id), ())
        out.append({
            "key":          slice_id,
            "display_name": sr.get("display_name") or slice_id,
            "is_bare_stem": bool(sr.get("_is_bare_stem"))
                            or slice_id == benchmark_id,
            "metrics": [
                {
                    "key":          r[0],
                    "display_name": r[1] or r[0],
                    "sources":      list(r[2] or []),
                }
                for r in rows
            ],
        })

    # A scoring revision is a whole-index measurement. Expose each qualified
    # leaderboard as a split without manufacturing a second set of facts.
    if benchmark_id == aa_index.INDEX:
        versions = metrics.get((composite_slug, benchmark_id), ())
        for key, display, sources, *_ in versions:
            label = key.rpartition("::")[2]
            if label == aa_index.UNKNOWN or aa_index.version_order(key) != (1,):
                out.append({
                    "key": label,
                    "display_name": label,
                    "is_bare_stem": False,
                    "metrics": [{"key": key, "display_name": display or key,
                                 "sources": list(sources or [])}],
                })

    # (2) Within-benchmark slice_key cuts (MMLU subjects, etc.).
    rows = slices.get((composite_slug, benchmark_id), ())
    sibling_keys = {s["key"] for s in out}
    for row in rows:
        slice_key = row[0]
        # Skip if a sibling-benchmark slice already covers this id (the
        # bare-stem `gaia` slice_key would otherwise duplicate the
        # `gaia` self-parented sibling slice).
        if slice_key in sibling_keys:
            continue
        out.append({
            "key":             slice_key,
            "display_name":    row[1] or slice_key,
            "is_bare_stem":    slice_key == benchmark_id,
            "aggregate_level": row[2],
            "metrics": [
                {
                    "key":          m["metric_id"],
                    "display_name": m["metric_display"] or m["metric_id"],
                    "sources":      list(m["sources"] or []),
                }
                for m in row[3]
            ],
        })

    _nest_subgroup_slices(out)
    out.sort(key=lambda s: s["key"])
    return out


def _nest_subgroup_slices(slices: list[dict]) -> None:
    """Point each slice at the group aggregate that covers it, in place.

    A source that reports a group rollup beside the tasks inside it
    (global_mmlu's `fr_overall` next to `fr_stem`, `fr_business`, ...) was
    rendering all three as peers of each other and of the benchmark total, so
    the tree said the French rollup and French STEM were siblings. They are
    not: one contains the other.

    The rollup's own key ends in the aggregate marker, so stripping it leaves
    the prefix its members share. A slice whose key extends that prefix is a
    member and gets `parent_key`; a rollup, and a task with no rollup above
    it, keeps `parent_key` None and stays directly under the benchmark."""
    marker = " overall"
    groups = {
        s["key"][: -len(marker)]: s["key"]
        for s in slices
        if s.get("aggregate_level") == "subgroup" and s["key"].endswith(marker)
    }
    for s in slices:
        s.setdefault("aggregate_level", None)
        parent = None
        if s.get("aggregate_level") != "subgroup":
            # longest matching prefix, so nested groups resolve to the
            # closest one rather than the outermost
            for prefix, group_key in groups.items():
                if s["key"].startswith(prefix + " ") and (
                    parent is None or len(prefix) > len(parent[0])
                ):
                    parent = (prefix, group_key)
        s["parent_key"] = parent[1] if parent else None


def _hierarchy_families_index(con) -> list[dict]:
    """Lightweight family lookup index. One entry per family_id with the
    member benchmark keys. No per-composite info — that lives under
    composites[].
    """
    rows = con.execute(
        """
        SELECT family_id, family_display_name, member_benchmark_keys
        FROM families
        ORDER BY family_id
        """
    ).fetchall()
    return [
        {
            "key":                   r[0],
            "display_name":          r[1] or r[0],
            "member_benchmark_keys": list(r[2] or []),
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Phantom / display-name helpers (used by Stage G phantom synthesis and
# the composite hierarchy aggregations).
# ---------------------------------------------------------------------------


# Acronyms preserved verbatim when title-casing a stem fallback display name.
# Keep small — only well-known names where the registry-style display would
# otherwise lose mixed-case (CapArena, GAIA, GPQA, MMLU, etc.).
_KNOWN_ACRONYMS: dict[str, str] = {
    "gaia":     "GAIA",
    "gpqa":     "GPQA",
    "mmlu":     "MMLU",
    "bfcl":     "BFCL",
    "helm":     "HELM",
    "bbh":      "BBH",
    "bbq":      "BBQ",
    "ifeval":   "IFEval",
    "musr":     "MuSR",
    "caparena": "CapArena",
    "videomme": "VideoMME",
    "math":     "MATH",
    "aime":     "AIME",
    "lcb":      "LCB",
    "ace":      "ACE",
    "mmmu":     "MMMU",
    "arc":      "ARC",
    "agi":      "AGI",
    "swe":      "SWE",
}


def _title_case_stem(stem: str) -> str:
    if stem in _KNOWN_ACRONYMS:
        return _KNOWN_ACRONYMS[stem]
    parts = [_KNOWN_ACRONYMS.get(p, p.capitalize()) for p in stem.split("-") if p]
    return " ".join(parts) if parts else stem


def _common_prefix(strings: list[str]) -> str:
    if not strings:
        return ""
    prefix = strings[0]
    for s in strings[1:]:
        i = 0
        while i < len(prefix) and i < len(s) and prefix[i] == s[i]:
            i += 1
        prefix = prefix[:i]
        if not prefix:
            return ""
    # If the prefix cuts mid-word in any of the originals (next char in
    # that string is alphanumeric), back off to the last word boundary so
    # we don't return ragged stubs like "ARC-AGI v".
    if any(
        len(s) > len(prefix) and s[len(prefix)].isalnum()
        for s in strings
    ):
        last_ws = max(
            (i for i, ch in enumerate(prefix) if ch.isspace()),
            default=-1,
        )
        prefix = prefix[:last_ws] if last_ws >= 0 else ""
    prefix = prefix.rstrip(" \t-_:/")
    # Drop trailing one-letter alphabetic tokens (e.g. "Videomme W" →
    # "Videomme") — they're artefacts of the LCP. Numeric tokens stay
    # ("RewardBench 2" should not collapse to "RewardBench").
    while True:
        tokens = prefix.split()
        if (
            len(tokens) >= 2
            and len(tokens[-1]) == 1
            and tokens[-1].isalpha()
        ):
            prefix = " ".join(tokens[:-1])
        else:
            break
    return prefix.rstrip(" \t-_:/")


def _aggregate_reproducibility(members: list[dict]) -> dict | None:
    """Sum results_total + has_reproducibility_gap_count; recompute
    populated_ratio_avg as a results-weighted mean."""
    total = 0
    gap_count = 0
    weighted_sum = 0.0
    weight = 0
    seen = False
    for m in members:
        s = m.get("reproducibility_summary")
        if not s:
            continue
        seen = True
        n = int(s.get("results_total") or 0)
        total += n
        gap_count += int(s.get("has_reproducibility_gap_count") or 0)
        ratio = s.get("populated_ratio_avg")
        if ratio is not None and n > 0:
            weighted_sum += float(ratio) * n
            weight += n
    if not seen:
        return None
    return {
        "results_total":                 total,
        "has_reproducibility_gap_count": gap_count,
        "populated_ratio_avg":           (weighted_sum / weight) if weight else None,
    }


def _aggregate_provenance(members: list[dict]) -> dict | None:
    out = {
        "total_results":           0,
        "total_groups":            0,
        "multi_source_groups":     0,
        "first_party_only_groups": 0,
        "source_type_distribution": {
            "first_party":   0,
            "third_party":   0,
            "collaborative": 0,
            "unspecified":   0,
        },
    }
    seen = False
    for m in members:
        s = m.get("provenance_summary")
        if not s:
            continue
        seen = True
        out["total_results"] += int(s.get("total_results") or 0)
        out["total_groups"] += int(s.get("total_groups") or 0)
        out["multi_source_groups"] += int(s.get("multi_source_groups") or 0)
        out["first_party_only_groups"] += int(s.get("first_party_only_groups") or 0)
        dist = s.get("source_type_distribution") or {}
        for k in out["source_type_distribution"]:
            out["source_type_distribution"][k] += int(dist.get(k) or 0)
    return out if seen else None


def _aggregate_comparability(members: list[dict]) -> dict | None:
    out = {
        "total_groups":                  0,
        "groups_with_variant_check":     0,
        "groups_with_cross_party_check": 0,
        "variant_divergent_count":       0,
        "cross_party_divergent_count":   0,
    }
    seen = False
    for m in members:
        s = m.get("comparability_summary")
        if not s:
            continue
        seen = True
        for k in out:
            out[k] += int(s.get(k) or 0)
    return out if seen else None


# ---------------------------------------------------------------------------
# comparison index (comparison_*.parquet)
# ---------------------------------------------------------------------------


# Tab-strip ordering that the frontend's plotbox expects. Capability surfaces
# first (the actual task score), then capability-adjacent groups, then
# instrumental groups, with "other" as the fallback bucket.
_METRIC_GROUP_ORDER = (
    "capability",
    "robustness",
    "efficiency",
    "cost",
    "speed",
    "latency",
    "rank",
    "other",
)
_METRIC_GROUP_INDEX = {group: i for i, group in enumerate(_METRIC_GROUP_ORDER)}


def _classify_metric_group(metric_kind: str | None, metric_name: str | None) -> str:
    """Return the tab-strip bucket for a metric (`speed` for throughput,
    `latency` for response-time metrics, `cost` for USD/pricing, etc.)."""
    return metric_meta_hotfix.classify_metric_group(metric_kind, metric_name)


def build_comparison_index(con, snapshot_meta: dict) -> dict:
    """Per-(eval, metric) leaderboards + inverse model→peer index.

    Backs the grid view on the model detail page. The frontend's
    `plotboxUnits` skips any eval not present here (`comparisonIndex.evals[id]
    ?? continue`), so this artifact's keyset must cover every evaluation_id
    in `eval_results_view`.

    `eval_results_view` carries one row per `(model_key, benchmark_id,
    metric_id, protocol_condition)` — protocol-varied collections
    (collections spec) surface several rows per triple. This builder is
    the designated submission-axis hook: it applies the answer-feedback
    exclusion predicate, then collapses the remaining protocol points to one
    representative per (model, benchmark, metric) — best score in the
    metric's direction — carrying the collapsed count as
    `submission_count` with `submission_axis="protocol"`. Ordinary rows
    keep `submission_count=1, submission_axis="default"`.

    Returns the index in its JSON form: non-finite floats are already
    spelled "Infinity" / "-Infinity".
    """
    # `metric_kind` is per-metric within a composite's benchmark; pre-aggregate from
    # fact_results once rather than carry it on every cell row. Mirrors the
    # MAX-FILTER pattern stage I uses when packing it into metric_config.
    rows = con.execute(
        """
        WITH protocol_points AS (
            -- Submission-axis bookkeeping, counted BEFORE the headline
            -- filter: how many protocol arms this cell stands for. Judge
            -- conditions are not submissions, so distinct protocol points
            -- is the count, not rows.
            SELECT
                evaluation_id, metric_summary_id, model_route_id,
                CAST(COUNT(DISTINCT COALESCE(protocol_condition, ''))
                     AS INTEGER) AS n_points
            FROM eval_results_view
            WHERE score IS NOT NULL
              AND model_route_id IS NOT NULL
              AND COALESCE(json_extract_string(protocol_condition, '$.feedback'),
                           'none') <> 'answer_feedback'
            GROUP BY 1, 2, 3
        ),
        metric_kinds AS (
            SELECT
                composite_slug,
                benchmark_key,
                metric_key,
                MAX(metric_kind) FILTER (WHERE metric_kind IS NOT NULL) AS metric_kind
            FROM fact_results
            WHERE benchmark_key IS NOT NULL AND metric_key IS NOT NULL
            GROUP BY composite_slug, benchmark_key, metric_key
        )
        SELECT
            erv.evaluation_id,
            erv.metric_summary_id,
            erv.metric_id,
            erv.metric_display_name,
            erv.metric_unit,
            erv.lower_is_better,
            erv.score,
            erv.score_canonical,
            erv.scale_conversion,
            -- Registry bounds of the EFFECTIVE metric — the scale
            -- score_canonical sits on. Stamped at the metric-entry level
            -- so consumers resolve fraction-vs-percent from registry
            -- truth, never from source-reported units.
            cme.min_score AS canonical_min_score,
            cme.max_score AS canonical_max_score,
            erv.model_key,
            erv.model_id,
            erv.model_route_id,
            -- The dataset split the row states. Carried onto every
            -- per-source score cell so a consumer can compare a model
            -- only against peers scored on the same split.
            erv.split,
            -- Decoder knobs from the row's generation_config struct; the
            -- per-source detail rows on the model page read these off the
            -- score cells (no eval-id join is possible from reported-results).
            erv.generation_config.generation_args.temperature AS temperature,
            erv.generation_config.generation_args.max_tokens  AS max_tokens,
            -- Group key (renamed `model_family_id` -> `model_group_id` on
            -- models_view). Aliased back to `model_family_id` so the rest
            -- of this builder and the emitted JSON field keep their name
            -- (frontend contract) while carrying the same group-key value.
            mv.model_group_id AS model_family_id,
            mv.model_family_name,
            mv.developer,
            mk.metric_kind,
            -- Protocol collapse bookkeeping (submission-axis hook): how
            -- many non-excluded protocol points this headline row stands
            -- for.
            COALESCE(pp.n_points, 1) AS n_protocol_points
        FROM eval_results_view erv
        -- Join on model_key (root-grain identity) so unresolved models
        -- still pick up models_view entries via the raw fallback.
        LEFT JOIN models_view mv
          ON mv.model_key = erv.model_key
        LEFT JOIN metric_kinds mk
          ON mk.composite_slug = erv.composite_slug
         AND mk.benchmark_key  = erv.benchmark_id
         AND mk.metric_key     = erv.metric_id
        LEFT JOIN canonical_metrics cme
          ON cme.id = erv.metric_base_id
        LEFT JOIN protocol_points pp
          ON  pp.evaluation_id     = erv.evaluation_id
          AND pp.metric_summary_id = erv.metric_summary_id
          AND pp.model_route_id    = erv.model_route_id
        -- The comparison scale, not the published one: this artifact ranks
        -- models against each other, and `score` is whatever each source
        -- printed (0.71 on one row, 60.5 on the next).
        WHERE erv.score_canonical   IS NOT NULL
          AND erv.lower_is_better   IS NOT NULL
          AND erv.evaluation_id     IS NOT NULL
          AND erv.metric_summary_id IS NOT NULL
          AND erv.model_route_id    IS NOT NULL
          -- one cell per (eval, metric, model): the headline reading
          AND erv.is_headline
          -- collections-spec answer-feedback rows are excluded from
          -- this precomputed cross-benchmark artifact outright.
          AND COALESCE(json_extract_string(erv.protocol_condition, '$.feedback'),
                       'none') <> 'answer_feedback'
        -- Collapse remaining protocol points to one representative per
        -- (eval, metric, model): best score in the metric's direction,
        -- protocol JSON as the deterministic tiebreak.
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY erv.evaluation_id, erv.metric_summary_id,
                         erv.model_route_id
            ORDER BY
                CASE WHEN COALESCE(erv.lower_is_better, FALSE)
                     THEN erv.score_canonical ELSE -erv.score_canonical END ASC,
                COALESCE(erv.protocol_condition, '') ASC
        ) = 1
        """
    ).fetchall()
    cols = [d[0] for d in con.description]

    # parent_benchmark_id comes from the benchmarks dim. For roots
    # (the eval *is* the benchmark) this is NULL; for slice rows it
    # carries the parent benchmark's id so the frontend's
    # getCompositeKey() fallback chain has a parent to fall back to.
    # Use is_slice as the gate: canonical_benchmarks stores
    # parent_benchmark_id == benchmark_id for roots in some cases, so
    # null-out the root path explicitly rather than trusting the raw
    # column value.
    eval_meta_rows = con.execute(
        """
        SELECT
            ev.evaluation_id,
            ev.evaluation_name,
            ev.canonical_display_name,
            ev.composite_slug,
            ev.composite_display_name,
            ev.benchmark_id,
            ev.family_id,
            ev.family_display_name,
            ev.is_slice,
            CASE WHEN ev.is_slice THEN b.parent_benchmark_id ELSE NULL END
                AS parent_benchmark_id,
            ev.derived_tags,
            ev.is_summary_score
        FROM evals_view ev
        LEFT JOIN benchmarks b
          ON b.composite_slug = ev.composite_slug
         AND b.benchmark_id   = ev.benchmark_id
        """
    ).fetchall()
    eval_meta_cols = [d[0] for d in con.description]
    eval_meta = {
        r[0]: dict(zip(eval_meta_cols, r))
        for r in eval_meta_rows
        if r[0] is not None
    }

    # Group cells by (evaluation_id, metric_summary_id) — this is the
    # leaderboard key.
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        rec = dict(zip(cols, r))
        grouped[(rec["evaluation_id"], rec["metric_summary_id"])].append(rec)

    eval_metric_buckets: dict[str, list[dict]] = defaultdict(list)
    by_model: dict[str, dict[str, dict[str, dict]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    for (eval_id, metric_summary_id), peer_rows in grouped.items():
        # Pin the bucket order *before* anything reads peer_rows[0]. The
        # query above has no ORDER BY, so DuckDB fills these buckets in
        # parallel-scan order, which is not stable run to run — and `first`
        # supplies the metric-level fields for the whole entry. metric_unit
        # genuinely disagrees across models inside a bucket (e.g. 'points'
        # vs 'proportion'), so an arbitrary pick flipped the emitted unit
        # between otherwise identical bakes. model_route_id is unique within
        # a bucket (the QUALIFY keeps one row per route), so it is a total
        # order.
        peer_rows.sort(key=lambda r: r["model_route_id"])
        first = peer_rows[0]
        lower_is_better = bool(first["lower_is_better"])

        # Stable second pass: score in the metric's preferred direction,
        # ties keeping the route-id order above.
        #
        # On `score_canonical`, the one scale every row here shares. Ranking
        # the published `score` compared a fraction against a percentage and
        # buried the leader: BFCL Memory's Claude Opus 4.5 is canonical 0.7097
        # on a `mixed` cell, first of 91 in `eval_results_view`, but 81st here
        # because percent-valued peers (2.155-60.535) sorted above it. The
        # emitted `score` stays the source's own number, for display.
        peer_rows.sort(
            key=lambda r: r["score_canonical"], reverse=not lower_is_better
        )

        total = len(peer_rows)
        scores_out: list[dict] = []
        position = 0
        previous_score = None
        for idx, rec in enumerate(peer_rows, start=1):
            sc = rec["score"]
            rank_on = rec["score_canonical"]
            # Dense-tie ranking: position only advances when the comparison
            # value changes, so peers at the same score share a rank.
            if previous_score is None or rank_on != previous_score:
                position = idx
                previous_score = rank_on

            scores_out.append({
                "model_route_id":    rec["model_route_id"],
                "model_family_id":   rec["model_family_id"]
                                       or rec["model_id"]
                                       or rec["model_key"],
                "model_family_name": rec["model_family_name"] or "",
                "developer":         rec["developer"] or "",
                "variant_key":       "default",
                "score":             sc,
                # Registry-scale twin of `score` + how it was derived —
                # lets consumers stop scale-guessing (frontend F5). NULL
                # canonical = flagged/unconvertible row.
                "score_canonical":   rec["score_canonical"],
                "scale_conversion":  rec["scale_conversion"],
                "rank":              position,
                "total":             total,
                # Split as the row states it, unnormalised; null when the
                # row states none.
                "split":             rec["split"],
                # Protocol-varied cells (collections spec): this cell
                # is the best of `submission_count` protocol points.
                "submission_count":  int(rec["n_protocol_points"] or 1),
                "submission_axis":   "protocol"
                                     if (rec["n_protocol_points"] or 1) > 1
                                     else "default",
                "temperature":       rec["temperature"],
                "max_tokens":        rec["max_tokens"],
            })
            by_model[rec["model_route_id"]][eval_id][metric_summary_id] = {
                "score":            sc,
                "score_canonical":  rec["score_canonical"],
                "scale_conversion": rec["scale_conversion"],
                "rank":             position,
                "total":            total,
                "submission_count": int(rec["n_protocol_points"] or 1),
                "submission_axis":  "protocol"
                                    if (rec["n_protocol_points"] or 1) > 1
                                    else "default",
                "temperature":      rec["temperature"],
                "max_tokens":       rec["max_tokens"],
            }

        group = _classify_metric_group(
            first.get("metric_kind"), first.get("metric_display_name")
        )
        eval_metric_buckets[eval_id].append({
            "metric_summary_id": metric_summary_id,
            "metric_name":       first["metric_display_name"] or "",
            "metric_id":         first["metric_id"],
            "metric_key":        first["metric_id"],
            "group":             group,
            "group_order":       _METRIC_GROUP_INDEX[group],
            "lower_is_better":   lower_is_better,
            "unit":              first["metric_unit"],
            "canonical_min_score": first["canonical_min_score"],
            "canonical_max_score": first["canonical_max_score"],
            "scores":            scores_out,
        })

    evals_out: dict[str, dict] = {}
    for eval_id, metrics in eval_metric_buckets.items():
        meta = eval_meta.get(eval_id, {})
        # Capability tabs surface first (so the actual task score is the
        # default tab on the histogram strip), then the rest of the group
        # taxonomy. Within-group ordering stays alphabetical for determinism.
        metrics.sort(
            key=lambda m: (m["group_order"], m["metric_name"] or "", m["metric_summary_id"])
        )
        evals_out[eval_id] = {
            "evaluation_id":           eval_id,
            "composite_slug":          meta.get("composite_slug"),
            "composite_display_name":  meta.get("composite_display_name"),
            "benchmark_id":            meta.get("benchmark_id"),
            "family_id":               meta.get("family_id"),
            "family_display_name":     meta.get("family_display_name"),
            "parent_benchmark_id":     meta.get("parent_benchmark_id"),
            "is_slice":                bool(meta.get("is_slice")),
            "display_name":            meta.get("canonical_display_name")
                                         or meta.get("evaluation_name"),
            "derived_tags":            json.loads(meta.get("derived_tags") or "[]"),
            "is_summary_score":        bool(meta.get("is_summary_score")),
            "summary_score_for":       None,
            # dropped `summary_eval_ids` — it was sourced from the dead
            # evals_view column (always []) and never read by consumers.
            "metrics":                 metrics,
        }

    # Merged benchmark entries (spec P6/Q9): one entry per benchmark-grain
    # merged page, keyed by the single-segment merged evaluation_id, with a
    # single metric (the merged default) whose scores are each model's BEST
    # canonical score across sources (Q10: directional, flagged rows
    # excluded, converted pool preferred over unconverted no_bounds rows;
    # the winning source is carried on the cell as `source_composite_slug`).
    # Slice-grain merged pages get no comparison entry in v1 — a best
    # across different slices would compare incomparables. Every merged
    # entry carries the `family_id` KEY (null ok) — an old-frontend shape
    # assertion throws on absent keys.
    try:
        merged_cand = con.execute(
            """
            SELECT
                m.evaluation_id                      AS merged_eval_id,
                m.benchmark_id,
                m.display_name,
                m.family_id,
                m.family_display_name,
                m.preferred_metric_id,
                m.preferred_metric_display_name,
                m.lower_is_better,
                cmm.min_score                        AS canonical_min_score,
                cmm.max_score                        AS canonical_max_score,
                metric_summary_id_udf(m.benchmark_id, m.preferred_metric_id)
                                                     AS metric_summary_id,
                r.model_key,
                r.model_id,
                r.model_route_id,
                r.score,
                r.score_canonical,
                r.scale_conversion,
                r.composite_slug,
                r.generation_config.generation_args.temperature AS temperature,
                r.generation_config.generation_args.max_tokens  AS max_tokens,
                mv.model_group_id                    AS model_family_id,
                mv.model_family_name,
                mv.developer,
                bcat.derived_tags
            FROM merged_evals_view m
            JOIN eval_results_view r
              ON r.benchmark_id = m.benchmark_id
             AND NOT r.is_slice
             AND r.metric_id_effective = m.preferred_metric_id
            LEFT JOIN models_view mv ON mv.model_key = r.model_key
            LEFT JOIN benchmark_categories bcat ON bcat.benchmark_id = m.benchmark_id
            -- On the ROW's base id, not the merged page's qualified default:
            -- `preferred_metric_id` is `metric_id_effective`, so a qualified
            -- default (`accuracy::strict`) matches no `canonical_metrics.id`
            -- and the comparison bounds silently come back NULL.
            LEFT JOIN canonical_metrics cmm ON cmm.id = r.metric_base_id
            WHERE m.grain = 'benchmark'
              -- a merged metric whose cells disagree on direction states
              -- none, and has no best score per model to compare
              AND m.lower_is_better IS NOT NULL
              AND r.score_canonical IS NOT NULL
              AND r.model_route_id IS NOT NULL
              AND r.is_headline
              AND r.scale_conversion != 'flagged'
              -- collections-spec answer-feedback rows never seed a
              -- merged best-score cell.
              AND COALESCE(json_extract_string(r.protocol_condition, '$.feedback'),
                           'none') <> 'answer_feedback'
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY m.evaluation_id, r.model_route_id
                ORDER BY
                    CASE WHEN r.scale_conversion = 'no_bounds' THEN 1 ELSE 0 END ASC,
                    CASE WHEN m.lower_is_better
                         THEN r.score_canonical ELSE -r.score_canonical END ASC,
                    r.composite_slug ASC,
                    COALESCE(r.protocol_condition, '') ASC
            ) = 1
            """
        ).fetchall()
        merged_cand_cols = [d[0] for d in con.description]
    except duckdb.CatalogException:
        merged_cand, merged_cand_cols = [], []

    merged_grouped: dict[str, list[dict]] = defaultdict(list)
    for r in merged_cand:
        rec = dict(zip(merged_cand_cols, r))
        merged_grouped[rec["merged_eval_id"]].append(rec)

    for merged_eval_id, peer_rows in merged_grouped.items():
        first = peer_rows[0]
        lower_is_better = bool(first["lower_is_better"])
        peer_rows.sort(key=lambda r: r["model_route_id"])
        peer_rows.sort(
            key=lambda r: r["score_canonical"], reverse=not lower_is_better
        )
        total = len(peer_rows)
        scores_out = []
        position = 0
        previous_score = None
        for idx, rec in enumerate(peer_rows, start=1):
            sc = rec["score_canonical"]
            if previous_score is None or sc != previous_score:
                position = idx
                previous_score = sc
            cell = {
                "model_route_id":    rec["model_route_id"],
                "model_family_id":   rec["model_family_id"]
                                       or rec["model_id"]
                                       or rec["model_key"],
                "model_family_name": rec["model_family_name"] or "",
                "developer":         rec["developer"] or "",
                "variant_key":       "default",
                "score":             sc,
                "rank":              position,
                "total":             total,
                "submission_count":  1,
                "submission_axis":   "default",
                "temperature":       rec["temperature"],
                "max_tokens":        rec["max_tokens"],
                "source_composite_slug": rec["composite_slug"],
            }
            scores_out.append(cell)
            by_model[rec["model_route_id"]][merged_eval_id][
                first["metric_summary_id"]
            ] = {
                "score":            sc,
                "rank":             position,
                "total":            total,
                "submission_count": 1,
                "submission_axis":  "default",
                "temperature":      rec["temperature"],
                "max_tokens":       rec["max_tokens"],
            }
        group = _classify_metric_group(
            None, first["preferred_metric_display_name"]
        )
        evals_out[merged_eval_id] = {
            "evaluation_id":          merged_eval_id,
            "composite_slug":         None,
            "composite_display_name": None,
            "benchmark_id":           first["benchmark_id"],
            "family_id":              first["family_id"],
            "family_display_name":    first["family_display_name"],
            "parent_benchmark_id":    None,
            "is_slice":               False,
            "is_merged":              True,
            "display_name":           first["display_name"],
            "derived_tags":           json.loads(first["derived_tags"] or "[]"),
            "is_summary_score":       False,
            "summary_score_for":      None,
            "metrics": [{
                "metric_summary_id": first["metric_summary_id"],
                "metric_name":       first["preferred_metric_display_name"] or "",
                "metric_id":         first["preferred_metric_id"],
                "metric_key":        first["preferred_metric_id"],
                "group":             group,
                "group_order":       _METRIC_GROUP_INDEX[group],
                "lower_is_better":   lower_is_better,
                "unit":              None,
                "canonical_min_score": first["canonical_min_score"],
                "canonical_max_score": first["canonical_max_score"],
                "scores":            scores_out,
            }],
        }

    payload = {
        "generated_at":       snapshot_meta["snapshot_id"],
        "config_version":     CONFIG_VERSION,
        # Capability marker for this artifact alone: 2 declares that
        # per-source score cells carry `split`. Consumers that need the
        # split gate on it and fall back when it is absent.
        "comparison_index_version": 2,
        "metric_group_order": list(_METRIC_GROUP_ORDER),
        "evals":              evals_out,
        "by_model":           {
            route: {ev: dict(metrics) for ev, metrics in evs.items()}
            for route, evs in by_model.items()
        },
    }
    return _json_finite(payload)


def write_comparison_index(con, out_dir: Path, snapshot_meta: dict) -> list[Path]:
    """Write the comparison index as the three `comparison_*.parquet` tables,
    so a reader can load one eval or one model's cells on their own.

    Returns the table paths (evals, metrics, scores). `flatten` raises on
    any value the tables cannot reproduce exactly.
    """
    index = build_comparison_index(con, snapshot_meta)
    paths = comparison_tables.write_tables(index, out_dir, snapshot_meta["snapshot_id"])
    # A re-bake into a directory written before the JSON was dropped.
    (out_dir / "comparison-index.json").unlink(missing_ok=True)
    return paths


# ---------------------------------------------------------------------------
# benchmark_index.json
# ---------------------------------------------------------------------------


def write_benchmark_index(con, out_dir: Path, snapshot_meta: dict) -> Path:
    """Per-benchmark cross-composite appearance index.

    Keyed by canonical `benchmark_id`. Each entry lists every composite
    reporting that benchmark, with the primary-metric aggregate stats
    pulled straight from `evals_view`.

    Apples-to-apples warning: different composites can pick different
    primary metrics for the same benchmark (e.g. MMLU as `accuracy` in
    one composite and `normalized_accuracy` in another). Each appearance
    carries its own `primary_metric_id` + display name so consumers can
    detect heterogeneity and choose to compare directly, filter to a
    shared metric, or normalise. We deliberately don't pre-bake any
    cross-appearance roll-up: that's policy, and consumers can compute
    weighted averages from `avg_score` × `models_count` themselves.

    Slice rows (e.g. `gpqa-diamond` under `gpqa`) appear as their own
    keys — they're benchmarks in the dim. `is_slice` and
    `parent_benchmark_id` are at the entry level so consumers can fold
    slices into their parent if they want to.
    """
    has_metrics_count = _column_exists(con, "evals_view", "metrics_count")
    metrics_count_expr = "COALESCE(ev.metrics_count, 0)" if has_metrics_count else "0"

    rows = con.execute(
        f"""
        SELECT
            ev.benchmark_id,
            ev.family_id,
            ev.family_display_name,
            ev.is_slice,
            ev.parent_benchmark_id,
            ev.composite_slug,
            ev.composite_display_name,
            ev.evaluation_id,
            ev.primary_metric_id,
            ev.metric_config.evaluation_description AS primary_metric_display_name,
            ev.metric_config.lower_is_better        AS lower_is_better,
            ev.metric_config.unit                   AS metric_unit,
            ev.metric_config.min_score              AS metric_min_score,
            ev.metric_config.max_score              AS metric_max_score,
            ev.models_count,
            ev.avg_score,
            ev.top_score,
            {metrics_count_expr}                    AS metrics_count
        FROM evals_view ev
        WHERE ev.benchmark_id IS NOT NULL
        ORDER BY ev.benchmark_id, ev.composite_slug
        """
    ).fetchall()
    cols = [d[0] for d in con.description]

    # Merged-view context (spec P6, additive): the benchmark's merged-page
    # default metric, and the modal scale_conversion of each source's rows
    # on that metric — the consumer's signal for "this appearance was
    # rescaled / is unconvertible" on the merged page.
    try:
        preferred = dict(con.execute(
            "SELECT benchmark_id, preferred_metric_id FROM merged_evals_view"
        ).fetchall())
        conv_rows = con.execute(
            """
            SELECT r.benchmark_id, r.composite_slug, r.scale_conversion,
                   COUNT(*) AS n
            FROM eval_results_view r
            JOIN merged_evals_view m
              ON m.benchmark_id = r.benchmark_id
             AND r.metric_id_effective = m.preferred_metric_id
            WHERE NOT r.is_slice AND r.scale_conversion IS NOT NULL
              AND r.is_headline
            GROUP BY 1, 2, 3
            ORDER BY 1, 2, n DESC, 3
            """
        ).fetchall()
    except duckdb.CatalogException:
        preferred, conv_rows = {}, []
    dominant_conversion: dict[tuple[str, str], str] = {}
    for bid_c, slug_c, conversion, _n in conv_rows:
        dominant_conversion.setdefault((bid_c, slug_c), conversion)

    benchmarks: dict[str, dict] = {}
    for r in rows:
        rec = dict(zip(cols, r))
        bid = rec["benchmark_id"]
        entry = benchmarks.get(bid)
        if entry is None:
            entry = {
                "family_id":           rec["family_id"] or bid,
                "family_display_name": rec["family_display_name"]
                                          or rec["family_id"]
                                          or bid,
                "is_slice":            bool(rec["is_slice"]),
                "parent_benchmark_id": rec["parent_benchmark_id"],
                "preferred_metric_id": preferred.get(bid),
                "metrics_count":       0,
                "top_score":           None,
                "appearances":         [],
            }
            benchmarks[bid] = entry
        app_metrics_count = int(rec["metrics_count"] or 0)
        if app_metrics_count > entry["metrics_count"]:
            entry["metrics_count"] = app_metrics_count
        raw_top = rec["top_score"]
        min_s, max_s = rec["metric_min_score"], rec["metric_max_score"]
        if (
            raw_top is not None
            and isinstance(raw_top, (int, float))
            and math.isfinite(raw_top)
            and min_s == 0
            and max_s == 1
            and rec["lower_is_better"] is False
            and 0.0 <= raw_top <= 1.0
        ):
            if entry["top_score"] is None or raw_top > entry["top_score"]:
                entry["top_score"] = float(raw_top)
        entry["appearances"].append({
            "composite_slug":              rec["composite_slug"],
            "composite_display_name":      rec["composite_display_name"]
                                              or rec["composite_slug"],
            "evaluation_id":               rec["evaluation_id"],
            "primary_metric_id":           rec["primary_metric_id"],
            "primary_metric_display_name": rec["primary_metric_display_name"]
                                              or rec["primary_metric_id"],
            "lower_is_better":             None if rec["lower_is_better"] is None
                                                else bool(rec["lower_is_better"]),
            "metric_unit":                 rec["metric_unit"],
            "avg_score":                   rec["avg_score"],
            "top_score":                   rec["top_score"],
            "models_count":                int(rec["models_count"] or 0),
            "metrics_count":               app_metrics_count,
            # Modal scale_conversion of this source's rows on the merged
            # default metric; None when the source doesn't report it.
            "preferred_metric_conversion": dominant_conversion.get(
                (bid, rec["composite_slug"])),
        })

    # Saturation of the benchmark on its lead metric, all sources pooled,
    # and of each reporting org's own evaluations of it (Stage J).
    lead_saturation, org_saturation = _benchmark_saturation(con)
    for bid, entry in benchmarks.items():
        entry["saturation"] = lead_saturation.get(bid)
        entry["saturation_by_evaluator"] = org_saturation.get(bid, {})

    payload = {
        "generated_at":    snapshot_meta["snapshot_id"],
        "config_version":  CONFIG_VERSION,
        "benchmark_count": len(benchmarks),
        "benchmarks":      benchmarks,
    }
    path = out_dir / "benchmark_index.json"
    path.write_text(json.dumps(_json_finite(payload), indent=2, default=_json_default))
    return path


def _benchmark_saturation(con) -> tuple[dict[str, dict], dict[str, dict[str, dict]]]:
    """`saturation_values` at the two benchmark grains, by benchmark id:
    the lead-metric value, and each org's value by evaluator name."""
    if not _table_exists(con, "saturation_values"):
        return {}, {}
    rows = con.execute(
        """
        SELECT grain, scope_id, evaluator, saturation
        FROM saturation_values
        WHERE is_lead AND grain IN ('benchmark', 'benchmark_evaluator')
        ORDER BY grain, scope_id, evaluator
        """
    ).to_arrow_table().to_pylist()
    lead: dict[str, dict] = {}
    by_org: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row["grain"] == "benchmark":
            lead[row["scope_id"]] = row["saturation"]
        else:
            by_org.setdefault(row["scope_id"], {})[row["evaluator"]] = row["saturation"]
    return lead, by_org


def _saturation_block(con) -> dict:
    """Corpus counts over root benchmarks' lead-metric saturation."""
    from eval_card_backend.signals.saturation import (
        CATEGORIES, REASONS, SATURATED_CATEGORIES,
    )

    by_category = dict.fromkeys(CATEGORIES, 0)
    by_reason = dict.fromkeys(REASONS, 0)
    if _table_exists(con, "saturation_values"):
        for category, reason, n in con.execute(
            """
            SELECT v.saturation.category, v.saturation.reason, COUNT(*)
            FROM saturation_values v
            WHERE v.is_lead AND v.grain = 'benchmark'
              AND v.scope_id IN (SELECT benchmark_id FROM evals_view
                                 WHERE NOT is_slice)
            GROUP BY ALL
            """
        ).fetchall():
            if category is not None:
                by_category[category] += int(n)
            else:
                by_reason[reason] += int(n)
    computed = sum(by_category.values())
    return {
        "benchmarks_count":  computed + sum(by_reason.values()),
        "computed_count":    computed,
        "saturated_count":   sum(by_category[c] for c in SATURATED_CATEGORIES),
        "by_category":       by_category,
        "by_reason":         by_reason,
    }


# ---------------------------------------------------------------------------
# peer-ranks.json
# ---------------------------------------------------------------------------


def write_peer_ranks(con, out_dir: Path, snapshot_meta: dict) -> Path:
    """Per-(eval, model) peer rank using each eval's primary metric.

    Frontend shape — `Record<eval_summary_id, Record<model_route_id,
    {position, total}>>`. Used by the model-detail page to attach a
    peer-rank badge to every benchmark cell. Comparison-index already
    carries per-metric ranks under `by_model`, but peer-ranks.json
    is a much smaller, primary-metric-only roll-up the model-detail
    grid loads as a single fetch (rather than scanning every cell's
    metric histograms).

    Pre-v3 the producer published this only at the dataset root and
    unversioned, so consumers that pinned a `warehouse/<snapshot>/`
    URL still hit the live `main`-branch ranks and could drift from
    the pinned views. Emitting it as a sidecar fixes that drift —
    peer-ranks.json now travels with the snapshot.
    """
    rows = con.execute(
        """
        SELECT
            erv.evaluation_id,
            erv.model_route_id,
            erv.position,
            erv.total
        FROM eval_results_view erv
        JOIN evals_view ev
          ON  ev.evaluation_id      = erv.evaluation_id
          AND ev.primary_metric_id  = erv.metric_id
        WHERE erv.score_canonical IS NOT NULL
          AND erv.is_headline
          AND erv.position       IS NOT NULL
          AND erv.total          IS NOT NULL
          AND erv.model_route_id IS NOT NULL
        """
    ).fetchall()

    by_eval: dict[str, dict[str, dict]] = defaultdict(dict)
    for evaluation_id, model_route_id, position, total in rows:
        # If a model appears more than once in the primary-metric set
        # for the same eval (shouldn't happen — eval_results_view is
        # collapsed to one row per (model, benchmark, metric)), keep
        # the better rank.
        existing = by_eval[evaluation_id].get(model_route_id)
        rank_entry = {"position": int(position), "total": int(total)}
        if existing is None or rank_entry["position"] < existing["position"]:
            by_eval[evaluation_id][model_route_id] = rank_entry

    payload = {
        "generated_at":   snapshot_meta["snapshot_id"],
        "config_version": CONFIG_VERSION,
        "ranks":          by_eval,
    }
    path = out_dir / "peer-ranks.json"
    # sort_keys: by-eval dict order follows scan order (run-unstable).
    path.write_text(json.dumps(_json_finite(payload), indent=2, sort_keys=True, default=_json_default))
    return path


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def _json_finite(value):
    """Wire form for non-finite floats: the registry marks a metric bound
    that is unbounded by definition with an infinite float, which JSON
    cannot carry; it is emitted as the string "Infinity" / "-Infinity", the
    form every_eval_ever's schema uses, and NaN as null. Applied to every
    sidecar payload before json.dumps (which would otherwise write the
    invalid literal `Infinity`, unreadable by JSON.parse)."""
    if isinstance(value, float):
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        if math.isnan(value):
            return None
        return value
    if isinstance(value, dict):
        return {k: _json_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(v) for v in value]
    return value


def _json_default(obj):
    """Coerce DuckDB-native types JSON can't serialise."""
    import datetime
    import decimal

    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    if isinstance(obj, decimal.Decimal):
        return float(obj)
    raise TypeError(f"Type not serialisable: {type(obj).__name__}")
