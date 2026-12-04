"""Corpus-wide and per-benchmark saturation signal rollups.

Implements the saturation index S_index = exp(-R_norm^2) from
evaleval/benchmark-saturation and the ceiling/headroom rollup that
drives the headline saturation card in Eval Cards.

Distinct-model deduplication is enforced before ranking the top-N scores
so multi-source merged benchmarks (where one model is reported by
several evaluators) never count the same model twice and inflate S_index.
"""
from __future__ import annotations

import math
import re
from statistics import median

CEILING_THRESHOLD = 0.85
SATURATED_AT = 0.7
SATURATION_TOP_N = 5

# Extract a positive sample count from benchmark_card.data.size free text
# (e.g. "500 questions", "2,500 examples", "10k samples"). Skips bare size
# units like GB/MB/tokens so file sizes are never mistaken for test-set N.
_CARD_SIZE_K_RE = re.compile(
    r"(?<!\w)(\d+(?:\.\d+)?)\s*k\b(?:\s*(?:questions?|items?|examples?|samples?|tasks?|problems?|instances?|prompts?|cases?))?",
    re.IGNORECASE,
)
_CARD_SIZE_INT_RE = re.compile(
    r"(?<!\w)(\d{1,3}(?:,\d{3})+|\d{2,7})(?!\s*(?:gb|mb|kb|tb|bytes?|tokens?|parameters?|params?|\.\d))\b",
    re.IGNORECASE,
)


def parse_card_test_set_size(raw: str | None) -> int | None:
    """Parse a positive integer test-set size from benchmark_card.data.size."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    m_k = _CARD_SIZE_K_RE.search(text)
    if m_k:
        try:
            val = int(round(float(m_k.group(1)) * 1000))
            if val >= 5:
                return val
        except ValueError:
            pass
    m_int = _CARD_SIZE_INT_RE.search(text)
    if m_int:
        try:
            val = int(m_int.group(1).replace(",", ""))
            if val >= 5:
                return val
        except ValueError:
            pass
    return None


def compute_saturation_index(
    scores_by_model: dict[str, float] | list[float],
    test_set_size: int | float,
    *,
    top_n: int = SATURATION_TOP_N,
    alpha: float = 0.5,
) -> dict | None:
    """Compute S_index for a single benchmark on normalized [0, 1] scores.

    Accepts either a mapping of `{model_id: score}` (already deduplicated by
    distinct model) or a sequence of distinct-model scores. Returns None when
    inputs are insufficient or out of bounds.
    """
    if not isinstance(test_set_size, (int, float)) or isinstance(test_set_size, bool):
        return None
    if not math.isfinite(test_set_size) or test_set_size <= 0:
        return None

    raw_scores = (
        list(scores_by_model.values())
        if isinstance(scores_by_model, dict)
        else list(scores_by_model)
    )
    valid = [
        float(s)
        for s in raw_scores
        if isinstance(s, (int, float))
        and not isinstance(s, bool)
        and math.isfinite(s)
        and -1e-9 <= s <= 1.0 + 1e-9
    ]
    if len(valid) < top_n:
        return None

    clamped = sorted((min(1.0, max(0.0, s)) for s in valid), reverse=True)
    s1 = clamped[0]
    sn = clamped[top_n - 1]
    n_eff = float(test_set_size) ** alpha

    def _se(s: float) -> float:
        if s <= 0.0 or s >= 1.0:
            return 0.0
        return math.sqrt((s * (1.0 - s)) / n_eff)

    se_delta = math.hypot(_se(s1), _se(sn))
    if se_delta == 0.0:
        if s1 != sn:
            return None
        r_norm = 0.0
    else:
        r_norm = (s1 - sn) / se_delta

    s_index = min(1.0, max(0.0, math.exp(-(r_norm ** 2))))
    if s_index < 0.01:
        category = "very_low"
    elif s_index < 0.3:
        category = "low"
    elif s_index < 0.7:
        category = "moderate"
    elif s_index < 0.9:
        category = "high"
    else:
        category = "very_high"

    return {
        "s1": s1,
        "s_n": sn,
        "score_range": s1 - sn,
        "n_eff": n_eff,
        "se_delta": se_delta,
        "r_norm": r_norm,
        "s_index": s_index,
        "category": category,
        "is_saturated": s_index >= SATURATED_AT,
        "test_set_size": int(round(test_set_size)),
        "distinct_models": len(clamped),
    }


def _table_exists(con, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_name = ?",
        [name],
    ).fetchone()
    return row is not None


def _column_exists(con, table: str, column: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM information_schema.columns "
        "WHERE table_name = ? AND column_name = ?",
        [table, column],
    ).fetchone()
    return row is not None


def compute_benchmark_saturation_rows(con) -> list[dict]:
    """Compute per-benchmark distinct-model normalized top scores and S_index.

    Each distinct model (`COALESCE(model_route_id, model_key)`) contributes at
    most one reading per benchmark (its best normalized score on the lead
    metric), so multi-source merged benchmarks cannot double-count a model.
    """
    if not _table_exists(con, "eval_results_view") or not _table_exists(con, "evals_view"):
        return []

    has_merged = _table_exists(con, "merged_evals_view")
    has_headline = _column_exists(con, "eval_results_view", "is_headline")
    has_canonical = _column_exists(con, "eval_results_view", "score_canonical")
    has_effective = _column_exists(con, "eval_results_view", "metric_id_effective")

    headline_clause = "AND r.is_headline" if has_headline else ""
    reading_expr = "COALESCE(r.score_canonical, r.score)" if has_canonical else "r.score"
    metric_match = (
        "(r.metric_id_effective = lead.metric OR r.metric_id = lead.metric)"
        if has_effective
        else "r.metric_id = lead.metric"
    )
    lead_metric_sql = (
        "COALESCE(ANY_VALUE(m.preferred_metric_id), "
        "arg_max(e.primary_metric_id, struct_pack(mc := e.models_count, id := e.primary_metric_id)))"
        if has_merged
        else "arg_max(e.primary_metric_id, struct_pack(mc := e.models_count, id := e.primary_metric_id))"
    )
    merged_join = (
        "LEFT JOIN merged_evals_view m ON m.benchmark_id = e.benchmark_id"
        if has_merged
        else ""
    )

    per_model_rows = con.execute(
        f"""
        WITH lead AS (
            SELECT e.benchmark_id, {lead_metric_sql} AS metric
            FROM evals_view e
            {merged_join}
            WHERE NOT COALESCE(e.is_slice, FALSE)
              AND e.benchmark_id IS NOT NULL
            GROUP BY 1
        ),
        per_model AS (
            SELECT
                r.benchmark_id,
                COALESCE(r.model_route_id, r.model_key) AS model_id,
                MAX(
                    CASE WHEN COALESCE(r.lower_is_better, FALSE)
                         THEN 1.0 - ({reading_expr} - r.min_score) / (r.max_score - r.min_score)
                         ELSE ({reading_expr} - r.min_score) / (r.max_score - r.min_score)
                    END
                ) AS fraction,
                MODE(TRY_CAST(COALESCE(
                    r.score_details.sample_size,
                    r.source_data.samples_number
                ) AS DOUBLE)) AS sample_size
            FROM eval_results_view r
            JOIN lead
              ON lead.benchmark_id = r.benchmark_id
             AND {metric_match}
            WHERE NOT COALESCE(r.is_slice, FALSE)
              AND {reading_expr} IS NOT NULL
              AND isfinite(r.min_score) AND isfinite(r.max_score)
              AND r.max_score > r.min_score
              AND {reading_expr} BETWEEN r.min_score AND r.max_score
              {headline_clause}
            GROUP BY 1, 2
        )
        SELECT benchmark_id, model_id, fraction, sample_size
        FROM per_model
        ORDER BY benchmark_id ASC, model_id ASC
        """
    ).fetchall()

    card_size_rows = con.execute(
        """
        SELECT benchmark_id, benchmark_card.data.size AS raw_size
        FROM evals_view
        WHERE NOT COALESCE(is_slice, FALSE)
          AND benchmark_id IS NOT NULL
          AND benchmark_card.data.size IS NOT NULL
        ORDER BY benchmark_id ASC, composite_slug ASC
        """
    ).fetchall()

    card_sizes: dict[str, int] = {}
    for bid, raw_size in card_size_rows:
        parsed = parse_card_test_set_size(raw_size)
        if parsed is not None:
            prev = card_sizes.get(bid)
            if prev is None or parsed > prev:
                card_sizes[bid] = parsed

    by_bench_scores: dict[str, dict[str, float]] = {}
    by_bench_size_votes: dict[str, dict[int, int]] = {}
    for bid, model_id, frac, sample_size in per_model_rows:
        if frac is None or not math.isfinite(frac):
            continue
        by_bench_scores.setdefault(bid, {})[model_id] = float(frac)
        if sample_size is not None and math.isfinite(sample_size) and sample_size >= 5:
            n_int = int(round(sample_size))
            votes = by_bench_size_votes.setdefault(bid, {})
            votes[n_int] = votes.get(n_int, 0) + 1

    out: list[dict] = []
    for bid in sorted(by_bench_scores):
        model_scores = by_bench_scores[bid]
        top_score = max(model_scores.values())

        # Agreed result-level test-set size requires >= 3 votes and >= 50% share.
        resolved_size: int | None = None
        size_source: str | None = None
        votes = by_bench_size_votes.get(bid)
        if votes:
            total_votes = sum(votes.values())
            best_n, best_count = max(votes.items(), key=lambda kv: (kv[1], kv[0]))
            if best_count >= 3 and best_count * 2 >= total_votes:
                resolved_size = best_n
                size_source = "results"
        if resolved_size is None and bid in card_sizes:
            resolved_size = card_sizes[bid]
            size_source = "card"

        sat = (
            compute_saturation_index(model_scores, resolved_size)
            if resolved_size is not None
            else None
        )
        out.append({
            "benchmark_id": bid,
            "top_score": top_score,
            "distinct_models": len(model_scores),
            "test_set_size": resolved_size,
            "size_source": size_source,
            "saturation": sat,
        })
    return out


def compute_corpus_saturation(con) -> dict:
    """Corpus-wide saturation rollup emitted into `headline.json`."""
    rows = compute_benchmark_saturation_rows(con)
    top_scores: list[float] = []
    above_85 = 0
    stat_evaluated = 0
    stat_saturated = 0

    for row in rows:
        top = row["top_score"]
        if math.isfinite(top) and 0.0 <= top <= 1.0:
            top_scores.append(top)
            if top >= CEILING_THRESHOLD:
                above_85 += 1
        sat = row["saturation"]
        if sat is not None:
            stat_evaluated += 1
            if sat["is_saturated"]:
                stat_saturated += 1

    median_headroom: float | None = None
    if top_scores:
        med_top = float(median(top_scores))
        median_headroom = max(0.0, round((1.0 - med_top) * 100.0, 1))

    return {
        "benchmarks_above_85_pct": above_85,
        "comparable_benchmarks_count": len(top_scores),
        "median_headroom": median_headroom,
        "statistically_saturated_count": stat_saturated,
        "statistically_evaluated_count": stat_evaluated,
    }
