"""Benchmark saturation index: can the top models still be told apart?

S_index = exp(-R_norm^2), R_norm = (s1 - s5) / SE_delta,
SE_delta = sqrt(SE(s1)^2 + SE(s5)^2), SE(s) = sqrt(s(1 - s) / n_eff),
n_eff = N^0.5, over the five best distinct models on a 0 to 1 scale
(evaleval/benchmark-saturation). One value per pool: the headline rows of
one scope (an evaluation, a benchmark, or one reporting org's evaluations
of a benchmark) on one metric.

A score is placed on 0 to 1 by `eval_results_view.score_normalized`: the
canonical score against the registry's bounds for the metric, direction
applied. That is the one placement the pipeline makes; no other scale is
inferred here.

A value that cannot be computed carries a `reason` code instead, so a
reader never re-derives why. Codes, in the order they are checked:

- `no_scores`: no model has a reading on the metric.
- `diagnostic_metric`: the registry marks the metric's role `diagnostic`:
  it describes how a run went, not how well the model did the task.
- `too_few_models`: fewer than five models have one.
- `scale_unknown`: a counted row has no `score_normalized`: the registry
  states no bounds for the metric. The remedy is a registry bound.
- `scores_outside_bounds`: a counted row's canonical score lies outside the
  registry bounds, which `score_normalized` would clamp.
- `direction_unknown`: a counted row states no direction.
- `test_set_size_not_agreed`: the five scores used state different sizes,
  one of them states no one size (its record's counts disagree, or its
  value pools parts of the benchmark), or one states a size the benchmark
  card contradicts.
- `no_test_set_size`: fewer than three of the five state a size and the
  card states no test-set size.
- `zero_standard_error`: the best score is 1 and the fifth 0, so the
  standard error of their difference is 0 while they differ.
"""
from __future__ import annotations

import math
import re
from typing import Any

TOP_N = 5
ALPHA = 0.5
Z = 1.96
# The five scores used give the test-set size when at least this many of
# them record one and none records another.
SIZE_MIN_RECORDED = 3
# A canonical score further than this outside the registry bounds is out of
# bounds; closer is rounding.
BOUNDS_TOLERANCE = 1e-9

REASONS = (
    "no_scores",
    "diagnostic_metric",
    "too_few_models",
    "scale_unknown",
    "scores_outside_bounds",
    "direction_unknown",
    "test_set_size_not_agreed",
    "no_test_set_size",
    "zero_standard_error",
)

CATEGORIES = ("very_low", "low", "moderate", "high", "very_high")

# Categories at which the top models are largely indistinguishable.
SATURATED_CATEGORIES = ("high", "very_high")

SATURATION_STRUCT_SQL = (
    "STRUCT(metric_id VARCHAR, slice_id VARCHAR, \"index\" DOUBLE, "
    "category VARCHAR, is_saturated BOOLEAN, reason VARCHAR, "
    "models_count INTEGER, top_n INTEGER, s1 DOUBLE, s_n DOUBLE, "
    "score_range DOUBLE, s1_reading DOUBLE, s_n_reading DOUBLE, "
    "mean_top DOUBLE, scale_min DOUBLE, scale_max DOUBLE, "
    "lower_is_better BOOLEAN, test_set_size DOUBLE, "
    "test_set_size_source VARCHAR, n_eff DOUBLE, se_delta DOUBLE, "
    "r_norm DOUBLE, statistically_similar BOOLEAN)"
)

# Words that name an evaluation split. A card key made only of the test
# label is the test split; any other key that names one of these words is a
# second candidate for the split the scores ran on.
_EVAL_SPLIT_WORDS = {
    "test", "testing", "testmini", "testdev", "validation", "valid", "val",
    "dev", "development", "eval", "evaluation", "heldout", "public", "private",
}
_TEST_LABELS = ({"test"}, {"testing"}, {"test", "set"})


def _split_words(label: str) -> set[str]:
    words = {w for w in re.split(r"[^a-z]+", label.lower()) if w}
    if {"held", "out"} <= words:
        words.add("heldout")
    return words


def card_test_set_size(breakdown: Any) -> float | None:
    """The test-set size a benchmark card states, else None.

    `breakdown` is the card's `data.size_breakdown` (an object of counts).
    The card states a test-set size when exactly one key is the test split
    (`test`, `testing`, `test set`), its count is a positive whole number,
    and no other key names an evaluation split (validation, dev, testmini,
    held-out, public, ...): with two candidates the card does not say which
    split the scores ran on. A total, a count in the free text, a combined
    label (`dev+test`, `train/test`) or a range is not a test-set size.
    """
    if not isinstance(breakdown, dict):
        return None
    test = [k for k in breakdown if _split_words(k) in _TEST_LABELS]
    if len(test) != 1:
        return None
    if any(_split_words(k) & _EVAL_SPLIT_WORDS for k in breakdown if k != test[0]):
        return None
    n = breakdown[test[0]]
    if isinstance(n, bool) or not isinstance(n, (int, float)) or n <= 0 or n != int(n):
        return None
    return float(n)


def test_set_size(
    recorded: list[float | None], card: float | None, conflict: bool = False
) -> tuple[float | None, str | None, str | None]:
    """`(size, source, reason)` from the sizes the five scores used state
    (`None` where one states none), the card's test-set size, and whether
    one of the five states no one size."""
    stated = {n for n in recorded if n is not None}
    if conflict or len(stated) > 1:
        return None, None, "test_set_size_not_agreed"
    if sum(n is not None for n in recorded) >= SIZE_MIN_RECORDED:
        return stated.pop(), "results", None
    if card is None:
        return None, None, "no_test_set_size"
    if stated and card not in stated:
        return None, None, "test_set_size_not_agreed"
    return card, "card", None


def categorize(index: float) -> str:
    if index < 0.01:
        return "very_low"
    if index < 0.3:
        return "low"
    if index < 0.7:
        return "moderate"
    if index < 0.9:
        return "high"
    return "very_high"


def _standard_error(score: float, n_eff: float) -> float:
    if score <= 0.0 or score >= 1.0:
        return 0.0
    return math.sqrt(score * (1.0 - score) / n_eff)


def saturation_index(top: list[float], test_set_size: float) -> dict:
    """The formula over the best `TOP_N` scores (0 to 1, best first).

    Returns the computed fields, or `{"reason": "zero_standard_error"}`
    when the scores differ but both sit on a boundary.
    """
    s1, s_n = top[0], top[TOP_N - 1]
    n_eff = test_set_size ** ALPHA
    se_delta = math.sqrt(_standard_error(s1, n_eff) ** 2 + _standard_error(s_n, n_eff) ** 2)
    if se_delta == 0.0:
        if s1 != s_n:
            return {"reason": "zero_standard_error"}
        r_norm = 0.0
    else:
        r_norm = (s1 - s_n) / se_delta
    index = min(1.0, max(0.0, math.exp(-(r_norm ** 2))))
    category = categorize(index)
    return {
        "index": index,
        "category": category,
        "is_saturated": category in SATURATED_CATEGORIES,
        "s1": s1,
        "s_n": s_n,
        "score_range": s1 - s_n,
        "mean_top": sum(top[:TOP_N]) / TOP_N,
        "n_eff": n_eff,
        "se_delta": se_delta,
        "r_norm": r_norm,
        "statistically_similar": (s1 - s_n) <= Z * se_delta,
    }


def empty_saturation(metric_id: str | None = None, slice_id: str | None = None) -> dict:
    return {
        "metric_id": metric_id,
        "slice_id": slice_id,
        "index": None,
        "category": None,
        "is_saturated": None,
        "reason": "no_scores",
        "models_count": 0,
        "top_n": TOP_N,
        "s1": None,
        "s_n": None,
        "score_range": None,
        "s1_reading": None,
        "s_n_reading": None,
        "mean_top": None,
        "scale_min": None,
        "scale_max": None,
        "lower_is_better": None,
        "test_set_size": None,
        "test_set_size_source": None,
        "n_eff": None,
        "se_delta": None,
        "r_norm": None,
        "statistically_similar": None,
    }


def assess_pool(pool: dict) -> dict:
    """One pool's published value.

    `pool` keys: `metric_id`, `slice_id`, `models_count`, `diagnostic`,
    `any_unbounded`, `any_outside`, `any_undirected`, `scale_min`,
    `scale_max`, `lower_is_better`, `top` (best first, one
    `{fraction, reading, n, n_conflict}` per model: its best observation,
    at most `TOP_N`) and `card_size`.
    """
    out = empty_saturation(pool.get("metric_id"), pool.get("slice_id"))
    models = int(pool.get("models_count") or 0)
    out["models_count"] = models
    out["scale_min"] = pool.get("scale_min")
    out["scale_max"] = pool.get("scale_max")
    out["lower_is_better"] = pool.get("lower_is_better")

    if models == 0:
        out["reason"] = "no_scores"
    elif pool.get("diagnostic"):
        out["reason"] = "diagnostic_metric"
    elif models < TOP_N:
        out["reason"] = "too_few_models"
    elif pool.get("any_unbounded"):
        out["reason"] = "scale_unknown"
    elif pool.get("any_outside"):
        out["reason"] = "scores_outside_bounds"
    elif pool.get("any_undirected"):
        out["reason"] = "direction_unknown"
    else:
        top = pool["top"][:TOP_N]
        size, source, reason = test_set_size(
            [t["n"] for t in top], pool.get("card_size"),
            any(t["n_conflict"] for t in top),
        )
        out["test_set_size"] = size
        out["test_set_size_source"] = source
        if reason is not None:
            out["reason"] = reason
            return out
        computed = saturation_index([t["fraction"] for t in top], size)
        if "reason" in computed:
            out["reason"] = computed["reason"]
            return out
        out.update(computed)
        out["reason"] = None
        out["s1_reading"] = top[0]["reading"]
        out["s_n_reading"] = top[TOP_N - 1]["reading"]
    return out
