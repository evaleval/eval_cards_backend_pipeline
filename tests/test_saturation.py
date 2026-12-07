"""Saturation index: the formula against the reference implementation, and
the Stage J pools that feed it (one score per model, the test-set size
from the scores used, every reason a value is absent, and where each grain
is published).
"""
from __future__ import annotations

import json

import duckdb
import pytest

from eval_card_backend.canonicalise import stages
from eval_card_backend.signals import saturation as sat

# Expected values from `compute_saturation_metrics` in
# analyzer/src/metrics/dynamic/saturation_utils.py of evaleval/benchmark-saturation
# at commit 6285e3dda145f575a0ccb3f7f4d70cd429832add, run on each input:
# (top five scores, test-set size, s_index, category, r_norm, se_delta,
#  n_eff, mean_score, is_statistically_similar).
REFERENCE = [
    ([0.9, 0.85, 0.8, 0.75, 0.7], 1000, 0.014752094392597552, "low", 2.0533801921606827, 0.09740037464252968, 31.622776601683793, 0.8, False),
    ([0.91, 0.905, 0.9, 0.899, 0.898], 500, 0.9816120127918037, "very_high", 0.13623196280557134, 0.08808505546621441, 22.360679774997898, 0.9024000000000001, True),
    ([0.5, 0.5, 0.5, 0.5, 0.5], 100, 1.0, "very_high", 0.0, 0.22360679774997896, 10.0, 0.5, True),
    ([1.0, 1.0, 1.0, 1.0, 1.0], 100, 1.0, "very_high", 0.0, 0.0, 10.0, 1.0, True),
    ([0.0, 0.0, 0.0, 0.0, 0.0], 100, 1.0, "very_high", 0.0, 0.0, 10.0, 0.0, True),
    ([1.0, 0.99, 0.98, 0.97, 0.96], 2700, 0.11474264712218564, "low", 1.4714154781913567, 0.02718470791755397, 51.96152422706632, 0.9800000000000001, True),
    ([0.3, 0.2, 0.1, 0.05, 0.0], 50, 0.04829353232248533, "low", 1.740820965423105, 0.17233248332753462, 7.0710678118654755, 0.13, True),
    ([0.62, 0.61, 0.6, 0.59, 0.4], 14042, 5.791112314815088e-06, "very_low", 3.4726338959340577, 0.06335248880038508, 118.49894514298428, 0.564, False),
    ([0.95, 0.94, 0.93, 0.92, 0.91], 1, 0.9877113691199075, "very_high", 0.1111969443499531, 0.359722114972099, 1.0, 0.93, True),
    ([0.8, 0.79, 0.78, 0.77, 0.76], 10_000_000, 3.823236208454995e-07, "very_low", 3.8440861608452277, 0.01040559402841401, 3162.2776601683795, 0.78, False),
    ([0.99, 0.98, 0.6, 0.5, 0.45], 200, 1.1017887707624144e-07, "very_low", 4.002644205606367, 0.13491081701532215, 14.142135623730951, 0.704, False),
]


@pytest.mark.parametrize("top,n,index,category,r_norm,se_delta,n_eff,mean,similar", REFERENCE)
def test_formula_equals_the_reference_utility(top, n, index, category, r_norm, se_delta, n_eff, mean, similar):
    got = sat.saturation_index(top, n)
    assert got["index"] == pytest.approx(index, rel=1e-12, abs=1e-300)
    assert got["category"] == category
    assert got["r_norm"] == pytest.approx(r_norm, rel=1e-12, abs=1e-300)
    assert got["se_delta"] == pytest.approx(se_delta, rel=1e-12, abs=1e-300)
    assert got["n_eff"] == pytest.approx(n_eff, rel=1e-12)
    assert got["mean_top"] == pytest.approx(mean, rel=1e-12, abs=1e-300)
    assert got["statistically_similar"] is similar


def test_top_one_and_fifth_zero_is_refused_where_the_reference_reports_full_saturation():
    # The reference returns R_norm 0, S_index 1.0 ("very_high") for
    # [1.0, 0.9, 0.8, 0.7, 0.0]: the standard error of the difference is 0
    # because both ends sit on a boundary, although the scores are as far
    # apart as they can be. The paper script leaves that index empty.
    assert sat.saturation_index([1.0, 0.9, 0.8, 0.7, 0.0], 300) == {"reason": "zero_standard_error"}


@pytest.mark.parametrize("breakdown,expected", [
    ({"train": 4000, "test": 1000}, 1000.0),
    ({"training": 45, "testing": 45}, 45.0),
    ({"Test set": 250, "Query dataset": 100}, 250.0),
    ({"test": 727}, 727.0),
    # A second evaluation split: the card does not say which one ran.
    ({"train": 9400, "dev": 3200, "test": 3200}, None),
    ({"validation": 1337, "test": 5341}, None),
    ({"testmini": 1000, "test": 5141}, None),
    ({"public": 731, "commercial": 276, "held_out": 858}, None),
    ({"public validation set": 50, "test set": 337}, None),
    # Combined labels, test variants and totals are not the test split.
    ({"train": 166000, "dev+test": 37000}, None),
    ({"train/test": 1000}, None),
    ({"training and testing": 1000}, None),
    ({"easy_test": 500, "hard_test": 500}, None),
    ({"testmini": 1000, "main test": 9000}, None),
    ({"Challenge Set": 2590, "Easy Set": 5197}, None),
    ({"valid": 8016}, None),
    # Not a whole positive count.
    ({"test": "1K to 10K"}, None),
    ({"test": 0}, None),
    ({"test": True}, None),
    (None, None),
    ("Not specified", None),
])
def test_card_size_is_an_unambiguous_test_split_count(breakdown, expected):
    assert sat.card_test_set_size(breakdown) == expected


# ---------------------------------------------------------------------------
# Stage J pools
# ---------------------------------------------------------------------------

def _connect(results, evals, merged=(), diagnostic=()):
    """Minimal view tables with the columns Stage J's saturation reads.

    `results`: dicts with evaluation_id, benchmark_id, model, norm and
    optional metric, canonical, lib, size (one stated item count), sizes
    (a (fewest, most) pair), level, headline, protocol, is_slice.
    `evals`: (evaluation_id, benchmark_id, primary_metric_id, models_count,
    evaluators, card, is_slice); `card` is the card's `data.size_breakdown`.
    `diagnostic`: metric ids the registry marks as diagnostic.
    `merged`: (benchmark_id, grain, preferred, [metric ids], [slice ids]).
    """
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE eval_results_view (
            evaluation_id VARCHAR, benchmark_id VARCHAR, is_slice BOOLEAN,
            metric_id VARCHAR, metric_id_effective VARCHAR,
            model_route_id VARCHAR, model_key VARCHAR,
            score DOUBLE, score_canonical DOUBLE, score_normalized DOUBLE,
            min_score DOUBLE, max_score DOUBLE, lower_is_better BOOLEAN,
            n_items_min INTEGER, n_items_max INTEGER, value_level VARCHAR,
            metric_base_id VARCHAR, is_headline BOOLEAN, protocol_condition VARCHAR
        )
        """
    )
    for r in results:
        metric = r.get("metric", "accuracy")
        norm = r["norm"]
        canonical = r.get("canonical", norm)
        lo, hi = r.get("sizes", (r.get("size"), r.get("size")))
        con.execute(
            "INSERT INTO eval_results_view VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1, ?, "
            "?, ?, ?, ?, ?, ?)",
            [r["evaluation_id"], r["benchmark_id"], r.get("is_slice", False), metric, metric,
             r["model"], r["model"], canonical, canonical, norm, r.get("lib", False),
             lo, hi, r.get("level", "whole"), metric, r.get("headline", True), r.get("protocol")],
        )
    con.execute("CREATE TABLE canonical_metrics (id VARCHAR, metadata VARCHAR)")
    for metric in diagnostic:
        con.execute("INSERT INTO canonical_metrics VALUES (?, ?)", [metric, '{"role": "diagnostic"}'])
    con.execute(
        """
        CREATE TABLE evals_view (
            evaluation_id VARCHAR, benchmark_id VARCHAR, is_slice BOOLEAN,
            primary_metric_id VARCHAR, models_count BIGINT,
            evaluator_names VARCHAR[],
            benchmark_card STRUCT(data STRUCT(size VARCHAR))
        )
        """
    )
    con.execute("CREATE TABLE cards_raw (benchmark_id VARCHAR, card JSON)")
    for eid, bid, primary, models, orgs, card, is_slice in evals:
        con.execute(
            "INSERT INTO evals_view VALUES (?, ?, ?, ?, ?, ?, {'data': {'size': NULL}})",
            [eid, bid, is_slice, primary, models, orgs],
        )
        if card is not None:
            con.execute(
                "INSERT INTO cards_raw VALUES (?, ?)",
                [bid, json.dumps({"data": {"size": None, "size_breakdown": card}})],
            )
    con.execute(
        """
        CREATE TABLE merged_evals_view (
            benchmark_id VARCHAR, grain VARCHAR, preferred_metric_id VARCHAR,
            metrics STRUCT(metric_id VARCHAR)[], slices STRUCT(slice_id VARCHAR)[]
        )
        """
    )
    for bid, grain, preferred, metrics, slices in merged:
        con.execute(
            "INSERT INTO merged_evals_view VALUES (?, ?, ?, ?, ?)",
            [bid, grain, preferred, [{"metric_id": m} for m in metrics],
             [{"slice_id": s} for s in slices]],
        )
    stages.stage_j_saturation(con)
    return con


def _value(con, grain, scope, metric="accuracy", evaluator=None):
    rows = con.execute(
        "SELECT saturation FROM saturation_values WHERE grain = ? AND scope_id = ? "
        "AND metric_id IS NOT DISTINCT FROM ? AND evaluator IS NOT DISTINCT FROM ?",
        [grain, scope, metric, evaluator],
    ).to_arrow_table().to_pylist()
    assert len(rows) == 1
    return rows[0]["saturation"]


def _models(eid, bid, scores, **kw):
    return [dict(evaluation_id=eid, benchmark_id=bid, model=f"m{i}", norm=s, **kw)
            for i, s in enumerate(scores)]


EVAL = ("src%2Fbench", "bench", "accuracy", 6, ["Org"], None, False)
SCORES = [0.9, 0.85, 0.8, 0.75, 0.7, 0.2]


def test_one_score_per_model_the_best():
    # m0 is reported again by a second source at a lower and a higher
    # score; it still fills one place, at its best.
    results = _models("src%2Fbench", "bench", SCORES, size=1000) + [
        dict(evaluation_id="src%2Fbench", benchmark_id="bench", model="m0", norm=0.95, size=1000),
        dict(evaluation_id="src%2Fbench", benchmark_id="bench", model="m0", norm=0.1, size=1000),
    ]
    v = _value(_connect(results, [EVAL]), "evaluation", "src%2Fbench")
    assert v["models_count"] == 6
    # Counted per row, m0 would also take second place and push s5 to 0.75.
    assert (v["s1"], v["s_n"]) == (0.95, 0.7)
    assert v["index"] == pytest.approx(sat.saturation_index([0.95, 0.85, 0.8, 0.75, 0.7], 1000)["index"])


def test_answer_feedback_arms_and_non_headline_rows_are_not_counted():
    results = _models("src%2Fbench", "bench", SCORES, size=1000) + [
        dict(evaluation_id="src%2Fbench", benchmark_id="bench", model="m5", norm=1.0, size=1000,
             protocol='{"feedback":"answer_feedback"}'),
        dict(evaluation_id="src%2Fbench", benchmark_id="bench", model="m4", norm=0.99, size=1000,
             headline=False),
    ]
    v = _value(_connect(results, [EVAL]), "evaluation", "src%2Fbench")
    assert (v["s1"], v["s_n"]) == (0.9, 0.7)


def test_size_comes_from_the_scores_used():
    # Four of the five best scores were run on 250 items; many lower-ranked
    # models record the full 5,761. The size is the one the five record,
    # each model's size read from the observation that gave its score.
    results = _models("src%2Fbench", "bench", [0.9, 0.85, 0.8, 0.75], size=250)
    results += [dict(evaluation_id="src%2Fbench", benchmark_id="bench", model="m4", norm=0.7)]
    results += [dict(evaluation_id="src%2Fbench", benchmark_id="bench", model="m0", norm=0.5, size=5761)]
    results += [dict(evaluation_id="src%2Fbench", benchmark_id="bench", model=f"low{i}", norm=0.1, size=5761)
                for i in range(20)]
    v = _value(_connect(results, [EVAL]), "evaluation", "src%2Fbench")
    assert (v["test_set_size"], v["test_set_size_source"]) == (250.0, "results")


def test_a_row_whose_counts_disagree_states_no_size():
    # One of the five states 198 and 792 (198 questions run four times).
    results = _models("src%2Fbench", "bench", SCORES, size=198)
    results[2] = dict(results[2], sizes=(198, 792))
    v = _value(_connect(results, [EVAL]), "evaluation", "src%2Fbench")
    assert (v["reason"], v["test_set_size"]) == ("test_set_size_not_agreed", None)


@pytest.mark.parametrize("level", ["pooled_parts", "derived"])
def test_a_value_pooled_from_parts_states_no_size(level):
    results = _models("src%2Fbench", "bench", SCORES, size=1000)
    results[4] = dict(results[4], level=level)
    v = _value(_connect(results, [EVAL]), "evaluation", "src%2Fbench")
    assert v["reason"] == "test_set_size_not_agreed"


def test_a_diagnostic_metric_is_not_indexed():
    results = _models("src%2Fbench", "bench", SCORES, size=1000)
    v = _value(_connect(results, [EVAL], diagnostic=["accuracy"]), "evaluation", "src%2Fbench")
    assert (v["reason"], v["index"], v["models_count"]) == ("diagnostic_metric", None, 6)


@pytest.mark.parametrize("sizes,card,expected", [
    # Three of the five record one size and none another; the sixth model
    # is not among the five.
    ([100, 100, 100, None, None, 200], None, (100.0, "results", None)),
    ([100, 100, 100, 100, 100, 200], {"test": 2700}, (100.0, "results", None)),
    # Two sizes among the five: no size, whatever the card says.
    ([100, 100, 100, 100, 200, None], {"test": 2700}, (None, None, "test_set_size_not_agreed")),
    # Fewer than three record one: the card, when it does not contradict them.
    ([100, None, None, None, None, None], {"test": 100}, (100.0, "card", None)),
    ([100, None, None, None, None, None], {"test": 2700}, (None, None, "test_set_size_not_agreed")),
    ([None] * 6, {"train": 9000, "test": 2700}, (2700.0, "card", None)),
    ([None] * 6, {"validation": 500, "test": 2700}, (None, None, "no_test_set_size")),
    ([100, 100, None, None, None, 100], None, (None, None, "no_test_set_size")),
])
def test_size_agreement_and_card_fallback(sizes, card, expected):
    results = [dict(evaluation_id="src%2Fbench", benchmark_id="bench", model=f"m{i}", norm=s, size=n)
               for i, (s, n) in enumerate(zip(SCORES, sizes))]
    evals = [("src%2Fbench", "bench", "accuracy", 6, ["Org"], card, False)]
    v = _value(_connect(results, evals), "evaluation", "src%2Fbench")
    assert (v["test_set_size"], v["test_set_size_source"], v["reason"]) == expected
    assert (v["index"] is None) == (expected[2] is not None)


@pytest.mark.parametrize("change,reason", [
    (lambda rs: rs[:4], "too_few_models"),
    (lambda rs: [dict(rs[0], canonical=1250.0, norm=None)] + rs[1:], "scale_unknown"),
    # 1.01 on a 0 to 1 metric: `score_normalized` clamps it to 1.0.
    (lambda rs: [dict(rs[0], canonical=1.01, norm=1.0)] + rs[1:], "scores_outside_bounds"),
    (lambda rs: [dict(rs[0], lib=None)] + rs[1:], "direction_unknown"),
    (lambda rs: [dict(r, size=None) for r in rs], "no_test_set_size"),
    (lambda rs: [dict(rs[0], norm=1.0), *rs[1:4], dict(rs[4], norm=0.0)], "zero_standard_error"),
])
def test_each_reason_a_value_is_absent(change, reason):
    results = change(_models("src%2Fbench", "bench", SCORES[:5], size=1000))
    v = _value(_connect(results, [EVAL]), "evaluation", "src%2Fbench")
    assert v["reason"] == reason
    assert v["index"] is None and v["category"] is None and v["is_saturated"] is None
    assert v["score_range"] is None


def test_zero_standard_error_keeps_the_test_set_size():
    results = _models("src%2Fbench", "bench", [1.0, 0.9, 0.8, 0.7, 0.0], size=1000)
    v = _value(_connect(results, [EVAL]), "evaluation", "src%2Fbench")
    assert (v["reason"], v["test_set_size"], v["test_set_size_source"]) == (
        "zero_standard_error", 1000.0, "results")


def test_a_computed_value_carries_its_range_and_saturated_flag():
    tight = _models("src%2Fbench", "bench", [0.91, 0.905, 0.9, 0.899, 0.898], size=500)
    v = _value(_connect(tight, [EVAL]), "evaluation", "src%2Fbench")
    assert v["score_range"] == pytest.approx(0.012)
    assert (v["category"], v["is_saturated"]) == ("very_high", True)
    spread = _models("src%2Fbench", "bench", SCORES, size=1000)
    v = _value(_connect(spread, [EVAL]), "evaluation", "src%2Fbench")
    assert (v["category"], v["is_saturated"]) == ("low", False)


def test_a_default_metric_with_no_rows_publishes_no_scores():
    evals = [EVAL, ("src%2Fempty", "empty", "accuracy", 0, ["Org"], None, False)]
    con = _connect(_models("src%2Fbench", "bench", SCORES, size=1000), evals)
    v = _value(con, "evaluation", "src%2Fempty")
    assert (v["reason"], v["models_count"], v["metric_id"]) == ("no_scores", 0, "accuracy")
    row = con.execute(
        "SELECT saturation.reason, [m.reason FOR m IN saturation_by_metric] FROM evals_view "
        "WHERE evaluation_id = 'src%2Fempty'"
    ).fetchone()
    assert row == ("no_scores", ["no_scores"])


def test_each_grain_reads_its_own_pool_and_lead_metric():
    # Two sources of one benchmark: org A reports models m0-m4 on accuracy,
    # org B reports m5-m9 on accuracy and m0-m4 on f1. The merged page
    # prefers accuracy; org B's own lead is accuracy (its largest eval).
    a = _models("a%2Fbench", "bench", [0.9, 0.89, 0.88, 0.87, 0.86], size=1000)
    b = [dict(r, model=f"n{i}") for i, r in enumerate(_models("b%2Fbench", "bench", [0.5, 0.4, 0.3, 0.2, 0.1], size=1000))]
    f1 = _models("b%2Fbench", "bench", [0.7, 0.6, 0.5, 0.4, 0.3], size=1000, metric="f1")
    evals = [
        ("a%2Fbench", "bench", "accuracy", 5, ["A"], None, False),
        ("b%2Fbench", "bench", "accuracy", 10, ["B"], None, False),
    ]
    merged = [("bench", "benchmark", "accuracy", ["accuracy", "f1"], [])]
    con = _connect(a + b + f1, evals, merged)

    pooled = _value(con, "benchmark", "bench")
    assert pooled["models_count"] == 10
    assert (pooled["s1"], pooled["s_n"]) == (0.9, 0.86)
    only_b = _value(con, "benchmark_evaluator", "bench", evaluator="B")
    assert (only_b["s1"], only_b["s_n"]) == (0.5, 0.1)
    assert _value(con, "evaluation", "a%2Fbench")["s_n"] == 0.86

    sat_row, by_metric = con.execute(
        "SELECT saturation, saturation_by_metric FROM merged_evals_view"
    ).to_arrow_table().to_pylist()[0].values()
    assert sat_row == pooled
    assert [m["metric_id"] for m in by_metric] == ["accuracy", "f1"]
    assert by_metric[1]["s1"] == 0.7
    ev_b = con.execute(
        "SELECT saturation.metric_id, [m.metric_id FOR m IN saturation_by_metric] "
        "FROM evals_view WHERE evaluation_id = 'b%2Fbench'"
    ).fetchone()
    assert ev_b == ("accuracy", ["accuracy", "f1"])


def test_a_slice_grain_merged_row_reads_each_slice():
    rows = _models("s%2Fpart", "part", SCORES, size=1000, is_slice=True)
    evals = [("s%2Fpart", "part", "accuracy", 6, ["S"], None, True)]
    merged = [("whole", "slice", "accuracy", ["accuracy"], ["part"])]
    con = _connect(rows, evals, merged)
    sat_row, by_metric = con.execute(
        "SELECT saturation, saturation_by_metric FROM merged_evals_view"
    ).to_arrow_table().to_pylist()[0].values()
    assert sat_row["slice_id"] == "part" and sat_row["index"] is not None
    assert by_metric == [sat_row]
