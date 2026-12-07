"""Saturation rules on one hand-built set of view tables.

The pools are built once and read by every test. Expected values are
written out from the formula S = exp(-R^2), R = (s1 - s5) / SE_delta,
SE_delta^2 = (s1(1 - s1) + s5(1 - s5)) / sqrt(N).
"""
from __future__ import annotations

import json

import duckdb
import pytest

from eval_card_backend.canonicalise import stages
from eval_card_backend.signals import saturation as sat

FEEDBACK = '{"feedback":"answer_feedback"}'
TOP = [0.9, 0.8, 0.7, 0.6, 0.5]


def _row(eid, model, norm, **kw):
    return dict(eid=eid, model=model, norm=norm, **kw)


def _rows(bench, norms, sizes=None, *, eid=None, prefix=None, canonicals=None, levels=None, **kw):
    """One row per score in `<bench>/e`, models `<bench>0`, `<bench>1`, ...;
    a size given as a pair is (n_items_min, n_items_max)."""
    out = []
    for i, norm in enumerate(norms):
        r = _row(eid or f"{bench}/e", f"{prefix or bench}{i}", norm, **kw)
        n = sizes[i] if sizes else None
        r["sizes"] = n if isinstance(n, tuple) else (n, n)
        if canonicals:
            r["canonical"] = canonicals[i]
        if levels and i in levels:
            r["level"] = levels[i]
        out.append(r)
    return out


ROWS = [
    # Only count0..count4 are counted: a NULL raw score, a NULL canonical
    # score, a non-headline row and an answer-feedback arm are left out.
    *_rows("count", TOP, [10000] * 5),
    _row("count/e", "count0", 0.99, score=None, canonical=0.99, size=10000),
    _row("count/e", "count0", 0.98, score=0.98, canonical=None, size=10000),
    _row("count/e", "count0", 0.97, headline=False, size=10000),
    _row("count/e", "count0", 0.96, protocol=FEEDBACK, size=10000),
    _row("count/e", "count9", 0.1, score=None, canonical=0.1, size=10000),
    # The raw metric id differs from the effective one.
    *_rows("ids", [0.6, 0.58, 0.55, 0.52, 0.5], [100] * 5, metric="acc_raw", eff="acc"),
    # OrgA reports f1 in lead/a and em in lead/b.
    *_rows("lead", TOP, [100] * 5, eid="lead/a", metric="f1"),
    *_rows("lead", TOP, [100] * 5, eid="lead/b", metric="em"),
    # Lower is better on 0 to 100: an error of 7.5 is the best score.
    *_rows("lower", [0.925, 0.9, 0.85, 0.8, 0.75], [1000] * 5,
           canonicals=[7.5, 10.0, 15.0, 20.0, 25.0], lib=True, hi=100.0),
    # A sixth model below the registry minimum.
    *_rows("out6", TOP, [100] * 5),
    _row("out6/e", "low", 0.0, canonical=-0.2, size=100),
    # Within 1e-9 of a bound is inside; further is outside.
    *_rows("tolin", [1.0, 0.8, 0.7, 0.6, 0.5], [100] * 5, canonicals=[1 + 5e-10, 0.8, 0.7, 0.6, 0.5]),
    _row("tolin/e", "low", 0.0, canonical=-5e-10, size=100),
    *_rows("tolout", [1.0, 0.8, 0.7, 0.6, 0.5], [100] * 5, canonicals=[1 + 2e-9, 0.8, 0.7, 0.6, 0.5]),
    # Shared minimum, mixed maximum, mixed direction.
    _row("mixed/e", "x0", 0.9, canonical=90.0, hi=100.0, size=10000),
    _row("mixed/e", "x1", 0.8, canonical=0.2, lib=True, size=10000),
    *[_row("mixed/e", f"x{i}", s, size=10000) for i, s in [(2, 0.7), (3, 0.6), (4, 0.5)]],
    # Pools where several reasons hold; the first in order is published.
    *_rows("rdiag", TOP[:4], metric="latency_p50", base="latency"),
    _row("rdiag/e", "rdiag0", None, canonical=900.0, metric="latency_p50", base="latency"),
    *_rows("rfew", [0.9, 0.8], [100] * 2),
    _row("rfew/e", "u", None, canonical=1250.0),
    _row("rfew/e", "o", 1.0, canonical=1.5),
    *_rows("rscale", [0.9, 0.8, 0.7], [100] * 3),
    _row("rscale/e", "u", None, canonical=1250.0, size=100),
    _row("rscale/e", "o", 1.0, canonical=1.5, lib=None, size=100),
    *_rows("rout", [0.9, 0.8, 0.7], [100] * 3),
    _row("rout/e", "o", 1.0, canonical=1.5, size=100),
    _row("rout/e", "d", 0.5, lib=None, sizes=(100, 400)),
    *_rows("rdir", [0.9, 0.8, 0.7, 0.6], [100, 100, 100, 200]),
    _row("rdir/e", "d", 0.5, lib=None, size=100),
    *_rows("rzero", [1.0, 0.9, 0.8, 0.7, 0.0], [100] * 5),
    # One model in two sources under two keys and one route; k5 has no route.
    *[_row("ident/a", f"r{i}", s, key=f"ka{i}", size=10000) for i, s in enumerate(TOP[:4])],
    _row("ident/b", "r0", 0.85, key="kb0", size=10000),
    _row("ident/b", None, 0.5, key="k5", size=10000),
    # Equal scores within one model; the row that must lose comes first.
    _row("tieobs/e", "a", 0.95, canonical=0.95),
    _row("tieobs/e", "a", 0.95, canonical=95.0, hi=100.0),
    _row("tieobs/e", "b", 0.9, size=200),
    _row("tieobs/e", "b", 0.9, size=100),
    _row("tieobs/e", "c", 0.8),
    _row("tieobs/e", "c", 0.8, size=100),
    _row("tieobs/e", "d", 0.7, size=100, level="pooled_parts"),
    _row("tieobs/e", "d", 0.7, size=100),
    _row("tieobs/e", "e", 0.6),
    _row("tieeval/b", "u0", 0.9, size=500),
    *_rows("tieeval", TOP, [300] * 5, eid="tieeval/a", prefix="u"),
    # Two models tie for fifth place.
    *[_row("tietop/e", f"a{i}", s, size=100) for i, s in enumerate(TOP[:4])],
    _row("tietop/e", "q5", 0.5, size=200),
    _row("tietop/e", "p5", 0.5, size=100),
    # Test-set size.
    *_rows("szpp", [0.5] * 5, [100] * 5, levels={4: "pooled_parts"}),
    *_rows("szdv", [0.5] * 5, [100] * 5, levels={0: "derived"}),
    *_rows("szub", [0.5] * 5, [100, 100, 100, 100, (100, 400)]),
    *_rows("sztwo", [0.5] * 5, [100, 100, 100, 200, None]),
    *_rows("szq3", [0.95, 0.94, 0.93, 0.92, 0.9], [2500, 2500, 2500, None, None]),
    *_rows("szq2", [0.5] * 5, [100, 100, None, None, None]),
    *_rows("szcard", [0.92, 0.9, 0.85, 0.82, 0.8], [400, None, None, None, None]),
    *_rows("szcontra", [0.5] * 5, [100, None, None, None, None]),
    *_rows("szcardonly", [0.5] * 5),
    *_rows("szval", [0.5] * 5),
    *_rows("szmini", [0.5] * 5),
    # Two slices of one merged benchmark; s2 has no m_b rows.
    *_rows("s1", TOP, [10000] * 5, metric="m_a", is_slice=True),
    *_rows("s1", [0.6, 0.58, 0.55, 0.52, 0.5], [100] * 5, metric="m_b", is_slice=True),
    *_rows("s2", [0.92, 0.9, 0.85, 0.82, 0.8], [400] * 5, metric="m_a", is_slice=True),
]

# (evaluation_id, primary_metric_id, models_count, evaluator_names)
EVALS = [
    ("count/e", "acc", 5, ["Org"]),
    ("lead/a", "f1", 7, ["OrgA"]),
    ("lead/b", "em", 7, ["OrgA"]),
    ("lead/c", "acc", 3, ["OrgB"]),
    ("lead/d", "bleu", 2, ["OrgA"]),
    ("pref/a", "f1", 9, ["OrgP"]),
    ("pref/b", "em", 4, ["OrgP"]),
    ("rnone/e", "acc", 0, ["Org"]),
    ("s1/e", "m_a", 5, ["OrgS"]),
    ("s2/e", "m_a", 5, ["OrgS"]),
]

# A card's `data.size_breakdown` per benchmark.
CARDS = {
    "szq3": {"test": 9999},
    "szcard": {"train": 1000, "test": 400},
    "szcontra": {"test": 2700},
    "szcardonly": {"train": 9000, "test": 2700},
    "szval": {"validation": 500, "test": 2700},
    "szmini": {"testmini": 1000},
}

# (benchmark_id, grain, preferred_metric_id, metrics, slices)
MERGED = [
    ("pref", "benchmark", "em", ["f1", "em"], []),
    ("multi", "slice", "m_a", ["m_b", "m_a"], ["s2", "s1"]),
]


def _values(r):
    norm = r["norm"]
    canonical = r.get("canonical", norm)
    lo, hi = r.get("sizes", (r.get("size"), r.get("size")))
    metric = r.get("metric", "acc")
    eff = r.get("eff", metric)
    return [r["eid"], r["eid"].split("/")[0], r.get("is_slice", False), metric, eff,
            r["model"], r.get("key", r["model"]), r.get("score", canonical), canonical, norm,
            0.0, r.get("hi", 1.0), r.get("lib", False), lo, hi, r.get("level", "whole"),
            r.get("base", eff), r.get("headline", True), r.get("protocol")]


@pytest.fixture(scope="module")
def con():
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
    for r in ROWS:
        con.execute(f"INSERT INTO eval_results_view VALUES ({', '.join(['?'] * 19)})", _values(r))
    con.execute("CREATE TABLE canonical_metrics (id VARCHAR, metadata VARCHAR)")
    con.execute("""INSERT INTO canonical_metrics VALUES
                   ('latency', '{"role": "diagnostic"}'), ('latency_p50', '{"role": "primary"}')""")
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
    for eid, primary, models, orgs in EVALS:
        bid = eid.split("/")[0]
        con.execute(
            "INSERT INTO evals_view VALUES (?, ?, ?, ?, ?, ?, {'data': {'size': NULL}})",
            [eid, bid, bid in ("s1", "s2"), primary, models, orgs],
        )
    con.execute("CREATE TABLE cards_raw (benchmark_id VARCHAR, card JSON)")
    for bid, breakdown in CARDS.items():
        con.execute("INSERT INTO cards_raw VALUES (?, ?)",
                    [bid, json.dumps({"data": {"size": None, "size_breakdown": breakdown}})])
    con.execute(
        """
        CREATE TABLE merged_evals_view (
            benchmark_id VARCHAR, grain VARCHAR, preferred_metric_id VARCHAR,
            metrics STRUCT(metric_id VARCHAR)[], slices STRUCT(slice_id VARCHAR)[]
        )
        """
    )
    for bid, grain, preferred, metrics, slices in MERGED:
        con.execute("INSERT INTO merged_evals_view VALUES (?, ?, ?, ?, ?)",
                    [bid, grain, preferred, [{"metric_id": m} for m in metrics],
                     [{"slice_id": s} for s in slices]])
    stages.stage_j_saturation(con)
    yield con
    con.close()


def _v(con, scope, grain="evaluation", metric="acc", evaluator=None):
    if grain == "evaluation" and "/" not in scope:
        scope = f"{scope}/e"
    rows = con.execute(
        "SELECT saturation FROM saturation_values WHERE grain = ? AND scope_id = ? "
        "AND metric_id IS NOT DISTINCT FROM ? AND evaluator IS NOT DISTINCT FROM ?",
        [grain, scope, metric, evaluator],
    ).to_arrow_table().to_pylist()
    assert len(rows) == 1, (scope, grain, metric, evaluator, rows)
    return rows[0]["saturation"]


def _pools(con, scope, grain, lead_only=False):
    return con.execute(
        "SELECT evaluator, metric_id FROM saturation_values WHERE grain = ? AND scope_id = ? "
        + ("AND is_lead " if lead_only else "")
        + "ORDER BY evaluator NULLS FIRST, metric_id",
        [grain, scope],
    ).fetchall()


def test_counted_rows_and_the_computed_value(con):
    v = _v(con, "count")
    # count0's four other rows and count9 are not counted.
    assert v["models_count"] == 5
    assert (v["s1"], v["s_n"], v["s1_reading"], v["s_n_reading"]) == (0.9, 0.5, 0.9, 0.5)
    assert (v["test_set_size"], v["test_set_size_source"], v["reason"]) == (10000.0, "results", None)
    assert v["n_eff"] == pytest.approx(100.0)
    assert v["se_delta"] == pytest.approx(0.058309518948453, rel=1e-12)
    assert v["r_norm"] == pytest.approx(6.8599434057003545, rel=1e-12)
    assert v["index"] == pytest.approx(3.652688323446554e-21, rel=1e-9)
    assert (v["category"], v["is_saturated"], v["statistically_similar"]) == ("very_low", False, False)
    assert v["score_range"] == pytest.approx(0.4)
    assert v["mean_top"] == pytest.approx(0.7)
    assert (v["scale_min"], v["scale_max"], v["lower_is_better"], v["top_n"]) == (0.0, 1.0, False, 5)
    assert (v["metric_id"], v["slice_id"]) == ("acc", None)


def test_evaluation_pools_by_metric_id_and_benchmark_by_effective_metric(con):
    assert _pools(con, "ids/e", "evaluation") == [(None, "acc_raw")]
    assert _pools(con, "ids", "benchmark") == [(None, "acc")]
    for v in (_v(con, "ids", metric="acc_raw"), _v(con, "ids", "benchmark", "acc")):
        assert v["index"] == pytest.approx(0.8153958055474629, rel=1e-12)
        assert (v["category"], v["is_saturated"], v["statistically_similar"]) == ("high", True, True)


def test_lead_metric_of_a_benchmark_and_of_each_org(con):
    # lead/a and lead/b tie on 7 models: the smaller evaluation_id leads.
    assert _pools(con, "lead", "benchmark", lead_only=True) == [(None, "f1")]
    assert _pools(con, "lead", "benchmark") == [(None, "em"), (None, "f1")]
    # An org's pool holds its lead metric only; OrgB's has no rows.
    assert _pools(con, "lead", "benchmark_evaluator") == [("OrgA", "f1"), ("OrgB", "acc")]
    assert _pools(con, "lead", "benchmark_evaluator", lead_only=True) == [("OrgA", "f1"), ("OrgB", "acc")]
    assert _v(con, "lead", "benchmark_evaluator", "f1", "OrgA")["models_count"] == 5
    assert _v(con, "lead", "benchmark_evaluator", "acc", "OrgB")["reason"] == "no_scores"
    # The merged page's preferred metric leads over the largest evaluation.
    assert _pools(con, "pref", "benchmark", lead_only=True) == [(None, "em")]


def test_lower_is_better_on_a_0_to_100_scale(con):
    v = _v(con, "lower")
    assert (v["s1"], v["s_n"]) == (0.925, 0.75)
    assert (v["s1_reading"], v["s_n_reading"]) == (7.5, 25.0)
    assert (v["scale_min"], v["scale_max"], v["lower_is_better"]) == (0.0, 100.0, True)
    assert v["index"] == pytest.approx(0.02304948039594417, rel=1e-12)
    assert v["mean_top"] == pytest.approx(0.845)
    assert v["category"] == "low"


def test_bounds_with_tolerance(con):
    out6 = _v(con, "out6")
    assert (out6["reason"], out6["models_count"], out6["index"], out6["test_set_size"]) == (
        "scores_outside_bounds", 6, None, None)
    assert (out6["scale_min"], out6["scale_max"], out6["lower_is_better"]) == (0.0, 1.0, False)
    inside = _v(con, "tolin")
    assert (inside["reason"], inside["s1"], inside["s1_reading"]) == (None, 1.0, 1 + 5e-10)
    assert inside["index"] == pytest.approx(4.5399929762484935e-05, rel=1e-12)
    assert _v(con, "tolout")["reason"] == "scores_outside_bounds"


def test_scale_metadata_published_only_when_shared(con):
    v = _v(con, "mixed")
    assert (v["scale_min"], v["scale_max"], v["lower_is_better"]) == (0.0, None, None)
    assert (v["s1_reading"], v["s_n_reading"]) == (90.0, 0.5)
    assert v["index"] == pytest.approx(3.652688323446554e-21, rel=1e-9)


@pytest.mark.parametrize("scope,reason,models,scale", [
    ("rnone", "no_scores", 0, (None, None, None)),
    # diagnostic, too few and an unbounded row: diagnostic.
    ("rdiag", "diagnostic_metric", 4, (None, None, False)),
    # too few, unbounded and outside: too few.
    ("rfew", "too_few_models", 4, (None, None, False)),
    # unbounded, outside and undirected: unbounded.
    ("rscale", "scale_unknown", 5, (None, None, None)),
    # outside, undirected and a size conflict: outside.
    ("rout", "scores_outside_bounds", 5, (0.0, 1.0, None)),
    # undirected and two sizes: undirected.
    ("rdir", "direction_unknown", 5, (0.0, 1.0, None)),
    ("rzero", "zero_standard_error", 5, (0.0, 1.0, False)),
])
def test_first_reason_in_order_is_published(con, scope, reason, models, scale):
    v = _v(con, scope, metric="latency_p50" if scope == "rdiag" else "acc")
    assert (v["reason"], v["models_count"]) == (reason, models)
    assert (v["scale_min"], v["scale_max"], v["lower_is_better"]) == scale
    assert v["index"] is None and v["category"] is None and v["is_saturated"] is None
    assert v["s1_reading"] is None and v["s_n_reading"] is None


def test_zero_standard_error_keeps_its_size(con):
    v = _v(con, "rzero")
    assert (v["test_set_size"], v["test_set_size_source"]) == (100.0, "results")


def test_model_identity_is_the_route_else_the_key(con):
    v = _v(con, "ident", "benchmark")
    assert v["models_count"] == 5
    assert (v["s1"], v["s_n"]) == (0.9, 0.5)


def test_best_observation_ties(con):
    # a: higher canonical reading. b: smaller size. c: a row with a size.
    # d: a row with no size conflict. Three of the five then state 100.
    v = _v(con, "tieobs")
    assert (v["s1"], v["s1_reading"], v["s_n"]) == (0.95, 95.0, 0.6)
    assert (v["test_set_size"], v["test_set_size_source"], v["reason"]) == (100.0, "results", None)
    assert v["index"] == pytest.approx(0.01411002748489613, rel=1e-12)
    assert (v["category"], v["scale_max"]) == ("low", None)
    # u0 scores 0.9 in tieeval/a (300 items) and tieeval/b (500): the
    # smaller evaluation_id gives the observation.
    v = _v(con, "tieeval", "benchmark")
    assert (v["models_count"], v["test_set_size"], v["reason"]) == (5, 300.0, None)
    assert v["index"] == pytest.approx(0.0002884965790681271, rel=1e-12)


def test_fifth_place_tie_takes_the_smaller_model_id(con):
    v = _v(con, "tietop")
    assert v["models_count"] == 6
    assert (v["test_set_size"], v["test_set_size_source"], v["reason"]) == (100.0, "results", None)
    assert v["index"] == pytest.approx(0.009041932521329801, rel=1e-12)
    assert (v["category"], v["is_saturated"]) == ("very_low", False)


@pytest.mark.parametrize("scope,size,source,reason", [
    ("szpp", None, None, "test_set_size_not_agreed"),
    ("szdv", None, None, "test_set_size_not_agreed"),
    ("szub", None, None, "test_set_size_not_agreed"),
    ("sztwo", None, None, "test_set_size_not_agreed"),
    # Three state 2500: the results win over the card's 9999.
    ("szq3", 2500.0, "results", None),
    ("szq2", None, None, "no_test_set_size"),
    ("szcard", 400.0, "card", None),
    ("szcontra", None, None, "test_set_size_not_agreed"),
    ("szcardonly", 2700.0, "card", None),
    ("szval", None, None, "no_test_set_size"),
    ("szmini", None, None, "no_test_set_size"),
])
def test_test_set_size(con, scope, size, source, reason):
    v = _v(con, scope)
    assert (v["test_set_size"], v["test_set_size_source"], v["reason"]) == (size, source, reason)
    assert (v["index"] is None) == (reason is not None)


@pytest.mark.parametrize("scope,index,category,saturated", [
    ("szcard", 0.29145294428993146, "low", False),
    ("szq3", 0.40289032152913407, "moderate", False),
    ("szcardonly", 1.0, "very_high", True),
])
def test_category_of_computed_values(con, scope, index, category, saturated):
    v = _v(con, scope)
    assert v["index"] == pytest.approx(index, rel=1e-12)
    assert (v["category"], v["is_saturated"]) == (category, saturated)


@pytest.mark.parametrize("index,category", [
    (0.0, "very_low"), (0.0099999, "very_low"), (0.01, "low"), (0.0100001, "low"),
    (0.2999999, "low"), (0.3, "moderate"), (0.3000001, "moderate"),
    (0.6999999, "moderate"), (0.7, "high"), (0.7000001, "high"),
    (0.8999999, "high"), (0.9, "very_high"), (0.9000001, "very_high"), (1.0, "very_high"),
])
def test_category_thresholds(index, category):
    assert sat.categorize(index) == category


def test_merged_slice_page_order_and_default(con):
    sat_row, by_metric = con.execute(
        "SELECT saturation, saturation_by_metric FROM merged_evals_view WHERE benchmark_id = 'multi'"
    ).fetchone()
    # slices[] order, then metrics[] order within each slice.
    assert [(m["slice_id"], m["metric_id"], m["reason"], m["models_count"], m["s1"]) for m in by_metric] == [
        ("s2", "m_b", "no_scores", 0, None),
        ("s2", "m_a", None, 5, 0.92),
        ("s1", "m_b", None, 5, 0.6),
        ("s1", "m_a", None, 5, 0.9),
    ]
    # Default: the first slice on the preferred metric.
    assert (sat_row["slice_id"], sat_row["metric_id"], sat_row["s1"]) == ("s2", "m_a", 0.92)
    assert sat_row["index"] == pytest.approx(0.29145294428993146, rel=1e-12)
    pref = con.execute(
        "SELECT saturation.metric_id, [m.metric_id FOR m IN saturation_by_metric] "
        "FROM merged_evals_view WHERE benchmark_id = 'pref'"
    ).fetchone()
    assert pref == ("em", ["f1", "em"])


def _helm(k, mx, total):
    return json.dumps({"description": f"min=1, mean=2, max={mx}, sum={total} ({k})"})


# (details, num_samples, source_data, (n_items_min, n_items_max))
STATED = [
    ({}, None, None, (None, None)),
    ({}, 100, None, (100, 100)),
    ({}, 0, None, (None, None)),
    ({}, -5, {"samples_number": 50}, (50, 50)),
    ({}, 100, {"samples_number": 120}, (100, 120)),
    ({}, None, {"samples_number": "abc", "sample_ids": []}, (None, None)),
    ({}, None, {"additional_details": {"samples_number": 77}}, (77, 77)),
    # HAL: the 33 tasks run, beside the 214 of the full benchmark.
    ({}, None, {"additional_details": {"tasks_evaluated": 33, "full_benchmark_size": 214}}, (33, 33)),
    # A dataset total is not a count of the items scored.
    ({}, None, {"additional_details": {"dataset_total_questions": 500}}, (None, None)),
    ({}, None, {"sample_ids": ["a", "a", "b"]}, (2, 2)),
    # HELM: one run of up to 50 items; three runs of up to 50 summing to 135.
    ({"acc - # eval": _helm(1, 50, 50)}, None, None, (50, 50)),
    ({"acc - # eval": _helm(3, 50, 135)}, None, None, (50, 135)),
    ({"acc - # eval": _helm(1, 0, 0), "acc - # train": _helm(1, 900, 900)}, None, None, (None, None)),
    # A trial count is not an item count: 445 trials may run on 89 tasks.
    ({"n_trials": "445", "successes": "54"}, 445, None, (1, 445)),
    ({"trials": "24", "tasks": "8", "trials_per_task": "3"}, 24, None, (1, 24)),
    ({"n_trials": "330"}, None, None, (1, 330)),
    # Without one, the same counts state one size; HELM's "# trials" is not one.
    ({"successes": "54"}, 445, None, (445, 445)),
    ({"acc - # trials": _helm(1, 3, 3)}, 100, None, (100, 100)),
]


def test_stated_items_from_every_count_a_record_states():
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE t (id INTEGER, sd STRUCT(details MAP(VARCHAR, VARCHAR), "
        "uncertainty STRUCT(num_samples BIGINT)), src VARCHAR)"
    )
    for i, (details, num, src, _) in enumerate(STATED):
        con.execute(
            "INSERT INTO t SELECT ?, {'details': MAP(?::VARCHAR[], ?::VARCHAR[]), "
            "'uncertainty': {'num_samples': ?::BIGINT}}, ?",
            [i, list(details), list(details.values()), num, None if src is None else json.dumps(src)],
        )
    got = con.execute(
        f"SELECT {stages.stated_items_sql('sd', 'src')} FROM t ORDER BY id"
    ).fetchall()
    assert got == [expected for *_, expected in STATED]
