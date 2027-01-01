"""Kaggle publishes one result per task of a benchmark ("board"), next to the
board's total. `kaggle_boards` puts them on one benchmark with the tasks as its
parts. Board shapes and titles below are ones Kaggle publishes."""
from __future__ import annotations

import duckdb
import pytest

from eval_card_backend.canonicalise.kaggle_boards import Column, classify_board
from tests.test_stage_e_invariants import _run

PERCENT = "percentages"


def _roles(board_name, *columns, slug="b"):
    """`{title: role}` for columns given as (task, title, unit[, is_metric])."""
    named = {}
    cols = []
    for task, title, unit, *metric in columns:
        name = f"kaggle.o.{slug}" + (f".{task}" if task else "")
        named[name] = title
        cols.append(Column(name, title, unit, *metric))
    roles = classify_board("o", slug, board_name, cols)
    return {named[name]: role for name, role in roles.items()}


def test_kaggles_overall_column_is_the_total_even_beside_a_task_titled_score():
    assert _roles("B", ("", "(Overall)", PERCENT), ("score", "Score", PERCENT),
                  ("t1", "t1", PERCENT)) == {
        "(Overall)": "total", "Score": "part", "t1": "part"}


def test_accuracy_outranks_score_as_the_total():
    """BrowseComp: its questions average to Accuracy, and Score is an older
    run of other models."""
    assert _roles("BrowseComp", ("score", "Score", PERCENT),
                  ("accuracy", "Accuracy", "rawPercentages", True),
                  ("task-0001", "browsecomp/task-0001", PERCENT)) == {
        "Score": "part", "Accuracy": "total", "browsecomp/task-0001": "part"}


def test_a_parenthetical_does_not_hide_the_total():
    assert _roles("DAYJOB", ("overall", "Overall (All-Pass %)", "rawValues"),
                  ("t1", "Held-Out Task (finance_1)", PERCENT),
                  ("t2", "Held-Out Task (finance_2)", PERCENT))[
        "Overall (All-Pass %)"] == "total"


def test_releases_side_by_side_have_no_total_and_are_not_parts():
    """LiveCodeBench V1..V6 must never be averaged into one number."""
    assert set(_roles("LiveCodeBench", *(
        (f"v{i}", f"LiveCodeBench V{i}", PERCENT) for i in range(1, 7)
    )).values()) == {"measure"}


def test_two_columns_fitting_a_rule_do_not_decide_the_total():
    roles = _roles("AutoPatchBench", ("a", "Fuzzing Pass Rate", PERCENT),
                   ("b", "Tests Pass Rate", PERCENT))
    assert set(roles.values()) == {"measure"}


def test_cost_beside_a_score_is_a_measure_but_many_columns_in_a_unit_are_tasks():
    roles = _roles("Chess", ("score", "Score", PERCENT),
                   ("cost", "Avg. Cost/Turn", "cents"),
                   *((f"t{i}", f"task {i}", "counts") for i in range(6)))
    assert roles["Avg. Cost/Turn"] == "measure"
    assert {roles[f"task {i}"] for i in range(6)} == {"part"}


def test_tokens_per_turn_is_a_measure_although_the_score_is_also_a_count():
    assert _roles("Checkers", ("score", "Score", "counts"),
                  ("tokens", "Avg. Tokens/Turn", "counts"),
                  ("t1", "token-bucket", "counts")) == {
        "Score": "total", "Avg. Tokens/Turn": "measure", "token-bucket": "part"}


def test_a_column_titled_as_a_metric_is_a_measure_in_the_totals_own_unit():
    roles = _roles("B", ("", "(Overall)", PERCENT), ("f1", "F1", PERCENT, True),
                   ("t1", "t1", PERCENT))
    assert roles == {"(Overall)": "total", "F1": "measure", "t1": "part"}


# -- through the pipeline ---------------------------------------------------


def _record(owner, slug, board_name, results, *, model="openai/gpt-4o"):
    """`results`: (task or "", title, score[, unit])."""
    out = []
    for task, title, score, *unit in results:
        name = f"kaggle.{owner}.{slug}" + (f".{task}" if task else "")
        out.append({
            "evaluation_name": name,
            "source_data": {"dataset_name": slug, "source_type": "url",
                            "url": [f"https://www.kaggle.com/benchmarks/{owner}/{slug}"]},
            "metric_config": {
                "evaluation_description": f"{board_name} - {title}",
                "metric_id": f"{name}.score", "metric_name": "score",
                "lower_is_better": False,
                "additional_details": {"kaggle_task_title": title,
                                       "kaggle_display_type": unit[0] if unit else PERCENT},
            },
            "score_details": {"score": score},
        })
    return {
        "evaluation_id": f"{owner}/{slug}/{model}", "schema_version": "0.3.0",
        "retrieved_timestamp": "2026-12-25T00:00:00Z",
        "model_info": {"developer": "openai", "name": model, "id": model},
        "source_metadata": {
            "source_name": "Kaggle Benchmarks", "source_type": "documentation",
            "source_organization_name": "Kaggle", "evaluator_relationship": "third_party",
            "additional_details": {"benchmark_name": board_name,
                                   "benchmark_owner": owner, "benchmark_slug": slug},
        },
        "eval_library": {"name": "unknown", "version": "unknown"},
        "evaluation_results": out,
    }


def _build(tmp_path, monkeypatch, *records):
    out = _run(tmp_path, monkeypatch, [
        ("kaggle", f"r{i}.json", record) for i, record in enumerate(records)])

    def query(sql):
        for view in ("fact_results", "eval_results_view", "evals_view"):
            sql = sql.replace(f"{{{view}}}", f"read_parquet('{out}/{view}.parquet')")
        return duckdb.connect().execute(sql).fetchall()
    return query


def test_tasks_fold_into_their_board_and_its_total_is_the_score(tmp_path, monkeypatch):
    query = _build(tmp_path, monkeypatch, _record("unlap", "maxxbench", "MaxxBench", [
        ("", "(Overall)", 0.7), ("add-csv", "Add CSV", 1.0), ("fix-io", "Fix IO", 0.0),
        ("cost", "Avg. Cost", 3.0, "cents")]))
    assert query("SELECT benchmark_id, canonical_display_name FROM {evals_view}") == [
        ("kaggle unlap maxxbench", "MaxxBench")]
    assert sorted(query("SELECT score, value_level FROM {eval_results_view}")) == [
        (0.7, "whole"), (3.0, "whole")]
    assert query("SELECT unnest(subtasks).display_name FROM {evals_view} ORDER BY 1") == [
        ("Add CSV",), ("Fix IO",)]


def test_a_model_with_only_task_results_gets_no_board_score(tmp_path, monkeypatch):
    """One answered question is not a score on the benchmark; the result is
    still in the facts."""
    query = _build(
        tmp_path, monkeypatch,
        _record("unlap", "maxxbench", "MaxxBench", [("", "(Overall)", 0.7), ("a", "A", 1.0)]),
        _record("unlap", "maxxbench", "MaxxBench", [("a", "A", 1.0)], model="openai/other"))
    assert query("SELECT score FROM {eval_results_view}") == [(0.7,)]
    assert query("SELECT count(*) FROM {fact_results} WHERE model_raw = 'openai/other'") == [(1,)]


def test_a_known_name_is_trusted_only_from_an_account_that_publishes_it(
    tmp_path, monkeypatch
):
    """`openai/minibench` is the registry's MiniBench and gets no score from
    its questions. `someone/minibench` only shares the title, so it stays a
    benchmark of its own, named apart."""
    query = _build(
        tmp_path, monkeypatch,
        _record("openai", "minibench", "MiniBench", [
            ("accuracy", "Accuracy", 0.6), ("q-1", "minibench/1", 1.0)]),
        _record("someone", "minibench", "MiniBench", [("", "(Overall)", 0.1), ("x", "X", 0.0)]))
    assert sorted(query(
        "SELECT e.benchmark_id, e.canonical_display_name, r.score "
        "FROM {evals_view} e JOIN {eval_results_view} r USING (benchmark_id)")) == [
        ("kaggle someone minibench", "MiniBench (someone)", 0.1),
        ("minibench", "MiniBench", 0.6)]


@pytest.mark.parametrize("titles", [
    ("Binary Accuracy", "Offline Binary Accuracy"),  # both read as accuracy
    ("What is Kaggle?", "What is Kaggle?"),
])
def test_measures_that_would_share_a_cell_are_not_averaged(tmp_path, monkeypatch, titles):
    query = _build(tmp_path, monkeypatch, _record("kaggle", "osworld", "OSWorld", [
        ("a", titles[0], 0.2), ("b", titles[1], 0.6)]))
    assert sorted(query("SELECT score FROM {eval_results_view}")) == [(0.2,), (0.6,)]
