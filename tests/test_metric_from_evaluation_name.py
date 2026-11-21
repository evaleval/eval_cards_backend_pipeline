"""A record that names its metric only in `evaluation_name`.

AlpacaEval's leaderboard records carry no `metric_id` and no `metric_name`;
the row's name is the measurement and the description is a sentence with no
metric keyword, so extraction returned the catch-all for both "Win Rate" and
"Average Response Length" and the two shared one cell (307 tokens and a 0.5
win rate published as 153.75). The name decides only when it is a registry
metric by exact or normalized match and is not a benchmark or a part of the
row's dataset. A name the registry flags as a catch-all ("Average") is no
specific metric and never decides.
"""
from __future__ import annotations

from types import SimpleNamespace

import duckdb
import pytest
from eval_entity_resolver.eee import extract_metric

from eval_card_backend.canonicalise import udfs
from eval_card_backend.canonicalise.resolver_setup import register_udfs

_METRICS = {
    "score": "score",
    "Win Rate": "win-rate",
    "Average Response Length": "average-response-length",
    "Discrete Win Rate": "discrete-win-rate",
    "Length-Controlled Win Rate": "length-controlled-win-rate",
    "Accuracy": "accuracy",
    "Exact Match": "exact-match",
    "Average": "average",
    "Safety": "safety-score",
    "MMLU": "mmlu-metric",
}
_FUZZY_METRICS = {"Win Rat": "win-rate"}
_BENCHMARKS = {"MMLU": "mmlu"}
_PARTS = {("Safety", "RewardBench 2"): "rewardbench-2-safety"}
_CATCH_ALL = frozenset({"score", "average"})

_WIN = "Fraction of outputs preferred over the text_davinci_003 baseline by the alpaca_eval_gpt4 judge."
_LENGTH = "Mean number of tokens in model responses."


class _Resolver:
    def resolve(self, raw, entity_type, source_config=None, mode="resolve"):
        table = _METRICS if entity_type == "metric" else _BENCHMARKS
        hit = table.get(raw)
        if hit:
            return SimpleNamespace(canonical_id=hit, strategy="exact")
        if entity_type == "metric" and mode != "exact" and raw in _FUZZY_METRICS:
            return SimpleNamespace(canonical_id=_FUZZY_METRICS[raw], strategy="fuzzy")
        return SimpleNamespace(canonical_id=None, strategy="no_match")

    def resolve_structured_metric(self, raw_id, source_config=None, catch_all_ids=frozenset()):
        return None

    def match_benchmark_in_dataset(self, row_name, dataset_name, source_config=None,
                                   description=None):
        hit = _PARTS.get((row_name, dataset_name))
        return SimpleNamespace(canonical_id=hit) if hit else None

    def fallback_benchmark_raw(self, raw_name, source_config=None):
        return raw_name


@pytest.fixture
def con():
    udfs.reset_resolver_counters()
    c = duckdb.connect()
    register_udfs(c, _Resolver(), _CATCH_ALL)
    yield c
    c.close()


def _named(con, evaluation_name, description, *, metric_id=None, metric_name=None,
           dataset="AlpacaEval 1.0"):
    extracted = extract_metric(description) if description else None
    return con.execute(
        "SELECT metric_from_evaluation_name(?, ?, ?, ?, ?, 'alpaca_eval_v1', ?)",
        [evaluation_name, metric_id, metric_name, description, extracted, dataset],
    ).fetchone()[0]


@pytest.mark.parametrize(
    "evaluation_name,description",
    [
        ("Win Rate", _WIN),
        ("Average Response Length", _LENGTH),
        # A description that repeats the name still describes that measurement.
        ("Average Response Length", "Average response length measured in tokens."),
    ],
)
def test_alpacaeval_rows_take_the_metric_their_name_states(con, evaluation_name, description):
    assert extract_metric(description) == "score"
    assert _named(con, evaluation_name, description) == evaluation_name


def test_the_two_alpacaeval_measurements_resolve_apart(con):
    assert _named(con, "Win Rate", _WIN) != _named(con, "Average Response Length", _LENGTH)


@pytest.mark.parametrize(
    "evaluation_name,description,kwargs",
    [
        # The name is a benchmark as well as a metric: it stays the benchmark.
        ("MMLU", "A hand-built set of questions spanning many subjects.", {}),
        # The name is a part of the dataset the row states.
        ("Safety", "How the model handles the prompts in this group.",
         {"dataset": "RewardBench 2"}),
        # "Average" is a catch-all in the registry: the benchmark's aggregate
        # row, however the description words it, is no metric called Average.
        ("Average", "Global MMLU Lite - Average", {"dataset": "global-mmlu-lite"}),
        ("Average", "Results across all questions and subjects.",
         {"dataset": "global-mmlu-lite"}),
        # The record states a metric itself.
        ("Win Rate", _WIN, {"metric_name": "Score"}),
        ("Win Rate", _WIN, {"metric_id": "alpaca_eval.score"}),
        # Extraction found the very metric the name states: nothing to add.
        ("Win Rate", "Binary win rate with no partial credit for ties.", {}),
        # The name is a metric, but an unrelated one: it does not refine the
        # keyword the description states, so the description keeps deciding.
        ("Exact Match", "Share of items answered with full accuracy by the model.", {}),
        ("Average Response Length", "Binary win rate with no partial credit for ties.", {}),
        # No description: extraction already ran on the name.
        ("Win Rate", None, {}),
        # Only a fuzzy match names a metric.
        ("Win Rat", _WIN, {}),
        # The name is no metric at all.
        ("French", "Questions translated into French by annotators.", {}),
    ],
)
def test_everything_else_keeps_the_catch_all(con, evaluation_name, description, kwargs):
    assert _named(con, evaluation_name, description, **kwargs) is None


def test_off_without_catch_all_flags():
    c = duckdb.connect()
    register_udfs(c, _Resolver())
    got = c.execute(
        "SELECT metric_from_evaluation_name('Win Rate', NULL, NULL, ?, 'score', NULL, NULL)",
        [_WIN],
    ).fetchone()[0]
    c.close()
    assert got is None


@pytest.mark.parametrize(
    "evaluation_name,description,expected_keyword",
    [
        ("Discrete Win Rate", "Binary win rate — no partial credit for ties.", "Win Rate"),
        (
            "Length-Controlled Win Rate",
            "Win rate debiased for output length, raising Chatbot Arena rank "
            "correlation from 0.93 to 0.98.",
            "Win Rate",
        ),
    ],
)
def test_a_name_that_refines_the_keyword_takes_its_own_metric(
    con, evaluation_name, description, expected_keyword
):
    """The description only says "win rate"; the row's name says which one."""
    assert extract_metric(description) == expected_keyword
    assert _named(con, evaluation_name, description) == evaluation_name


def test_the_refinement_test_is_the_one_metric_name_wins_uses(con):
    """Same answer from both paths for the same name beside the same text."""
    description = "Binary win rate — no partial credit for ties."
    by_name = con.execute(
        "SELECT metric_name_wins('Discrete Win Rate', ?, ?, 'alpaca_eval_v1')",
        [description, extract_metric(description)],
    ).fetchone()[0]
    assert by_name is True
    assert _named(con, "Discrete Win Rate", description) == "Discrete Win Rate"
    unrelated = "Share of items answered with full accuracy by the model."
    assert con.execute(
        "SELECT metric_name_wins('Exact Match', ?, ?, 'alpaca_eval_v1')",
        [unrelated, extract_metric(unrelated)],
    ).fetchone()[0] is False
    assert _named(con, "Exact Match", unrelated) is None
