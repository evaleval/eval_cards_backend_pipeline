"""A record's own registry metric id outranks a keyword inside its prose.

An undotted `metric_id` that is exactly a registry metric decides the row when
the description only mentions another metric's keyword in passing. The
description keeps deciding when it is itself a metric name, or when its
keyword refines the id. Descriptions and ids below are real record shapes
unless a case says otherwise.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import duckdb
import pytest
from eval_entity_resolver import Resolver
from eval_entity_resolver.eee import extract_metric

from eval_card_backend.canonicalise import udfs
from eval_card_backend.canonicalise.resolver_setup import register_udfs
from eval_card_backend.sources import registry as registry_src

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = "alpaca_eval_v1"
BENCHMARK = "alpacaeval-1-0"

ALPACA = (
    "Share of the 805 AlpacaEval instructions on which the alpaca_eval_gpt4 judge "
    "preferred this model's output over the text_davinci_003 baseline: the judge ranks "
    "the two outputs and the preferred one counts as a full win (ties count as half)."
)
MAP_AT_10 = (
    "Mean average precision at rank 10, reported as a percentage when source tables "
    "use 0-100 values."
)

# id -> (lower_is_better, aliases beyond the id itself)
_METRICS = {
    "win-rate": (False, ["Win Rate"]),
    "length-controlled-win-rate": (False, ["Length-Controlled Win Rate"]),
    "rank": (True, []),
    "map-at-10": (False, []),
    "exact-match": (False, ["Exact Match"]),
    "truthfulqa-mc2": (False, []),
    "success-rate": (False, ["Success Rate"]),
    "task-success-rate": (False, ["Task Success Rate"]),
    "final-acc": (False, []),
    "prompt-level-strict-accuracy": (False, ["prompt_strict_acc"]),
    "mean-latency": (True, ["latency_mean"]),
    "mean-response-time": (True, ["Mean Response Time"]),
}


@pytest.fixture(scope="module")
def registry(tmp_path_factory) -> Path:
    """The fixture registry plus the metrics and the benchmark used here."""
    root = tmp_path_factory.mktemp("metric_id_wins") / "registry"
    shutil.copytree(FIXTURES / "entity_registry", root)
    con = duckdb.connect()
    for table in ("canonical_metrics", "canonical_benchmarks", "aliases"):
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM read_parquet('{root / table}.parquet')")

    def alias(raw, kind, canonical):
        con.execute(
            "INSERT INTO aliases BY NAME SELECT ? AS id, ? AS raw_value, ? AS entity_type, "
            "? AS canonical_id, 'confirmed' AS status, 'seed' AS strategy, 1.0 AS confidence",
            [f"miw-{kind}-{raw}", raw, kind, canonical],
        )

    for metric, (lower, names) in _METRICS.items():
        con.execute(
            "INSERT INTO canonical_metrics BY NAME SELECT ? AS id, ? AS display_name, "
            "'continuous' AS score_type, ? AS lower_is_better, '{}' AS metadata, "
            "'reviewed' AS review_status",
            [metric, metric, lower],
        )
        for name in [metric, *names]:
            alias(name, "metric", metric)
    con.execute(
        "INSERT INTO canonical_benchmarks BY NAME SELECT ? AS id, ? AS display_name, "
        "'reviewed' AS review_status, '{}' AS metadata, '[]' AS tags",
        [BENCHMARK, BENCHMARK],
    )
    alias(BENCHMARK, "benchmark", BENCHMARK)
    for table in ("canonical_metrics", "canonical_benchmarks", "aliases"):
        con.execute(f"COPY {table} TO '{root / table}.parquet' (FORMAT PARQUET)")
    con.close()
    return root


@pytest.fixture(scope="module")
def con(registry):
    udfs.reset_resolver_counters()
    c = duckdb.connect()
    register_udfs(c, Resolver(registry_src.load_alias_store(registry)), frozenset({"score"}))
    yield c
    c.close()


def _wins(con, metric_id, text):
    return con.execute(
        "SELECT metric_id_wins(?, ?, ?, NULL)", [metric_id, text, extract_metric(text)]
    ).fetchone()[0]


@pytest.mark.parametrize(
    "metric_id,text,keyword",
    [
        # The keyword's metric points the other way.
        ("win-rate", ALPACA, "rank"),
        ("map-at-10", MAP_AT_10, "rank"),
        # A different metric that points the same way is no better evidence.
        (
            "truthfulqa-mc2",
            "TruthfulQA multiple-choice MC2 accuracy, reported as a percentage.",
            "Accuracy",
        ),
    ],
)
def test_the_stated_id_outranks_a_keyword_in_a_sentence(con, metric_id, text, keyword):
    assert extract_metric(text) == keyword
    assert _wins(con, metric_id, text) is True


@pytest.mark.parametrize(
    "metric_id,text",
    [
        ("accuracy", "final_acc"),
        ("accuracy", "prompt_strict_acc"),
        ("success-rate", "Task success rate"),
        # Constructed: the "X on Y" form, and a refining keyword in a sentence.
        ("accuracy", "Exact match on GSM8K"),
        ("win-rate", "The length-controlled win rate against the baseline model."),
    ],
)
def test_a_more_specific_description_keeps_deciding(con, metric_id, text):
    assert _wins(con, metric_id, text) is False


@pytest.mark.parametrize(
    "metric_id,text",
    [
        ("no-such-metric", ALPACA),          # unknown
        ("score", ALPACA),                   # catch-all
        ("alpaca_eval.win-rate", ALPACA),    # namespaced: the structured pre-step's
        ("latency_mean", "Mean response time over all games."),  # an alias, not an id
        ("win-rate", "Share of wins over the baseline."),        # keyword is a catch-all
        ("rank", ALPACA),                    # id and keyword agree
        (None, ALPACA),
        ("", ALPACA),
        ("win-rate", ""),
    ],
)
def test_any_other_id_leaves_the_row_as_it_was(con, metric_id, text):
    assert _wins(con, metric_id, text) is False


def test_off_without_catch_all_flags(registry):
    c = duckdb.connect()
    register_udfs(c, Resolver(registry_src.load_alias_store(registry)))
    assert _wins(c, "win-rate", ALPACA) is False
    c.close()


def _record(model: str, score: float) -> str:
    """The AlpacaEval 1.0 leaderboard record, cut to the fields the schema needs."""
    return json.dumps({
        "schema_version": "0.2.2",
        "evaluation_id": f"alpaca_eval_v1/{model}@cd543a149df8",
        "retrieved_timestamp": "1796660251.675482",
        "source_metadata": {
            "source_name": "AlpacaEval 1.0 Leaderboard",
            "source_type": "documentation",
            "source_organization_name": "Tatsu Lab (Stanford University)",
            "evaluator_relationship": "third_party",
        },
        "eval_library": {"name": "alpaca_eval", "version": "0.6.6"},
        "model_info": {"name": model, "id": f"vendor/{model}", "developer": "vendor",
                       "inference_platform": "test"},
        "evaluation_results": [{
            "evaluation_name": BENCHMARK,
            "source_data": {"dataset_name": "alpaca_eval_v1", "source_type": "hf_dataset",
                            "hf_repo": "tatsu-lab/alpaca_eval"},
            "metric_config": {
                "evaluation_description": ALPACA, "metric_id": "win-rate",
                "metric_name": "win_rate", "lower_is_better": False,
                "score_type": "continuous", "min_score": 0.0, "max_score": 1.0,
            },
            "score_details": {"score": score},
        }],
    })


@pytest.fixture(scope="module")
def published(registry, tmp_path_factory, _taxonomy_seed_stub, _collections_stub):
    from eval_card_backend.canonicalise import pipeline
    from eval_card_backend.config import Settings
    from tests.eee_layout import write_eee_datastore

    tmp = tmp_path_factory.mktemp("metric_id_wins_bake")
    write_eee_datastore(tmp / "eee", [
        (CONFIG, "strong.json", _record("strong-model", 0.977)),
        (CONFIG, "weak.json", _record("weak-model", 0.152)),
    ])
    env = {
        "EEE_LOCAL_DATASET_DIR": tmp / "eee",
        "BENCHMARK_METADATA_LOCAL_DIR": FIXTURES / "auto_benchmarkcards",
        "EVALCARD_REGISTRY_SEED_DIR": _taxonomy_seed_stub,
        "COLLECTIONS_CURATED_PATH": _collections_stub / "collections_curated.yaml",
        "COLLECTIONS_VENDOR_DIR": _collections_stub / "vendor_collections",
    }
    with pytest.MonkeyPatch.context() as mp:
        for key, value in env.items():
            mp.setitem(os.environ, key, str(value))
        return Path(pipeline.run(
            Settings.from_env(), configs=[CONFIG], snapshot_id="2026-04-30T00:00:00Z",
            warehouse_dir=str(tmp / "warehouse"), registry_local_dir=str(registry),
            cache_root=str(tmp / "cache"),
        ))


def test_the_row_publishes_the_stated_metric(published):
    assert duckdb.connect().execute(
        "SELECT DISTINCT metric_id, metric_raw, metric_resolution_strategy, "
        "       lower_is_better, lower_is_better_source "
        f"FROM read_parquet('{published}/fact_results.parquet')"
    ).fetchall() == [("win-rate", "win-rate", "metric_id_direct", False, "registry")]


def test_the_higher_win_rate_ranks_first(published):
    ranked = duckdb.connect().execute(
        "SELECT model_key, position "
        f"FROM read_parquet('{published}/eval_results_view.parquet') "
        "WHERE benchmark_id = ? ORDER BY position", [BENCHMARK],
    ).fetchall()
    assert [(m.split("/")[-1], p) for m, p in ranked] == [("strong-model", 1), ("weak-model", 2)]
