"""Which way a published number is better, and which layer said so.

Precedence: the benchmark's own direction for the metric (a registry fold row
carrying `lower_is_better`) > the registry metric's direction > the record's
`lower_is_better` > higher-is-better. `lower_is_better_source` names the
layer: `benchmark`, `registry`, `record` or `default`. The EEE schema requires a record to state
`lower_is_better`, so `default` is reachable only below Stage A's validation
and is checked on `derive_metric_meta` directly.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import duckdb
import pytest

from eval_card_backend.metric_meta_hotfix import derive_metric_meta

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = "fixtures_direction"


@pytest.mark.parametrize(
    "benchmark,registry,record,expected",
    [
        (True, False, False, (True, "benchmark")),
        (None, True, False, (True, "registry")),
        (None, None, True, (True, "record")),
        (None, None, None, (False, "default")),
    ],
)
def test_direction_layers(benchmark, registry, record, expected):
    meta = derive_metric_meta(
        {"lower_is_better": record}, None, None, 0, 1, registry, "m",
        benchmark_lower_is_better=benchmark,
    )
    assert (meta["lower_is_better"], meta["lower_is_better_source"]) == expected


def _result(name, metric_name, score, lower):
    config = {"metric_name": metric_name, "metric_id": None,
              "evaluation_description": None, "score_type": "continuous",
              "min_score": 0.0, "max_score": 1.0}
    if lower is not None:
        config["lower_is_better"] = lower
    return {"evaluation_name": name,
            "source_data": {"dataset_name": name, "source_type": "other"},
            "metric_config": config, "score_details": {"score": score}}


def _record(eid, results, model="dir-model"):
    return json.dumps({
        "evaluation_id": eid, "schema_version": "0.2.2",
        "retrieved_timestamp": "2026-04-30T00:00:00Z",
        "evaluation_timestamp": "2026-04-29T00:00:00Z",
        "model_info": {"developer": "vendor", "name": model,
                       "id": f"vendor/{model}", "inference_platform": "test"},
        "source_metadata": {"source_name": "Dir Inc", "source_type": "evaluation_run",
                            "source_organization_name": "Dir Inc",
                            "evaluator_relationship": "third_party"},
        "eval_library": {"name": "minibench", "version": "1.0"},
        "evaluation_results": results,
    })


@pytest.fixture(scope="module")
def published(tmp_path_factory, _taxonomy_seed_stub, _collections_stub):
    import os

    from eval_card_backend.canonicalise import pipeline
    from eval_card_backend.config import Settings
    from tests.eee_layout import write_eee_datastore

    tmp = tmp_path_factory.mktemp("direction")
    reg = tmp / "registry"
    reg.mkdir()
    for f in FIXTURES.joinpath("entity_registry").glob("*.parquet"):
        shutil.copy(f, reg / f.name)
    con = duckdb.connect()
    con.execute(f"CREATE TABLE cm AS SELECT * FROM read_parquet('{reg / 'canonical_metrics.parquet'}')")
    con.execute(f"CREATE TABLE cb AS SELECT * REPLACE (CAST(parent_benchmark_id AS VARCHAR) "
                f"AS parent_benchmark_id) FROM read_parquet('{reg / 'canonical_benchmarks.parquet'}')")
    con.execute(f"CREATE TABLE al AS SELECT * FROM read_parquet('{reg / 'aliases.parquet'}')")
    con.execute(f"CREATE TABLE fo AS SELECT * FROM read_parquet('{reg / 'benchmark_metric_folds.parquet'}')")
    for mid, lower in (("dir-registry", True), ("dir-open", None), ("dir-flip", False)):
        con.execute("INSERT INTO cm BY NAME SELECT ? AS id, ? AS display_name, "
                    "'continuous' AS score_type, ? AS lower_is_better, '{}' AS metadata, "
                    "'reviewed' AS review_status", [mid, mid, lower])
        con.execute("INSERT INTO al BY NAME SELECT ? AS id, ? AS raw_value, 'metric' AS entity_type, "
                    "? AS canonical_id, 'confirmed' AS status, 'seed' AS strategy, 1.0 AS confidence",
                    [f"dir-{mid}", mid, mid])
    for bid in ("dir-bench", "dir-other", "dir-flip-bench", "dir-split-bench"):
        con.execute("INSERT INTO cb BY NAME SELECT ? AS id, ? AS display_name, "
                    "'reviewed' AS review_status, '{}' AS metadata, '[]' AS tags", [bid, bid])
        con.execute("INSERT INTO al BY NAME SELECT ? AS id, ? AS raw_value, 'benchmark' AS entity_type, "
                    "? AS canonical_id, 'confirmed' AS status, 'seed' AS strategy, 1.0 AS confidence",
                    [f"dir-{bid}", bid, bid])
    # dir-bench states its own direction for dir-open; dir-other does not.
    con.execute("ALTER TABLE fo ADD COLUMN lower_is_better BOOLEAN")
    con.execute("INSERT INTO fo BY NAME SELECT 'dir-bench' AS benchmark_id, "
                "'dir-open' AS from_metric_id, 'dir-open' AS to_metric_id, "
                "TRUE AS lower_is_better")
    # dir-flip-bench reverses a metric the registry calls higher-is-better.
    con.execute("INSERT INTO fo BY NAME SELECT 'dir-flip-bench' AS benchmark_id, "
                "'dir-flip' AS from_metric_id, 'dir-flip' AS to_metric_id, "
                "TRUE AS lower_is_better")
    for table, name in (("cm", "canonical_metrics"), ("cb", "canonical_benchmarks"),
                        ("al", "aliases"), ("fo", "benchmark_metric_folds")):
        con.execute(f"COPY {table} TO '{reg / (name + '.parquet')}' (FORMAT PARQUET)")
    con.close()

    eee = tmp / "eee"
    write_eee_datastore(eee, [(CONFIG, "01.json", _record("ev_dir", [
        _result("dir-bench", "dir-open", 0.1, False),     # benchmark override
        _result("dir-other", "dir-registry", 0.2, False),  # registry
        _result("dir-other", "dir-open", 0.3, True),       # record
    ])), (CONFIG, "02.json", _record("ev_merged_a", [
        _result("dir-flip-bench", "dir-flip", 0.1, False),
        _result("dir-split-bench", "dir-open", 0.1, True),
    ], model="dir-model-a")), (CONFIG, "03.json", _record("ev_merged_b", [
        _result("dir-flip-bench", "dir-flip", 0.9, False),
        _result("dir-split-bench", "dir-open", 0.9, False),
    ], model="dir-model-b"))])
    keys = ("EEE_LOCAL_DATASET_DIR", "BENCHMARK_METADATA_LOCAL_DIR",
            "EVALCARD_REGISTRY_SEED_DIR", "COLLECTIONS_CURATED_PATH", "COLLECTIONS_VENDOR_DIR")
    prior = {k: os.environ.get(k) for k in keys}
    os.environ["EEE_LOCAL_DATASET_DIR"] = str(eee)
    os.environ["BENCHMARK_METADATA_LOCAL_DIR"] = str(FIXTURES / "auto_benchmarkcards")
    os.environ["EVALCARD_REGISTRY_SEED_DIR"] = str(_taxonomy_seed_stub)
    os.environ["COLLECTIONS_CURATED_PATH"] = str(_collections_stub / "collections_curated.yaml")
    os.environ["COLLECTIONS_VENDOR_DIR"] = str(_collections_stub / "vendor_collections")
    try:
        out = pipeline.run(
            Settings.from_env(), configs=[CONFIG], snapshot_id="2026-04-30T00:00:00Z",
            warehouse_dir=str(tmp / "warehouse"), registry_local_dir=str(reg),
            cache_root=str(tmp / "cache"),
        )
    finally:
        for k, v in prior.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return Path(out)


def test_each_layer_decides_one_published_row(published):
    con = duckdb.connect()
    rows = con.execute(
        "SELECT score, lower_is_better, lower_is_better_source "
        f"FROM read_parquet('{published}/fact_results.parquet') "
        "WHERE benchmark_id IN ('dir-bench', 'dir-other') ORDER BY score"
    ).fetchall()
    assert [(round(s, 1), d, src) for s, d, src in rows] == [
        (0.1, True, "benchmark"),
        (0.2, True, "registry"),
        (0.3, True, "record"),
    ]


def test_the_view_carries_the_source(published):
    con = duckdb.connect()
    got = con.execute(
        "SELECT DISTINCT metric_id, lower_is_better, lower_is_better_source "
        f"FROM read_parquet('{published}/eval_results_view.parquet') "
        "WHERE metric_id IN ('dir-open', 'dir-registry') ORDER BY ALL"
    ).fetchall()
    assert ("dir-open", True, "benchmark") in got
    assert ("dir-registry", True, "registry") in got


def _merged(published, benchmark):
    return duckdb.connect().execute(
        "SELECT lower_is_better, best_result.score, best_result.model_key, "
        "       metrics[1].lower_is_better "
        f"FROM read_parquet('{published}/merged_evals_view.parquet') "
        "WHERE benchmark_id = ?", [benchmark],
    ).fetchone()


def test_merged_page_follows_the_benchmark_direction(published):
    """The registry calls dir-flip higher-is-better; dir-flip-bench says lower.
    Its merged page says lower and its best result is the 0.1, not the 0.9."""
    cells = duckdb.connect().execute(
        "SELECT DISTINCT lower_is_better, lower_is_better_source "
        f"FROM read_parquet('{published}/eval_results_view.parquet') "
        "WHERE benchmark_id = 'dir-flip-bench'"
    ).fetchall()
    assert cells == [(True, "benchmark")]
    lower, best_score, best_model, listed = _merged(published, "dir-flip-bench")
    assert lower is True and listed is True
    assert best_score == pytest.approx(0.1)
    assert "dir-model-a" in best_model


def test_merged_page_states_no_direction_when_its_cells_disagree(published):
    """One record calls dir-open lower-is-better on dir-split-bench and one
    calls it higher: the merged page states no direction and no best result."""
    cells = duckdb.connect().execute(
        "SELECT lower_is_better FROM "
        f"read_parquet('{published}/eval_results_view.parquet') "
        "WHERE benchmark_id = 'dir-split-bench' ORDER BY 1"
    ).fetchall()
    assert cells == [(False,), (True,)]
    lower, best_score, best_model, listed = _merged(published, "dir-split-bench")
    assert lower is None and listed is None
    assert best_score is None and best_model is None
