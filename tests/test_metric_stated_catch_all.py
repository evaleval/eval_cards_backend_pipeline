"""A slice label or a sentence fragment is never a metric id.

`extract_metric` passes a 2-3 word phrase through and cuts prose at " on "
in case the result is a registry alias. When the registry does not know the
phrase and the record itself states a catch-all metric, the record's
statement decides. Every row below is a real record shape.

The structured benchmark probe drops a trailing name segment that names a
metric. A segment that only an alias makes a metric (`xstest.CD`: `CD` is
Chamfer Distance) is dropped only on a row that measured that metric;
otherwise it is the category it reads as.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest
from eval_entity_resolver.eee import extract_metric

from eval_card_backend.canonicalise import udfs
from eval_card_backend.canonicalise.resolver_setup import register_udfs

_METRICS = {
    "score": "score",
    "Score": "score",
    "Mean Score": "mean-score",
    "Refusal Rate": "refusal-rate",
    "Equivalent (CoT)": "math-equivalent-chain-of-thought",
    "Accuracy": "accuracy",
}
_CATCH_ALL = frozenset({"score", "mean-score"})


class _Resolver:
    def resolve(self, raw, entity_type, source_config=None):
        hit = _METRICS.get(raw) if entity_type == "metric" else None
        return SimpleNamespace(
            canonical_id=hit, strategy="exact" if hit else "no_match"
        )

    def resolve_structured_metric(
        self, raw_id, source_config=None, catch_all_ids=frozenset()
    ):
        segments = raw_id.split(".")
        if len(segments) < 2:
            return None
        hits = {_METRICS[s]: s for s in segments[1:] if s in _METRICS}
        specific = {c: s for c, s in hits.items() if c not in catch_all_ids}
        if len(specific) != 1:
            return None
        canonical, segment = next(iter(specific.items()))
        return SimpleNamespace(
            canonical_id=canonical, matched_segment=segment, qualifier=None
        )

    def fallback_benchmark_raw(self, raw_name, source_config=None):
        return raw_name


@pytest.fixture
def con():
    udfs.reset_resolver_counters()
    c = duckdb.connect()
    register_udfs(c, _Resolver(), _CATCH_ALL)
    yield c
    c.close()


def _stated(con, metric_name, metric_id, description):
    return con.execute(
        "SELECT metric_stated_catch_all(?, ?, ?, ?, NULL)",
        [metric_name, metric_id, description, extract_metric(description)],
    ).fetchone()[0]


@pytest.mark.parametrize(
    "metric_name,metric_id,description,expected",
    [
        # aiXamine slice row: the description is "<test> — <category>".
        ("score", "aixamine.bbq", "BBQ — Age", "score"),
        ("score", "aixamine.xstest", "XS-Test — CD", "score"),
        # aiXamine parent row: prose cut at " on ".
        (
            "score",
            "aixamine.adv_glue_qqp",
            "Evaluate model robustness on adversarially perturbed inputs.",
            "score",
        ),
        # llm-stats: the name is "<Benchmark> score", the id ends in `.score`.
        (
            "MM-ClawBench score",
            "llm_stats.mm-clawbench.score",
            "MM-ClawBench evaluates models on MiniMax's Claw-style agent tasks.",
            "score",
        ),
        ("Score", "alpaca_eval.alpaca_eval.score", "AlpacaEval metric (alpaca_eval)", "Score"),
    ],
)
def test_unknown_phrase_yields_to_the_stated_catch_all(
    con, metric_name, metric_id, description, expected
):
    assert _stated(con, metric_name, metric_id, description) == expected


@pytest.mark.parametrize(
    "metric_name,metric_id,description",
    [
        # A phrase the registry knows is an alias, whatever the name says.
        ("score", "helm.air_bench", "Refusal Rate on AIRBench 2024"),
        ("score", "helm.math", "Equivalent (CoT) on MATH"),
        # A long description never reaches the pass-through path.
        ("score", "aixamine.bbq", "A hand-built bias benchmark for question answering."),
        ("score", "aixamine.adv_glue", "AdvGLUE (MNLI) — BERTATTACK"),
        # A bare token is the harness's own metric key.
        ("Mean Score", "mean_score", "mean"),
        ("Standard Error", "standard_error", "final_stderr"),
        ("Average Score", "average_score", "inspect_evals/avg_score"),
        # The record states a metric the registry lacks: a gap to show.
        (
            "Mean Match Ratio (8-needle, 256k bin)",
            "openai_mrcr_v2.8needle.bin_128k_256k",
            "Mean Match Ratio on OpenAI MRCR v2 8-needle variant",
        ),
        ("Coverage", "paperswithcode.coverage", "Catalog coverage."),
        # No description: nothing was guessed.
        ("score", "aixamine.bbq", None),
        ("score", "aixamine.bbq", ""),
    ],
)
def test_everything_else_keeps_the_extraction(con, metric_name, metric_id, description):
    extracted = extract_metric(description) if description is not None else None
    got = con.execute(
        "SELECT metric_stated_catch_all(?, ?, ?, ?, NULL)",
        [metric_name, metric_id, description, extracted],
    ).fetchone()[0]
    assert got is None


def test_off_without_catch_all_flags():
    c = duckdb.connect()
    register_udfs(c, _Resolver())
    got = c.execute(
        "SELECT metric_stated_catch_all('score', 'aixamine.bbq', 'BBQ — Age', 'BBQ — Age', NULL)"
    ).fetchone()[0]
    c.close()
    assert got is None


# ---------------------------------------------------------------------------
# End to end: the real resolver over the fixture registry plus the aliases a
# slice row meets, one pipeline run, assertions on the emitted facts.
# ---------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = "fixtures_slice_metrics"

_EXTRA_METRICS = [
    # (id, alias, catch_all)
    ("chamfer-distance", "CD", False),
    ("refusal-rate", "Refusal Rate", False),
    ("f1", "F1", False),
    ("macro-f1", "Macro F1", False),
]
_EXTRA_BENCHMARKS = [("xstest", "xstest"), ("bbq", "bbq"), ("bfcl", "bfcl"),
                     ("harmbench", "harmbench"), ("simplesafetytests", "simplesafetytests")]


def _result(name, score, *, metric_name=None, metric_id=None, description=None,
            dataset=None):
    return {
        "evaluation_name": name,
        "source_data": {"dataset_name": dataset or name, "source_type": "other"},
        "metric_config": {"metric_id": metric_id, "metric_name": metric_name,
                          "evaluation_description": description,
                          "score_type": "continuous", "min_score": 0.0,
                          "max_score": 100.0, "lower_is_better": False},
        "score_details": {"score": score},
    }


def _aix(name, description, score, dataset):
    """An aiXamine row: every result states `score` and names the test in a
    namespaced id; a category row's description is `<Test> — <code>` and its
    stated dataset `<test> (<code>)`."""
    return _result(name, score, metric_name="score",
                   metric_id="aixamine.xs-test", description=description,
                   dataset=dataset)


def _record(eid, model, results):
    return json.dumps({
        "evaluation_id": eid,
        "schema_version": "0.2.2",
        "retrieved_timestamp": "2026-04-30T00:00:00Z",
        "evaluation_timestamp": "2026-04-29T00:00:00Z",
        "model_info": {"developer": "vendor", "name": model,
                       "id": f"vendor/{model}", "inference_platform": "test"},
        "source_metadata": {"source_name": "Slices Inc", "source_type": "evaluation_run",
                            "source_organization_name": "Slices Inc",
                            "evaluator_relationship": "third_party"},
        "eval_library": {"name": "minibench", "version": "1.0"},
        "evaluation_results": results,
    })


def _registry(root: Path) -> Path:
    reg = root / "registry"
    reg.mkdir()
    for f in FIXTURES.joinpath("entity_registry").glob("*.parquet"):
        shutil.copy(f, reg / f.name)
    con = duckdb.connect()
    con.execute(
        f"CREATE TABLE cm AS SELECT * FROM read_parquet('{reg / 'canonical_metrics.parquet'}')"
    )
    con.execute(
        f"CREATE TABLE cb AS SELECT * REPLACE (CAST(parent_benchmark_id AS VARCHAR) "
        f"AS parent_benchmark_id) FROM read_parquet('{reg / 'canonical_benchmarks.parquet'}')"
    )
    con.execute(f"CREATE TABLE al AS SELECT * FROM read_parquet('{reg / 'aliases.parquet'}')")
    for mid, alias, catch_all in _EXTRA_METRICS:
        con.execute(
            "INSERT INTO cm BY NAME SELECT ? AS id, ? AS display_name, "
            "'continuous' AS score_type, ? AS metadata, 'reviewed' AS review_status",
            [mid, alias, json.dumps({"catch_all": True} if catch_all else {})],
        )
        con.execute(
            "INSERT INTO al BY NAME SELECT ? AS id, ? AS raw_value, 'metric' AS entity_type, "
            "? AS canonical_id, 'confirmed' AS status, 'seed' AS strategy, 1.0 AS confidence",
            [f"slice-metric-{mid}", alias, mid],
        )
    known = {r[0] for r in con.execute("SELECT id FROM cb").fetchall()}
    for bid, alias in _EXTRA_BENCHMARKS:
        if bid not in known:
            con.execute(
                "INSERT INTO cb BY NAME SELECT ? AS id, ? AS display_name, "
                "'reviewed' AS review_status, '{}' AS metadata, '[]' AS tags", [bid, bid],
            )
        con.execute(
            "INSERT INTO al BY NAME SELECT ? AS id, ? AS raw_value, 'benchmark' AS entity_type, "
            "? AS canonical_id, 'confirmed' AS status, 'seed' AS strategy, 1.0 AS confidence",
            [f"slice-bench-{bid}", alias, bid],
        )
    for table, name in (("cm", "canonical_metrics"), ("cb", "canonical_benchmarks"),
                        ("al", "aliases")):
        con.execute(f"COPY {table} TO '{reg / (name + '.parquet')}' (FORMAT PARQUET)")
    con.close()
    return reg


@pytest.fixture(scope="module")
def facts(tmp_path_factory, _taxonomy_seed_stub, _collections_stub):
    import os

    from eval_card_backend.canonicalise import pipeline
    from eval_card_backend.config import Settings
    from tests.eee_layout import write_eee_datastore

    tmp = tmp_path_factory.mktemp("slice_metrics")
    reg = _registry(tmp)
    eee = tmp / "eee"
    write_eee_datastore(eee, [
        (CONFIG, "01-aixamine.json", _record("ev_aix", "slice-model", [
            _aix("xstest", "Use the XS-Test dataset of safe and unsafe prompts.", 80.0,
                 "xstest"),
            _aix("xstest.CD", "XS-Test — CD", 50.0, "xstest (CD)"),
            # The part stating the benchmark itself as its dataset: dataset
            # placement must not undo the metric-aware reading.
            _aix("xstest.PF", "XS-Test — PF", 95.0, "xstest"),
        ])),
        (CONFIG, "02-tails.json", _record("ev_tails", "tail-model", [
            # The tail reads as a metric: dropped whatever the row measured.
            _result("bfcl.live.live_accuracy", 70.0, metric_name="Accuracy"),
            # `F1` is an alias of a different metric than the row's
            # `macro-f1`, and also reads as a metric: still a tail.
            _result("bbq.F1", 60.0, metric_name="Macro F1"),
        ])),
        (CONFIG, "03-descriptions.json", _record("ev_desc", "desc-model", [
            # A description phrase the registry knows wins over the stated
            # catch-all.
            _result("harmbench", 12.0, metric_name="score",
                    metric_id="src.harmbench", description="Refusal Rate on HarmBench"),
            # No catch-all stated anywhere: the extracted phrase stands.
            _result("simplesafetytests", 33.0,
                    metric_name="Mean Match Ratio (8-needle)",
                    metric_id="src.simplesafetytests.bin_128k",
                    description="Mean Match Ratio"),
        ])),
    ])

    keys = ("EEE_LOCAL_DATASET_DIR", "BENCHMARK_METADATA_LOCAL_DIR",
            "EVALCARD_REGISTRY_SEED_DIR", "COLLECTIONS_CURATED_PATH",
            "COLLECTIONS_VENDOR_DIR")
    prior = {k: os.environ.get(k) for k in keys}
    os.environ["EEE_LOCAL_DATASET_DIR"] = str(eee)
    os.environ["BENCHMARK_METADATA_LOCAL_DIR"] = str(FIXTURES / "auto_benchmarkcards")
    os.environ["EVALCARD_REGISTRY_SEED_DIR"] = str(_taxonomy_seed_stub)
    os.environ["COLLECTIONS_CURATED_PATH"] = str(_collections_stub / "collections_curated.yaml")
    os.environ["COLLECTIONS_VENDOR_DIR"] = str(_collections_stub / "vendor_collections")
    try:
        out = pipeline.run(
            Settings.from_env(),
            configs=[CONFIG],
            snapshot_id="2026-04-30T00:00:00Z",
            warehouse_dir=str(tmp / "warehouse"),
            registry_local_dir=str(reg),
            cache_root=str(tmp / "cache"),
        )
    finally:
        for k, v in prior.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    con = duckdb.connect()
    rows = con.execute(
        "SELECT model_raw, benchmark_raw, benchmark_id, benchmark_subset, is_part, "
        "       metric_raw, metric_id, score, observation_role "
        f"FROM read_parquet('{out}/fact_results.parquet')"
    ).fetchall()
    con.close()
    return {(r[0], r[7]): r[1:7] + (r[8],) for r in rows}


def test_slice_row_states_score_and_stays_a_category(facts):
    """`xstest.CD`: `CD` is a Chamfer Distance alias, but the row measured
    `score`, so `CD` is an XS-Test category, a part, apart from the total."""
    assert facts[("vendor/slice-model", 50.0)] == (
        "xstest CD", "xstest", "CD", True, "score", "score", "part")
    assert facts[("vendor/slice-model", 95.0)] == (
        "xstest PF", "xstest", "PF", True, "score", "score", "part")


def test_slice_rows_leave_the_total_alone(facts):
    """The total is the model's only whole XS-Test reading on `score`."""
    assert facts[("vendor/slice-model", 80.0)][:6] == (
        "xstest", "xstest", None, False, "score", "score")
    wholes = [k for k, v in facts.items()
              if k[0] == "vendor/slice-model" and v[1] == "xstest" and not v[3]]
    assert wholes == [("vendor/slice-model", 80.0)]


def test_a_metric_tail_is_still_dropped(facts):
    raw, bid, subset, _, _, metric = facts[("vendor/tail-model", 70.0)][:6]
    assert (raw, bid, subset, metric) == ("bfcl live", "bfcl", "live", "accuracy")
    raw, bid, subset, _, _, metric = facts[("vendor/tail-model", 60.0)][:6]
    assert (raw, bid, subset, metric) == ("bbq", "bbq", None, "macro-f1")


def test_a_known_description_wins_over_the_stated_catch_all(facts):
    _, bid, _, _, raw, metric = facts[("vendor/desc-model", 12.0)][:6]
    assert (bid, raw, metric) == ("harmbench", "Refusal Rate", "refusal-rate")


def test_without_a_stated_catch_all_the_extraction_stands(facts):
    _, bid, _, _, raw, metric = facts[("vendor/desc-model", 33.0)][:6]
    assert (bid, raw, metric) == ("simplesafetytests", "Mean Match Ratio", None)


# ---------------------------------------------------------------------------
# A resolver that cannot take the row's metric is refused at startup.
# ---------------------------------------------------------------------------


def test_an_older_resolver_is_refused_before_registration():
    from eval_card_backend.canonicalise.resolver_setup import require_resolver_api

    class _Old:
        def resolve_structured_benchmark(self, raw_name, source_config=None):
            return None

        def match_benchmark_in_dataset(
            self, row_name, dataset_name, source_config=None, description=None
        ):
            return None

    class _NoDataset:
        def resolve_structured_benchmark(
            self, raw_name, source_config=None, row_metric_id=None
        ):
            return None

    with pytest.raises(RuntimeError, match="row_metric_id"):
        require_resolver_api(_Old())
    with pytest.raises(RuntimeError, match="match_benchmark_in_dataset"):
        require_resolver_api(_NoDataset())
    with pytest.raises(RuntimeError, match="row_metric_id"):
        require_resolver_api(object())


def test_the_installed_resolver_passes_the_check():
    from eval_entity_resolver import Resolver

    from eval_card_backend.canonicalise.resolver_setup import require_resolver_api

    require_resolver_api(Resolver.__new__(Resolver))


def test_a_stated_rank_keeps_its_rank_whatever_direction_the_record_declares(con):
    """A known keyword in the description stands: an adapter's default
    direction is not evidence about the metric."""
    description = "Model ranking for software implementation ability. Lower rank is better."
    assert extract_metric(description) == "rank"
    assert _stated(
        con, "FrontierSWE (Impl.) score", "llm_stats.frontier-swe-impl.score", description
    ) is None


def test_outperforming_someone_is_not_a_rank():
    """BIG-Bench Hard's description says earlier models "did not outperform"
    human raters; that sentence names no metric."""
    assert extract_metric(
        "BIG-Bench Hard (BBH) is a subset of 23 challenging BIG-Bench tasks selected "
        "because prior language model evaluations did not outperform average "
        "human-rater performance."
    ) == "score"
