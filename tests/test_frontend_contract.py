"""Automated frontend contract gate tests for warehouse views and sidecars.

Validates every invariant documented in `docs/FRONTEND_CONTRACT.md`, including:
- `developer` left NULL when the registry names no developer;
- `model_url` / `hf_repo_id` from the registry's attested Hugging Face repo;
- `median-output-tokens-per-second` classification under `speed` (`metric_kind = "throughput"`, `lower_is_better = False`);
- pre-computed `metrics_count`, `has_cost_metric`, `has_latency_metric`, `top_score`;
- negative refusal tests verifying the contract gate rejects broken snapshots.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from eval_card_backend import metric_meta_hotfix
from eval_card_backend.canonicalise import sidecars, stages

FIXTURES = Path(__file__).parent / "fixtures"


def validate_snapshot_frontend_contract(snapshot_dir: Path) -> list[str]:
    """Check a built snapshot directory against frontend contract invariants.

    Returns a list of human-readable violation strings (empty when valid).
    """
    violations: list[str] = []
    con = duckdb.connect()
    try:
        models_pq = snapshot_dir / "models_view.parquet"
        evals_pq = snapshot_dir / "evals_view.parquet"
        bidx_path = snapshot_dir / "benchmark_index.json"

        if models_pq.exists():
            cols = {
                r[0]
                for r in con.execute(
                    f"DESCRIBE SELECT * FROM read_parquet('{models_pq}')"
                ).fetchall()
            }
            for req in ("developer", "model_url", "hf_repo_id"):
                if req not in cols:
                    violations.append(f"models_view missing column: {req}")
        else:
            violations.append("missing models_view.parquet")

        if evals_pq.exists():
            cols = {
                r[0]
                for r in con.execute(
                    f"DESCRIBE SELECT * FROM read_parquet('{evals_pq}')"
                ).fetchall()
            }
            for req in (
                "metrics_count",
                "has_cost_metric",
                "has_latency_metric",
                "top_score",
                "is_slice",
                "parent_benchmark_id",
            ):
                if req not in cols:
                    violations.append(f"evals_view missing column: {req}")
            if {"has_cost_metric", "has_latency_metric", "metrics_count"} <= cols:
                null_flags = con.execute(
                    f"SELECT COUNT(*) FROM read_parquet('{evals_pq}') "
                    f"WHERE metrics_count IS NULL "
                    f"OR has_cost_metric IS NULL "
                    f"OR has_latency_metric IS NULL"
                ).fetchone()[0]
                if null_flags:
                    violations.append(
                        f"evals_view has {null_flags} row(s) with NULL precomputed metric flags"
                    )
        else:
            violations.append("missing evals_view.parquet")

        if bidx_path.exists():
            bidx = json.loads(bidx_path.read_text())
            for bid, entry in (bidx.get("benchmarks") or {}).items():
                for key in (
                    "metrics_count",
                    "has_cost_metric",
                    "has_latency_metric",
                    "top_score",
                ):
                    if key not in entry:
                        violations.append(
                            f"benchmark_index.json[{bid}] missing required key {key}"
                        )
                        break
        else:
            violations.append("missing benchmark_index.json")
    finally:
        con.close()
    return violations


# ---------------------------------------------------------------------------
# 1. Developer hygiene & bogus hyphen-split guard + model_url / hf_repo_id
# ---------------------------------------------------------------------------


def _stage_g_and_models_view_over_cache(
    cache_dir: Path, rekey: dict[str, str], after_stage_g=None, before_stage_g=None,
):
    """Run the real Stage G and models_view over the fixture corpus's stage
    cache after re-keying some models in `fact_results` (old key -> new key,
    unresolved)."""
    from eval_card_backend import slugs
    from eval_card_backend.canonicalise import udfs

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    stage_g_outputs = {
        "models", "benchmarks", "composites", "families", "benchmark_catalog",
        "models_view", "evals_view", "merged_evals_view",
    }
    for p in sorted(cache_dir.glob("*.parquet")):
        if p.stem not in stage_g_outputs:
            con.execute(f"CREATE TABLE {p.stem} AS SELECT * FROM read_parquet('{p}')")
    con.create_function("url_encode_udf", slugs.url_encode, ["VARCHAR"], "VARCHAR", null_handling="special")
    con.create_function("extract_params_billions_udf", udfs.extract_params_billions_py, ["VARCHAR"], "DOUBLE", null_handling="special")
    con.create_function("benchmark_priority_udf", udfs.benchmark_priority_py, ["VARCHAR"], "INTEGER", null_handling="special")
    for old, new in rekey.items():
        con.execute(
            "UPDATE fact_results SET model_aggregation_key = ?, model_id = NULL, "
            "model_leaf_id = NULL, model_raw = ? WHERE model_aggregation_key = ?",
            [new, new, old],
        )
    if before_stage_g is not None:
        before_stage_g(con)
    stages.stage_g_materialise_dim_tables(con, "2026-04-30T00:00:00Z")
    if after_stage_g is not None:
        after_stage_g(con)
    stages.stage_j_models_view(con, "2026-04-30T00:00:00Z")
    return con


def test_bogus_hyphen_split_org_guard():
    con = duckdb.connect()
    sql = stages._is_bogus_hyphen_split_org_sql("slug")
    result = dict(con.execute(
        f"""
        SELECT slug, {sql} AS is_bogus
        FROM (VALUES
            ('nvidia-nemotron-3-nano-30b-a3b-bf16-w/nvidia-nemotron-3-nano-30b-a3b-bf16-w-tools'),
            ('dinov2-vit-g/dinov2-vit-g-14'),
            ('meta-llama/meta-llama-3-8b'),
            ('openai/gpt-4o'),
            ('orgless-model')
        ) t(slug)
        """
    ).fetchall())
    assert result == {
        "nvidia-nemotron-3-nano-30b-a3b-bf16-w/nvidia-nemotron-3-nano-30b-a3b-bf16-w-tools": True,
        "dinov2-vit-g/dinov2-vit-g-14": True,
        "meta-llama/meta-llama-3-8b": False,
        "openai/gpt-4o": False,
        "orgless-model": False,
    }


def test_developer_rejects_name_fragments_and_keeps_attested_prefixes(fixture_corpus_build):
    """A prefix cut from inside the model name (Papers with Code `DINOv2
    (ViT-g/14)`) is not a developer; the same shape under a namespace the
    record's own Hugging Face link names is. A model with no developer
    stays NULL, never the string 'unknown'."""
    fabricated = "dinov2-vit-g/dinov2-vit-g-14"
    attested = "ICT-TIME-and-Querit/ICT-TIME-and-Querit-embedding-v1"
    nvidia = "nvidia-nemotron-3-nano-30b-a3b-bf16-w/nvidia-nemotron-3-nano-30b-a3b-bf16-w-tools"
    plain = "jaspionjader/llama-merged"
    con0 = duckdb.connect()
    keys = [r[0] for r in con0.execute(
        f"SELECT DISTINCT model_aggregation_key FROM read_parquet('{fixture_corpus_build.cache_dir}/fact_results.parquet') ORDER BY 1 LIMIT 5"
    ).fetchall()]
    new_keys = [fabricated, attested, nvidia, plain, "orgless-model"]

    def link_and_add_nvidia(con):
        con.execute(
            "UPDATE fact_results SET model_hf_url = "
            "'https://huggingface.co/ICT-TIME-and-Querit/ICT-TIME-and-Querit-embedding-v1' "
            "WHERE model_aggregation_key = ?", [attested],
        )
        con.execute(
            "INSERT INTO canonical_orgs BY NAME "
            "SELECT 'nvidia' AS id, 'NVIDIA' AS display_name"
        )

    con = _stage_g_and_models_view_over_cache(
        fixture_corpus_build.cache_dir, dict(zip(keys, new_keys)),
        before_stage_g=link_and_add_nvidia,
    )
    dev = dict(con.execute(
        "SELECT model_key, developer FROM models_view WHERE model_key IN (?, ?, ?, ?, ?)",
        new_keys,
    ).fetchall())
    assert dev == {
        fabricated: None,
        attested: "ICT-TIME-and-Querit",
        nvidia: "NVIDIA",
        plain: "jaspionjader",
        "orgless-model": None,
    }


def test_model_url_and_hf_repo_id_sql_helpers():
    con = duckdb.connect()
    hf_sql = stages._model_hf_repo_id_sql("meta", "res_src", "mid")
    url_sql = stages._model_url_sql("meta", "res_src", "mid")
    rows = con.execute(
        f"""
        SELECT mid, {hf_sql} AS hf_repo_id, {url_sql} AS model_url
        FROM (VALUES
            ('Aleph-Alpha/Kolibri-1', '{{"hf_id": "Aleph-Alpha/Kolibri-1"}}'::JSON, 'models_dev'),
            ('Qwen/Qwen3-32B', '{{}}'::JSON, 'hf'),
            ('acme/shadow-slug', '{{"hf_id": "acme/real-repo"}}'::JSON, 'models_dev'),
            ('mystery-model', NULL::JSON, NULL::VARCHAR)
        ) t(mid, meta, res_src)
        """
    ).fetchall()
    by_id = {mid: (hf, url) for mid, hf, url in rows}
    # hub-stats attestation (`metadata.hf_id` equal to the id), as the resolver's
    # `_hf_repo_id_of` reads it
    assert by_id["Aleph-Alpha/Kolibri-1"] == (
        "Aleph-Alpha/Kolibri-1",
        "https://huggingface.co/Aleph-Alpha/Kolibri-1",
    )
    assert by_id["Qwen/Qwen3-32B"] == (
        "Qwen/Qwen3-32B",
        "https://huggingface.co/Qwen/Qwen3-32B",
    )
    # a shadow slug whose hf_id names a different repo is not attested
    assert by_id["acme/shadow-slug"] == (None, None)
    assert by_id["mystery-model"] == (None, None)


# ---------------------------------------------------------------------------
# 2. Artificial Analysis throughput classification
# ---------------------------------------------------------------------------


def test_median_output_tokens_per_second_is_speed_and_higher_is_better():
    meta = metric_meta_hotfix.derive_metric_meta(
        eee_metric_config={"lower_is_better": True},
        registry_metric_kind=None,
        registry_metric_unit=None,
        registry_min_score=0.0,
        registry_max_score=float("inf"),
        registry_lower_is_better=None,
        metric_name="median-output-tokens-per-second",
    )
    assert meta["metric_kind"] == "throughput"
    assert meta["lower_is_better"] is False

    group = sidecars._classify_metric_group(
        meta["metric_kind"], "median-output-tokens-per-second"
    )
    assert group == "speed"
    assert sidecars._classify_metric_group(None, "Median Output Tokens per Second") == "speed"
    assert sidecars._classify_metric_group(None, "ttft") == "latency"
    assert sidecars._classify_metric_group("latency", "median-time-to-first-token") == "latency"


def test_evals_view_metric_flags_follow_the_comparison_classifier(fixture_corpus_build):
    """`has_cost_metric` / `has_latency_metric` come from the classifier that
    groups comparison metrics: RTFx (speed) counts as a timing metric, and a
    profit `Score` in USD is not a cost metric."""
    from eval_entity_resolver import Resolver

    from eval_card_backend.canonicalise.resolver_setup import register_udfs
    from eval_card_backend.sources import registry as registry_src

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    for p in sorted(fixture_corpus_build.cache_dir.glob("*.parquet")):
        if p.stem not in {"evals_view", "merged_evals_view"}:
            con.execute(f"CREATE TABLE {p.stem} AS SELECT * FROM read_parquet('{p}')")
    register_udfs(con, Resolver(registry_src.load_alias_store(FIXTURES / "entity_registry")))
    a, b = [r[0] for r in con.execute(
        "SELECT DISTINCT benchmark_id FROM eval_results_view WHERE is_headline "
        "ORDER BY 1 LIMIT 2"
    ).fetchall()]
    con.execute(
        "UPDATE eval_results_view SET metric_display_name = 'RTFx', metric_unit = NULL "
        "WHERE benchmark_id = ?", [a],
    )
    con.execute(
        "UPDATE eval_results_view SET metric_display_name = 'Score', metric_unit = 'usd' "
        "WHERE benchmark_id = ?", [b],
    )
    con.execute("UPDATE fact_results SET metric_kind = NULL WHERE benchmark_key = ?", [a])
    con.execute("UPDATE fact_results SET metric_kind = 'profit' WHERE benchmark_key = ?", [b])
    stages.stage_j_evals_view(con, "2026-04-30T00:00:00Z")
    flags = {
        bid: (cost, lat)
        for bid, cost, lat in con.execute(
            "SELECT benchmark_id, BOOL_OR(has_cost_metric), BOOL_OR(has_latency_metric) "
            "FROM evals_view WHERE benchmark_id IN (?, ?) GROUP BY 1", [a, b],
        ).fetchall()
    }
    assert sidecars._classify_metric_group(None, "RTFx") == "speed"
    assert sidecars._classify_metric_group("profit", "Score") != "cost"
    assert flags[a] == (False, True)
    assert flags[b] == (False, False)


def test_metric_kind_of_another_composite_never_decides_a_page(fixture_corpus_build):
    """Two composites share a benchmark and metric key. A throughput fact
    under one must not make the other's score metric a timing metric, on
    the page flags or in the comparison index."""
    from eval_entity_resolver import Resolver

    from eval_card_backend.canonicalise.resolver_setup import register_udfs
    from eval_card_backend.sources import registry as registry_src

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    for p in sorted(fixture_corpus_build.cache_dir.glob("*.parquet")):
        if p.stem not in {"evals_view", "merged_evals_view"}:
            con.execute(f"CREATE TABLE {p.stem} AS SELECT * FROM read_parquet('{p}')")
    register_udfs(con, Resolver(registry_src.load_alias_store(FIXTURES / "entity_registry")))
    composite, benchmark, metric, evaluation_id, summary_id = con.execute(
        "SELECT composite_slug, benchmark_id, metric_id, evaluation_id, metric_summary_id "
        "FROM eval_results_view WHERE is_headline AND score_canonical IS NOT NULL "
        "AND model_route_id IS NOT NULL ORDER BY ALL LIMIT 1"
    ).fetchone()
    con.execute(
        "UPDATE eval_results_view SET metric_display_name = 'Score', metric_unit = NULL "
        "WHERE composite_slug = ? AND benchmark_id = ?", [composite, benchmark],
    )
    con.execute(
        "UPDATE fact_results SET metric_kind = 'benchmark_score' "
        "WHERE composite_slug = ? AND benchmark_key = ?", [composite, benchmark],
    )
    con.execute(
        "INSERT INTO fact_results SELECT * REPLACE ("
        "'another-composite' AS composite_slug, 'throughput' AS metric_kind) "
        "FROM fact_results WHERE composite_slug = ? AND benchmark_key = ? "
        "AND metric_key = ? LIMIT 1", [composite, benchmark, metric],
    )
    stages.stage_j_evals_view(con, "2026-04-30T00:00:00Z")

    assert con.execute(
        "SELECT has_cost_metric, has_latency_metric FROM evals_view "
        "WHERE composite_slug = ? AND benchmark_id = ?", [composite, benchmark],
    ).fetchone() == (False, False)
    index = sidecars.build_comparison_index(con, {"snapshot_id": "2026-04-30T00:00:00Z"})
    group = next(
        m["group"] for m in index["evals"][evaluation_id]["metrics"]
        if m["metric_summary_id"] == summary_id
    )
    assert group == "capability"


# ---------------------------------------------------------------------------
# 5. End-to-end fixture contract gate + negative refusal tests
# ---------------------------------------------------------------------------


def test_fixture_snapshot_passes_frontend_contract_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("EEE_LOCAL_DATASET_DIR", str(FIXTURES / "eee"))
    monkeypatch.setenv("BENCHMARK_METADATA_LOCAL_DIR", str(FIXTURES / "auto_benchmarkcards"))
    monkeypatch.delenv("EEE_REFRESH_SNAPSHOT", raising=False)
    monkeypatch.delenv("BENCHMARK_METADATA_REFRESH", raising=False)

    from eval_card_backend.canonicalise import pipeline
    from eval_card_backend.config import Settings

    out_dir = pipeline.run(
        Settings.from_env(),
        configs=["fixtures_clean"],
        snapshot_id="2026-04-30T00:00:00Z",
        warehouse_dir=str(tmp_path / "warehouse"),
        registry_local_dir=str(FIXTURES / "entity_registry"),
        cache_root=str(tmp_path / "cache"),
    )
    assert out_dir is not None
    violations = validate_snapshot_frontend_contract(out_dir)
    assert violations == [], f"frontend contract violations: {violations}"


def test_frontend_contract_gate_refuses_missing_columns_and_flags(tmp_path):
    """Negative gate test: corrupt snapshots must be refused with clear errors."""
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT NULL::VARCHAR AS developer, NULL::VARCHAR AS model_url
        ) TO '{tmp_path}/models_view.parquet' (FORMAT PARQUET)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT NULL::INTEGER AS metrics_count, NULL::BOOLEAN AS has_cost_metric,
                   NULL::BOOLEAN AS has_latency_metric, 0.5::DOUBLE AS top_score,
                   FALSE AS is_slice, NULL::VARCHAR AS parent_benchmark_id
        ) TO '{tmp_path}/evals_view.parquet' (FORMAT PARQUET)
        """
    )
    (tmp_path / "benchmark_index.json").write_text(
        json.dumps({"benchmarks": {"mmlu": {"appearances": []}}})
    )

    violations = validate_snapshot_frontend_contract(tmp_path)
    assert any("models_view missing column: hf_repo_id" in v for v in violations)
    assert any("NULL precomputed metric flags" in v for v in violations)
    assert any("benchmark_index.json[mmlu]" in v for v in violations)


# ---------------------------------------------------------------------------
# 6. params_billions from the model name
# ---------------------------------------------------------------------------

# Main read these right and PR #84's rewrite did not.
_PARAMS_KEPT_FROM_MAIN = [
    ("yfzp/Llama-3-8B-Instruct-SPPO-Iter1_bt_2b-table", 8.0),  # `_2b` names the preference model
    ("Llama 3 8B Instruct SPPO Iter1_gp_2b Table", 8.0),
    ("upstage_ai/solar-10_7b-instruct-v1_0", None),            # a 7B reading is wrong; truth 10.7B
    ("aligner-2b_claude-3-opus-20240229", None),               # a 2B corrector on a closed model
    ("Marsouuu/lareneg1_78B-ECE-PRYMMAL-Martial", None),       # the source states 1.777B
    ("minishlab/potion-base-2M", 0.002),
    ("minishlab/potion-base-8M", 0.008),
    ("paris-noah/Mantis-8M", 0.008),
]
# Main read these wrong: the fraction of a decimal, a 1M context tag, a
# dataset size, and the Mixtral expert layout.
_PARAMS_FIXED_FROM_MAIN = [
    ("JetBrains/Mellum2-12B-A2.5B-Thinking", 12.0),
    ("ai-sage/Giga-Embeddings-instruct-10B-A1.8B-0826", 10.0),
    ("google/aliceai-t5-35b-a0.6b-base", 35.0),
    ("Quazim0t0/Heretic1.5b", None),
    ("T3Q Qwen2.5 14B Instruct 1M E3", 14.0),
    ("claude-fable-5-1m-max", None),
    ("Llama 2 Chat 7B Nectar 3.8m.json", 7.0),
    ("Mixtral 8x7B", 46.7),
    ("mistralai/Mixtral-8x22B-v0.1", 140.62),
]


@pytest.mark.parametrize("name,expected", _PARAMS_KEPT_FROM_MAIN + _PARAMS_FIXED_FROM_MAIN)
def test_extract_params_billions(name, expected):
    from eval_card_backend.canonicalise.udfs import extract_params_billions_py

    got = extract_params_billions_py(name)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)


def test_models_view_params_reads_names_whatever_the_open_weights_flag(fixture_corpus_build):
    """A size stated in the name is published even when the registry marks
    the model closed (several such flags are wrong, e.g. R1-Distill-Qwen-14B),
    and a registry value always wins."""
    key = [r[0] for r in duckdb.connect().execute(
        f"SELECT DISTINCT model_aggregation_key FROM read_parquet('{fixture_corpus_build.cache_dir}/fact_results.parquet') ORDER BY 1 LIMIT 1"
    ).fetchall()][0]

    def mark_closed(con):
        con.execute(
            "UPDATE models SET open_weights = FALSE, params_billions = NULL, "
            "display_name = 'DeepSeek R1 Distill Qwen 14B' WHERE model_key = 'deepseek-ai/r1-distill-14b'"
        )

    con = _stage_g_and_models_view_over_cache(
        fixture_corpus_build.cache_dir, {key: "deepseek-ai/r1-distill-14b"}, mark_closed,
    )
    got = con.execute(
        "SELECT params_billions FROM models_view WHERE model_key = 'deepseek-ai/r1-distill-14b'"
    ).fetchone()[0]
    assert got == pytest.approx(14.0)
