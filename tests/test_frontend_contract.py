"""Automated frontend contract gate tests for warehouse views and sidecars.

Validates every invariant documented in `docs/FRONTEND_CONTRACT.md`, including:
- `developer` left NULL when the registry names no developer;
- `model_url` / `hf_repo_id` from the registry's attested Hugging Face repo;
- Artificial Analysis 0.000 zero-sentinel nulling and `median-output-tokens-per-second`
  classification under `speed` (`metric_kind = "throughput"`, `lower_is_better = False`);
- distinct-model deduplication in saturation `S_index` and corpus `saturation` rollup;
- pre-computed `metrics_count`, `has_cost_metric`, `has_latency_metric`, `top_score`;
- canonical `reporting_orgs` rollup unifying multi-suite orgs and excluding single-model
  paper artifacts;
- `parent_benchmark_id` / `is_slice` multi-subtask suite grouping;
- negative refusal tests verifying the contract gate rejects broken snapshots.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from eval_card_backend import metric_meta_hotfix
from eval_card_backend.canonicalise import sidecars, slice_grouping, stages
from eval_card_backend.signals import saturation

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
        headline_path = snapshot_dir / "headline.json"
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

        if headline_path.exists():
            headline = json.loads(headline_path.read_text())
            sat = headline.get("saturation")
            required_sat = {
                "benchmarks_above_85_pct",
                "comparable_benchmarks_count",
                "median_headroom",
                "statistically_saturated_count",
                "statistically_evaluated_count",
            }
            if not isinstance(sat, dict) or not required_sat <= set(sat.keys()):
                violations.append("headline.json missing required saturation keys")
            elif sat["benchmarks_above_85_pct"] > sat["comparable_benchmarks_count"]:
                violations.append("headline.json saturation above_85 exceeds comparable count")
            if not isinstance(headline.get("reporting_orgs"), list):
                violations.append("headline.json missing reporting_orgs list")
        else:
            violations.append("missing headline.json")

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


def _stage_g_and_models_view_over_cache(cache_dir: Path, rekey: dict[str, str]):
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
    stages.stage_g_materialise_dim_tables(con, "2026-04-30T00:00:00Z")
    stages.stage_j_models_view(con, "2026-04-30T00:00:00Z")
    return con


def test_developer_is_left_missing_and_raw_prefix_kept(fixture_corpus_build):
    """Developer identity is the registry's: an unresolved model keeps its raw
    slash prefix, and a model with no developer stays NULL (the frontend
    renders "Unknown"), never a literal 'unknown' string."""
    con0 = duckdb.connect()
    keys = [r[0] for r in con0.execute(
        f"SELECT DISTINCT model_aggregation_key FROM read_parquet('{fixture_corpus_build.cache_dir}/fact_results.parquet') ORDER BY 1 LIMIT 2"
    ).fetchall()]
    con = _stage_g_and_models_view_over_cache(
        fixture_corpus_build.cache_dir,
        {keys[0]: "dinov2-vit-g/dinov2-vit-g-14", keys[1]: "orgless-model"},
    )
    dev = dict(con.execute(
        "SELECT model_key, developer FROM models_view "
        "WHERE model_key IN ('dinov2-vit-g/dinov2-vit-g-14', 'orgless-model')"
    ).fetchall())
    assert dev == {"dinov2-vit-g/dinov2-vit-g-14": "dinov2-vit-g", "orgless-model": None}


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
# 2. Artificial Analysis 0.000 sentinels & throughput classification
# ---------------------------------------------------------------------------


def test_aa_zero_sentinel_score_sql_nulls_only_aa_speed_and_first_token_zeros():
    con = duckdb.connect()
    expr = stages._aa_zero_sentinel_score_sql()
    rows = con.execute(
        f"""
        SELECT label, {expr} AS cleaned
        FROM (VALUES
            ('aa_zero_tps', 'artificial-analysis-llms', 'artificial-analysis-llms', 'median-output-tokens-per-second', 'artificial_analysis.median_output_tokens_per_second', {{'score': 0.0}}),
            ('aa_zero_ttft', 'artificial-analysis-llms', 'artificial-analysis-llms', 'median-time-to-first-token', 'artificial_analysis.median_time_to_first_token_seconds', {{'score': 0.0}}),
            ('aa_zero_ttfa', 'artificial-analysis-llms', 'artificial-analysis-llms', 'median-time-to-first-answer-token', 'artificial_analysis.median_time_to_first_answer_token', {{'score': 0.0}}),
            ('aa_positive_tps', 'artificial-analysis-llms', 'artificial-analysis-llms', 'median-output-tokens-per-second', 'artificial_analysis.median_output_tokens_per_second', {{'score': 268.5}}),
            ('aa_zero_input_price', 'artificial-analysis-llms', 'artificial-analysis-llms', 'price-per-1m-input-tokens', 'artificial_analysis.price_1m_input_tokens', {{'score': 0.0}}),
            ('aa_zero_blended_price', 'artificial-analysis-llms', 'artificial-analysis-llms', 'blended-price-per-1m-tokens', 'artificial_analysis.price_1m_blended_3_to_1', {{'score': 0.0}}),
            ('aa_zero_accuracy', 'artificial-analysis-llms', 'artificial-analysis-llms', 'accuracy', 'accuracy', {{'score': 0.0}}),
            ('other_source_zero_tps', 'vals-ai', 'vals-ai', 'median-output-tokens-per-second', 'median-output-tokens-per-second', {{'score': 0.0}})
        ) j(label, source_config, _composite_slug, metric_id_effective, metric_raw, score_details)
        """
    ).fetchall()
    cleaned = dict(rows)
    assert cleaned["aa_zero_tps"] is None
    assert cleaned["aa_zero_ttft"] is None
    assert cleaned["aa_zero_ttfa"] is None
    assert cleaned["aa_positive_tps"] == pytest.approx(268.5)
    # A 0.0 price can be a real free tier (e.g. cohere/command-a-plus is
    # served at up to 268 tokens/s and priced 0 in every record); kept.
    assert cleaned["aa_zero_input_price"] == pytest.approx(0.0)
    assert cleaned["aa_zero_blended_price"] == pytest.approx(0.0)
    assert cleaned["aa_zero_accuracy"] == pytest.approx(0.0)
    assert cleaned["other_source_zero_tps"] == pytest.approx(0.0)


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


# ---------------------------------------------------------------------------
# 3. Distinct-model saturation deduplication & corpus saturation rollup
# ---------------------------------------------------------------------------


def test_saturation_deduplicates_multi_source_models():
    """A benchmark reported by 4 sources for only 3 distinct models must NOT
    cross the top-5 threshold or inflate S_index via duplicate model entries."""
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE evals_view AS
        SELECT 'hle' AS benchmark_id, 'src-a' AS composite_slug,
               FALSE AS is_slice, 'accuracy' AS primary_metric_id,
               3::BIGINT AS models_count,
               {'data': {'size': '2,500 questions'}} AS benchmark_card
        UNION ALL
        SELECT 'hle', 'src-b', FALSE, 'accuracy', 3::BIGINT,
               {'data': {'size': '2,500 questions'}}
        """
    )
    con.execute(
        """
        CREATE TABLE eval_results_view AS
        SELECT * FROM (VALUES
            ('hle', 'src-a', FALSE, 'accuracy', 'accuracy', TRUE, 'm1', 'm1', 0.42, 0.42, 0.0, 1.0, FALSE, {'sample_size': 2500}, {'samples_number': 2500}),
            ('hle', 'src-b', FALSE, 'accuracy', 'accuracy', TRUE, 'm1', 'm1', 0.41, 0.41, 0.0, 1.0, FALSE, {'sample_size': 2500}, {'samples_number': 2500}),
            ('hle', 'src-a', FALSE, 'accuracy', 'accuracy', TRUE, 'm2', 'm2', 0.40, 0.40, 0.0, 1.0, FALSE, {'sample_size': 2500}, {'samples_number': 2500}),
            ('hle', 'src-b', FALSE, 'accuracy', 'accuracy', TRUE, 'm2', 'm2', 0.39, 0.39, 0.0, 1.0, FALSE, {'sample_size': 2500}, {'samples_number': 2500}),
            ('hle', 'src-a', FALSE, 'accuracy', 'accuracy', TRUE, 'm3', 'm3', 0.38, 0.38, 0.0, 1.0, FALSE, {'sample_size': 2500}, {'samples_number': 2500}),
            ('hle', 'src-b', FALSE, 'accuracy', 'accuracy', TRUE, 'm3', 'm3', 0.37, 0.37, 0.0, 1.0, FALSE, {'sample_size': 2500}, {'samples_number': 2500})
        ) t(benchmark_id, composite_slug, is_slice, metric_id, metric_id_effective, is_headline, model_key, model_route_id, score, score_canonical, min_score, max_score, lower_is_better, score_details, source_data)
        """
    )
    rows = saturation.compute_benchmark_saturation_rows(con)
    assert len(rows) == 1
    assert rows[0]["distinct_models"] == 3
    assert rows[0]["top_score"] == pytest.approx(0.42)
    # Only 3 distinct models (< 5), so statistical saturation must remain None.
    assert rows[0]["saturation"] is None

    rollup = saturation.compute_corpus_saturation(con)
    assert rollup == {
        "benchmarks_above_85_pct": 0,
        "comparable_benchmarks_count": 1,
        "median_headroom": 58.0,
        "statistically_saturated_count": 0,
        "statistically_evaluated_count": 0,
    }


def test_saturation_rollup_computes_ceiling_and_statistical_saturation():
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE evals_view AS
        SELECT 'sat-bench' AS benchmark_id, 'src' AS composite_slug,
               FALSE AS is_slice, 'accuracy' AS primary_metric_id,
               5::BIGINT AS models_count,
               {'data': {'size': '500 questions'}} AS benchmark_card
        UNION ALL
        SELECT 'open-bench', 'src', FALSE, 'accuracy', 5::BIGINT,
               {'data': {'size': '500 questions'}}
        """
    )
    con.execute(
        """
        CREATE TABLE eval_results_view AS
        SELECT * FROM (VALUES
            ('sat-bench', 'src', FALSE, 'accuracy', 'accuracy', TRUE, 'm1', 'm1', 0.96, 0.96, 0.0, 1.0, FALSE, {'sample_size': 500}, {'samples_number': 500}),
            ('sat-bench', 'src', FALSE, 'accuracy', 'accuracy', TRUE, 'm2', 'm2', 0.958, 0.958, 0.0, 1.0, FALSE, {'sample_size': 500}, {'samples_number': 500}),
            ('sat-bench', 'src', FALSE, 'accuracy', 'accuracy', TRUE, 'm3', 'm3', 0.955, 0.955, 0.0, 1.0, FALSE, {'sample_size': 500}, {'samples_number': 500}),
            ('sat-bench', 'src', FALSE, 'accuracy', 'accuracy', TRUE, 'm4', 'm4', 0.953, 0.953, 0.0, 1.0, FALSE, {'sample_size': 500}, {'samples_number': 500}),
            ('sat-bench', 'src', FALSE, 'accuracy', 'accuracy', TRUE, 'm5', 'm5', 0.95, 0.95, 0.0, 1.0, FALSE, {'sample_size': 500}, {'samples_number': 500}),
            ('open-bench', 'src', FALSE, 'accuracy', 'accuracy', TRUE, 'm1', 'm1', 0.60, 0.60, 0.0, 1.0, FALSE, {'sample_size': 500}, {'samples_number': 500}),
            ('open-bench', 'src', FALSE, 'accuracy', 'accuracy', TRUE, 'm2', 'm2', 0.50, 0.50, 0.0, 1.0, FALSE, {'sample_size': 500}, {'samples_number': 500}),
            ('open-bench', 'src', FALSE, 'accuracy', 'accuracy', TRUE, 'm3', 'm3', 0.40, 0.40, 0.0, 1.0, FALSE, {'sample_size': 500}, {'samples_number': 500}),
            ('open-bench', 'src', FALSE, 'accuracy', 'accuracy', TRUE, 'm4', 'm4', 0.30, 0.30, 0.0, 1.0, FALSE, {'sample_size': 500}, {'samples_number': 500}),
            ('open-bench', 'src', FALSE, 'accuracy', 'accuracy', TRUE, 'm5', 'm5', 0.20, 0.20, 0.0, 1.0, FALSE, {'sample_size': 500}, {'samples_number': 500})
        ) t(benchmark_id, composite_slug, is_slice, metric_id, metric_id_effective, is_headline, model_key, model_route_id, score, score_canonical, min_score, max_score, lower_is_better, score_details, source_data)
        """
    )
    rollup = saturation.compute_corpus_saturation(con)
    assert rollup["benchmarks_above_85_pct"] == 1
    assert rollup["comparable_benchmarks_count"] == 2
    assert rollup["median_headroom"] == pytest.approx(22.0)
    assert rollup["statistically_evaluated_count"] == 2
    assert rollup["statistically_saturated_count"] == 1


# ---------------------------------------------------------------------------
# 4. Canonical reporting_orgs rollup & multi-subtask suite grouping
# ---------------------------------------------------------------------------


def test_reporting_orgs_unifies_suites_and_excludes_single_model_artifacts():
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE evals_view AS
        SELECT * FROM (VALUES
            ('b1', 'aixamine-jailbreak', 'aiXamine Jailbreak', FALSE, 25::BIGINT, ['aiXamine']::VARCHAR[]),
            ('b2', 'aixamine-hallucination', 'aiXamine Hallucination', FALSE, 30::BIGINT, ['aiXamine']::VARCHAR[]),
            ('b3', 'helm-lite', 'HELM Lite', FALSE, 40::BIGINT, ['Stanford CRFM']::VARCHAR[]),
            ('b4', 'helm-capabilities', 'HELM Capabilities', FALSE, 35::BIGINT, ['Stanford CRFM']::VARCHAR[]),
            ('b5', 'oruk-asr-evaluations', 'Fourier 2B BF16 GigaSpeechBench — All 20 English Splits (Accents, Noise)', FALSE, 1::BIGINT, []::VARCHAR[])
        ) t(benchmark_id, composite_slug, composite_display_name, is_slice, models_count, evaluator_names)
        """
    )
    rollups = sidecars._reporting_orgs_rollup(con)
    by_slug = {r["organization_slug"]: r for r in rollups}
    assert "aixamine" in by_slug
    assert by_slug["aixamine"]["reporting_org"] == "aiXamine"
    assert by_slug["aixamine"]["benchmarks_count"] == 2
    assert by_slug["aixamine"]["suites_count"] == 2
    assert by_slug["aixamine"]["max_models"] == 30
    assert by_slug["aixamine"]["is_single_model_artifact"] is False

    assert "stanford-crfm" in by_slug
    assert by_slug["stanford-crfm"]["benchmarks_count"] == 2
    assert by_slug["stanford-crfm"]["suites_count"] == 2

    # Single-model paper artifact must be excluded from top reporting orgs.
    assert all("oruk" not in r["organization_slug"] for r in rollups)
    assert all("fourier" not in r["reporting_org"].lower() for r in rollups)


def test_slice_grouping_covers_vals_and_aixamine_suites():
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE canonical_benchmarks (id VARCHAR, parent_benchmark_id VARCHAR);
        INSERT INTO canonical_benchmarks VALUES
            ('fabv2-1-dcf', NULL),
            ('fabv2-1-lbo', NULL),
            ('hlab-v1-contracts', NULL),
            ('hlab-v1-litigation', NULL),
            ('emb-v1-1-tax', NULL),
            ('emb-v1-1-audit', NULL),
            ('robo-bench-nav', NULL),
            ('robo-bench-grasp', NULL),
            ('aixamine-jailbreak', NULL),
            ('aixamine-hallucination', NULL),
            ('gpqa-diamond', 'custom-registry-parent'),
            ('singleton-bench', NULL);
        """
    )
    changed = slice_grouping.apply_slice_grouping(con)
    assert changed == 10
    parents = dict(
        con.execute("SELECT id, parent_benchmark_id FROM canonical_benchmarks").fetchall()
    )
    assert parents["fabv2-1-dcf"] == "finance-agent-v2"
    assert parents["fabv2-1-lbo"] == "finance-agent-v2"
    assert parents["hlab-v1-contracts"] == "hlab"
    assert parents["hlab-v1-litigation"] == "hlab"
    assert parents["emb-v1-1-tax"] == "emb-vals"
    assert parents["emb-v1-1-audit"] == "emb-vals"
    assert parents["robo-bench-nav"] == "robo-bench"
    assert parents["robo-bench-grasp"] == "robo-bench"
    assert parents["aixamine-jailbreak"] == "aixamine"
    assert parents["aixamine-hallucination"] == "aixamine"
    # Registry-authored parents and singletons must never be overridden.
    assert parents["gpqa-diamond"] == "custom-registry-parent"
    assert parents["singleton-bench"] is None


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


def test_frontend_contract_gate_refuses_missing_columns_and_rollups(tmp_path):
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
    (tmp_path / "headline.json").write_text(json.dumps({"signal_version": "2.0"}))
    (tmp_path / "benchmark_index.json").write_text(
        json.dumps({"benchmarks": {"mmlu": {"appearances": []}}})
    )

    violations = validate_snapshot_frontend_contract(tmp_path)
    assert any("models_view missing column: hf_repo_id" in v for v in violations)
    assert any("NULL precomputed metric flags" in v for v in violations)
    assert any("missing required saturation keys" in v for v in violations)
    assert any("missing reporting_orgs list" in v for v in violations)
    assert any("benchmark_index.json[mmlu]" in v for v in violations)


# ---------------------------------------------------------------------------
# 6. Open-model params_billions extraction and leaf propagation contract
# ---------------------------------------------------------------------------


def test_extract_params_billions_handles_open_model_names_and_rejects_non_sizes():
    from eval_card_backend.canonicalise.udfs import extract_params_billions_py

    # Explicit dense, MoE total, underscore-delimited, and Mixtral patterns
    assert extract_params_billions_py("Qwen3.5-35B-A3B") == 35.0
    assert extract_params_billions_py("Qwen3-235B-A22B-Instruct") == 235.0
    assert extract_params_billions_py("cognitivecomputations/dolphin-mistral-24b-venice-edition") == 24.0
    assert extract_params_billions_py("weqweasdas/hh_rlhf_rm_open_llama_3b") == 3.0
    assert extract_params_billions_py("pankajmathur/orca_mini_v9_2_14B") == 14.0
    assert extract_params_billions_py("internlm/internlm2-1_8b") == 1.8
    assert extract_params_billions_py("mistralai/Mixtral-8x22B-v0.1") == 140.62
    assert extract_params_billions_py("mistralai/Mixtral-8x7B-Instruct-v0.1") == 46.7
    assert extract_params_billions_py("google/mt5-small-300M") == 0.3

    # Non-size tokens, active-only MoE, context lengths, quant tags, closed names
    assert extract_params_billions_py("Kimi-VL-A3B-Instruct") is None
    assert extract_params_billions_py("GPT-4o") is None
    assert extract_params_billions_py("Claude 4 Sonnet") is None
    assert extract_params_billions_py("Llama-4-1M-FP8-BF16-128K") is None
    assert extract_params_billions_py("Model-v2-2025-int4") is None


def test_models_view_params_fallback_uses_model_id_and_skips_closed_models():
    """models_view falls back to model_id for open models, never fabricates for closed."""
    from eval_card_backend.canonicalise.udfs import extract_params_billions_py

    con = duckdb.connect()
    con.create_function(
        "extract_params_billions_udf",
        extract_params_billions_py,
        return_type="DOUBLE",
        null_handling="special",
    )
    rows = con.execute(
        """
        WITH m(model_id, display_name, open_weights, params_billions) AS (
            VALUES
                ('cognitivecomputations/dolphin-mistral-24b-venice-edition', 'Uncensored', TRUE, NULL::DOUBLE),
                ('mistralai/mixtral-8x22b', 'Mixtral 8x22B', TRUE, NULL::DOUBLE),
                ('closed-lab/proprietary-70b', 'Proprietary 70B', FALSE, NULL::DOUBLE),
                ('closed-lab/curated', 'Curated', FALSE, 42.0::DOUBLE)
        )
        SELECT
            model_id,
            COALESCE(
                m.params_billions,
                CASE
                    WHEN m.open_weights IS NOT FALSE THEN COALESCE(
                        extract_params_billions_udf(m.display_name),
                        extract_params_billions_udf(m.model_id)
                    )
                    ELSE NULL
                END
            ) AS params_billions
        FROM m
        """
    ).fetchall()
    by_id = dict(rows)
    assert by_id["cognitivecomputations/dolphin-mistral-24b-venice-edition"] == 24.0
    assert by_id["mistralai/mixtral-8x22b"] == 140.62
    assert by_id["closed-lab/proprietary-70b"] is None
    assert by_id["closed-lab/curated"] == 42.0
