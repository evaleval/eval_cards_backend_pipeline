"""Automated frontend contract gate tests for warehouse views and sidecars.

Validates every invariant documented in `docs/FRONTEND_CONTRACT.md`, including:
- `developer` left NULL when the registry names no developer;
- `model_url` / `hf_repo_id` from the registry's attested Hugging Face repo;
- `median-output-tokens-per-second` classification under `speed` (`metric_kind = "throughput"`);
- pre-computed `metrics_count`, `top_score`;
- negative refusal tests verifying the contract gate rejects broken snapshots.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from eval_card_backend import metric_meta_hotfix
from eval_card_backend.canonicalise import evalcard_tags, sidecars, stages

FIXTURES = Path(__file__).parent / "fixtures"

# The saturation value the frontend reads: its fields and types, and the
# reason codes a value without an index carries.
SATURATION_FIELDS = (
    ("metric_id", "VARCHAR"), ("slice_id", "VARCHAR"), ("index", "DOUBLE"),
    ("category", "VARCHAR"), ("is_saturated", "BOOLEAN"), ("reason", "VARCHAR"),
    ("models_count", "INTEGER"), ("top_n", "INTEGER"), ("s1", "DOUBLE"),
    ("s_n", "DOUBLE"), ("score_range", "DOUBLE"), ("s1_reading", "DOUBLE"),
    ("s_n_reading", "DOUBLE"), ("mean_top", "DOUBLE"), ("scale_min", "DOUBLE"),
    ("scale_max", "DOUBLE"), ("lower_is_better", "BOOLEAN"),
    ("test_set_size", "DOUBLE"), ("test_set_size_source", "VARCHAR"),
    ("n_eff", "DOUBLE"), ("se_delta", "DOUBLE"), ("r_norm", "DOUBLE"),
    ("statistically_similar", "BOOLEAN"),
)
SATURATION_STRUCT = "STRUCT(" + ", ".join(f'"{n}" {t}' for n, t in SATURATION_FIELDS) + ")"
SATURATION_REASONS = (
    "no_scores", "diagnostic_metric", "too_few_models", "scale_unknown",
    "scores_outside_bounds", "direction_unknown", "test_set_size_not_agreed",
    "no_test_set_size", "zero_standard_error",
)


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
                "top_score",
                "is_slice",
                "parent_benchmark_id",
            ):
                if req not in cols:
                    violations.append(f"evals_view missing column: {req}")
            if "metrics_count" in cols:
                null_counts = con.execute(
                    f"SELECT COUNT(*) FROM read_parquet('{evals_pq}') "
                    f"WHERE metrics_count IS NULL"
                ).fetchone()[0]
                if null_counts:
                    violations.append(
                        f"evals_view has {null_counts} row(s) with NULL metrics_count"
                    )
            violations.extend(_category_violations(con, evals_pq, cols))
        else:
            violations.append("missing evals_view.parquet")

        for view in ("evals_view", "merged_evals_view"):
            pq = snapshot_dir / f"{view}.parquet"
            if pq.exists():
                violations += _saturation_column_violations(con, view, pq)

        if bidx_path.exists():
            bidx = json.loads(bidx_path.read_text())
            for bid, entry in (bidx.get("benchmarks") or {}).items():
                for key in (
                    "metrics_count",
                    "top_score",
                ):
                    if key not in entry:
                        violations.append(
                            f"benchmark_index.json[{bid}] missing required key {key}"
                        )
                        break
            for bid, entry in (bidx.get("benchmarks") or {}).items():
                sat_value = entry.get("saturation")
                by_org = entry.get("saturation_by_evaluator")
                if not isinstance(sat_value, dict) or not isinstance(by_org, dict):
                    violations.append(
                        f"benchmark_index.json[{bid}] missing saturation or saturation_by_evaluator"
                    )
                    continue
                for value in [sat_value, *by_org.values()]:
                    violations += _saturation_value_violations(f"benchmark_index.json[{bid}]", value)
        else:
            violations.append("missing benchmark_index.json")

        headline_path = snapshot_dir / "headline.json"
        if headline_path.exists():
            block = json.loads(headline_path.read_text()).get("saturation")
            from eval_card_backend.signals.saturation import CATEGORIES
            if not isinstance(block, dict) or (
                set(block.get("by_category") or {}) != set(CATEGORIES)
                or set(block.get("by_reason") or {}) != set(SATURATION_REASONS)
                or block.get("benchmarks_count")
                != block.get("computed_count", 0) + sum((block.get("by_reason") or {}).values())
            ):
                violations.append("headline.json saturation block missing or inconsistent")
    finally:
        con.close()
    return violations


def _saturation_value_violations(where: str, value: dict) -> list[str]:
    from eval_card_backend.signals.saturation import CATEGORIES, SATURATED_CATEGORIES

    out = []
    computed = value.get("index") is not None
    if computed == (value.get("reason") is not None):
        out.append(f"{where} saturation: index and reason must be exactly one of set")
    if value.get("reason") is not None and value["reason"] not in SATURATION_REASONS:
        out.append(f"{where} saturation: unknown reason {value['reason']!r}")
    if computed and (value.get("category") not in CATEGORIES or not 0 <= value["index"] <= 1):
        out.append(f"{where} saturation: index/category out of contract")
    if value.get("is_saturated") != (
        value.get("category") in SATURATED_CATEGORIES if computed else None
    ):
        out.append(f"{where} saturation: is_saturated disagrees with category")
    if not isinstance(value.get("models_count"), int):
        out.append(f"{where} saturation: models_count must be an integer")
    return out


def _saturation_column_violations(con, view: str, pq: Path) -> list[str]:
    types = {
        r[0]: r[1]
        for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq}')").fetchall()
    }
    want = con.execute(f"SELECT typeof(CAST(NULL AS {SATURATION_STRUCT}))").fetchone()[0]
    out = []
    if types.get("saturation") != want:
        out.append(f"{view} missing column: saturation of type {want}")
    if types.get("saturation_by_metric") != f"{want}[]":
        out.append(f"{view} missing column: saturation_by_metric of type {want}[]")
    if out:
        return out
    rows = con.execute(
        f"SELECT saturation, saturation_by_metric FROM read_parquet('{pq}')"
    ).to_arrow_table().to_pylist()
    for row in rows:
        if row["saturation"] is None:
            out.append(f"{view} has a NULL saturation")
            break
        for value in [row["saturation"], *row["saturation_by_metric"]]:
            out += _saturation_value_violations(view, value)
    return out


def _category_violations(con, evals_pq: Path, cols: set[str]) -> list[str]:
    """`derived_tags` is a non-empty display-ordered tag list ("general" only
    alone, "agentic" last); `tags_basis` names how it was decided;
    `primary_category` is its first subject tag. One value per benchmark."""
    out = [f"evals_view missing column: {c}"
           for c in ("derived_tags", "tags_basis", "primary_category") if c not in cols]
    if out:
        return out
    rows = con.execute(
        f"SELECT benchmark_id, derived_tags, tags_basis, primary_category "
        f"FROM read_parquet('{evals_pq}')"
    ).fetchall()
    seen: dict[str, tuple] = {}
    for bid, raw, basis, primary in rows:
        tags = tuple(json.loads(raw or "[]"))
        if not tags or tags != evalcard_tags.display_order(tags):
            out.append(f"evals_view[{bid}] derived_tags not in display order: {raw}")
        if not set(tags) <= evalcard_tags.VALID_TAGS:
            out.append(f"evals_view[{bid}] derived_tags outside the vocabulary: {raw}")
        if basis not in evalcard_tags.BASES:
            out.append(f"evals_view[{bid}] tags_basis {basis!r} unknown")
        if primary != evalcard_tags.primary_category(tags):
            out.append(f"evals_view[{bid}] primary_category {primary!r} is not that of {raw}")
        if seen.setdefault(bid, (raw, basis, primary)) != (raw, basis, primary):
            out.append(f"evals_view[{bid}] categories differ between rows")
    return out


# ---------------------------------------------------------------------------
# 1. Developer hygiene + model_url / hf_repo_id
# ---------------------------------------------------------------------------


def _stage_g_and_models_view_over_cache(
    cache_dir: Path, rekey: dict[str, str], after_stage_g=None, before_stage_g=None,
    registry_dir: Path = FIXTURES / "entity_registry",
):
    """Run the real Stage G and models_view over the fixture corpus's stage
    cache after re-keying some models in `fact_results` (old key -> new key,
    unresolved), with the resolver over `registry_dir`."""
    from eval_card_backend.canonicalise.resolver_setup import register_udfs
    from eval_card_backend.sources.registry import load_resolver

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    stage_g_outputs = {
        "models", "benchmarks", "composites", "families", "benchmark_catalog",
        "models_view", "evals_view", "merged_evals_view",
    }
    for p in sorted(cache_dir.glob("*.parquet")):
        if p.stem not in stage_g_outputs:
            con.execute(f"CREATE TABLE {p.stem} AS SELECT * FROM read_parquet('{p}')")
    register_udfs(con, load_resolver(registry_dir))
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


def test_developer_needs_a_record_that_states_one(fixture_corpus_build):
    """A namespace no record stands behind is not a developer: the datafix
    overlay withdraws a developer cut from the model's own name (Papers
    with Code `DINOv2 (ViT-g/14)`), and that model stays NULL. A namespace
    a record states keeps, whatever its shape. A model with no developer
    stays NULL, never the string 'unknown'."""
    withdrawn = "dinov2-vit-g/dinov2-vit-g-14"
    stated = "ICT-TIME-and-Querit/ICT-TIME-and-Querit-embedding-v1"
    nvidia = "nvidia-nemotron-3-nano-30b-a3b-bf16-w/nvidia-nemotron-3-nano-30b-a3b-bf16-w-tools"
    plain = "jaspionjader/llama-merged"
    con0 = duckdb.connect()
    keys = [r[0] for r in con0.execute(
        f"SELECT DISTINCT model_aggregation_key FROM read_parquet('{fixture_corpus_build.cache_dir}/fact_results.parquet') ORDER BY 1 LIMIT 5"
    ).fetchall()]
    new_keys = [withdrawn, stated, nvidia, plain, "orgless-model"]

    def state_developers(con):
        con.execute(
            "UPDATE fact_results SET model_developer_raw = "
            "split_part(model_aggregation_key, '/', 1) WHERE model_aggregation_key IN (?, ?, ?)",
            [stated, plain, nvidia],
        )
        con.execute(
            "UPDATE fact_results SET model_developer_raw = NULL WHERE model_aggregation_key = ?",
            [withdrawn],
        )
        con.execute(
            "INSERT INTO canonical_orgs BY NAME "
            "SELECT 'nvidia' AS id, 'NVIDIA' AS display_name"
        )

    con = _stage_g_and_models_view_over_cache(
        fixture_corpus_build.cache_dir, dict(zip(keys, new_keys)),
        before_stage_g=state_developers,
    )
    dev = dict(con.execute(
        "SELECT model_key, developer FROM models_view WHERE model_key IN (?, ?, ?, ?, ?)",
        new_keys,
    ).fetchall())
    assert dev == {
        withdrawn: None,
        stated: "ICT-TIME-and-Querit",
        nvidia: "NVIDIA",
        plain: "jaspionjader",
        "orgless-model": None,
    }


def test_developer_reads_the_namespace_through_the_registry_org_aliases(
    fixture_corpus_build, tmp_path,
):
    """An unresolved model under a namespace the registry lists as an alias
    of an org reads that org, as a resolved model of the org does."""
    import shutil

    registry = tmp_path / "entity_registry"
    shutil.copytree(fixture_corpus_build.registry_dir, registry)
    con0 = duckdb.connect()
    aliases = registry / "aliases.parquet"
    con0.execute(
        f"COPY (SELECT * FROM read_parquet('{aliases}') UNION ALL BY NAME "
        f"SELECT 'org-meta-llama' AS id, 'meta-llama' AS raw_value, 'org' AS entity_type, "
        f"'meta' AS canonical_id, 'confirmed' AS status, 'seed' AS strategy) "
        f"TO '{tmp_path}/aliases.parquet'"
    )
    aliases.unlink()
    shutil.move(tmp_path / "aliases.parquet", aliases)

    aliased = "meta-llama/community-finetune"
    plain = "jaspionjader/llama-merged"
    keys = [r[0] for r in con0.execute(
        f"SELECT DISTINCT model_aggregation_key FROM read_parquet('{fixture_corpus_build.cache_dir}/fact_results.parquet') ORDER BY 1 LIMIT 2"
    ).fetchall()]
    con = _stage_g_and_models_view_over_cache(
        fixture_corpus_build.cache_dir, dict(zip(keys, [aliased, plain])),
        registry_dir=registry,
        before_stage_g=lambda con: con.execute(
            "INSERT INTO canonical_orgs BY NAME SELECT 'meta' AS id, 'Meta' AS display_name"
        ),
    )
    dev = dict(con.execute(
        "SELECT model_key, developer FROM models_view WHERE model_key IN (?, ?)",
        [aliased, plain],
    ).fetchall())
    assert dev == {aliased: "Meta", plain: "jaspionjader"}


def test_headline_developer_lists_the_values_the_registry_resolves_to_it(
    fixture_corpus_build, tmp_path,
):
    """Each `headline.developers` entry lists, as `aliases`, the stated
    developer values and page-key namespaces that the registry resolves to
    its org, so an address built from one still finds it. Where the value
    was seen does not matter: `meta-llama` stated on another developer's
    model is still Meta's. A value the registry does not resolve, and a
    developer the datafix withdrew, is no alias."""
    import shutil

    registry = tmp_path / "entity_registry"
    shutil.copytree(fixture_corpus_build.registry_dir, registry)
    con0 = duckdb.connect()
    aliases = registry / "aliases.parquet"
    con0.execute(
        f"COPY (SELECT * FROM read_parquet('{aliases}') UNION ALL BY NAME "
        f"SELECT 'org-meta-llama' AS id, 'meta-llama' AS raw_value, 'org' AS entity_type, "
        f"'meta' AS canonical_id, 'confirmed' AS status, 'seed' AS strategy) "
        f"TO '{tmp_path}/aliases.parquet'"
    )
    aliases.unlink()
    shutil.move(tmp_path / "aliases.parquet", aliases)

    aliased, second, plain, withdrawn = (
        "meta-llama/community-finetune", "meta-llama/other-finetune",
        "jaspionjader/llama-merged", "dinov2-vit-g/dinov2-vit-g-14",
    )
    new_keys = [aliased, second, plain, withdrawn]
    keys = [r[0] for r in con0.execute(
        f"SELECT DISTINCT model_aggregation_key FROM read_parquet('{fixture_corpus_build.cache_dir}/fact_results.parquet') ORDER BY 1 LIMIT 4"
    ).fetchall()]

    def state(con):
        con.execute("INSERT INTO canonical_orgs BY NAME SELECT 'meta' AS id, 'Meta' AS display_name")
        for key, raw in ((aliased, "meta-llama"), (second, "Llama Community Lab"),
                         (plain, "meta-llama"), (withdrawn, None)):
            con.execute(
                "UPDATE fact_results SET model_developer_raw = ? WHERE model_aggregation_key = ?",
                [raw, key],
            )

    con = _stage_g_and_models_view_over_cache(
        fixture_corpus_build.cache_dir, dict(zip(keys, new_keys)),
        registry_dir=registry, before_stage_g=state,
    )
    developers = {d["developer"]: d for d in sidecars._developers_list(con)}
    assert developers["Meta"]["aliases"] == ["meta-llama"]
    assert developers["jaspionjader"]["aliases"] == []
    assert all(
        "Llama Community Lab" not in d["aliases"] and "dinov2-vit-g" not in d["aliases"]
        for d in developers.values()
    )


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


def test_median_output_tokens_per_second_is_speed_and_takes_the_record_direction():
    meta = metric_meta_hotfix.derive_metric_meta(
        eee_metric_config={"lower_is_better": False},
        registry_metric_kind=None,
        registry_metric_unit=None,
        registry_min_score=0.0,
        registry_max_score=float("inf"),
        registry_lower_is_better=None,
        metric_name="median-output-tokens-per-second",
    )
    assert meta["metric_kind"] == "throughput"
    assert meta["lower_is_better"] is False
    assert meta["lower_is_better_source"] == "record"

    group = sidecars._classify_metric_group(
        meta["metric_kind"], "median-output-tokens-per-second"
    )
    assert group == "speed"
    assert sidecars._classify_metric_group(None, "Median Output Tokens per Second") == "speed"
    assert sidecars._classify_metric_group(None, "ttft") == "latency"
    assert sidecars._classify_metric_group("latency", "median-time-to-first-token") == "latency"


def test_comparison_classifier_groups_rtfx_as_speed_and_profit_apart_from_cost():
    assert sidecars._classify_metric_group(None, "RTFx") == "speed"
    assert sidecars._classify_metric_group("profit", "Score") != "cost"


def test_metric_kind_of_another_composite_never_decides_a_page(fixture_corpus_build):
    """Two composites share a benchmark and metric key. A throughput fact
    under one must not make the other's score metric a timing metric in
    the comparison index."""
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
    evalcard_tags.build_benchmark_categories(con)
    stages.stage_j_evals_view(con, "2026-04-30T00:00:00Z")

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


def test_frontend_contract_gate_refuses_missing_columns_and_counts(tmp_path):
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
            SELECT NULL::INTEGER AS metrics_count, 0.5::DOUBLE AS top_score,
                   FALSE AS is_slice, NULL::VARCHAR AS parent_benchmark_id,
                   'mmlu' AS benchmark_id, '["agentic", "knowledge"]' AS derived_tags,
                   'guessed' AS tags_basis, 'agentic' AS primary_category
        ) TO '{tmp_path}/evals_view.parquet' (FORMAT PARQUET)
        """
    )
    (tmp_path / "benchmark_index.json").write_text(
        json.dumps({"benchmarks": {"mmlu": {"appearances": []}}})
    )

    violations = validate_snapshot_frontend_contract(tmp_path)
    assert any("models_view missing column: hf_repo_id" in v for v in violations)
    assert any("NULL metrics_count" in v for v in violations)
    assert any("benchmark_index.json[mmlu]" in v for v in violations)
    assert any("evals_view missing column: saturation of type" in v for v in violations)
    assert any("benchmark_index.json[mmlu] missing saturation" in v for v in violations)
    assert any("not in display order" in v for v in violations)
    assert any("tags_basis 'guessed' unknown" in v for v in violations)
    assert any("primary_category 'agentic'" in v for v in violations)


def test_frontend_contract_gate_refuses_a_saturation_value_that_breaks_its_rules(tmp_path):
    from eval_card_backend.signals.saturation import empty_saturation

    con = duckdb.connect()
    for view in ("evals_view", "merged_evals_view"):
        con.execute(
            f"""
            COPY (
                SELECT 1::INTEGER AS metrics_count, 0.5::DOUBLE AS top_score,
                       FALSE AS is_slice, NULL::VARCHAR AS parent_benchmark_id,
                       CAST({{'metric_id': 'accuracy', 'index': 0.4,
                              'reason': 'too_few_models', 'models_count': 3}}
                            AS {SATURATION_STRUCT}) AS saturation,
                       CAST([] AS {SATURATION_STRUCT}[]) AS saturation_by_metric
            ) TO '{tmp_path}/{view}.parquet' (FORMAT PARQUET)
            """
        )
    bad = dict(empty_saturation("accuracy"), reason="saturated")
    (tmp_path / "benchmark_index.json").write_text(json.dumps({"benchmarks": {"mmlu": {
        "metrics_count": 1, "top_score": None,
        "saturation": bad, "saturation_by_evaluator": {},
    }}}))
    (tmp_path / "headline.json").write_text(json.dumps({"saturation": {"computed_count": 1}}))

    violations = validate_snapshot_frontend_contract(tmp_path)
    assert any("evals_view saturation: index and reason" in v for v in violations)
    assert any("merged_evals_view saturation: index and reason" in v for v in violations)
    assert any("unknown reason 'saturated'" in v for v in violations)
    assert any("is_saturated disagrees" in v for v in violations)
    assert any("headline.json saturation block" in v for v in violations)


# ---------------------------------------------------------------------------
# 6. params_billions from the model name
# ---------------------------------------------------------------------------

# Sizes the name states, including ones written with underscores.
_PARAMS_READ = [
    ("Qwen3.5-35B-A3B", 35.0),
    ("Qwen3-235B-A22B-Instruct", 235.0),
    ("cognitivecomputations/dolphin-mistral-24b-venice-edition", 24.0),
    ("weqweasdas/hh_rlhf_rm_open_llama_3b", 3.0),
    ("pankajmathur/orca_mini_v9_2_14B", 14.0),
    ("internlm/internlm2-1_8b", 1.8),
    ("upstage_ai/solar-10_7b-instruct-v1_0", 10.7),
    ("Winged_Imp_8B", 8.0),
    ("TNLGv2_530B", 530.0),
    ("YingLong_300m", 0.3),
    ("google/mt5-small-300M", 0.3),
    ("minishlab/potion-base-2M", 0.002),
    ("paris-noah/Mantis-8M", 0.008),
    ("empero-ai/PiVo-1.4M", 0.0014),
    # A size set apart by hyphens outranks one joined by an underscore:
    # `_2b` names the preference model.
    ("yfzp/Llama-3-8B-Instruct-SPPO-Iter1_bt_2b-table", 8.0),
    ("Llama 3 8B Instruct SPPO Iter1_gp_2b Table", 8.0),
    # The total before an active-parameter tag, not the fraction of it.
    ("JetBrains/Mellum2-12B-A2.5B-Thinking", 12.0),
    ("ai-sage/Giga-Embeddings-instruct-10B-A1.8B-0826", 10.0),
    ("google/aliceai-t5-35b-a0.6b-base", 35.0),
    # A billions size outranks a millions tag (context length, dataset size).
    ("T3Q Qwen2.5 14B Instruct 1M E3", 14.0),
    ("Llama 2 Chat 7B Nectar 3.8m.json", 7.0),
    # A count of training tokens is a data size.
    ("gdn-1.3b-single-fa-layer-12-24-50b-tokens", 1.3),
    # A `.` on either side of `<word><number>_<size>` rules out `_` as the
    # decimal point.
    ("minima-ai/mnma_qwen3.8_27b_nvfp4", 27.0),
    ("Fanbin/ARPO_UITARS1.5_7B", 7.0),
    ("NCP_ArchPreview_dolma3_8.9B_Stage1", 8.9),
]
# No size: active-only tags, context lengths, version digits, an org
# prefix, a zero, a data size, a size the name does not spell out, and one
# it spells two ways.
_PARAMS_NONE = [
    "Kimi-VL-A3B-Instruct",
    "GPT-4o",
    "Claude 4 Sonnet",
    "Llama-4-1M-FP8-BF16-128K",
    "Model-v2-2025-int4",
    "claude-fable-5-1m-max",
    "Quazim0t0/Heretic1.5b",
    "1024m/PHI-4-Hindi",
    "EleutherAI/pythia12-0b",
    "Mixtral 8x7B",
    "mistralai/Mixtral-8x22B-v0.1",
    "metaclip-vit-l-14-2.5b-data",
    "cappa-l-14-lit-12b-pairs",
    "claude-opus-5-10m-token-budget",
    "fused-mirror-sit-xl-2-repa-0.35m-fine-tuning",
    # A number glued to a word before the `_` may be the integer part.
    "Marsouuu/lareneg1_78B-ECE-PRYMMAL-Martial",
    "iFaz/llama31_8B_en_emo_v4",
    "allenai/open_instruct_dev-rm_tulu3_70b_1__8__1742924455",
]


@pytest.mark.parametrize("name,expected", _PARAMS_READ)
def test_extract_params_billions_reads_the_stated_size(name, expected):
    from eval_card_backend.canonicalise.udfs import extract_params_billions_py

    assert extract_params_billions_py(name) == pytest.approx(expected)


@pytest.mark.parametrize("name", _PARAMS_NONE)
def test_extract_params_billions_reads_no_size(name):
    from eval_card_backend.canonicalise.udfs import extract_params_billions_py

    assert extract_params_billions_py(name) is None


def _fixture_model_keys(cache_dir: Path, n: int) -> list[str]:
    """`n` model keys of the fixture corpus that carry at least two facts."""
    return [r[0] for r in duckdb.connect().execute(
        f"SELECT model_aggregation_key FROM read_parquet('{cache_dir}/fact_results.parquet') "
        f"GROUP BY 1 HAVING COUNT(*) >= 2 ORDER BY 1 LIMIT {n}"
    ).fetchall()]


def test_models_view_params_falls_back_to_the_model_id_and_a_registry_value_wins(
    fixture_corpus_build,
):
    first, second = _fixture_model_keys(fixture_corpus_build.cache_dir, 2)

    def set_models(con):
        con.execute(
            "UPDATE models SET model_id = 'cognitivecomputations/dolphin-mistral-24b-venice-edition', "
            "display_name = 'Uncensored', params_billions = NULL WHERE model_key = 'acme/fallback'"
        )
        con.execute(
            "UPDATE models SET display_name = 'Curated 70B', params_billions = 42.0 "
            "WHERE model_key = 'acme/curated'"
        )

    con = _stage_g_and_models_view_over_cache(
        fixture_corpus_build.cache_dir,
        {first: "acme/fallback", second: "acme/curated"}, set_models,
    )
    got = dict(con.execute(
        "SELECT model_key, params_billions FROM models_view "
        "WHERE model_key IN ('acme/fallback', 'acme/curated')"
    ).fetchall())
    assert got == {"acme/fallback": 24.0, "acme/curated": 42.0}


@pytest.mark.parametrize("leaf_sizes,expected", [
    ((8.03, 8.03), 8.03),
    ((235.67, 235.68), 235.7),
    ((1.7771, 1.7772), 1.78),
    ((7.0, 13.0), None),
    ((0.0, 9.0), 9.0),
])
def test_models_view_params_take_the_leaves_size_where_they_agree(
    fixture_corpus_build, leaf_sizes, expected,
):
    (key,) = _fixture_model_keys(fixture_corpus_build.cache_dir, 1)
    leaves = [f"acme/leaf-{i}" for i in range(len(leaf_sizes))]

    def add_leaves(con):
        for leaf, size in zip(leaves, leaf_sizes):
            con.execute(
                "INSERT INTO canonical_models BY NAME SELECT ? AS id, ? AS display_name, "
                "? AS params_billions",
                [leaf, leaf, size],
            )
        con.execute(
            "UPDATE fact_results SET model_leaf_id = l.leaf FROM ("
            "  SELECT fact_id, ?[(row_number() OVER (ORDER BY fact_id) - 1) % ? + 1] AS leaf"
            "  FROM fact_results WHERE model_aggregation_key = 'acme/rollup'"
            ") l WHERE fact_results.fact_id = l.fact_id",
            [leaves, len(leaves)],
        )

    con = _stage_g_and_models_view_over_cache(
        fixture_corpus_build.cache_dir, {key: "acme/rollup"}, before_stage_g=add_leaves,
    )
    got = con.execute(
        "SELECT params_billions FROM models_view WHERE model_key = 'acme/rollup'"
    ).fetchone()[0]
    assert got == (None if expected is None else pytest.approx(expected))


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
