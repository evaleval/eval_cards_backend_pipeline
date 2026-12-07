"""Stage J — JSON sidecars (manifest, headline, hierarchy)."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from eval_card_backend.canonicalise import comparison_tables
from eval_card_backend.signals.reproducibility import SETUP_ITEMS


FIXTURES = Path(__file__).parent / "fixtures"


def _run_through_stage_i(tmp_path, monkeypatch, config: str) -> Path:
    eee_root = FIXTURES / "eee"
    cards_root = FIXTURES / "auto_benchmarkcards"
    reg_root = FIXTURES / "entity_registry"
    warehouse = tmp_path / "warehouse"

    monkeypatch.setenv("EEE_LOCAL_DATASET_DIR", str(eee_root))
    monkeypatch.setenv("BENCHMARK_METADATA_LOCAL_DIR", str(cards_root))
    monkeypatch.delenv("EEE_REFRESH_SNAPSHOT", raising=False)
    monkeypatch.delenv("BENCHMARK_METADATA_REFRESH", raising=False)

    from eval_card_backend.canonicalise import pipeline
    from eval_card_backend.config import Settings

    out_dir = pipeline.run(
        Settings.from_env(),
        configs=[config],
        snapshot_id="2026-04-30T00:00:00Z",
        warehouse_dir=str(warehouse),
        registry_local_dir=str(reg_root),
        cache_root=str(tmp_path / "cache"),
    )
    assert out_dir is not None
    return out_dir


def _materialise_views_and_sidecars(out_dir: Path):
    from eval_card_backend.canonicalise import sidecars, stages
    from eval_card_backend.canonicalise.resolver_setup import register_udfs
    from eval_card_backend.sources import registry as registry_src
    from eval_entity_resolver import Resolver

    con = duckdb.connect()
    alias_store = registry_src.load_alias_store(FIXTURES / "entity_registry")
    register_udfs(con, Resolver(alias_store))
    for table in (
        "fact_results", "benchmarks", "composites", "families", "models",
        "canonical_metrics",
    ):
        con.execute(
            f"CREATE TABLE {table} AS "
            f"SELECT * FROM read_parquet('{out_dir}/{table}.parquet')"
        )
    con.execute(
        "CREATE TABLE IF NOT EXISTS canonical_models AS SELECT * FROM "
        f"read_parquet('{FIXTURES}/entity_registry/canonical_models.parquet')"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS canonical_orgs AS SELECT * FROM "
        f"read_parquet('{FIXTURES}/entity_registry/canonical_orgs.parquet')"
    )
    stages.stage_j_eval_results_view(con, "2026-04-30T00:00:00Z")
    stages.stage_j_scoring_mode(con)
    stages.stage_j_reproducibility(con)
    stages.stage_j_models_view(con, "2026-04-30T00:00:00Z")
    stages.stage_j_evals_view(con, "2026-04-30T00:00:00Z")

    snap = json.loads((out_dir / "snapshot_meta.json").read_text())
    sidecars.write_manifest(con, out_dir, snap)
    sidecars.write_headline(con, out_dir, snap)
    sidecars.write_hierarchy(con, out_dir, snap)
    sidecars.write_comparison_index(con, out_dir, snap)
    sidecars.write_benchmark_index(con, out_dir, snap)
    sidecars.write_peer_ranks(con, out_dir, snap)
    return con


# ---------------------------------------------------------------------------
# manifest.json
# ---------------------------------------------------------------------------


def test_manifest_required_keys(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert {
        "generated_at", "schema_version", "config_version", "skipped_configs",
        "model_count", "eval_count", "metric_eval_count",
        "source_config_count", "skipped_config_count",
        "summary_artifacts",
    } <= set(manifest.keys())
    # Pinned by the contract: the warehouse schema, the config generation
    # (bumped for the judge/headline grain) and the comparability semantics
    # a consumer keys its own caches on.
    from eval_card_backend.canonicalise import sidecars

    assert manifest["schema_version"] == sidecars.SCHEMA_VERSION
    assert manifest["config_version"] == 2
    headline = json.loads((out / "headline.json").read_text())
    assert headline["signal_version"] == "2.0"


def test_manifest_skipped_configs_lists_alphaxiv(tmp_path, monkeypatch):
    """alphaxiv is the canonical IGNORED_CONFIGS member."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert "alphaxiv" in manifest["skipped_configs"]
    assert manifest["skipped_config_count"] == len(manifest["skipped_configs"])


def test_manifest_summary_artifact_pointers(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["summary_artifacts"]["corpus_aggregates"] == "headline.json"
    assert manifest["summary_artifacts"]["eval_hierarchy"] == "hierarchy.json"
    # The comparison index is the comparison_*.parquet tables, not a JSON
    # sidecar, so the manifest carries no pointer for it.
    assert "comparison_index" not in manifest["summary_artifacts"]
    assert "comparison-index.json" not in manifest["summary_artifacts"].values()
    assert manifest["summary_artifacts"]["benchmark_index"] == "benchmark_index.json"


# ---------------------------------------------------------------------------
# headline.json
# ---------------------------------------------------------------------------


def test_headline_top_level_shape(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    h = json.loads((out / "headline.json").read_text())
    for key in ("reproducibility", "completeness", "provenance", "comparability"):
        assert key in h
        assert "overall" in h[key]
        assert "by_tag" in h[key]
    assert "developers" in h
    # The model-family rollup got renamed `model_families` (was `families`)
    # to disambiguate from the benchmark-family taxonomy in hierarchy.json.
    assert "model_families" in h
    assert "families" not in h
    assert "composites" in h
    assert "tags" in h


def test_headline_total_benchmarks_matches_dim(tmp_path, monkeypatch):
    # Same universe as hierarchy.stats.benchmark_count — the home page
    # and /models denominator must agree.
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    con = _materialise_views_and_sidecars(out)
    h = json.loads((out / "headline.json").read_text())
    expected = con.execute(
        "SELECT COUNT(DISTINCT benchmark_id) FROM benchmarks "
        "WHERE benchmark_id IS NOT NULL"
    ).fetchone()[0]
    assert h["total_benchmarks"] == expected
    assert h["total_benchmarks"] >= 1
    hierarchy = json.loads((out / "hierarchy.json").read_text())
    assert h["total_benchmarks"] == hierarchy["stats"]["benchmark_count"]


def test_headline_by_tag_keys_are_valid(tmp_path, monkeypatch):
    """by_tag blocks key on valid 17-tag vocabulary."""
    pytest.importorskip("duckdb")
    from eval_card_backend.canonicalise.evalcard_tags import VALID_TAGS
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    h = json.loads((out / "headline.json").read_text())
    for signal in ("reproducibility", "completeness", "provenance", "comparability"):
        assert set(h[signal]["by_tag"].keys()) == VALID_TAGS


def test_reproducibility_per_field_missingness(tmp_path, monkeypatch):
    """Per-item missingness is keyed by setup item, over every tuple.
    fixtures_clean states temperature and max_tokens on every result."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    h = json.loads((out / "headline.json").read_text())
    pfm = h["reproducibility"]["overall"]["per_field_missingness"]
    assert list(pfm) == [item for item, _, _ in SETUP_ITEMS]
    assert {entry["denominator"] for entry in pfm.values()} == {"all_triples"}
    assert pfm["decoding"]["missing_count"] == 0
    assert pfm["output_length"]["missing_count"] == 0


def test_developers_list_route_id_set(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    h = json.loads((out / "headline.json").read_text())
    assert len(h["developers"]) >= 1
    for dev in h["developers"]:
        assert "developer" in dev
        assert "route_id" in dev
        assert dev["model_count"] >= 0


def test_tags_list_valid(tmp_path, monkeypatch):
    """Each entry in tags[] uses the 17-tag vocabulary."""
    pytest.importorskip("duckdb")
    from eval_card_backend.canonicalise.evalcard_tags import VALID_TAGS
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    h = json.loads((out / "headline.json").read_text())
    for entry in h["tags"]:
        assert entry["tag"] in VALID_TAGS


# ---------------------------------------------------------------------------
# hierarchy.json
# ---------------------------------------------------------------------------


def test_hierarchy_top_level_shape(tmp_path, monkeypatch):
    """v3 shape: families[] is the rich top-level entity. Composites
    nest under families[].composites[] when a family has multiple
    distinct named groupings; otherwise the family uses
    standalone_benchmarks[] (single-bench) or benchmarks[] (flat)
    layouts."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    hi = json.loads((out / "hierarchy.json").read_text())
    assert {"schema_version", "generated_at", "stats", "families"} <= hi.keys()
    assert hi["schema_version"] == "v3.hierarchy.1"
    # Top-level composites[] is gone — composites nest inside families.
    assert "composites" not in hi
    s = hi["stats"]
    assert {
        "composite_count", "family_count", "benchmark_count",
        "slice_count", "metric_count", "metric_rows_scanned",
    } <= s.keys()


def test_hierarchy_families_have_layout(tmp_path, monkeypatch):
    """Each family carries exactly one of standalone_benchmarks /
    benchmarks / composites. Top-level family fields (key, display_name,
    derivedTags, tags, evals_count, constituent_evaluation_ids, signal
    summaries) are always present."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    hi = json.loads((out / "hierarchy.json").read_text())
    assert hi["families"], "no families in hierarchy"
    for fam in hi["families"]:
        assert {
            "key", "display_name", "derivedTags", "tags",
            "evals_count", "constituent_evaluation_ids",
            "reproducibility_summary", "provenance_summary",
            "comparability_summary",
        } <= fam.keys()
        layouts = [k for k in ("standalone_benchmarks", "benchmarks", "composites")
                   if k in fam]
        assert len(layouts) == 1, (
            f"family {fam['key']!r} should have exactly one layout, has {layouts!r}"
        )


def test_hierarchy_benchmark_records_intact(tmp_path, monkeypatch):
    """Per-benchmark fields (key, display_name, family_id, is_slice,
    tags, metrics, slices, constituent_evaluation_ids) are preserved
    through the family-rooted reshape."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    hi = json.loads((out / "hierarchy.json").read_text())

    benches: list[dict] = []
    for fam in hi["families"]:
        benches.extend(fam.get("standalone_benchmarks") or [])
        benches.extend(fam.get("benchmarks") or [])
        for c in fam.get("composites") or []:
            benches.extend(c.get("benchmarks") or [])
    assert benches, "no benchmarks across all families"
    for b in benches:
        assert {
            "key", "display_name", "family_id", "is_slice",
            "tags", "metrics", "slices", "constituent_evaluation_ids",
        } <= b.keys()


def test_hierarchy_legacy_top_level_composites_absent(tmp_path, monkeypatch):
    """v3 dropped top-level composites[] — they nest inside
    families[].composites[]. Guards against accidental schema reversion."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    hi = json.loads((out / "hierarchy.json").read_text())
    assert "composites" not in hi.keys()
    # The thin family-lookup shape from v2 (families[] entries with just
    # member_benchmark_keys) is also gone.
    assert all("member_benchmark_keys" not in f for f in hi["families"])


def test_hierarchy_gpqa_diamond_emits_as_benchmark_not_slice(tmp_path):
    """A promoted family member should surface as a benchmark sibling,
    not as a slice under the bare-stem benchmark.
    """
    from eval_card_backend.canonicalise import sidecars

    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE composites AS
        SELECT
            TIMESTAMP '2026-04-30 00:00:00' AS snapshot_id,
            'wasp' AS composite_slug,
            'WASP' AS composite_display_name,
            ['gpqa-diamond']::VARCHAR[] AS source_configs,
            2::BIGINT AS evals_count
        """
    )
    con.execute(
        """
        CREATE TABLE families AS
        SELECT
            TIMESTAMP '2026-04-30 00:00:00' AS snapshot_id,
            'gpqa' AS family_id,
            'GPQA family' AS family_display_name,
            ['gpqa', 'gpqa-diamond']::VARCHAR[] AS member_benchmark_keys
        """
    )
    con.execute(
        """
        CREATE TABLE benchmarks AS
        SELECT
            TIMESTAMP '2026-04-30 00:00:00' AS snapshot_id,
            'wasp' AS composite_slug,
            'WASP' AS composite_display_name,
            'gpqa' AS benchmark_id,
            'GPQA' AS display_name,
            'GPQA' AS benchmark_display_name,
            NULL::VARCHAR AS description,
            NULL::VARCHAR AS dataset_repo,
            NULL::VARCHAR AS parent_benchmark_id,
            'gpqa' AS family_id,
            'GPQA family' AS family_display_name,
            FALSE AS is_slice,
            ['reasoning']::VARCHAR[] AS registry_tags,
            NULL::JSON AS registry_metadata,
            'reviewed' AS review_status,
            NULL::VARCHAR AS card_name,
            NULL::VARCHAR AS overview,
            NULL::VARCHAR AS data_type,
            ['reasoning']::VARCHAR[] AS domains,
            []::VARCHAR[] AS languages,
            []::VARCHAR[] AS similar_benchmarks,
            []::VARCHAR[] AS resources,
            NULL::VARCHAR AS goal,
            []::VARCHAR[] AS audience,
            ['qa']::VARCHAR[] AS tasks,
            NULL::VARCHAR AS limitations,
            []::VARCHAR[] AS out_of_scope_uses,
            NULL::VARCHAR AS data_source,
            NULL::VARCHAR AS data_size,
            NULL::VARCHAR AS data_format,
            NULL::VARCHAR AS data_annotation,
            []::VARCHAR[] AS methods,
            []::VARCHAR[] AS card_metrics,
            NULL::VARCHAR AS calculation,
            NULL::VARCHAR AS interpretation,
            NULL::VARCHAR AS baseline_results,
            NULL::VARCHAR AS validation,
            NULL::VARCHAR AS privacy_and_anonymity,
            NULL::VARCHAR AS data_licensing,
            NULL::VARCHAR AS consent_procedures,
            NULL::VARCHAR AS compliance_with_regulations,
            NULL AS possible_risks,
            NULL::JSON AS flagged_fields,
            FALSE AS card_present,
            NULL::VARCHAR AS card_generated_by,
            0 AS card_flagged_count,
            0 AS card_missing_count
        UNION ALL
        SELECT
            TIMESTAMP '2026-04-30 00:00:00',
            'wasp',
            'WASP',
            'gpqa-diamond',
            'GPQA Diamond',
            'GPQA Diamond',
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL::VARCHAR,
            'gpqa',
            'GPQA family',
            FALSE,
            ['reasoning']::VARCHAR[],
            NULL::JSON,
            'reviewed',
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL::VARCHAR,
            ['reasoning']::VARCHAR[],
            []::VARCHAR[],
            []::VARCHAR[],
            []::VARCHAR[],
            NULL::VARCHAR,
            []::VARCHAR[],
            ['qa']::VARCHAR[],
            NULL::VARCHAR,
            []::VARCHAR[],
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL::VARCHAR,
            []::VARCHAR[],
            []::VARCHAR[],
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL::VARCHAR,
            NULL,
            NULL::JSON,
            FALSE,
            NULL::VARCHAR,
            0,
            0
        """
    )
    con.execute(
        """
        CREATE TABLE evals_view AS
        SELECT
            'wasp%2Fgpqa' AS evaluation_id,
            'wasp' AS composite_slug,
            'gpqa' AS benchmark_id,
            'GPQA' AS evaluation_name,
            '["applied_reasoning"]' AS derived_tags,
            1::BIGINT AS models_count,
            NULL AS reproducibility_summary,
            NULL AS provenance_summary,
            NULL AS comparability_summary
        UNION ALL
        SELECT
            'wasp%2Fgpqa-diamond',
            'wasp',
            'gpqa-diamond',
            'GPQA Diamond',
            '["natural_sciences"]',
            1::BIGINT,
            NULL,
            NULL,
            NULL
        """
    )
    con.execute(
        """
        CREATE TABLE eval_results_view AS
        SELECT
            'wasp' AS composite_slug,
            'gpqa' AS benchmark_id,
            'accuracy' AS metric_id,
            'accuracy' AS metric_base_id,
            'Accuracy' AS metric_display_name,
            'openai/gpt-5' AS model_key,
            struct_pack(source_organization_name := 'WASP') AS source_metadata,
            TRUE AS is_headline
        UNION ALL
        SELECT
            'wasp',
            'gpqa-diamond',
            'accuracy',
            'accuracy',
            'Accuracy',
            'openai/gpt-5',
            struct_pack(source_organization_name := 'WASP'),
            TRUE
        """
    )
    con.execute(
        "CREATE TABLE benchmark_catalog AS "
        "SELECT 'gpqa' AS id, NULL::VARCHAR AS preferred_metric_id"
    )
    con.execute(
        """
        CREATE TABLE fact_results (
            composite_slug VARCHAR,
            benchmark_id VARCHAR,
            slice_key VARCHAR,
            slice_name VARCHAR,
            metric_id VARCHAR,
            model_key VARCHAR,
            org_raw VARCHAR,
            -- Aggregation keys mirror canonical ids in this synthetic
            -- test (no resolution-failure cases). Computed columns
            -- preserve the original 7-column INSERT shape.
            benchmark_key VARCHAR AS (benchmark_id),
            metric_key VARCHAR AS (metric_id),
            -- no scoring-variant qualifiers here, so the registry-lookup
            -- key is the observation key
            metric_base_key VARCHAR AS (metric_id),
            model_aggregation_key VARCHAR AS (model_key),
            aggregate_level VARCHAR AS ('leaf'),
            -- the slice helper filters on the Stage J headline map
            fact_id VARCHAR AS (benchmark_id || '|' || metric_id
                                || '|' || model_key)
        )
        """
    )
    con.execute(
        "CREATE VIEW fact_headline AS "
        "SELECT fact_id, TRUE AS is_headline FROM fact_results"
    )
    con.executemany(
        "INSERT INTO fact_results VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("wasp", "gpqa", None, None, "accuracy", "m1", "WASP"),
            ("wasp", "gpqa-diamond", None, None, "accuracy", "m1", "WASP"),
        ],
    )
    con.execute(
        "CREATE TABLE canonical_metrics AS "
        "SELECT 'accuracy' AS id, 'Accuracy' AS display_name, "
        "NULL::JSON AS metadata"
    )

    sidecars.write_hierarchy(
        con,
        tmp_path,
        {"snapshot_id": "2026-04-30T00:00:00Z"},
    )
    hierarchy = json.loads((tmp_path / "hierarchy.json").read_text())

    # v3 shape: composites nest under families. The wasp composite's
    # benchmarks live at hierarchy.families[?].composites[?].benchmarks[]
    # — the test's synthetic input doesn't load canonical_composites
    # with a curated family_id, so the wasp composite ends up as its
    # own singleton family (family.id == composite.id == "wasp").
    wasp_family = next(f for f in hierarchy["families"] if f["key"] == "wasp")
    # Single composite, multiple benchmarks → flat benchmarks[] layout.
    bench_keys = [b["key"] for b in wasp_family.get("benchmarks", [])]
    assert bench_keys == ["gpqa", "gpqa-diamond"]
    assert all(
        s["key"] != "gpqa-diamond"
        for b in wasp_family["benchmarks"]
        for s in b["slices"]
    )


@pytest.mark.parametrize("pwc_has_slice", [False, True],
                         ids=["aggregator-dedup", "poorer-duplicate"])
def test_hierarchy_index_keeps_appearance_of_deduped_echo(tmp_path, pwc_has_slice):
    """llm-stats republishes paperswithcode's TextVQA scores. The dedup
    passes hide the llm-stats copy from the tree (the aggregator pass, or
    the poorer-duplicate pass when the paperswithcode copy carries a
    slice), but llm-stats still claims the eval and benchmark_index.json
    lists it, so the cross-suite index must too: a reader folds the copy
    into the TextVQA row only if the index names it."""
    from eval_card_backend.canonicalise import sidecars

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE canonical_families (id VARCHAR, display_name VARCHAR, "
        "category VARCHAR, tags VARCHAR, benchmark_ids VARCHAR, "
        "composite_keys VARCHAR, folder_aliases VARCHAR, "
        "primary_benchmark_key VARCHAR)"
    )
    pairs = [("llm-stats", "textvqa"), ("llm-stats", "docvqa"),
             ("paperswithcode", "textvqa")]
    con.execute(
        "CREATE TABLE composites AS SELECT * FROM (VALUES "
        "('llm-stats', 2::BIGINT), ('paperswithcode', 1::BIGINT)"
        ") t(composite_slug, evals_count)"
    )
    con.execute(
        "CREATE TABLE benchmarks (composite_slug VARCHAR, "
        "composite_display_name VARCHAR, benchmark_id VARCHAR, "
        "display_name VARCHAR, family_id VARCHAR, is_slice BOOLEAN, "
        "parent_benchmark_id VARCHAR, card_present BOOLEAN, "
        "domains VARCHAR[], languages VARCHAR[], tasks VARCHAR[])"
    )
    con.execute(
        "CREATE TABLE evals_view (evaluation_id VARCHAR, composite_slug VARCHAR, "
        "benchmark_id VARCHAR, parent_benchmark_id VARCHAR, "
        "evaluation_name VARCHAR, derived_tags VARCHAR, models_count BIGINT, "
        "reproducibility_summary JSON, provenance_summary JSON, "
        "comparability_summary JSON)"
    )
    for slug, bid in pairs:
        con.execute(
            "INSERT INTO benchmarks VALUES (?, ?, ?, ?, ?, FALSE, NULL, FALSE, "
            "[], [], [])", [slug, slug, bid, bid, bid],
        )
        con.execute(
            "INSERT INTO evals_view VALUES (?, ?, ?, NULL, ?, '[]', 3, NULL, "
            "NULL, NULL)", [f"{slug}%2F{bid}", slug, bid, bid],
        )
    # The paperswithcode copy reports under its own metric name; the two
    # copies agree on every shared model.
    con.execute(
        "CREATE TABLE eval_results_view AS "
        "SELECT ev.evaluation_id, ev.composite_slug, ev.benchmark_id, "
        "       m.metric_id, m.metric_id AS metric_base_id, "
        "       m.metric_id AS metric_display_name, s.model_key, s.score, "
        "       struct_pack(source_organization_name := ev.composite_slug) "
        "           AS source_metadata, TRUE AS is_headline "
        "FROM evals_view ev "
        "JOIN (VALUES ('llm-stats', 'score'), ('paperswithcode', 'accuracy')) "
        "     m(composite_slug, metric_id) USING (composite_slug) "
        "CROSS JOIN (VALUES ('m1', 0.81), ('m2', 0.74), ('m3', 0.69)) "
        "     s(model_key, score)"
    )
    con.execute(
        "CREATE TABLE fact_results (composite_slug VARCHAR, benchmark_key VARCHAR, "
        "slice_key VARCHAR, slice_name VARCHAR, metric_key VARCHAR, "
        "metric_base_key VARCHAR, aggregate_level VARCHAR, org_raw VARCHAR, "
        "fact_id VARCHAR)"
    )
    if pwc_has_slice:
        con.execute(
            "INSERT INTO fact_results VALUES ('paperswithcode', 'textvqa', "
            "'textvqa val', 'textvqa val', 'accuracy', 'accuracy', 'leaf', "
            "'paperswithcode', 'f1')"
        )
    con.execute(
        "CREATE VIEW fact_headline AS "
        "SELECT fact_id, TRUE AS is_headline FROM fact_results"
    )
    con.execute(
        "CREATE TABLE benchmark_catalog AS "
        "SELECT 'textvqa' AS id, NULL::VARCHAR AS preferred_metric_id"
    )
    con.execute(
        "CREATE TABLE canonical_metrics (id VARCHAR, display_name VARCHAR, "
        "metadata JSON)"
    )

    sidecars.write_hierarchy(con, tmp_path, {"snapshot_id": "2026-04-30T00:00:00Z"})
    hierarchy = json.loads((tmp_path / "hierarchy.json").read_text())

    llm_stats = next(f for f in hierarchy["families"] if f["key"] == "llm-stats")
    assert [b["key"] for b in sidecars._walk_family_benchmarks(llm_stats)] == ["docvqa"]
    assert "llm-stats%2Ftextvqa" in llm_stats["constituent_evaluation_ids"]

    entry = next(
        (e for e in hierarchy["benchmark_index"] if e["key"] == "textvqa"), None,
    )
    assert entry is not None, "textvqa lost its cross-suite entry"
    assert {
        (a["family_key"], tuple(a["constituent_evaluation_ids"]))
        for a in entry["appearances"]
    } == {
        ("llm-stats", ("llm-stats%2Ftextvqa",)),
        ("paperswithcode", ("paperswithcode%2Ftextvqa",)),
    }


def test_metric_count_matches_distinct_composite_benchmark_metric_triples(
    tmp_path, monkeypatch,
):
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    con = _materialise_views_and_sidecars(out)
    hi = json.loads((out / "hierarchy.json").read_text())
    expected = con.execute(
        "SELECT COUNT(DISTINCT (composite_slug, benchmark_id, metric_id)) "
        "FROM fact_results "
        "WHERE composite_slug IS NOT NULL "
        "  AND benchmark_id IS NOT NULL AND metric_id IS NOT NULL"
    ).fetchone()[0]
    assert hi["stats"]["metric_count"] == expected


def test_manifest_has_composite_count(tmp_path, monkeypatch):
    """AC-9 — manifest.json carries composite_count alongside the
    existing model/eval/metric counts."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert "composite_count" in manifest
    assert manifest["composite_count"] >= 1


def test_comparison_index_evaluation_id_format(tmp_path, monkeypatch):
    """AC-10 — evaluation_id is `<composite_slug>/<benchmark_id>` URL-encoded."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    for eval_id in ci["evals"]:
        # Decoded form contains a `/` separator.
        from urllib.parse import unquote
        decoded = unquote(eval_id)
        assert "/" in decoded, f"evaluation_id missing /: {eval_id}"


# ---------------------------------------------------------------------------
# comparison index (comparison_*.parquet)
# ---------------------------------------------------------------------------


def test_comparison_index_written_as_tables_only(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    from eval_card_backend.canonicalise import sidecars

    # The pipeline run itself, then a direct call into a cleared directory.
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    assert not (out / "comparison-index.json").exists()
    assert all((out / name).exists() for name in comparison_tables.TABLE_FILES)
    for name in comparison_tables.TABLE_FILES:
        (out / name).unlink()
    con = _materialise_views_and_sidecars(out)
    snap = json.loads((out / "snapshot_meta.json").read_text())
    # Left by a bake from before the JSON was dropped.
    (out / "comparison-index.json").write_text("{}")
    paths = sidecars.write_comparison_index(con, out, snap)
    assert [p.name for p in paths] == list(comparison_tables.TABLE_FILES)
    assert all(p.exists() for p in paths)
    assert not (out / "comparison-index.json").exists()


def test_comparison_index_top_level_shape(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    assert {
        "generated_at", "config_version", "metric_group_order",
        "evals", "by_model",
    } <= set(ci.keys())
    assert ci["metric_group_order"][0] == "capability"


def test_comparison_index_eval_keyset_covers_eval_results_view(tmp_path, monkeypatch):
    """Every (evaluation_id, metric_summary_id) with a non-NULL score in
    eval_results_view must be reachable in comparison-index. The frontend
    skips evals not in this keyset, so any gap silently empties the grid.
    """
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    con = _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    expected = {
        (row[0], row[1])
        for row in con.execute(
            """
            SELECT DISTINCT evaluation_id, metric_summary_id
            FROM eval_results_view
            WHERE score IS NOT NULL
              AND evaluation_id IS NOT NULL
              AND metric_summary_id IS NOT NULL
              AND model_route_id IS NOT NULL
            """
        ).fetchall()
    }
    actual = {
        (eval_id, metric["metric_summary_id"])
        for eval_id, eval_entry in ci["evals"].items()
        for metric in eval_entry["metrics"]
    }
    assert expected == actual


def test_comparison_index_eval_entry_required_fields(tmp_path, monkeypatch):
    """ComparisonEvalEntry contract — fields the frontend reads for
    composite_slug / family_id / display_name / category, etc.
    """
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    assert ci["evals"], "comparison-index has no evals; nothing to validate"
    sample = next(iter(ci["evals"].values()))
    assert {
        "evaluation_id",
        "composite_slug", "composite_display_name",
        "benchmark_id",
        "family_id", "family_display_name",
        "parent_benchmark_id",
        "is_slice",
        "display_name", "derived_tags", "is_summary_score",
        "summary_score_for", "metrics",
    } <= set(sample.keys())
    # Legacy fields removed in the composite/family/slice cutover:
    assert "benchmark_family_key" not in sample
    assert "benchmark_leaf_key" not in sample
    # Renamed: eval_summary_id→evaluation_id; dropped dead summary_eval_ids.
    assert "eval_summary_id" not in sample
    assert "summary_eval_ids" not in sample


def test_comparison_index_scores_ranked_best_first(tmp_path, monkeypatch):
    """Within a metric, scores[] is ranked best-first respecting
    lower_is_better; ties share a rank (dense-tie ranking)."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    for eval_entry in ci["evals"].values():
        for metric in eval_entry["metrics"]:
            scores = metric["scores"]
            if len(scores) < 2:
                continue
            lib = metric["lower_is_better"]
            for prev, curr in zip(scores, scores[1:]):
                if lib:
                    assert prev["score"] <= curr["score"]
                else:
                    assert prev["score"] >= curr["score"]
                # Rank monotonic; equal-score peers may share a rank.
                if prev["score"] == curr["score"]:
                    assert prev["rank"] == curr["rank"]
                else:
                    assert prev["rank"] < curr["rank"]


def test_comparison_index_metric_group_classified(tmp_path, monkeypatch):
    """Every metric carries a group from the legacy taxonomy (not just a
    flat default). Verifies the kind→group classifier and the regex
    fallback both flow through to the emitted artifact."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    valid = set(ci["metric_group_order"])
    seen_groups = set()
    for eval_entry in ci["evals"].values():
        for metric in eval_entry["metrics"]:
            assert metric["group"] in valid
            assert isinstance(metric["group_order"], int)
            seen_groups.add(metric["group"])
    # Fixtures_clean covers at least one capability metric (accuracy).
    assert "capability" in seen_groups


def test_comparison_index_metrics_ordered_by_group(tmp_path, monkeypatch):
    """Within an eval, metrics sort by (group_order, metric_name) so
    capability tabs surface first across every benchmark."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    for eval_entry in ci["evals"].values():
        metrics = eval_entry["metrics"]
        keys = [(m["group_order"], m["metric_name"] or "") for m in metrics]
        assert keys == sorted(keys)


def test_comparison_index_by_model_inverse_consistent(tmp_path, monkeypatch):
    """For every (route, eval, metric) entry in by_model, the corresponding
    score in evals[eval].metrics[metric].scores must agree on score/rank/total."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    for route, eval_map in ci["by_model"].items():
        for eval_id, metric_map in eval_map.items():
            for metric_summary_id, by_model_entry in metric_map.items():
                metric = next(
                    m for m in ci["evals"][eval_id]["metrics"]
                    if m["metric_summary_id"] == metric_summary_id
                )
                forward = next(
                    s for s in metric["scores"] if s["model_route_id"] == route
                )
                assert forward["score"] == by_model_entry["score"]
                assert forward["rank"]  == by_model_entry["rank"]
                assert forward["total"] == by_model_entry["total"]
                assert forward["temperature"] == by_model_entry["temperature"]
                assert forward["max_tokens"]  == by_model_entry["max_tokens"]


def test_comparison_index_score_cells_carry_generation_params(tmp_path, monkeypatch):
    """Every score cell carries temperature/max_tokens from the row's
    generation config. fixtures_clean reports temperature=0.0 and
    max_tokens=1024 on every scored row, so the known values must
    round-trip onto each cell."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    assert ci["evals"], "comparison-index has no evals; nothing to validate"
    for eval_entry in ci["evals"].values():
        for metric in eval_entry["metrics"]:
            for cell in metric["scores"]:
                assert "temperature" in cell
                assert "max_tokens" in cell
                assert cell["temperature"] == 0.0
                assert cell["max_tokens"] == 1024


def test_comparison_index_generation_params_null_when_unreported(tmp_path, monkeypatch):
    """Rows without a generation config emit temperature/max_tokens as
    null, never a sentinel and never a missing key."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    con = _materialise_views_and_sidecars(out)
    con.execute("UPDATE eval_results_view SET generation_config = NULL")
    snap = json.loads((out / "snapshot_meta.json").read_text())
    from eval_card_backend.canonicalise import sidecars
    sidecars.write_comparison_index(con, out, snap)
    ci = comparison_tables.read_index(out)
    assert ci["evals"], "comparison-index has no evals; nothing to validate"
    for eval_entry in ci["evals"].values():
        for metric in eval_entry["metrics"]:
            for cell in metric["scores"]:
                assert "temperature" in cell
                assert "max_tokens" in cell
                assert cell["temperature"] is None
                assert cell["max_tokens"] is None


# Split labels a consumer can compare on. Anything else a row states is
# carried through verbatim and treated as unknown for comparison.
_RECOGNISED_SPLITS = {"train", "test", "validation", "val", "dev"}


def _connection_with_merged(out_dir: Path):
    """A connection that also carries the registry benchmark dim, so
    `merged_evals_view` is populated and the comparison index holds merged
    entries beside the per-source ones.
    """
    from eval_card_backend.canonicalise import stages
    from eval_card_backend.canonicalise.resolver_setup import register_udfs
    from eval_card_backend.sources import registry as registry_src
    from eval_entity_resolver import Resolver

    con = duckdb.connect()
    alias_store = registry_src.load_alias_store(FIXTURES / "entity_registry")
    register_udfs(con, Resolver(alias_store))
    for table in (
        "fact_results", "benchmarks", "composites", "families", "models",
        "canonical_metrics",
    ):
        con.execute(
            f"CREATE TABLE {table} AS "
            f"SELECT * FROM read_parquet('{out_dir}/{table}.parquet')"
        )
    # The committed fixture parquet carries neither preferred_metric_id nor
    # preferred_metric_llm_judged; pad it the way the dim loader does.
    con.execute(
        "CREATE TABLE benchmark_catalog AS "
        "SELECT id, display_name, "
        "       CAST(parent_benchmark_id AS VARCHAR) AS parent_benchmark_id, "
        "       CAST(NULL AS VARCHAR) AS preferred_metric_id, "
        "       CAST(metadata AS VARCHAR) AS metadata, "
        "       CAST(NULL AS BOOLEAN) AS preferred_metric_llm_judged "
        f"FROM read_parquet('{FIXTURES}/entity_registry/canonical_benchmarks.parquet')"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS canonical_models AS SELECT * FROM "
        f"read_parquet('{FIXTURES}/entity_registry/canonical_models.parquet')"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS canonical_orgs AS SELECT * FROM "
        f"read_parquet('{FIXTURES}/entity_registry/canonical_orgs.parquet')"
    )
    stages.stage_j_eval_results_view(con, "2026-04-30T00:00:00Z")
    stages.stage_j_scoring_mode(con)
    stages.stage_j_reproducibility(con)
    stages.stage_j_models_view(con, "2026-04-30T00:00:00Z")
    stages.stage_j_evals_view(con, "2026-04-30T00:00:00Z")
    stages.stage_j_merged_evals_view(con, "2026-04-30T00:00:00Z")
    return con


def _comparison_index_with_merged(out_dir: Path) -> dict:
    """Write the comparison index with merged entries and read it back."""
    from eval_card_backend.canonicalise import sidecars

    con = _connection_with_merged(out_dir)
    snap = json.loads((out_dir / "snapshot_meta.json").read_text())
    sidecars.write_comparison_index(con, out_dir, snap)
    return comparison_tables.read_index(out_dir)


def _per_source_cells(ci: dict) -> list[dict]:
    return [
        cell
        for entry in ci["evals"].values() if not entry.get("is_merged")
        for metric in entry["metrics"]
        for cell in metric["scores"]
    ]


def _merged_cells(ci: dict) -> list[dict]:
    return [
        cell
        for entry in ci["evals"].values() if entry.get("is_merged")
        for metric in entry["metrics"]
        for cell in metric["scores"]
    ]


def test_comparison_index_declares_version_two(tmp_path, monkeypatch):
    """The artifact's own capability marker: 2 means per-source score cells
    carry `split`. Independent of the warehouse-wide config_version."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    assert ci["comparison_index_version"] == 2


def test_comparison_index_per_source_scores_carry_split(tmp_path, monkeypatch):
    """Per-source score cells carry the split their row states. The splits
    fixture states `test` on at least one scored row; the key is present
    (null) on every other cell."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_splits")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    cells = _per_source_cells(ci)
    assert cells, "comparison-index has no per-source scores; nothing to validate"
    for cell in cells:
        assert "split" in cell
        assert cell["split"] is None or isinstance(cell["split"], str)
    stated = {c["split"] for c in cells if c["split"] is not None}
    assert stated & _RECOGNISED_SPLITS, stated


def test_comparison_index_split_null_when_unstated(tmp_path, monkeypatch):
    """A corpus whose rows state no split emits the key as null on every
    per-source cell, never a sentinel and never a missing key."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    cells = _per_source_cells(ci)
    assert cells, "comparison-index has no per-source scores; nothing to validate"
    for cell in cells:
        assert "split" in cell
        assert cell["split"] is None


def test_comparison_index_merged_scores_have_no_split(tmp_path, monkeypatch):
    """Merged cells are a best-across-sources pick made before any split is
    known, so they carry no split at all."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_splits")
    ci = _comparison_index_with_merged(out)
    cells = _merged_cells(ci)
    assert cells, "comparison-index has no merged scores; nothing to validate"
    for cell in cells:
        assert "split" not in cell


def test_comparison_index_by_model_has_no_split(tmp_path, monkeypatch):
    """The inverse index is a per-model score lookup, not a comparison pool;
    it stays on its existing shape."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_splits")
    _materialise_views_and_sidecars(out)
    ci = comparison_tables.read_index(out)
    assert ci["by_model"], "comparison-index has no by_model entries"
    for eval_map in ci["by_model"].values():
        for metric_map in eval_map.values():
            for entry in metric_map.values():
                assert "split" not in entry


@pytest.mark.parametrize("config", ["fixtures_clean", "fixtures_splits"])
def test_comparison_index_split_is_the_only_addition(tmp_path, monkeypatch, config):
    """Strip the split key off every per-source cell and the version marker
    off the top level, and the artifact must equal the golden byte for byte.

    The goldens are a producer run over the committed fixture corpus, whose
    output is deterministic run to run. Regenerate them alongside any
    intended change to this builder's output.
    """
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, config)
    ci = _comparison_index_with_merged(out)

    assert ci.pop("comparison_index_version") == 2
    for entry in ci["evals"].values():
        for metric in entry["metrics"]:
            for cell in metric["scores"]:
                cell.pop("split", None)

    golden = json.loads(
        (Path(__file__).parent / "golden" / f"comparison-index-{config}.json").read_text()
    )
    assert ci == golden


def test_a_merged_comparison_entry_carries_its_benchmarks_tags(tmp_path, monkeypatch):
    """A merged entry's `derived_tags` are its benchmark's row of the
    categories table, the same list `evals_view` publishes for it."""
    from eval_card_backend.canonicalise import sidecars

    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_splits")
    con = _connection_with_merged(out)
    published = dict(con.execute(
        "SELECT DISTINCT benchmark_id, derived_tags FROM evals_view"
    ).fetchall())
    index = sidecars.build_comparison_index(con, {"snapshot_id": "2026-04-30T00:00:00Z"})
    merged = {e["benchmark_id"]: e["derived_tags"]
              for e in index["evals"].values() if e.get("is_merged")}
    assert merged["lexam"] == ["law", "applied_reasoning"]
    assert merged == {b: json.loads(published[b]) for b in merged}


# ---------------------------------------------------------------------------
# benchmark_index.json
# ---------------------------------------------------------------------------


def test_benchmark_index_top_level_shape(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    bi = json.loads((out / "benchmark_index.json").read_text())
    assert {"generated_at", "config_version", "benchmark_count", "benchmarks"} <= bi.keys()
    assert isinstance(bi["benchmarks"], dict)
    assert bi["benchmark_count"] == len(bi["benchmarks"])


def test_benchmark_index_entries_have_required_keys(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    bi = json.loads((out / "benchmark_index.json").read_text())
    assert bi["benchmarks"], "no benchmarks in benchmark_index.json"
    for bid, entry in bi["benchmarks"].items():
        assert {
            "family_id", "family_display_name", "is_slice",
            "parent_benchmark_id", "appearances",
        } <= entry.keys()
        assert isinstance(entry["appearances"], list)
        assert entry["appearances"], f"benchmark {bid} has no appearances"
        for app in entry["appearances"]:
            assert {
                "composite_slug", "composite_display_name", "evaluation_id",
                "primary_metric_id", "primary_metric_display_name",
                "lower_is_better", "metric_unit",
                "avg_score", "top_score", "models_count",
            } <= app.keys()


def test_benchmark_index_keyset_matches_evals_view(tmp_path, monkeypatch):
    """Every benchmark_id in evals_view must appear in the index, and vice
    versa. Source-of-truth check: the index is a re-shape of evals_view."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    con = _materialise_views_and_sidecars(out)
    bi = json.loads((out / "benchmark_index.json").read_text())
    view_keys = {
        r[0] for r in con.execute(
            "SELECT DISTINCT benchmark_id FROM evals_view "
            "WHERE benchmark_id IS NOT NULL"
        ).fetchall()
    }
    assert set(bi["benchmarks"].keys()) == view_keys


def test_benchmark_index_appearances_match_evals_view_stats(tmp_path, monkeypatch):
    """For each (benchmark_id, composite_slug) appearance in the index,
    avg_score / top_score / models_count / primary_metric_id must equal
    the corresponding row in evals_view. Catches any reshape that drops
    or recomputes columns instead of carrying them through.
    """
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    con = _materialise_views_and_sidecars(out)
    bi = json.loads((out / "benchmark_index.json").read_text())
    rows = con.execute(
        """
        SELECT benchmark_id, composite_slug, primary_metric_id,
               avg_score, top_score, models_count
        FROM evals_view
        WHERE benchmark_id IS NOT NULL
        """
    ).fetchall()
    expected = {
        (bid, slug): (pmid, avg, top, int(mc or 0))
        for (bid, slug, pmid, avg, top, mc) in rows
    }
    seen: set[tuple[str, str]] = set()
    for bid, entry in bi["benchmarks"].items():
        for app in entry["appearances"]:
            key = (bid, app["composite_slug"])
            assert key in expected, f"unexpected appearance {key}"
            pmid, avg, top, mc = expected[key]
            assert app["primary_metric_id"] == pmid
            assert app["avg_score"]         == avg
            assert app["top_score"]         == top
            assert app["models_count"]      == mc
            seen.add(key)
    assert seen == set(expected.keys()), "missing appearances vs. evals_view"


def test_benchmark_index_appearances_sorted_by_composite(tmp_path, monkeypatch):
    """Appearances are ordered by composite_slug for stable diffs."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    bi = json.loads((out / "benchmark_index.json").read_text())
    for entry in bi["benchmarks"].values():
        slugs = [a["composite_slug"] for a in entry["appearances"]]
        assert slugs == sorted(slugs)


# ---------------------------------------------------------------------------
# peer-ranks.json
# ---------------------------------------------------------------------------


def test_peer_ranks_top_level_shape(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    pr = json.loads((out / "peer-ranks.json").read_text())
    assert {"generated_at", "config_version", "ranks"} <= pr.keys()
    assert isinstance(pr["ranks"], dict)


def test_peer_ranks_entries_have_position_total(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    _materialise_views_and_sidecars(out)
    pr = json.loads((out / "peer-ranks.json").read_text())
    assert pr["ranks"], "no eval keys in peer-ranks.json"
    for eval_id, models in pr["ranks"].items():
        assert isinstance(models, dict), f"{eval_id} not a model dict"
        assert models, f"{eval_id} has no model entries"
        for mid, rank in models.items():
            assert {"position", "total"} == rank.keys()
            assert isinstance(rank["position"], int)
            assert isinstance(rank["total"], int)
            assert 1 <= rank["position"] <= rank["total"]


def test_peer_ranks_uses_primary_metric(tmp_path, monkeypatch):
    """Each (eval, model) entry must come from the eval's primary metric.
    Catches any reshape that ranks across all metrics instead of pinning
    to primary_metric_id."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")
    con = _materialise_views_and_sidecars(out)
    pr = json.loads((out / "peer-ranks.json").read_text())
    expected_rows = con.execute(
        """
        SELECT
            erv.evaluation_id,
            erv.model_route_id,
            erv.position,
            erv.total
        FROM eval_results_view erv
        JOIN evals_view ev
          ON  ev.evaluation_id      = erv.evaluation_id
          AND ev.primary_metric_id  = erv.metric_id
        WHERE erv.score          IS NOT NULL
          AND erv.position       IS NOT NULL
          AND erv.total          IS NOT NULL
          AND erv.model_route_id IS NOT NULL
        """
    ).fetchall()
    expected = {
        (eid, mid): (int(pos), int(tot))
        for (eid, mid, pos, tot) in expected_rows
    }
    seen: set[tuple[str, str]] = set()
    for eval_id, models in pr["ranks"].items():
        for mid, rank in models.items():
            key = (eval_id, mid)
            assert key in expected, f"unexpected entry {key}"
            pos, tot = expected[key]
            # Same eval × model can have multiple primary-metric rows in
            # principle (shouldn't, post-stage-J), so we allow the entry
            # to match any of them.
            assert (rank["position"], rank["total"]) == (pos, tot)
            seen.add(key)
    assert seen == set(expected.keys()), "missing entries vs. eval_results_view"


def _comparison_index_units(out_dir: Path, tmp_path: Path, scan_order: str) -> dict:
    """Build the comparison index with one model's `metric_unit` changed
    so a leaderboard bucket holds two different units, and with
    `eval_results_view` pinned to `scan_order`.

    A bucket keyed by (evaluation_id, metric_summary_id) spans models, and
    `metric_unit` is a per-row value, so the models in one bucket really can
    disagree — 29 buckets do in the production corpus. Returns the emitted
    unit per eval.
    """
    from eval_card_backend.canonicalise import sidecars, stages
    from eval_card_backend.canonicalise.resolver_setup import register_udfs
    from eval_card_backend.sources import registry as registry_src
    from eval_entity_resolver import Resolver

    con = duckdb.connect()
    alias_store = registry_src.load_alias_store(FIXTURES / "entity_registry")
    register_udfs(con, Resolver(alias_store))
    for table in (
        "fact_results", "benchmarks", "composites", "families", "models",
        "canonical_metrics",
    ):
        con.execute(
            f"CREATE TABLE {table} AS "
            f"SELECT * FROM read_parquet('{out_dir}/{table}.parquet')"
        )
    con.execute(
        "UPDATE fact_results SET metric_unit = 'percent' "
        "WHERE model_aggregation_key = 'openai/gpt-4o'"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS canonical_models AS SELECT * FROM "
        f"read_parquet('{FIXTURES}/entity_registry/canonical_models.parquet')"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS canonical_orgs AS SELECT * FROM "
        f"read_parquet('{FIXTURES}/entity_registry/canonical_orgs.parquet')"
    )
    stages.stage_j_eval_results_view(con, "2026-04-30T00:00:00Z")
    con.execute(
        "CREATE OR REPLACE TABLE eval_results_view AS SELECT * FROM "
        f"eval_results_view ORDER BY metric_id {scan_order}, model_key {scan_order}"
    )
    stages.stage_j_scoring_mode(con)
    stages.stage_j_reproducibility(con)
    stages.stage_j_models_view(con, "2026-04-30T00:00:00Z")
    stages.stage_j_evals_view(con, "2026-04-30T00:00:00Z")
    stages.stage_j_merged_evals_view(con, "2026-04-30T00:00:00Z")

    dest = tmp_path / f"ci-{scan_order}"
    dest.mkdir(parents=True, exist_ok=True)
    snap = json.loads((out_dir / "snapshot_meta.json").read_text())
    sidecars.write_comparison_index(con, dest, snap)
    ci = comparison_tables.read_index(dest)
    return {
        eval_id: [m["unit"] for m in entry["metrics"]]
        for eval_id, entry in ci["evals"].items()
    }


def test_comparison_index_unit_is_scan_order_independent(tmp_path, monkeypatch):
    """The metric-level fields of a comparison-index entry are read off one
    representative row of the leaderboard bucket. The bucket is filled in
    DuckDB scan order, which is not stable run to run, so an unpinned
    representative made the emitted `unit` flip between identical bakes.

    The representative is now the lowest `model_route_id` in the bucket.
    """
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_clean")

    forward = _comparison_index_units(out, tmp_path, "ASC")
    reverse = _comparison_index_units(out, tmp_path, "DESC")

    assert forward == reverse

    # Guard against a vacuous pass: the plant gave openai/gpt-4o 'percent'
    # while community/fine-tune-7b kept 'proportion', so the bucket really
    # does hold two units — and the emitted one must be the lower route id's.
    assert set(forward) == {"fixtures-clean%2Fmmlu"}, forward
    assert forward["fixtures-clean%2Fmmlu"] == ["proportion"], forward


def _synthetic_bench(key: str, family_id: str, composite_slug: str) -> dict:
    """Minimal benchmark record in the shape `_hierarchy_composite_benchmark`
    emits, for driving `_hierarchy_families` without the dim tables."""
    return {
        "key": key,
        "benchmark_id": key,
        "display_name": key.upper(),
        "family_id": family_id,
        "is_slice": False,
        "is_overall": False,
        "primary_metric_key": "accuracy",
        "has_card": False,
        "tags": {"domains": [], "languages": [], "tasks": []},
        "metrics": [],
        "slices": [],
        "constituent_evaluation_ids": [f"{composite_slug}%2F{key}"],
        "reproducibility_summary": None,
        "provenance_summary": None,
        "comparability_summary": None,
    }


def test_curated_family_keeps_its_root_benchmark():
    """A curated family whose key is also a member benchmark (superglue ->
    [superglue, boolq, ...], mmlu -> [mmlu, mmlu-pro]) must surface that
    root row in the benchmark-driven family, and mark it overall/primary.

    Regression: the auto-fallback guard (`family_id == key` means "no
    curated family, skip") also matched the curated root, so the family
    rendered with only its other members and the headline fell back to
    the alphabetically-first one (SuperGLUE -> BoolQ).
    """
    from eval_card_backend.canonicalise import sidecars

    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE canonical_families AS
        SELECT 'superglue' AS id, 'SuperGLUE family' AS display_name,
               'general' AS category, '[]' AS tags,
               '["superglue", "boolq"]' AS benchmark_ids,
               '[]' AS composite_keys, '[]' AS folder_aliases,
               NULL AS primary_benchmark_key
        """
    )
    con.execute(
        "CREATE TABLE fact_results (source_config VARCHAR, composite_slug VARCHAR)"
    )
    composites = [
        {
            "key": "llm-stats", "display_name": "LLM Stats", "evals_count": 2,
            "benchmarks": [
                _synthetic_bench("superglue", "superglue", "llm-stats"),
                # Auto-fallback singleton: family_id == key and NOT curated.
                # Must still be skipped (no noise family for it).
                _synthetic_bench("hellaswag", "hellaswag", "llm-stats"),
            ],
        },
        {
            "key": "helm-classic", "display_name": "HELM Classic", "evals_count": 1,
            "benchmarks": [_synthetic_bench("boolq", "superglue", "helm-classic")],
        },
    ]

    families = sidecars._hierarchy_families(con, composites)
    by_key = {f["key"]: f for f in families}

    superglue = by_key["superglue"]
    members = {b["key"]: b for b in superglue["benchmarks"]}
    assert set(members) == {"superglue", "boolq"}, sorted(members)
    assert members["superglue"]["is_overall"] is True
    assert members["superglue"]["is_primary"] is True
    assert members["boolq"]["is_primary"] is False
    # The uncurated self-keyed singleton still does not become a family.
    assert "hellaswag" not in by_key


def test_curated_primary_benchmark_key_picks_the_headline():
    """families.yaml `primary_benchmark_key` is the registry's curation of the
    family headline; it was loaded into the dim and never read, so the
    producer fell back to the root-or-alphabetical rule."""
    from eval_card_backend.canonicalise import sidecars

    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE canonical_families AS
        SELECT 'apex' AS id, 'APEX' AS display_name, 'agentic' AS category,
               '[]' AS tags, '["apex-v1", "apex-agents", "apex-swe"]' AS benchmark_ids,
               '[]' AS composite_keys, '[]' AS folder_aliases,
               'apex-v1' AS primary_benchmark_key
        """
    )
    con.execute("CREATE TABLE fact_results (source_config VARCHAR, composite_slug VARCHAR)")
    composites = [{
        "key": "vals-ai", "display_name": "Vals.ai", "evals_count": 3,
        "benchmarks": [
            _synthetic_bench("apex-agents", "apex", "vals-ai"),
            _synthetic_bench("apex-swe", "apex", "vals-ai"),
            _synthetic_bench("apex-v1", "apex", "vals-ai"),
        ],
    }]
    fam = next(f for f in sidecars._hierarchy_families(con, composites) if f["key"] == "apex")
    primary = [b["key"] for b in fam["benchmarks"] if b["is_primary"]]
    # Without the curated key the alphabetical fallback would pick apex-agents.
    assert primary == ["apex-v1"]


def test_curated_primary_benchmark_key_also_picks_the_primary_composite():
    """In a composites layout the primary composite is the one holding the
    curated headline benchmark, so the headline does not sit inside a
    composite marked not-primary (apex: apex-v1 lives under the apex-v1
    composite, not the alphabetically-first apex-agents)."""
    from eval_card_backend.canonicalise import sidecars

    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE canonical_families AS
        SELECT 'apex' AS id, 'APEX' AS display_name, 'agentic' AS category,
               '[]' AS tags, '["apex-v1", "apex-agents"]' AS benchmark_ids,
               '["apex-agents", "apex-v1"]' AS composite_keys, '[]' AS folder_aliases,
               'apex-v1' AS primary_benchmark_key
        """
    )
    con.execute(
        "CREATE TABLE canonical_composites AS "
        "SELECT 'apex-agents' AS id, 'apex' AS family_id UNION ALL SELECT 'apex-v1', 'apex'"
    )
    con.execute("CREATE TABLE fact_results (source_config VARCHAR, composite_slug VARCHAR)")
    composites = [
        {"key": "apex-agents", "display_name": "APEX Agents", "evals_count": 1,
         "benchmarks": [_synthetic_bench("apex-agents", "apex", "apex-agents")]},
        {"key": "apex-v1", "display_name": "APEX v1", "evals_count": 1,
         "benchmarks": [_synthetic_bench("apex-v1", "apex", "apex-v1")]},
    ]
    fam = next(f for f in sidecars._hierarchy_families(con, composites) if f["key"] == "apex")
    assert [c["key"] for c in fam["composites"] if c["is_primary"]] == ["apex-v1"]
    primary_benches = [b["key"] for c in fam["composites"] for b in c["benchmarks"] if b["is_primary"]]
    assert primary_benches == ["apex-v1"]


def test_primary_override_naming_an_absent_benchmark_falls_through():
    from eval_card_backend.canonicalise import sidecars

    benches = [_synthetic_bench("b-two", "fam", "c"), _synthetic_bench("b-one", "fam", "c")]
    sidecars._FAMILY_PRIMARY_OVERRIDE["fam"] = "not-rendered"
    try:
        sidecars._mark_family_primary_benchmark("fam", benches)
    finally:
        del sidecars._FAMILY_PRIMARY_OVERRIDE["fam"]
    assert [b["key"] for b in benches if b["is_primary"]] == ["b-one"]


def test_forced_composites_layout_also_follows_the_curated_primary():
    from eval_card_backend.canonicalise import sidecars

    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE canonical_families AS
        SELECT 'forced' AS id, 'Forced' AS display_name, 'general' AS category,
               '[]' AS tags, '["zzz-bench", "aaa-bench"]' AS benchmark_ids,
               '["aaa-comp", "bbb-comp"]' AS composite_keys, '[]' AS folder_aliases,
               'zzz-bench' AS primary_benchmark_key
        """
    )
    con.execute(
        "CREATE TABLE canonical_composites AS "
        "SELECT 'aaa-comp' AS id, 'forced' AS family_id UNION ALL SELECT 'bbb-comp', 'forced'"
    )
    con.execute("CREATE TABLE fact_results (source_config VARCHAR, composite_slug VARCHAR)")
    composites = [
        {"key": "aaa-comp", "display_name": "A", "evals_count": 1,
         "benchmarks": [_synthetic_bench("aaa-bench", "forced", "aaa-comp")]},
        {"key": "bbb-comp", "display_name": "B", "evals_count": 1,
         "benchmarks": [_synthetic_bench("zzz-bench", "forced", "bbb-comp")]},
    ]
    sidecars._FORCE_LAYOUT["forced"] = "composites"
    try:
        fam = next(f for f in sidecars._hierarchy_families(con, composites) if f["key"] == "forced")
    finally:
        del sidecars._FORCE_LAYOUT["forced"]
    assert [c["key"] for c in fam["composites"] if c["is_primary"]] == ["bbb-comp"]


def test_sidecar_json_carries_infinite_bounds_as_strings(tmp_path):
    """The registry marks unbounded metric bounds with an infinite float;
    json.dumps would write the invalid literal `Infinity`, which JSON.parse
    rejects. Sidecars emit "Infinity" / "-Infinity" instead."""
    import json

    from eval_card_backend.canonicalise import sidecars

    payload = {"metrics": [{"canonical_min_score": 1.0, "canonical_max_score": float("inf")},
                           {"canonical_min_score": float("-inf"), "canonical_max_score": float("nan")}],
               "nested": [[float("inf")]]}
    text = json.dumps(sidecars._json_finite(payload))
    back = json.loads(text)
    assert back["metrics"][0]["canonical_max_score"] == "Infinity"
    assert back["metrics"][1]["canonical_min_score"] == "-Infinity"
    assert back["metrics"][1]["canonical_max_score"] is None
    assert back["nested"] == [["Infinity"]]
    assert "inf" not in text.replace("Infinity", "")


def test_every_published_tag_reads_the_one_categorisation(tmp_path, monkeypatch):
    """evals_view, eval_results_view and the hierarchy's benchmark nodes all
    carry the benchmark's row of `benchmark_categories`, never a value
    worked out again from a name."""
    pytest.importorskip("duckdb")
    out = _run_through_stage_i(tmp_path, monkeypatch, "fixtures_splits")
    con = _materialise_views_and_sidecars(out)
    table = {
        r[0]: r[1:]
        for r in con.execute("SELECT * FROM benchmark_categories").fetchall()
    }
    assert table
    for bid, tags, basis, primary in con.execute(
        "SELECT benchmark_id, derived_tags, tags_basis, primary_category FROM evals_view"
    ).fetchall():
        assert (tags, basis, primary) == table[bid], bid
    for bid, tags in con.execute(
        "SELECT DISTINCT benchmark_id, derived_tags FROM eval_results_view "
        "WHERE benchmark_id IN (SELECT benchmark_id FROM benchmarks)"
    ).fetchall():
        assert tags == table[bid][0], bid
    hierarchy = json.loads((out / "hierarchy.json").read_text())
    nodes = [
        b for fam in hierarchy["families"]
        for b in (fam.get("standalone_benchmarks") or []) + (fam.get("benchmarks") or [])
        + [b for c in fam.get("composites") or [] for b in c.get("benchmarks") or []]
    ]
    assert nodes
    for node in nodes:
        if node.get("benchmark_id") in table:
            assert node["derivedTags"] == json.loads(table[node["benchmark_id"]][0])
