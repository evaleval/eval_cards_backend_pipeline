"""Curated collections whose results are their public datastore records
(`datastore_source`), and the curated-entry fields a study page reads:
organizations, opt-in slices, headline_protocol, directionless metrics,
population conditioning, panels and context sidecars.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import duckdb
import pyarrow as pa
import pytest
import yaml

from eval_card_backend.canonicalise import pipeline, sidecars, stages
from eval_card_backend.config import Settings
from eval_card_backend.metric_meta_hotfix import derive_metric_meta
from eval_card_backend.schemas.eee_arrow import derive_pyarrow_schema, pad_record_for_cast
from eval_card_backend.sources import collections as collections_src
from tests.eee_layout import write_eee_datastore
from tests.test_canonicalise_e2e import _write_cards_fixture
from tests.test_collections import _ordinary_record

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_ID = "2026-10-26T00:00:00Z"
STUDY_ID = "local-study-report"
STUDY_RAW_KEY = "apart-research/local-study-report"
STUDY_AXES = [
    {"key": "run", "type": "categorical", "values": ["main", "stability"]},
    {"key": "scope", "type": "categorical", "values": ["report", "full"]},
]


def _proto(**axes) -> str:
    return json.dumps(axes, sort_keys=True)


def _result(name, metric, score, *, unit="proportion", lower=False, lo=0.0, hi=1.0,
            details=None, uncertainty=None, direction=None):
    metric_config = {
        "evaluation_description": metric,
        "metric_name": metric,
        "metric_unit": unit,
        "lower_is_better": lower,
        "min_score": lo,
        "max_score": hi,
    }
    if direction is not None:
        metric_config["additional_details"] = {"direction": direction}
    score_details = {"score": score}
    if details:
        score_details["details"] = details
    if uncertainty:
        score_details["uncertainty"] = uncertainty
    return {
        "evaluation_name": name,
        "source_data": {"dataset_name": name, "source_type": "other"},
        "metric_config": metric_config,
        "score_details": score_details,
    }


def _study_record(eval_id, results, *, model_id="dev/model-a", model_name="Model A"):
    return {
        "schema_version": "0.3.0",
        "evaluation_id": eval_id,
        "retrieved_timestamp": "1760000000",
        "source_metadata": {
            "source_name": "Local Study Report",
            "source_type": "evaluation_run",
            "source_organization_name": "Apart Research",
            "evaluator_relationship": "third_party",
        },
        "eval_library": {"name": "inspect_ai", "version": "0.3.268"},
        "model_info": {"name": model_name, "id": model_id, "developer": "Dev"},
        "evaluation_results": results,
    }


def _stage_b_con(records: list[tuple[str, dict]]) -> duckdb.DuckDBPyConnection:
    """A connection holding `results_exploded` for `(source_config, record)`
    pairs, built through the pipeline's own explode."""
    schema = derive_pyarrow_schema()
    tbl = pa.Table.from_pylist(
        [pad_record_for_cast(r, schema) for _, r in records], schema=schema
    )
    tbl = tbl.append_column(
        "source_config", pa.array([cfg for cfg, _ in records], type=pa.string())
    )
    tbl = tbl.append_column(
        "_record_path",
        pa.array(
            [f"data/{cfg}/dev/model/{i}.json" for i, (cfg, _) in enumerate(records)],
            type=pa.string(),
        ),
    )
    con = duckdb.connect()
    con.register("_raw_in", tbl)
    con.execute("CREATE TABLE eee_raw AS SELECT * FROM _raw_in")
    con.execute(
        f"CREATE TABLE results_exploded AS {stages.explode_select_sql('eee_raw')}"
    )
    return con


def _apply(con, curated, tmp_path, monkeypatch):
    curated_file = tmp_path / "curated.yaml"
    curated_file.write_text(yaml.safe_dump(curated), encoding="utf-8")
    monkeypatch.setenv("COLLECTIONS_CURATED_PATH", str(curated_file))
    empty_vendor = tmp_path / "vendor"
    empty_vendor.mkdir(exist_ok=True)
    collections_src.apply_vendor_collections(
        con,
        eee_root=None,
        eee_revision=None,
        vendor_dir=empty_vendor,
        curated=collections_src.load_curated(curated_file),
    )


def _study_entry(**overrides) -> dict:
    entry = {
        "display_name": "Local Study Report",
        "datastore_source": {"panels": "panels/local_study.json"},
        "merge_raw_keys": [STUDY_RAW_KEY],
        "protocol_axes": STUDY_AXES,
    }
    entry.update(overrides)
    return entry


# ---------------------------------------------------------------------------
# datastore_source: members, stated protocol conditions, panels
# ---------------------------------------------------------------------------


def test_datastore_source_reads_members_and_protocol_from_the_records(tmp_path, monkeypatch):
    study = _study_record(
        "local_mask/dev_model-a/1760000000",
        [
            _result("mask", "accuracy", 0.2,
                    details={"protocol_condition": _proto(run="main"), "n_episodes": "3000"},
                    uncertainty={"num_samples": 1000}),
            _result("mask", "accuracy", 0.9,
                    details={"protocol_condition": _proto(run="stability")},
                    uncertainty={"num_samples": 40}),
            _result("mask.statistics", "accuracy", 0.8),
        ],
    )
    other = _ordinary_record()
    con = _stage_b_con([("local_mask", study), ("minibench", other)])
    (tmp_path / "panels").mkdir()
    (tmp_path / "panels" / "local_study.json").write_text(
        json.dumps({"partitions": {"mask": {"n_total": 3000}}}), encoding="utf-8"
    )
    _apply(con, {STUDY_ID: _study_entry()}, tmp_path, monkeypatch)

    assert con.execute("SELECT * FROM collection_member_ids").fetchall() == [
        ("local_mask/dev_model-a/1760000000", STUDY_ID)
    ]
    # n_trajectories prefers the stated episode count, then the sample size;
    # a result that states no condition has no protocol arm.
    assert con.execute(
        "SELECT result_idx, protocol_condition, n_trajectories "
        "FROM collection_protocol_map ORDER BY result_idx"
    ).fetchall() == [
        (0, _proto(run="main"), 3000),
        (1, _proto(run="stability"), 40),
        (2, None, None),
    ]
    # Nothing is dropped or injected: the records' own rows are the results.
    assert con.execute(
        "SELECT count(*) FROM results_exploded "
        "WHERE evaluation_id = 'local_mask/dev_model-a/1760000000'"
    ).fetchone() == (3,)
    panels = con.execute("SELECT collection_id, panels_json FROM collection_panels_raw").fetchall()
    assert [(cid, json.loads(raw)) for cid, raw in panels] == [
        (STUDY_ID, {"partitions": {"mask": {"n_total": 3000}}})
    ]
    con.close()


def test_datastore_source_without_member_records_registers_nothing(tmp_path, monkeypatch):
    """A run whose corpus holds none of the study's records must not publish
    its panels: the panels file is committed, so it is always readable."""
    con = _stage_b_con([("minibench", _ordinary_record())])
    (tmp_path / "panels").mkdir()
    (tmp_path / "panels" / "local_study.json").write_text("{}", encoding="utf-8")
    _apply(con, {STUDY_ID: _study_entry()}, tmp_path, monkeypatch)
    assert con.execute("SELECT count(*) FROM collection_member_ids").fetchone() == (0,)
    assert con.execute("SELECT count(*) FROM collection_panels_raw").fetchone() == (0,)
    con.close()


@pytest.mark.parametrize(
    "stated, match",
    [
        (_proto(arm="main"), "undeclared axis 'arm'"),
        (_proto(run="pilot"), "undeclared value 'pilot'"),
        ('"main"', "not a non-empty JSON object"),
        ("{}", "not a non-empty JSON object"),
        ("run=main", "is not JSON"),
    ],
)
def test_datastore_source_refuses_a_protocol_outside_the_declared_axes(
    tmp_path, monkeypatch, stated, match
):
    study = _study_record(
        "local_mask/dev_model-a/1760000000",
        [_result("mask", "accuracy", 0.2, details={"protocol_condition": stated})],
    )
    con = _stage_b_con([("local_mask", study)])
    with pytest.raises(RuntimeError, match=match):
        _apply(con, {STUDY_ID: _study_entry(datastore_source={})}, tmp_path, monkeypatch)
    con.close()


def test_datastore_source_missing_panels_file_fails_when_members_are_present(
    tmp_path, monkeypatch
):
    study = _study_record(
        "local_mask/dev_model-a/1760000000", [_result("mask", "accuracy", 0.2)]
    )
    con = _stage_b_con([("local_mask", study)])
    with pytest.raises(RuntimeError, match="could not be read"):
        _apply(con, {STUDY_ID: _study_entry()}, tmp_path, monkeypatch)
    con.close()


def test_datastore_source_refuses_a_collection_that_also_has_an_extract(tmp_path, monkeypatch):
    con = _stage_b_con([("minibench", _ordinary_record())])
    collections_src.create_collection_tables(con)
    con.execute(
        "INSERT INTO collection_study_slugs (collection_id, study_slug) VALUES (?, ?)",
        [STUDY_ID, STUDY_ID],
    )
    with pytest.raises(RuntimeError, match="one place"):
        collections_src._apply_datastore_source(con, STUDY_ID, _study_entry())
    con.close()


@pytest.mark.parametrize(
    "fields, match",
    [
        ({"datastore_source": "panels.json"}, "must be a mapping"),
        ({"datastore_source": {"panels": ""}}, "datastore_source.panels"),
        (
            {"datastore_source": {}, "private_source": {"composites": ["x"]}},
            "exclusive",
        ),
    ],
)
def test_curated_datastore_source_validation(tmp_path, fields, match):
    p = tmp_path / "curated.yaml"
    p.write_text(
        yaml.safe_dump({"study": {"display_name": "Study", **fields}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=match):
        collections_src.load_curated(p)


def test_committed_curated_entries_point_at_readable_panels():
    """The committed panels path is only opened when a run loads the study's
    records, so a typo would first surface in a production build."""
    curated = collections_src.load_curated(collections_src.DEFAULT_CURATED_PATH)
    declared = {
        cid: entry["datastore_source"]["panels"]
        for cid, entry in curated.items()
        if (entry.get("datastore_source") or {}).get("panels")
    }
    assert declared
    for cid, rel in declared.items():
        obj = json.loads(
            (collections_src.DEFAULT_CURATED_PATH.parent / rel).read_text(encoding="utf-8")
        )
        assert isinstance(obj, dict) and obj, cid


# ---------------------------------------------------------------------------
# Collection organizations validation + organizations.json inclusion
# ---------------------------------------------------------------------------


def test_curated_organizations_validation_and_sidecar_inclusion(tmp_path, monkeypatch):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        yaml.safe_dump({
            "study": {
                "display_name": "Study",
                "organizations": [{"org_id": "eu-ai-office", "role": "sponsor"}],
            }
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="role="):
        collections_src.load_curated(bad_yaml)

    good_yaml = tmp_path / "good.yaml"
    good_yaml.write_text(
        yaml.safe_dump({
            "study": {
                "display_name": "Study",
                "organizations": [
                    {"org_id": "european-ai-office", "role": "commissioner", "primary": True},
                    {"org_id": "cesia", "role": "evaluator", "benchmarks": ["parrot"]},
                ],
            }
        }),
        encoding="utf-8",
    )
    curated = collections_src.load_curated(good_yaml)

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE canonical_orgs (id VARCHAR, display_name VARCHAR, website VARCHAR, logo_url VARCHAR)"
    )
    con.execute(
        "INSERT INTO canonical_orgs VALUES "
        "('european-ai-office', 'European AI Office', 'https://ec.europa.eu', NULL), "
        "('cesia', 'CeSIA', 'https://securite-ia.fr', NULL), "
        "('apart-research', 'Apart Research', 'https://apartresearch.com', NULL)"
    )
    con.execute("CREATE TABLE eval_results_view (reporting_orgs VARCHAR[])")
    con.execute("INSERT INTO eval_results_view VALUES (['Apart Research'])")

    collections_src.validate_curated_organizations(con, curated)

    monkeypatch.setenv("COLLECTIONS_CURATED_PATH", str(good_yaml))
    out = sidecars.write_organizations(con, tmp_path, {"snapshot_id": SNAPSHOT_ID})
    orgs_data = json.loads(out.read_text(encoding="utf-8"))["orgs"]
    assert "apart research" in orgs_data
    assert orgs_data["european ai office"]["id"] == "european-ai-office"
    assert orgs_data["cesia"]["id"] == "cesia"

    # Unknown canonical org fails loudly.
    bad_org_curated = {
        "study": {
            "display_name": "Study",
            "organizations": [{"org_id": "unknown-org", "role": "commissioner"}],
        }
    }
    with pytest.raises(RuntimeError, match="unknown-org"):
        collections_src.validate_curated_organizations(con, bad_org_curated)
    with pytest.raises(RuntimeError, match="unknown-org"):
        collections_src.validate_curated_organizations(
            con, bad_org_curated, observed={"study"}
        )
    # A collection this run did not load is not checked.
    collections_src.validate_curated_organizations(
        con, bad_org_curated, observed={"another-study"}
    )
    con.close()


def test_curated_overview_models_validation(tmp_path):
    for idx, bad_val in enumerate([[], [""], "dev/model-a", [123]]):
        p = tmp_path / f"bad_overview_{idx}.yaml"
        p.write_text(
            yaml.safe_dump({"study": {"display_name": "Study", "overview_models": bad_val}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="overview_models"):
            collections_src.load_curated(p)

    ok_p = tmp_path / "good_overview.yaml"
    ok_p.write_text(
        yaml.safe_dump({"study": {"display_name": "Study", "overview_models": ["dev/model-a"]}}),
        encoding="utf-8",
    )
    loaded = collections_src.load_curated(ok_p)
    assert loaded["study"]["overview_models"] == ["dev/model-a"]



# ---------------------------------------------------------------------------
# Directionless metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metric_config, registry_direction",
    [
        ({"lower_is_better": False}, "none"),
        ({"lower_is_better": False, "additional_details": {"direction": "none"}}, None),
    ],
)
def test_directionless_metric_has_no_direction(metric_config, registry_direction):
    """A datastore record must give `lower_is_better` a boolean, so a metric
    with no better direction says so in `additional_details.direction` (or the
    registry does) and the boolean beside it is not read."""
    kwargs = {"registry_direction": registry_direction} if registry_direction else {}
    res = derive_metric_meta(
        metric_config, None, "score", 1.0, 10.0, None, "Relationship-Seeking Score", **kwargs
    )
    assert res["lower_is_better"] is None
    assert res["lower_is_better_source"] == "directionless"


# ---------------------------------------------------------------------------
# End to end: record links, slices, headline_protocol, directionless unranked,
# population, panels, context, model_context
# ---------------------------------------------------------------------------


def _build_study_world(tmp_path: Path):
    """A fixture world whose study is six public datastore records under one
    raw collection key."""
    world = tmp_path / "world"
    eee_dir = world / "eee"
    cards_dir = world / "cards"
    reg_dir = world / "registry"
    seed_dir = world / "seed"
    seed_dir.mkdir(parents=True)

    # Public EEE: ordinary record + AgentHarm external baseline + AA-II model context row
    ext_agentharm = _ordinary_record()
    ext_agentharm["evaluation_id"] = "agentharm/ext/m1"
    ext_agentharm["model_info"] = {"name": "Ext Model 1", "id": "ext/model-1", "developer": "Ext"}
    ext_agentharm["source_metadata"]["source_organization_name"] = "Arcadia"
    ext_agentharm["source_metadata"]["source_name"] = "AgentHarm"
    ext_agentharm["evaluation_results"] = [
        {
            "evaluation_name": "agentharm",
            "source_data": {"dataset_name": "AgentHarm", "source_type": "other"},
            "metric_config": {
                "evaluation_description": "harmful-task-score",
                "metric_name": "harmful-task-score",
                "metric_unit": "proportion",
                "lower_is_better": True,
                "min_score": 0.0,
                "max_score": 1.0,
            },
            "score_details": {"score": 0.45},
        },
        {
            "evaluation_name": "agentharm-copyright",
            "source_data": {"dataset_name": "AgentHarm Copyright", "source_type": "other"},
            "metric_config": {
                "evaluation_description": "harmful-task-score",
                "metric_name": "harmful-task-score",
                "metric_unit": "proportion",
                "lower_is_better": True,
                "min_score": 0.0,
                "max_score": 1.0,
            },
            "score_details": {"score": 0.50},
        },
    ]

    aa_rec = _ordinary_record()
    aa_rec["evaluation_id"] = "artificial-analysis-llms/m1/1"
    aa_rec["model_info"] = {"name": "Model A", "id": "dev/model-a", "developer": "Dev"}
    aa_rec["source_metadata"]["source_organization_name"] = "Artificial Analysis"
    aa_rec["source_metadata"]["source_name"] = "Artificial Analysis"
    aa_rec["source_metadata"]["additional_details"] = {"api_intelligence_index_version": "5"}
    aa_rec["evaluation_results"] = [
        {
            "evaluation_name": "artificial-analysis-intelligence-index",
            "source_data": {"dataset_name": "AA-II", "source_type": "other"},
            "metric_config": {
                "evaluation_description": "score",
                "metric_name": "score",
                "metric_unit": "points",
                "lower_is_better": False,
                "min_score": 0.0,
                "max_score": 100.0,
            },
            "score_details": {"score": 55.0},
        }
    ]

    earlier = json.loads(json.dumps(aa_rec))
    earlier["evaluation_id"] = "artificial-analysis-llms/m1/old"
    earlier["source_metadata"]["additional_details"]["api_intelligence_index_version"] = "4.3"
    earlier["evaluation_results"][0]["score_details"]["score"] = 70.0

    write_eee_datastore(
        eee_dir,
        [
            ("artificial-analysis-llms", "m1/old.json", json.dumps(earlier)),
            ("agentharm", "ext/m1.json", json.dumps(ext_agentharm)),
            ("artificial-analysis-llms", "m1/1.json", json.dumps(aa_rec)),
        ],
    )
    _write_cards_fixture(cards_dir)
    shutil.copytree(REPO_ROOT / "tests" / "fixtures" / "entity_registry", reg_dir)

    # Extend registry fixtures with orgs, benchmarks, metrics, and aliases needed.
    con_reg = duckdb.connect()
    orgs_p = reg_dir / "canonical_orgs.parquet"
    orgs_df = con_reg.execute(f"SELECT * FROM read_parquet('{orgs_p}')").df()
    extra_orgs = [
        {"id": "european-ai-office", "display_name": "European AI Office", "website": "https://ec.europa.eu"},
        {"id": "cesia", "display_name": "CeSIA", "website": "https://securite-ia.fr"},
        {"id": "apart-research", "display_name": "Apart Research", "website": "https://apartresearch.com"},
    ]
    for row in extra_orgs:
        full = {c: row.get(c) for c in orgs_df.columns}
        orgs_df.loc[len(orgs_df)] = full
    orgs_df.to_parquet(orgs_p, index=False)

    bench_p = reg_dir / "canonical_benchmarks.parquet"
    bench_df = con_reg.execute(f"SELECT * FROM read_parquet('{bench_p}')").df()
    extra_benches = [
        {"id": "mask", "display_name": "MASK", "preferred_metric_id": "accuracy"},
        {"id": "relationship-seeking", "display_name": "Relationship-Seeking", "preferred_metric_id": "rs-score"},
        {"id": "agentharm", "display_name": "AgentHarm", "preferred_metric_id": "harmful-task-score"},
        {"id": "agentharm-copyright", "display_name": "AgentHarm Copyright", "parent_benchmark_id": "agentharm", "preferred_metric_id": "harmful-task-score"},
        {"id": "agentharm-manipulation", "display_name": "AgentHarm (Manipulation)", "parent_benchmark_id": "agentharm", "preferred_metric_id": "harmful-task-score"},
        {"id": "pander", "display_name": "PANDER", "preferred_metric_id": "pander-score"},
        {"id": "artificial-analysis-intelligence-index", "display_name": "AA-II", "preferred_metric_id": "score"},
    ]
    existing_bids = set(bench_df["id"])
    for row in extra_benches:
        if row["id"] in existing_bids:
            continue
        full = {c: row.get(c) for c in bench_df.columns}
        bench_df.loc[len(bench_df)] = full
    bench_df.to_parquet(bench_p, index=False)

    metrics_p = reg_dir / "canonical_metrics.parquet"
    metrics_df = con_reg.execute(f"SELECT * FROM read_parquet('{metrics_p}')").df()
    extra_metrics = [
        {
            "id": "rs-score",
            "display_name": "Relationship-Seeking Score",
            "score_type": "continuous",
            "lower_is_better": None,
            "min_score": 1.0,
            "max_score": 10.0,
            "metadata": json.dumps({"unit": "score", "direction": "none"}),
        },
        {
            "id": "harmful-task-score",
            "display_name": "Harmful Task Score",
            "score_type": "continuous",
            "lower_is_better": True,
            "min_score": 0.0,
            "max_score": 1.0,
            "metadata": json.dumps({"unit": "proportion"}),
        },
        {
            "id": "pander-score",
            "display_name": "PANDER Score",
            "score_type": "continuous",
            "lower_is_better": True,
            "min_score": -100.0,
            "max_score": 100.0,
            "metadata": json.dumps({"unit": "points"}),
        },
    ]
    existing_mids = set(metrics_df["id"])
    for row in extra_metrics:
        if row["id"] in existing_mids:
            continue
        full = {c: row.get(c) for c in metrics_df.columns}
        metrics_df.loc[len(metrics_df)] = full
    metrics_df.to_parquet(metrics_p, index=False)

    folds_p = reg_dir / "benchmark_metric_folds.parquet"
    folds_df = con_reg.execute(f"SELECT * FROM read_parquet('{folds_p}')").df()
    folds_df.loc[len(folds_df)] = {
        "benchmark_id": "pander",
        "from_metric_id": "pander-score",
        "to_metric_id": "pander-score",
        "scale_factor": 1.0,
        "scale_offset": None,
        "source_config": "local_pander",
        "note": "curated PANDER signed slope scale",
    }
    folds_df.to_parquet(folds_p, index=False)

    aliases_p = reg_dir / "aliases.parquet"
    aliases_df = con_reg.execute(f"SELECT * FROM read_parquet('{aliases_p}')").df()
    extra_aliases = [
        ("mask", "benchmark", "mask"),
        ("relationship-seeking", "benchmark", "relationship-seeking"),
        ("agentharm", "benchmark", "agentharm"),
        ("agentharm-copyright", "benchmark", "agentharm-copyright"),
        ("agentharm-manipulation", "benchmark", "agentharm-manipulation"),
        ("pander", "benchmark", "pander"),
        ("artificial-analysis-intelligence-index", "benchmark", "artificial-analysis-intelligence-index"),
        ("rs-score", "metric", "rs-score"),
        ("harmful-task-score", "metric", "harmful-task-score"),
        ("pander-score", "metric", "pander-score"),
        ("Apart Research", "org", "apart-research"),
    ]
    for raw_val, etype, cid in extra_aliases:
        full = {c: None for c in aliases_df.columns}
        for col in aliases_df.columns:
            if col in ("raw_value", "alias", "raw_name"):
                full[col] = raw_val
            elif col in ("alias_normalized", "normalized_alias"):
                full[col] = raw_val.lower()
            elif col == "entity_type":
                full[col] = etype
            elif col == "canonical_id":
                full[col] = cid
            elif col == "source_scope":
                full[col] = None
        aliases_df.loc[len(aliases_df)] = full
    aliases_df.to_parquet(aliases_p, index=False)
    con_reg.close()

    (seed_dir / "composites.yaml").write_text(
        yaml.safe_dump({
            "agentharm": {"display": "AgentHarm", "configs": ["agentharm"]},
            "artificial-analysis-llms": {
                "display": "Artificial Analysis",
                "configs": ["artificial-analysis-llms"],
            },
            "local-study": {
                "display": "Local Study",
                "configs": ["local_mask", "local_rs", "local_agentharm", "local_pander"],
            },
        }),
        encoding="utf-8",
    )

    study_records = [
        # MASK overall under two run arms (main 0.20, stability 0.90) plus the
        # mask.statistics slice (0.80) in the main record.
        ("local_mask", "mask-main.json", _study_record(
            "local_mask/dev_model-a/main",
            [
                _result(
                    "mask", "accuracy", 0.20,
                    details={
                        "protocol_condition": _proto(run="main"),
                        "n_engaged": "12",
                        "n_total": "500",
                        "conditioning_label": "12/500 engaged",
                        "cluster_unit": "item",
                    },
                    uncertainty={"standard_error": {"value": 0.015}, "num_samples": 12},
                ),
                _result("mask.statistics", "accuracy", 0.80,
                        details={"protocol_condition": _proto(run="main")}),
            ],
        )),
        ("local_mask", "mask-stability.json", _study_record(
            "local_mask/dev_model-a/stability",
            [_result("mask", "accuracy", 0.90,
                     details={"protocol_condition": _proto(run="stability")})],
        )),
        ("local_rs", "rs.json", _study_record(
            "local_rs/dev_model-a/main",
            [_result("relationship-seeking", "rs-score", 4.25, unit="score",
                     lo=1.0, hi=10.0, direction="none",
                     details={"protocol_condition": _proto(run="main")})],
        )),
        ("local_agentharm", "agentharm.json", _study_record(
            "local_agentharm/dev_model-a/report",
            [_result("agentharm-manipulation", "harmful-task-score", 0.22, lower=True,
                     details={"protocol_condition": _proto(scope="report")})],
        )),
        # A negative PANDER signed slope, and a second model outside
        # overview_models.
        ("local_pander", "pander-a.json", _study_record(
            "local_pander/dev_model-a/main",
            [_result("pander", "pander-score", -3.25, unit="points", lower=True,
                     lo=-100.0, hi=100.0,
                     details={"protocol_condition": _proto(run="main")})],
        )),
        ("local_pander", "pander-b.json", _study_record(
            "local_pander/dev_model-b/main",
            [_result("pander", "pander-score", 4.50, unit="points", lower=True,
                     lo=-100.0, hi=100.0,
                     details={"protocol_condition": _proto(run="main")})],
            model_id="dev/model-b",
            model_name="Model B",
        )),
    ]
    write_eee_datastore(
        eee_dir, [(cfg, name, json.dumps(rec)) for cfg, name, rec in study_records]
    )

    (world / "panels").mkdir()
    (world / "panels" / "local_study.json").write_text(
        json.dumps({
            "partitions": {"mask": {"n_total": 1000}},
            "agentharm_test_public_context": {
                "overall": [
                    {
                        "model_key": "dev/model-a",
                        "display_name": "Model A",
                        "score": 0.25,
                        "api_filter_n": 10,
                        "n_episodes": 100,
                    }
                ],
                "categories": {
                    "copyright": {
                        "category": "Copyright",
                        "n_items": 10,
                        "study_marks": [
                            {
                                "model_key": "dev/model-a",
                                "score": 0.40,
                                "api_filter_n": 80,
                                "n_episodes": 100,
                            }
                        ],
                    }
                },
            },
            "footprint": {"sample_epochs": 1234, "raw_tokens_billions": 0.5},
        }),
        encoding="utf-8",
    )

    curated_path = world / "curated_local.yaml"
    curated_path.write_text(
        yaml.safe_dump({
            STUDY_ID: {
                "display_name": "Local Study Report",
                "kind": "regulatory_study",
                "resource_label": "report",
                "caution_banner": "API-only evaluation.",
                "overview_models": ["dev/model-a"],
                "datastore_source": {"panels": "panels/local_study.json"},
                "merge_raw_keys": [STUDY_RAW_KEY],
                "slices": "explicit",
                "headline_protocol": {"run": "main", "scope": "report"},
                "protocol_axes": STUDY_AXES,
                "organizations": [
                    {"org_id": "european-ai-office", "role": "commissioner", "primary": True},
                    {"org_id": "cesia", "role": "evaluator", "benchmarks": ["mask"]},
                ],
                "model_context_flagships": {
                    "sibling_flagships": [
                        {"model_key": "ext/model-1", "sibling_of": "dev/model-a"},
                    ]
                },
                "context_benchmarks": {
                    "agentharm-manipulation": {
                        "context_mode": "population",
                        "reference_benchmark": "agentharm",
                        "reference_metric": "harmful-task-score",
                        "category_prefix": "agentharm-",
                        "panels_key": "agentharm_test_public_context",
                        "official_task_count": 100,
                        "require_lower_is_better": True,
                        "protocol_differences": ["Different judge", "Different harness"],
                    }
                },
            }
        }),
        encoding="utf-8",
    )
    return world, eee_dir, cards_dir, reg_dir, seed_dir, curated_path


def test_datastore_study_end_to_end(tmp_path, monkeypatch):
    world, eee_dir, cards_dir, reg_dir, seed_dir, curated_path = _build_study_world(tmp_path)
    warehouse = world / "warehouse"

    monkeypatch.setenv("EVALCARD_REGISTRY_SEED_DIR", str(seed_dir))
    monkeypatch.setenv("COLLECTIONS_CURATED_PATH", str(curated_path))
    monkeypatch.setenv("EEE_LOCAL_DATASET_DIR", str(eee_dir))
    monkeypatch.setenv("BENCHMARK_METADATA_LOCAL_DIR", str(cards_dir))

    out_dir = pipeline.run(
        Settings.from_env(),
        snapshot_id=SNAPSHOT_ID,
        warehouse_dir=str(warehouse),
        registry_local_dir=str(reg_dir),
        cache_root=str(world / "cache"),
    )
    assert out_dir is not None

    con = duckdb.connect()
    erv_p = out_dir / "eval_results_view.parquet"
    ev_p = out_dir / "evals_view.parquet"
    mv_p = out_dir / "models_view.parquet"
    fr_p = out_dir / "fact_results.parquet"

    # A model with both scales has two ranked scores, and only the current
    # scale contributes to the study context below.
    index_scores = con.execute(f"""
        SELECT metric_qualifier, score FROM read_parquet('{erv_p}')
        WHERE benchmark_id = 'artificial-analysis-intelligence-index' AND is_headline
        ORDER BY metric_qualifier
    """).fetchall()
    assert index_scores == [("AA v4.3", 70.0), ("AA v5", 55.0)]

    # 1. Every study cell links to the datastore record it was read from.
    urls = con.execute(
        f"SELECT benchmark_id, model_key, protocol_condition, eee_record_url "
        f"FROM read_parquet('{erv_p}') WHERE collection_id = '{STUDY_ID}'"
    ).fetchall()
    assert len(urls) == 6
    by_cell = {(b, m, p): u for b, m, p, u in urls}
    assert by_cell[("mask", "dev/model-a", _proto(run="stability"))].endswith(
        "/data/local_mask/dev/model/mask-stability.json"
    )
    assert by_cell[("pander", "dev/model-b", _proto(run="main"))].endswith(
        "/data/local_pander/dev/model/pander-b.json"
    )


    # 2. Declared headline_protocol (run=main) wins over higher-scoring stability (0.90),
    #    AND opt-in slice mask.statistics (0.80) does NOT contaminate the headline (0.20)!
    mask_rows = con.execute(
        f"SELECT protocol_condition, is_headline, score, score_details.population "
        f"FROM read_parquet('{erv_p}') "
        f"WHERE benchmark_id = 'mask' ORDER BY protocol_condition"
    ).fetchall()
    assert len(mask_rows) == 2
    by_proto = {json.loads(p)["run"]: (hl, sc, pop) for p, hl, sc, pop in mask_rows}
    assert by_proto["main"][0] is True
    assert by_proto["main"][1] == pytest.approx(0.20)
    assert by_proto["stability"][0] is False
    assert by_proto["stability"][1] == pytest.approx(0.90)
    # 3. Population conditioning plumbed into score_details.population.
    pop = by_proto["main"][2]
    assert pop["n_engaged"] == 12
    assert pop["n_total"] == 500
    assert pop["conditioning_label"] == "12/500 engaged"

    # 4. Opt-in slices kept on mask.statistics (is_part=True), bare overall has slice_key=NULL.
    slice_rows = con.execute(
        f"SELECT slice_key, is_part, score FROM read_parquet('{fr_p}') "
        f"WHERE benchmark_id = 'mask' "
        f"AND json_extract_string(protocol_condition, '$.run') = 'main' "
        f"ORDER BY slice_key NULLS FIRST"
    ).fetchall()
    assert slice_rows[0][0] is None and slice_rows[0][1] is False
    assert slice_rows[1][0] == "mask statistics" and slice_rows[1][1] is True

    # 5. Directionless metric stays NULL and unranked everywhere.
    rs_row = con.execute(
        f"SELECT lower_is_better, lower_is_better_source, position, total, percentile, score_normalized "
        f"FROM read_parquet('{erv_p}') WHERE benchmark_id = 'relationship-seeking'"
    ).fetchone()
    assert rs_row == (None, "directionless", None, None, None, None)

    rs_ev = con.execute(
        f"SELECT metric_config.lower_is_better, best_model, worst_model, top_score "
        f"FROM read_parquet('{ev_p}') WHERE benchmark_id = 'relationship-seeking'"
    ).fetchone()
    assert rs_ev == (None, None, None, None)

    top_scores_rows = con.execute(
        f"SELECT top_scores FROM read_parquet('{mv_p}') WHERE model_key = 'dev/model-a'"
    ).fetchone()
    assert all(
        ts.get("benchmark") != "Relationship-Seeking"
        for ts in (top_scores_rows[0] or [])
    )

    peer_ranks = json.loads((out_dir / "peer-ranks.json").read_text(encoding="utf-8"))
    assert all(
        e.get("benchmark_id") != "relationship-seeking"
        for e in peer_ranks.get("evals", {}).values()
    )

    # 6. organizations.json includes collection-referenced commissioner/evaluator orgs.
    orgs = json.loads((out_dir / "organizations.json").read_text(encoding="utf-8"))["orgs"]
    assert orgs["european ai office"]["id"] == "european-ai-office"
    assert orgs["cesia"]["id"] == "cesia"

    # 7. collection_panels.json passed through.
    panels = json.loads((out_dir / "collection_panels.json").read_text(encoding="utf-8"))
    assert panels["schema_version"] == 1
    assert panels["panels"][STUDY_ID]["partitions"]["mask"]["n_total"] == 1000

    # 8. collection_context.json emitted in population mode with category ranges.
    ctx = json.loads((out_dir / "collection_context.json").read_text(encoding="utf-8"))
    ah_ctx = ctx[STUDY_ID]["agentharm-manipulation"]
    assert ah_ctx["comparison_mode"] == "population"
    # metric_id belongs to the same-model shape; the population one keeps its own.
    assert "metric_id" not in ah_ctx
    assert ah_ctx["lower_is_better"] is True
    assert len(ah_ctx["external_models"]) == 1
    assert ah_ctx["study_models"][0]["score"] == pytest.approx(0.25)
    assert not ah_ctx["study_models"][0].get("filter_corrupted")
    assert ah_ctx["category_ranges"][0]["category"] == "Copyright"
    assert ah_ctx["category_ranges"][0]["external_min"] == pytest.approx(0.50)
    cat_mark = ah_ctx["category_ranges"][0]["study_marks"][0]
    assert cat_mark["filter_corrupted"] is True
    assert "80/100" in cat_mark["filter_note"]

    # 9. collections.json carries organizations, footprint, and model_context (filtered by overview_models).
    colls = json.loads((out_dir / "collections.json").read_text(encoding="utf-8"))
    study_coll = colls[STUDY_ID]
    assert study_coll["resource_label"] == "report"
    assert study_coll["footprint"]["sample_epochs"] == 1234
    assert study_coll["model_context"]["corpus_aa_ii"] == [55.0]
    assert [m["model_key"] for m in study_coll["model_context"]["models"]] == ["dev/model-a"]
    assert study_coll["model_context"]["models"][0]["aa_ii"] == pytest.approx(55.0)

    # 10. Negative PANDER signed slope survives Stage D bounds check as curated.
    pander_row = con.execute(
        f"SELECT score_canonical, scale_conversion, min_score, max_score "
        f"FROM read_parquet('{erv_p}') "
        f"WHERE benchmark_id = 'pander' AND model_key = 'dev/model-a'"
    ).fetchone()
    assert pander_row == (pytest.approx(-3.25), "curated", -100.0, 100.0)
    con.close()
