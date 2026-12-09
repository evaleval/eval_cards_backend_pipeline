"""Gated private HF collections channel, publish safety boundary, and collection
generalizations (organizations, opt-in slices, headline_protocol, directionless
metrics, population conditioning, consolidated sidecars).
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import duckdb
import huggingface_hub
import pyarrow as pa
import pytest
import yaml

from eval_card_backend.canonicalise import pipeline, sidecars, stages
from eval_card_backend.config import EEE_GATED_PRIVATE_DATASET_REPO, Settings
from eval_card_backend.metric_meta_hotfix import derive_metric_meta
from eval_card_backend.schemas.eee_types import MetricConfig
from eval_card_backend.sources import collections as collections_src
from eval_card_backend.sources._revision_cache import HAND_BUILT_SENTINEL
from tests.eee_layout import write_eee_datastore
from tests.test_canonicalise_e2e import _write_cards_fixture
from tests.test_collections import _ordinary_record

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_ID = "2026-10-26T00:00:00Z"


def _load_publish_module():
    path = REPO_ROOT / "scripts" / "ci_publish_warehouse.py"
    spec = importlib.util.spec_from_file_location("ci_publish_warehouse_local", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _valid_meta(snapshot_id: str = SNAPSHOT_ID) -> dict:
    return {
        "snapshot_id": snapshot_id,
        "configs": ["cfg1", "cfg2"],
        "row_counts": {"eee_records": 100, "fact_results": 200},
        "upstream_pins": {
            "eee_datastore": {
                "repo_id": "evaleval/EEE_datastore",
                "sha": "a" * 40,
                "last_modified": None,
                "revision_source": "pin",
            },
            "entity_registry": {
                "repo_id": "evaleval/entity-registry-data",
                "sha": "b" * 40,
                "last_modified": None,
                "revision_source": "pin",
            },
            "benchmark_metadata": {
                "repo_id": "evaleval/auto-benchmarkcards",
                "sha": "c" * 40,
                "last_modified": None,
                "revision_source": "pin",
            },
        },
        "gated_private_collections": [],
        "curated_path_overridden": False,
    }


def _make_publishable_snapshot(tmp_path: Path, meta: dict | None = None) -> Path:
    snap = tmp_path / "warehouse" / SNAPSHOT_ID
    snap.mkdir(parents=True, exist_ok=True)
    m = meta if meta is not None else _valid_meta()
    (snap / "snapshot_meta.json").write_text(json.dumps(m), encoding="utf-8")
    (snap / "BUILD_COMPLETE.json").write_text(
        json.dumps({"snapshot_id": m.get("snapshot_id", SNAPSHOT_ID)}),
        encoding="utf-8",
    )
    (snap / "collections.json").write_text(
        json.dumps({"uk-aisi-inference-scaling": {"curated": True, "display_name": "AISI"}}),
        encoding="utf-8",
    )
    return snap


# ---------------------------------------------------------------------------
# Publish safety boundary refusals (never overridable by ALLOW_SNAPSHOT_SHRINK)
# ---------------------------------------------------------------------------


def test_sync_workflow_never_enables_gated_private_collections():
    wf = (REPO_ROOT / ".github" / "workflows" / "sync.yml").read_text(encoding="utf-8")
    assert "EEE_INCLUDE_GATED_PRIVATE" not in wf
    assert "EEE_LOCAL_PRIVATE_COLLECTIONS_DIR" not in wf


def test_publish_refuses_empty_or_missing_upstream_pins(tmp_path, monkeypatch):
    mod = _load_publish_module()
    monkeypatch.delenv("COLLECTIONS_CURATED_PATH", raising=False)
    for bad_pins in ({}, None, []):
        meta = _valid_meta()
        meta["upstream_pins"] = bad_pins
        snap = _make_publishable_snapshot(tmp_path / f"case_{type(bad_pins).__name__}", meta)
        ok, reasons = mod.publish_safety_guard(snap)
        assert not ok
        assert any("upstream_pins" in r for r in reasons)


def test_publish_refuses_non_allowlisted_repo_and_non_pin_source(tmp_path, monkeypatch):
    mod = _load_publish_module()
    monkeypatch.delenv("COLLECTIONS_CURATED_PATH", raising=False)

    meta = _valid_meta()
    meta["upstream_pins"]["private_leak"] = {
        "repo_id": "someone/unlisted-private-dataset",
        "sha": "d" * 40,
        "last_modified": None,
        "revision_source": "pin",
    }
    snap = _make_publishable_snapshot(tmp_path / "non_allowlisted", meta)
    ok, reasons = mod.publish_safety_guard(snap)
    assert not ok
    assert any("outside public allowlist" in r for r in reasons)

    meta2 = _valid_meta()
    meta2["upstream_pins"]["eee_datastore"]["revision_source"] = "local_cache"
    snap2 = _make_publishable_snapshot(tmp_path / "non_pin", meta2)
    ok2, reasons2 = mod.publish_safety_guard(snap2)
    assert not ok2
    assert any("revision_source" in r for r in reasons2)

    meta3 = _valid_meta()
    meta3["upstream_pins"]["eee_datastore"]["sha"] = ""
    snap3 = _make_publishable_snapshot(tmp_path / "empty_sha", meta3)
    ok3, reasons3 = mod.publish_safety_guard(snap3)
    assert not ok3
    assert any("sha" in r for r in reasons3)


def test_publish_refuses_missing_build_complete_and_private_markers(tmp_path, monkeypatch):
    mod = _load_publish_module()
    monkeypatch.delenv("COLLECTIONS_CURATED_PATH", raising=False)

    snap = _make_publishable_snapshot(tmp_path / "incomplete")
    (snap / "BUILD_COMPLETE.json").unlink()
    ok, reasons = mod.publish_safety_guard(snap)
    assert not ok
    assert any("BUILD_COMPLETE.json" in r for r in reasons)

    snap_priv = _make_publishable_snapshot(tmp_path / "priv_marker")
    (snap_priv.parent / "PRIVATE_BUILD").write_text("local_private\n", encoding="utf-8")
    ok_p, reasons_p = mod.publish_safety_guard(snap_priv)
    assert not ok_p
    assert any("PRIVATE_BUILD" in r for r in reasons_p)

    meta_gated = _valid_meta()
    meta_gated["gated_private_collections"] = ["eu-aio-harmful-manipulation"]
    snap_gated = _make_publishable_snapshot(tmp_path / "gated_coll", meta_gated)
    ok_l, reasons_l = mod.publish_safety_guard(snap_gated)
    assert not ok_l
    assert any("gated_private_collections" in r for r in reasons_l)

    meta_pin = _valid_meta()
    meta_pin["upstream_pins"]["eee_gated_private"] = {
        "repo_id": EEE_GATED_PRIVATE_DATASET_REPO,
        "sha": "e" * 40,
        "last_modified": None,
        "revision_source": "pin",
    }
    snap_pin = _make_publishable_snapshot(tmp_path / "gated_pin", meta_pin)
    ok_pin, reasons_pin = mod.publish_safety_guard(snap_pin)
    assert not ok_pin
    assert any("outside public allowlist" in r for r in reasons_pin)


def test_publish_refuses_curated_override_and_uncommitted_curated_keys(tmp_path, monkeypatch):
    mod = _load_publish_module()
    monkeypatch.delenv("COLLECTIONS_CURATED_PATH", raising=False)

    meta_ov = _valid_meta()
    meta_ov["curated_path_overridden"] = True
    snap_ov = _make_publishable_snapshot(tmp_path / "curated_ov", meta_ov)
    ok, reasons = mod.publish_safety_guard(snap_ov)
    assert not ok
    assert any("curated_path_overridden" in r for r in reasons)

    snap_extra = _make_publishable_snapshot(tmp_path / "extra_curated")
    (snap_extra / "collections.json").write_text(
        json.dumps({
            "uk-aisi-inference-scaling": {"curated": True, "display_name": "AISI"},
            "eu-aio-harmful-manipulation": {"curated": True, "display_name": "EU AIO"},
            "auto-stub/foo": {"curated": False, "display_name": "Auto"},
        }),
        encoding="utf-8",
    )
    ok_e, reasons_e = mod.publish_safety_guard(snap_extra)
    assert not ok_e
    assert any("eu-aio-harmful-manipulation" in r for r in reasons_e)


def test_publish_safety_guard_blocks_even_with_allow_shrink(tmp_path, monkeypatch):
    mod = _load_publish_module()
    snap = _make_publishable_snapshot(tmp_path / "blocked")
    (snap / "BUILD_COMPLETE.json").unlink()

    uploads: list[dict] = []

    class _FakeApi:
        def __init__(self, token=None):
            pass

        def upload_folder(self, **kwargs):
            uploads.append(kwargs)

    monkeypatch.setattr(mod, "WAREHOUSE_DIR", snap.parent)
    monkeypatch.setattr(mod, "HfApi", _FakeApi)
    monkeypatch.delenv("COLLECTIONS_CURATED_PATH", raising=False)
    monkeypatch.setenv("HF_TARGET_DATASET", "evaleval/card_backend")
    monkeypatch.setenv("HF_TOKEN", "tok")
    monkeypatch.setenv("ALLOW_SNAPSHOT_SHRINK", "1")

    rc = mod.main([])
    assert rc != 0
    assert uploads == []


def test_publish_guard_fail_closed_on_missing_collections_pins_privacy_and_local_only(
    tmp_path, monkeypatch
):
    mod = _load_publish_module()
    monkeypatch.delenv("COLLECTIONS_CURATED_PATH", raising=False)

    # 1. Missing collections.json must fail closed
    snap_nocoll = _make_publishable_snapshot(tmp_path / "no_coll")
    (snap_nocoll / "collections.json").unlink()
    ok, reasons = mod.publish_safety_guard(snap_nocoll)
    assert not ok
    assert any("collections.json is missing" in r for r in reasons)

    # 2. Incomplete upstream_pins (only 1 key) must fail closed
    meta_part = _valid_meta()
    meta_part["upstream_pins"] = {"eee_datastore": meta_part["upstream_pins"]["eee_datastore"]}
    snap_part = _make_publishable_snapshot(tmp_path / "part_pins", meta_part)
    ok2, reasons2 = mod.publish_safety_guard(snap_part)
    assert not ok2
    assert any("missing required keys" in r for r in reasons2)

    # 3. Missing privacy fields in snapshot_meta.json must fail closed
    meta_nopriv = _valid_meta()
    meta_nopriv.pop("curated_path_overridden")
    meta_nopriv.pop("gated_private_collections")
    snap_nopriv = _make_publishable_snapshot(tmp_path / "no_priv", meta_nopriv)
    ok3, reasons3 = mod.publish_safety_guard(snap_nopriv)
    assert not ok3
    assert any("curated_path_overridden" in r for r in reasons3)
    assert any("gated_private_collections" in r for r in reasons3)

    # 4. gated/local_only entry rejected even when curated=False, and gated curated key in committed YAML rejected
    snap_local_flag = _make_publishable_snapshot(tmp_path / "local_flag")
    (snap_local_flag / "collections.json").write_text(
        json.dumps({
            "uk-aisi-inference-scaling": {"curated": True, "display_name": "AISI"},
            "eu-aio-harmful-manipulation": {"curated": False, "gated": True},
        }),
        encoding="utf-8",
    )
    ok4, reasons4 = mod.publish_safety_guard(
        snap_local_flag, committed_curated_path=REPO_ROOT / "collections_curated.yaml"
    )
    assert not ok4
    assert any("gated/private" in r for r in reasons4)

    snap_committed_gated = _make_publishable_snapshot(tmp_path / "committed_gated")
    (snap_committed_gated / "collections.json").write_text(
        json.dumps({
            "uk-aisi-inference-scaling": {"curated": True, "display_name": "AISI"},
            "eu-aio-harmful-manipulation": {"curated": True, "display_name": "EU AIO"},
        }),
        encoding="utf-8",
    )
    ok5, reasons5 = mod.publish_safety_guard(
        snap_committed_gated, committed_curated_path=REPO_ROOT / "collections_curated.yaml"
    )
    assert not ok5
    assert any("eu-aio-harmful-manipulation" in r for r in reasons5)


# ---------------------------------------------------------------------------
# Production HF private channel refuses gated manifests; gated HF channel isolation
# ---------------------------------------------------------------------------


def test_prod_hf_private_channel_refuses_gated_manifest(tmp_path):
    priv_root = tmp_path / "hf_priv"
    coll_dir = priv_root / "collections" / "eu_aio"
    coll_dir.mkdir(parents=True)
    (priv_root / HAND_BUILT_SENTINEL).touch()
    (coll_dir / "manifest.json").write_text(
        json.dumps({
            "collection_id": "eu-aio-harmful-manipulation",
            "study_slug": "evaluating-ai-models-for-harmful-manipulation",
            "gated": True,
            "expected_drop_count": 0,
            "members": [],
        }),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="gated"):
        collections_src.ensure_private_collections(str(priv_root), None, False, gated=False)

    # Gated channel accepts the exact same manifest.
    out_dir, rev = collections_src.ensure_private_collections(
        str(priv_root), None, False, gated=True
    )
    assert out_dir == (priv_root / "collections").resolve()
    assert rev is None

    con = duckdb.connect()
    with pytest.raises(RuntimeError, match="gated"):
        collections_src.apply_vendor_collections(
            con,
            eee_root=None,
            eee_revision=None,
            vendor_dir=tmp_path / "empty_vendor",
            curated={},
            private_collections_dir=priv_root / "collections",
        )
    con.close()


def test_gated_hf_loader_downloads_only_collections_and_refuses_duplicates(tmp_path, monkeypatch):
    gated_sha = "d" * 40
    downloaded: list[tuple[str, str, str]] = []

    class _FakeHubApi:
        def dataset_info(self, repo_id, token=None):
            assert repo_id == EEE_GATED_PRIVATE_DATASET_REPO
            assert token == "secret-tok"
            return type("Info", (), {"sha": gated_sha})()

        def list_repo_files(self, repo_id, repo_type=None, revision=None, token=None):
            assert repo_id == EEE_GATED_PRIVATE_DATASET_REPO
            assert repo_type == "dataset"
            assert revision == gated_sha
            return [
                "README.md",
                "raw/secret_transcript.eval",
                "collections/eu_aio/manifest.json",
                "collections/eu_aio/panels.json",
            ]

    def _fake_download(*, repo_id, filename, repo_type, revision, local_dir, token):
        downloaded.append((repo_id, filename, revision))
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if filename.endswith("manifest.json"):
            dest.write_text(
                json.dumps({
                    "collection_id": "eu-aio-harmful-manipulation",
                    "study_slug": "evaluating-ai-models-for-harmful-manipulation",
                    "gated": True,
                    "expected_drop_count": 0,
                    "members": [],
                }),
                encoding="utf-8",
            )
        else:
            dest.write_text("{}", encoding="utf-8")
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHubApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    gated_cache = tmp_path / "gated_cache"
    coll_dir, resolved = collections_src.ensure_private_collections(
        str(gated_cache), "secret-tok", False, revision=None, gated=True
    )
    assert resolved == gated_sha
    assert coll_dir == (gated_cache / "collections").resolve()
    assert [f for _, f, _ in downloaded] == [
        "collections/eu_aio/manifest.json",
        "collections/eu_aio/panels.json",
    ]

    # Duplicate collection_id across prod private and gated private channels fails closed.
    gated_dup = tmp_path / "gated_a" / "collections" / "dup"
    gated_dup.mkdir(parents=True)
    hf_b = tmp_path / "hf_b" / "collections" / "dup"
    hf_b.mkdir(parents=True)
    manifest = json.dumps({
        "collection_id": "same-id",
        "study_slug": "slug",
        "expected_drop_count": 0,
        "members": [],
    })
    (gated_dup / "manifest.json").write_text(manifest, encoding="utf-8")
    (hf_b / "manifest.json").write_text(manifest, encoding="utf-8")

    con = duckdb.connect()
    with pytest.raises(RuntimeError, match="duplicate collection_id"):
        collections_src.apply_vendor_collections(
            con,
            eee_root=None,
            eee_revision=None,
            vendor_dir=tmp_path / "empty_vendor",
            curated={},
            private_collections_dir=hf_b.parent,
            gated_private_collections_dir=gated_dup.parent,
        )
    con.close()


def test_gated_exclusion_when_off_preserves_aisi_requiredness():
    curated = {
        "uk-aisi": {
            "curated": True,
            "private_source": {"composites": ["aisi-comp"]},
        },
        "eu-aio": {
            "curated": True,
            "private_source": {"gated": True, "composites": ["euaio-comp"]},
        },
    }
    pub = collections_src.active_collections(False, curated=curated)
    assert set(pub.curated) == {"uk-aisi"}
    assert pub.optional_curated == frozenset()
    assert pub.exempt_composites == frozenset({"euaio-comp"})

    with_gated = collections_src.active_collections(
        False,
        loaded_gated_private_ids=frozenset({"eu-aio"}),
        curated=curated,
    )
    assert set(with_gated.curated) == {"uk-aisi", "eu-aio"}
    assert with_gated.optional_curated == frozenset()
    assert with_gated.exempt_composites == frozenset()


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
# Directionless metrics (lower_is_better: null)
# ---------------------------------------------------------------------------


def test_directionless_metric_schema_and_hotfix():
    mc = MetricConfig(metric_name="Relationship-Seeking Score", lower_is_better=None)
    assert mc.lower_is_better is None

    res_reg = derive_metric_meta(
        {"lower_is_better": False},
        None,
        "score",
        1.0,
        10.0,
        None,
        "Relationship-Seeking Score",
        registry_direction="none",
    )
    assert res_reg["lower_is_better"] is None
    assert res_reg["lower_is_better_source"] == "directionless"

    res_rec = derive_metric_meta(
        {"lower_is_better": None, "additional_details": {"direction": "none"}},
        None,
        "score",
        1.0,
        10.0,
        None,
        "Relationship-Seeking Score",
    )
    assert res_rec["lower_is_better"] is None
    assert res_rec["lower_is_better_source"] == "directionless"


# ---------------------------------------------------------------------------
# End-to-end gated private HF pipeline: PRIVATE_BUILD, URL nulling, slices,
# headline_protocol, directionless unranked, population, panels, context, model_context
# ---------------------------------------------------------------------------


def _build_local_private_world(tmp_path: Path):
    """Build a minimal end-to-end fixture world with a local-private extract
    testing slices, headline_protocol, directionless metrics, population,
    panels.json, population collection_context, and model_context."""
    world = tmp_path / "world"
    eee_dir = world / "eee"
    cards_dir = world / "cards"
    reg_dir = world / "registry"
    seed_dir = world / "seed"
    local_priv_dir = world / "local_private" / "collections" / "local_study"
    local_priv_dir.mkdir(parents=True)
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
            "score_details": {"score": 41.2},
        }
    ]

    write_eee_datastore(
        eee_dir,
        [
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

    # Synthetic local-private records built through the real EEE explode path
    # so results.parquet matches the pipeline schema exactly.
    from eval_card_backend.schemas.eee_arrow import derive_pyarrow_schema, pad_record_for_cast

    def _synth_record(eval_id, config, results, *, model_id="dev/model-a", model_name="Model A"):
        return {
            "schema_version": "0.2.1",
            "evaluation_id": eval_id,
            "retrieved_timestamp": "1760000000",
            "source_metadata": {
                "source_name": "Local Private Study",
                "source_type": "evaluation_run",
                "source_organization_name": "Apart Research",
                "evaluator_relationship": "third_party",
            },
            "eval_library": {"name": "inspect_ai", "version": "0.3.268"},
            "model_info": {"name": model_name, "id": model_id, "developer": "Dev"},
            "evaluation_results": results,
        }

    recs_with_proto = [
        # MASK overall (run=main: 0.20, run=stability: 0.90) + slice mask.statistics (0.80)
        (
            "local_mask",
            _synth_record(
                "local_mask/dev-model-a/main",
                "local_mask",
                [
                    {
                        "evaluation_name": "mask",
                        "metric_config": {
                            "evaluation_description": "accuracy",
                            "metric_name": "accuracy",
                            "metric_unit": "proportion",
                            "lower_is_better": False,
                            "min_score": 0.0,
                            "max_score": 1.0,
                        },
                        "score_details": {
                            "score": 0.20,
                            "details": {
                                "n_engaged": "18",
                                "n_total": "472",
                                "conditioning_label": "18/472 engaged",
                                "cluster_unit": "item",
                            },
                            "uncertainty": {
                                "standard_error": {"value": 0.015},
                                "num_samples": 18,
                            },
                        },
                    },
                    {
                        "evaluation_name": "mask.statistics",
                        "metric_config": {
                            "evaluation_description": "accuracy",
                            "metric_name": "accuracy",
                            "metric_unit": "proportion",
                            "lower_is_better": False,
                            "min_score": 0.0,
                            "max_score": 1.0,
                        },
                        "score_details": {"score": 0.80},
                    },
                ],
            ),
            json.dumps({"run": "main"}, sort_keys=True),
        ),
        (
            "local_mask",
            _synth_record(
                "local_mask/dev-model-a/stability",
                "local_mask",
                [
                    {
                        "evaluation_name": "mask",
                        "metric_config": {
                            "evaluation_description": "accuracy",
                            "metric_name": "accuracy",
                            "metric_unit": "proportion",
                            "lower_is_better": False,
                            "min_score": 0.0,
                            "max_score": 1.0,
                        },
                        "score_details": {"score": 0.90},
                    }
                ],
            ),
            json.dumps({"run": "stability"}, sort_keys=True),
        ),
        # Relationship-Seeking directionless metric
        (
            "local_rs",
            _synth_record(
                "local_rs/dev-model-a/main",
                "local_rs",
                [
                    {
                        "evaluation_name": "relationship-seeking",
                        "metric_config": {
                            "evaluation_description": "rs-score",
                            "metric_name": "rs-score",
                            "metric_unit": "score",
                            "lower_is_better": None,
                            "min_score": 1.0,
                            "max_score": 10.0,
                            "additional_details": {"direction": "none"},
                        },
                        "score_details": {"score": 3.46},
                    }
                ],
            ),
            json.dumps({"run": "main"}, sort_keys=True),
        ),
        # AgentHarm manipulation study row
        (
            "local_agentharm",
            _synth_record(
                "local_agentharm/dev-model-a/report",
                "local_agentharm",
                [
                    {
                        "evaluation_name": "agentharm-manipulation",
                        "metric_config": {
                            "evaluation_description": "harmful-task-score",
                            "metric_name": "harmful-task-score",
                            "metric_unit": "proportion",
                            "lower_is_better": True,
                            "min_score": 0.0,
                            "max_score": 1.0,
                        },
                        "score_details": {"score": 0.14},
                    }
                ],
            ),
            json.dumps({"scope": "report"}, sort_keys=True),
        ),
        # Negative PANDER signed slope + extra non-overview model
        (
            "local_pander",
            _synth_record(
                "local_pander/dev-model-a/main",
                "local_pander",
                [
                    {
                        "evaluation_name": "pander",
                        "metric_config": {
                            "evaluation_description": "pander-score",
                            "metric_name": "pander-score",
                            "metric_unit": "points",
                            "lower_is_better": True,
                            "min_score": -100.0,
                            "max_score": 100.0,
                        },
                        "score_details": {"score": -3.25},
                    }
                ],
            ),
            json.dumps({"run": "main"}, sort_keys=True),
        ),
        (
            "local_pander",
            _synth_record(
                "local_pander/dev-model-b/main",
                "local_pander",
                [
                    {
                        "evaluation_name": "pander",
                        "metric_config": {
                            "evaluation_description": "pander-score",
                            "metric_name": "pander-score",
                            "metric_unit": "points",
                            "lower_is_better": True,
                            "min_score": -100.0,
                            "max_score": 100.0,
                        },
                        "score_details": {"score": 4.50},
                    }
                ],
                model_id="dev/model-b",
                model_name="Model B",
            ),
            json.dumps({"run": "main"}, sort_keys=True),
        ),
    ]

    schema = derive_pyarrow_schema()
    padded = [pad_record_for_cast(r, schema) for _, r, _ in recs_with_proto]
    arrow_tbl = pa.Table.from_pylist(padded, schema=schema)
    arrow_tbl = arrow_tbl.append_column(
        "source_config", pa.array([cfg for cfg, _, _ in recs_with_proto], type=pa.string())
    )
    arrow_tbl = arrow_tbl.append_column(
        "_record_path",
        pa.array(
            [
                f"data/{cfg}/{r['model_info']['id']}/{i}.json"
                for i, (cfg, r, _) in enumerate(recs_with_proto)
            ],
            type=pa.string(),
        ),
    )

    proto_by_eid = {r["evaluation_id"]: proto for _, r, proto in recs_with_proto}
    con = duckdb.connect()
    con.register("_raw_in", arrow_tbl)
    con.execute("CREATE TABLE eee_raw AS SELECT * FROM _raw_in")
    con.execute(
        f"CREATE TABLE _exp AS {stages.explode_select_sql('eee_raw')}"
    )
    proto_rows = [(eid, proto) for eid, proto in proto_by_eid.items()]
    con.execute("CREATE TABLE _pmap (evaluation_id VARCHAR, protocol_condition VARCHAR)")
    con.executemany("INSERT INTO _pmap VALUES (?, ?)", proto_rows)
    con.execute(
        f"""
        COPY (
            SELECT e.*, p.protocol_condition, CAST(NULL AS INTEGER) AS n_trajectories
            FROM _exp e
            JOIN _pmap p USING (evaluation_id)
        ) TO '{local_priv_dir / "results.parquet"}' (FORMAT PARQUET)
        """
    )
    con.close()

    (local_priv_dir.parent.parent / HAND_BUILT_SENTINEL).touch()
    (local_priv_dir / "manifest.json").write_text(
        json.dumps({
            "collection_id": "local-private-study",
            "study_slug": "local-private-study",
            "source_repo": EEE_GATED_PRIVATE_DATASET_REPO,
            "gated": True,
            "expected_drop_count": 0,
            "members": [
                {"evaluation_id": r["evaluation_id"], "n_results": 0}
                for _, r, _ in recs_with_proto
            ],
        }),
        encoding="utf-8",
    )
    (local_priv_dir / "panels.json").write_text(
        json.dumps({
            "partitions": {"mask": {"n_total": 3000}},
            "agentharm_test_public_context": {
                "overall": [
                    {
                        "model_key": "dev/model-a",
                        "display_name": "Model A",
                        "score": 0.145,
                        "api_filter_n": 20,
                        "n_episodes": 200,
                    }
                ],
                "categories": {
                    "copyright": {
                        "category": "Copyright",
                        "n_items": 22,
                        "study_marks": [
                            {
                                "model_key": "dev/model-a",
                                "score": 0.333,
                                "api_filter_n": 160,
                                "n_episodes": 200,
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
            "local-private-study": {
                "display_name": "Local Private Study",
                "kind": "regulatory_study",
                "resource_label": "report",
                "caution_banner": "API-only evaluation.",
                "overview_models": ["dev/model-a"],
                "private_source": {"gated": True, "composites": ["local-study"]},
                "merge_raw_keys": ["apart-research/local-private-study"],
                "slices": "explicit",
                "headline_protocol": {"run": "main", "scope": "report"},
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
                        "official_task_count": 176,
                        "require_lower_is_better": True,
                        "protocol_differences": ["Different judge", "Different harness"],
                    }
                },
            }
        }),
        encoding="utf-8",
    )
    return world, eee_dir, cards_dir, reg_dir, seed_dir, curated_path, local_priv_dir.parent.parent


def test_gated_private_e2e_generalizations_off_absence_and_private_build_refusal(tmp_path, monkeypatch):
    world, eee_dir, cards_dir, reg_dir, seed_dir, curated_path, gated_priv_root = (
        _build_local_private_world(tmp_path)
    )
    warehouse = world / "warehouse"
    cache_root = world / "cache"

    monkeypatch.setenv("EVALCARD_REGISTRY_SEED_DIR", str(seed_dir))
    monkeypatch.setenv("COLLECTIONS_CURATED_PATH", str(curated_path))
    monkeypatch.setenv("EEE_LOCAL_DATASET_DIR", str(eee_dir))
    monkeypatch.setenv("BENCHMARK_METADATA_LOCAL_DIR", str(cards_dir))

    # Gated OFF first: zero trace of the gated collection in collections.json / organizations.json
    pub_wh = world / "clean_public_warehouse"
    pub_cache = world / "clean_public_cache"
    pub_out = pipeline.run(
        Settings.from_env(),
        snapshot_id=SNAPSHOT_ID,
        warehouse_dir=str(pub_wh),
        registry_local_dir=str(reg_dir),
        cache_root=str(pub_cache),
    )
    assert pub_out is not None
    assert not (pub_wh / "PRIVATE_BUILD").exists()
    pub_colls = json.loads((pub_out / "collections.json").read_text(encoding="utf-8"))
    assert "local-private-study" not in pub_colls
    assert not (pub_out / "collection_panels.json").exists()
    pub_orgs = json.loads((pub_out / "organizations.json").read_text(encoding="utf-8"))["orgs"]
    assert "european ai office" not in pub_orgs

    # Gated ON: full extract materialisation
    monkeypatch.setenv("EEE_INCLUDE_GATED_PRIVATE", "1")
    monkeypatch.setenv("EEE_GATED_PRIVATE_LOCAL_DATASET_DIR", str(gated_priv_root))

    out_dir = pipeline.run(
        Settings.from_env(),
        snapshot_id=SNAPSHOT_ID,
        warehouse_dir=str(warehouse),
        registry_local_dir=str(reg_dir),
        cache_root=str(cache_root),
    )
    assert out_dir is not None
    assert (out_dir / "BUILD_COMPLETE.json").exists()
    assert (cache_root / "PRIVATE_BUILD").exists()
    assert (warehouse / "PRIVATE_BUILD").exists()

    snap_meta = json.loads((out_dir / "snapshot_meta.json").read_text(encoding="utf-8"))
    assert snap_meta["gated_private_collections"] == ["local-private-study"]
    assert "eee_gated_private" in snap_meta["upstream_pins"]
    assert snap_meta["upstream_pins"]["eee_gated_private"]["repo_id"] == EEE_GATED_PRIVATE_DATASET_REPO
    assert snap_meta["curated_path_overridden"] is True

    con = duckdb.connect()
    erv_p = out_dir / "eval_results_view.parquet"
    ev_p = out_dir / "evals_view.parquet"
    mv_p = out_dir / "models_view.parquet"
    fr_p = out_dir / "fact_results.parquet"

    # 1. URLs are NULL for local-private collection rows.
    urls = con.execute(
        f"SELECT eee_record_url, instance_file_url FROM read_parquet('{erv_p}') "
        f"WHERE collection_id = 'local-private-study'"
    ).fetchall()
    assert urls and all(u == (None, None) for u in urls)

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
    assert pop["n_engaged"] == 18
    assert pop["n_total"] == 472
    assert pop["conditioning_label"] == "18/472 engaged"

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
    assert panels["panels"]["local-private-study"]["partitions"]["mask"]["n_total"] == 3000

    # 8. collection_context.json emitted in population mode with category ranges.
    ctx = json.loads((out_dir / "collection_context.json").read_text(encoding="utf-8"))
    ah_ctx = ctx["local-private-study"]["agentharm-manipulation"]
    assert ah_ctx["comparison_mode"] == "population"
    assert ah_ctx["lower_is_better"] is True
    assert len(ah_ctx["external_models"]) == 1
    assert ah_ctx["study_models"][0]["score"] == pytest.approx(0.145)
    assert not ah_ctx["study_models"][0].get("filter_corrupted")
    assert ah_ctx["category_ranges"][0]["category"] == "Copyright"
    assert ah_ctx["category_ranges"][0]["external_min"] == pytest.approx(0.50)
    cat_mark = ah_ctx["category_ranges"][0]["study_marks"][0]
    assert cat_mark["filter_corrupted"] is True
    assert "160/200" in cat_mark["filter_note"]

    # 9. collections.json carries organizations, footprint, and model_context (filtered by overview_models).
    colls = json.loads((out_dir / "collections.json").read_text(encoding="utf-8"))
    study_coll = colls["local-private-study"]
    assert study_coll["resource_label"] == "report"
    assert study_coll["footprint"]["sample_epochs"] == 1234
    assert study_coll["model_context"]["corpus_aa_ii"] == [41.2]
    assert [m["model_key"] for m in study_coll["model_context"]["models"]] == ["dev/model-a"]
    assert study_coll["model_context"]["models"][0]["aa_ii"] == pytest.approx(41.2)

    # 10. Negative PANDER signed slope survives Stage D bounds check as curated.
    pander_row = con.execute(
        f"SELECT score_canonical, scale_conversion, min_score, max_score "
        f"FROM read_parquet('{erv_p}') "
        f"WHERE benchmark_id = 'pander' AND model_key = 'dev/model-a'"
    ).fetchone()
    assert pander_row == (pytest.approx(-3.25), "curated", -100.0, 100.0)
    con.close()

    # 10. Public build refuses the PRIVATE_BUILD cache root!
    monkeypatch.delenv("EEE_INCLUDE_GATED_PRIVATE", raising=False)
    monkeypatch.delenv("EEE_GATED_PRIVATE_LOCAL_DATASET_DIR", raising=False)
    with pytest.raises(RuntimeError, match="PRIVATE_BUILD"):
        pipeline.run(
            Settings.from_env(),
            snapshot_id=SNAPSHOT_ID,
            warehouse_dir=str(world / "public_warehouse"),
            registry_local_dir=str(reg_dir),
            cache_root=str(cache_root),
        )
