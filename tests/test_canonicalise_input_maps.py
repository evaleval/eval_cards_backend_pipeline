"""Stage C and Stage E compute some per-row values once per distinct input
and join them back to every row (`_metric_map`, `_description_map`,
`_completeness_map`). These runs check that the join gives every row the
value for its own inputs and drops none, including rows whose inputs are
repeated, differ in a single key, or are missing (NULL)."""
from __future__ import annotations

import json

import duckdb
import pandas as pd

from eval_card_backend.canonicalise import udfs
from tests.eee_layout import write_eee_datastore
from tests.test_canonicalise_e2e import (
    _write_cards_fixture,
    _write_minimal_seed_fixture,
    _write_registry_fixture,
)
from tests.test_stage_e_invariants import _run


def _record(
    evaluation_id: str,
    score: float,
    *,
    metric_id: str | None = "minibench.acc",
    org: str = "OpenAI",
    relationship: str = "first_party",
    source_type: str = "documentation",
) -> dict:
    metric_config = {
        "metric_name": "accuracy",
        "evaluation_description": "Accuracy on minibench",
        "lower_is_better": False,
    }
    if metric_id is not None:
        metric_config["metric_id"] = metric_id
    source_metadata = {
        "source_name": "OpenAI", "source_type": source_type,
        "source_organization_name": org, "evaluator_relationship": relationship,
    }
    return {
        "evaluation_id": evaluation_id,
        "schema_version": "0.2.2",
        "retrieved_timestamp": "2026-04-30T00:00:00Z",
        "model_info": {
            "developer": "openai", "name": "GPT-4o", "id": "openai/gpt-4o",
            "inference_platform": "openai-api",
        },
        "source_metadata": source_metadata,
        "eval_library": {"name": "minibench", "version": "1.0"},
        "evaluation_results": [{
            "evaluation_name": "minibench",
            "source_data": {"dataset_name": "minibench", "source_type": "other"},
            "metric_config": metric_config,
            "score_details": {"score": score},
            "generation_config": {
                "generation_args": {"temperature": 0.0, "max_tokens": 1024}
            },
        }],
    }


def _facts(out_dir, columns: str) -> list[tuple]:
    return duckdb.connect().execute(
        f"SELECT evaluation_id, {columns} "
        f"FROM read_parquet('{out_dir}/fact_results.parquet') ORDER BY evaluation_id"
    ).fetchall()


def _scope_headline_alias(reg_root) -> None:
    """`headline` means accuracy in config alpha and f1 in config beta. A
    catch-all metric turns structured metric-id resolution on."""
    _write_registry_fixture(reg_root)
    aliases = pd.read_parquet(reg_root / "aliases" / "part-0.parquet")
    scoped = [
        {**aliases.iloc[2].to_dict(), "id": str(i), "raw_value": "headline",
         "canonical_id": canonical, "source_config": config}
        for i, (config, canonical) in enumerate([("alpha", "accuracy"), ("beta", "f1")], start=10)
    ]
    pd.concat([aliases, pd.DataFrame(scoped)], ignore_index=True).to_parquet(
        reg_root / "aliases" / "part-0.parquet"
    )
    metrics = pd.read_parquet(reg_root / "canonical_metrics" / "part-0.parquet")
    f1 = {**metrics.iloc[0].to_dict(), "id": "f1", "display_name": "F1"}
    catch_all = {**metrics.iloc[0].to_dict(), "id": "score", "display_name": "Score",
                 "metadata": '{"catch_all": true}'}
    pd.concat([metrics, pd.DataFrame([f1, catch_all])], ignore_index=True).to_parquet(
        reg_root / "canonical_metrics" / "part-0.parquet"
    )


def test_stage_c_resolves_one_metric_id_per_source_config(tmp_path, monkeypatch):
    records = [
        ("alpha", "a1.json", _record("ev_alpha_1", 0.30, metric_id="minibench.headline")),
        ("alpha", "a2.json", _record("ev_alpha_2", 0.31, metric_id="minibench.headline")),
        ("beta", "b1.json", _record("ev_beta_1", 0.40, metric_id="minibench.headline")),
        ("beta", "b2.json", _record("ev_beta_2", 0.41, metric_id="minibench.headline")),
        # No structured id: the description decides the metric.
        ("alpha", "a3.json", _record("ev_alpha_no_id", 0.32, metric_id=None)),
    ]
    # _run writes its default fixtures only when the registry is absent, so
    # this run reads the scoped alias and these records.
    _scope_headline_alias(tmp_path / "reg")
    _write_minimal_seed_fixture(tmp_path / "seed")
    _write_cards_fixture(tmp_path / "cards")
    write_eee_datastore(tmp_path / "eee", [(c, n, json.dumps(r)) for c, n, r in records])
    out_dir = _run(tmp_path, monkeypatch, records)

    assert _facts(out_dir, "source_config, metric_id") == [
        ("ev_alpha_1", "alpha", "accuracy"),
        ("ev_alpha_2", "alpha", "accuracy"),
        ("ev_alpha_no_id", "alpha", "accuracy"),
        ("ev_beta_1", "beta", "f1"),
        ("ev_beta_2", "beta", "f1"),
    ]


def test_stage_e_completeness_follows_each_rows_own_inputs(tmp_path, monkeypatch):
    out_dir = _run(tmp_path, monkeypatch, [
        ("alpha", "a.json", _record("ev_a", 0.30)),
        # Same completeness inputs as ev_a.
        ("alpha", "b.json", _record("ev_b", 0.31)),
        # Each of these differs from the rows above in one input. An
        # organisation of "unknown" is cleaned to NULL.
        ("alpha", "c.json", _record("ev_c_no_org", 0.32, org="unknown")),
        ("alpha", "d.json", _record("ev_d_third_party", 0.33, relationship="third_party")),
        ("alpha", "e.json", _record("ev_e_other_org", 0.34, org="Acme Evals")),
        ("alpha", "f.json", _record("ev_f_other_type", 0.35, source_type="evaluation_run")),
    ])

    rows = _facts(
        out_dir,
        "benchmark_id, source_type, org_raw, evaluator_relationship, "
        "completeness_score, completeness_populated_count, completeness_total_fields_evaluated",
    )
    assert [r[0] for r in rows] == [
        "ev_a", "ev_b", "ev_c_no_org", "ev_d_third_party", "ev_e_other_org", "ev_f_other_type",
    ]
    by_id = {r[0]: r for r in rows}
    assert by_id["ev_c_no_org"][3] is None
    assert len({r[1:5] for r in rows}) == 5

    # The run leaves its card registry loaded, so each row's value can be
    # recomputed from that row's own inputs.
    for evaluation_id, benchmark_id, source_type, org_raw, relationship, score, populated, total in rows:
        expected = udfs.compute_completeness_by_benchmark_py(
            benchmark_id, source_type, org_raw, relationship, None, None
        )
        assert (score, populated, total) == (
            expected["completeness_score"],
            expected["populated_count"],
            expected["total_fields_evaluated"],
        ), evaluation_id

    # A missing organisation is one field fewer than the same row with one.
    assert by_id["ev_c_no_org"][6] == by_id["ev_a"][6] - 1
