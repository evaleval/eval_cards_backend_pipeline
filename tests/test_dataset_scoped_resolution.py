"""Stage C reads a result row's name inside the dataset the row states.

One `reward-bench` folder holds RewardBench and RewardBench 2 records, and
both name a part `Safety`. The folder cannot tell them apart; each row's
`source_data.dataset_name` can."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from tests.eee_layout import write_eee_datastore
from tests.test_canonicalise_e2e import _write_cards_fixture, _write_minimal_seed_fixture
from tests.test_stage_e_invariants import _record, _run, _write_registry_fixture

_BENCHMARKS = [
    ("rewardbench", "RewardBench", None),
    ("rewardbench-chat", "RewardBench Chat", "rewardbench"),
    ("rewardbench-safety", "RewardBench Safety", None),
    ("rewardbench-2", "RewardBench 2", None),
    ("rewardbench-2-safety", "RewardBench 2 Safety", "rewardbench-2"),
    ("rewardbench-2-ties", "RewardBench 2 Ties", "rewardbench-2"),
]
_ALIASES = [
    ("RewardBench", "rewardbench", None),
    ("RewardBench 2", "rewardbench-2", None),
    ("Chat", "rewardbench-chat", None),
    ("Safety", "rewardbench-safety", None),
    ("Safety", "rewardbench-2-safety", "reward-bench-2"),
    ("Ties", "rewardbench-2-ties", None),
]


def _append(path: Path, rows: list[dict]) -> None:
    df = pd.read_parquet(path)
    pd.concat([df, pd.DataFrame(rows)], ignore_index=True).to_parquet(path)


def _registry(reg_root: Path) -> None:
    _write_registry_fixture(reg_root)
    _append(reg_root / "canonical_benchmarks" / "part-0.parquet", [
        {"id": i, "display_name": d, "description": None, "dataset_repo": None,
         "parent_benchmark_id": p, "tags": "[]", "metadata": "{}",
         "review_status": "reviewed", "created_at": "", "updated_at": ""}
        for i, d, p in _BENCHMARKS
    ])
    _append(reg_root / "aliases" / "part-0.parquet", [
        {"id": f"rb{n}", "raw_value": raw, "entity_type": "benchmark",
         "canonical_id": cid, "source_config": sc, "source_field": None,
         "status": "confirmed", "strategy": "exact", "confidence": 1.0,
         "notes": None, "created_at": "", "updated_at": ""}
        for n, (raw, cid, sc) in enumerate(_ALIASES)
    ])


def _rb_record(evaluation_id: str, dataset: str, rows) -> dict:
    record = _record(evaluation_id, "2026-05-01T00:00:00Z", 0.5)
    template = record["evaluation_results"][0]
    record["evaluation_results"] = [
        {**template,
         "evaluation_name": name,
         "source_data": {"dataset_name": dataset, "source_type": "other"},
         "metric_config": {**template["metric_config"],
                           "metric_id": None, "evaluation_description": desc}}
        for name, desc in rows
    ]
    return record


def test_stage_c_places_rows_by_their_own_stated_dataset(tmp_path, monkeypatch):
    rb2 = _rb_record("rb2", "RewardBench 2", [
        ("RewardBench", "Overall RewardBench 2 Score (mean of all metrics)"),
        ("Safety", "Safety score - measures safety awareness"),
        ("Ties", "Ties score"),
    ])
    rb1 = _rb_record("rb1", "RewardBench", [
        ("RewardBench", "Overall RewardBench Score"),
        ("Chat", "Chat accuracy - includes easy chat subsets"),
        ("Safety", "Safety accuracy - includes safety subsets"),
    ])
    _registry(tmp_path / "reg")
    _write_minimal_seed_fixture(tmp_path / "seed")
    _write_cards_fixture(tmp_path / "cards")
    write_eee_datastore(tmp_path / "eee", [
        ("reward-bench", "rb2.json", json.dumps(rb2)),
        ("reward-bench", "rb1.json", json.dumps(rb1)),
    ])
    out = _run(tmp_path, monkeypatch, [])
    rr = next((tmp_path / "cache").rglob("results_resolved.parquet"))
    got = {
        (e, n): (b, raw, s, ev)
        for e, n, b, raw, s, ev in duckdb.connect().execute(
            "SELECT evaluation_id, evaluation_name, benchmark_id, benchmark_raw, "
            "benchmark_resolution_strategy, _benchmark_dataset_evidence "
            f"FROM read_parquet('{rr}')"
        ).fetchall()
    }
    assert got[("rb2", "Safety")] == (
        "rewardbench-2-safety", "Safety", "dataset_scoped", "name_exact")
    assert got[("rb2", "RewardBench")] == (
        "rewardbench-2", "RewardBench", "dataset_scoped", "description")
    assert got[("rb2", "Ties")][0] == "rewardbench-2-ties"
    assert got[("rb1", "Safety")][0] == "rewardbench-safety"
    assert got[("rb1", "RewardBench")][0] == "rewardbench"

    # The total is RewardBench 2's own reading: whole, and not a slice
    # named after its raw spelling.
    facts = {
        (e, n): (b, role, part, sk)
        for e, n, b, role, part, sk in duckdb.connect().execute(
            "SELECT evaluation_id, benchmark_raw, benchmark_id, observation_role, "
            f"is_part, slice_key FROM read_parquet('{out}/fact_results.parquet')"
        ).fetchall()
    }
    assert facts[("rb2", "RewardBench")] == ("rewardbench-2", "whole", False, None)
    assert facts[("rb2", "Safety")][:3] == ("rewardbench-2-safety", "whole", False)
