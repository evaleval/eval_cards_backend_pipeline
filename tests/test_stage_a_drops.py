"""Stage A drop-counter tests.

Drops are counted with first-occurrence logging and surfaced at end of
run via `eee.log_drop_summary` + `snapshot_meta.row_counts`. Without the
counter, per-row WARN logs in a 30k-input run hide aggregate loss.

The typed Arrow loader rejects records at three gates: read_error
(unreadable JSON), not_a_dict (non-object root), and validation_error
(Pydantic contract violation). All three feed the same counter.
"""
from __future__ import annotations

import json

import duckdb
import pytest

from eval_card_backend.canonicalise import stages
from eval_card_backend.sources import eee as eee_src
from tests.eee_layout import write_eee_datastore


@pytest.fixture(autouse=True)
def _reset():
    eee_src.reset_drop_counter()
    yield
    eee_src.reset_drop_counter()


def _conformant_record(eval_id: str = "ev_good") -> dict:
    """Minimal record that satisfies every required field of EvaluationLog."""
    return {
        "schema_version": "0.2.2",
        "evaluation_id": eval_id,
        "retrieved_timestamp": "2026-04-30T00:00:00Z",
        "source_metadata": {
            "source_type": "evaluation_run",
            "source_organization_name": "test-org",
            "evaluator_relationship": "first_party",
        },
        "model_info": {"name": "test-model", "id": "test/test-model"},
        "eval_library": {"name": "test-lib", "version": "1.0"},
        "evaluation_results": [
            {
                "evaluation_name": "test-eval",
                "source_data": {"dataset_name": "test", "source_type": "other"},
                "metric_config": {"lower_is_better": False},
                "score_details": {"score": 0.5},
            }
        ],
    }


def test_corrupt_json_increments_drop_counter(tmp_path, monkeypatch):
    eee_root = tmp_path / "eee"
    write_eee_datastore(eee_root, [
        # One valid record (passes pydantic validation under the typed loader)
        ("minicfg", "good.json", json.dumps(_conformant_record())),
        # One corrupt JSON
        ("minicfg", "bad.json", "{not valid json"),
    ])

    monkeypatch.setenv("EEE_LOCAL_DATASET_DIR", str(eee_root))
    monkeypatch.delenv("EEE_REFRESH_SNAPSHOT", raising=False)

    con = duckdb.connect()
    table = eee_src.load_arrow_table(eee_root, ["minicfg"], hf_token=None)
    n = stages.stage_a_load_eee(con, table)

    # One record loaded, one dropped
    assert n == 1
    drops = sum(eee_src._drop_counter.values())
    assert drops == 1
    # The drop reason should be a read_error of some sort
    assert any(
        reason.startswith("read_error:")
        for (_cfg, reason) in eee_src._drop_counter
    )


def test_validation_error_increments_drop_counter(tmp_path, monkeypatch):
    """A record that parses cleanly but violates the upstream Pydantic
    contract (e.g. score is a string instead of a number) must be dropped
    at the validation gate. Without this, a malformed score silently
    propagates NULLs through to Stage E and the row gets dropped for
    'no_score' reasons that hide the real cause."""
    eee_root = tmp_path / "eee"
    # Record with a type error: score must be a number per the contract.
    bad = _conformant_record("ev_bad")
    bad["evaluation_results"][0]["score_details"]["score"] = "not a number"
    write_eee_datastore(eee_root, [
        # Conformant record
        ("minicfg", "good.json", json.dumps(_conformant_record())),
        ("minicfg", "bad_score.json", json.dumps(bad)),
    ])

    con = duckdb.connect()
    table = eee_src.load_arrow_table(eee_root, ["minicfg"], hf_token=None)
    n = stages.stage_a_load_eee(con, table)

    assert n == 1, "good record should load; bad-score record should drop"
    assert any(
        reason == "validation_error"
        for (_cfg, reason) in eee_src._drop_counter
    ), f"expected validation_error in {dict(eee_src._drop_counter)}"


def test_drop_counter_distinguishes_configs(tmp_path, monkeypatch):
    eee_root = tmp_path / "eee"
    write_eee_datastore(eee_root, [
        (cfg, f"bad_{cfg}.json", "nope") for cfg in ("a", "b")
    ])

    monkeypatch.setenv("EEE_LOCAL_DATASET_DIR", str(eee_root))
    monkeypatch.delenv("EEE_REFRESH_SNAPSHOT", raising=False)

    con = duckdb.connect()
    table = eee_src.load_arrow_table(eee_root, ["a", "b"], hf_token=None)
    n = stages.stage_a_load_eee(con, table)
    assert n == 0

    cfgs_with_drops = {cfg for (cfg, _reason) in eee_src._drop_counter}
    assert cfgs_with_drops == {"a", "b"}


def test_drops_reach_snapshot_meta_through_the_stage_a_table():
    """`snapshot_meta.json` reads the drops from the `stage_a_drops` table
    Stage A caches, not from the loader's counter, so the breakdown is still
    there once the counter has been reset by a later, resumed run."""
    eee_src._record_drop("cfg1", "read_error:ValueError", "data/cfg1/a.json")
    eee_src._record_drop("cfg1", "read_error:ValueError", "data/cfg1/b.json")
    eee_src._record_drop("cfg1", "not_a_dict", "data/cfg1/c.json")
    con = duckdb.connect()
    stages.stage_a_record_drops(con, eee_src.drop_breakdown())
    eee_src.reset_drop_counter()

    assert stages.read_stage_a_drops(con) == [
        {"config": "cfg1", "reason": "not_a_dict", "count": 1,
         "first_path": "data/cfg1/c.json"},
        {"config": "cfg1", "reason": "read_error:ValueError", "count": 2,
         "first_path": "data/cfg1/a.json"},
    ]


def test_parallel_validation_preserves_first_drop_and_record_order(tmp_path, monkeypatch):
    records = [
        ("minicfg", "a.json", json.dumps(_conformant_record("ev_a"))),
        ("minicfg", "b.json", "invalid"),
        ("minicfg", "c.json", json.dumps(_conformant_record("ev_c"))),
        ("minicfg", "d.json", "also invalid"),
    ]
    write_eee_datastore(tmp_path, records)
    monkeypatch.setenv("CANONICALISE_BATCH_ROWS", "2")
    monkeypatch.setenv("EEE_VALIDATION_WORKERS", "2")
    table = eee_src.load_arrow_table(tmp_path, ["minicfg"], hf_token=None)
    assert table.column("evaluation_id").to_pylist() == ["ev_a", "ev_c"]
    assert eee_src.drop_breakdown() == [{
        "config": "minicfg",
        "reason": "read_error:JSONDecodeError",
        "count": 2,
        "first_path": "data/minicfg/dev/model/b.json",
    }]
