"""Artificial Analysis records of a model the source never measured.

The fixtures follow the shape the `artificial_analysis` cron adapter
writes: benchmark scores first, then prices, then the three median
performance fields.
"""
from __future__ import annotations

import copy
import json

from eval_card_backend import datafix
from eval_card_backend.datafix.core import apply_fixes
from eval_card_backend.sources import eee as eee_src
from tests.eee_layout import write_eee_datastore

CONFIG = "artificial-analysis-llms"
FIX_ID = "aa_unmeasured_endpoint"

SPEED = "artificial_analysis.median_output_tokens_per_second"
TTFT = "artificial_analysis.median_time_to_first_token_seconds"
TTFA = "artificial_analysis.median_time_to_first_answer_token"
BLENDED = "artificial_analysis.price_1m_blended_3_to_1"
INPUT = "artificial_analysis.price_1m_input_tokens"
OUTPUT = "artificial_analysis.price_1m_output_tokens"
GPQA = "artificial_analysis.gpqa"


def _result(metric_id: str, score: float) -> dict:
    return {
        "evaluation_result_id": metric_id,
        "evaluation_name": metric_id,
        "source_data": {
            "dataset_name": "Artificial Analysis LLM API", "source_type": "url",
            "url": ["https://artificialanalysis.ai/api/v2/data/llms/models"],
        },
        "metric_config": {"metric_id": metric_id, "lower_is_better": False},
        "score_details": {"score": score},
    }


def _record(scores: list[tuple[str, float]], evaluation_id: str = "aa/m/1") -> dict:
    return {
        "schema_version": "0.2.2",
        "evaluation_id": evaluation_id,
        "retrieved_timestamp": "1757376000",
        "source_metadata": {
            "source_name": "Artificial Analysis LLM API",
            "source_type": "documentation",
            "source_organization_name": "Artificial Analysis",
            "evaluator_relationship": "third_party",
            "additional_details": {"cron_adapter": "artificial_analysis"},
        },
        "model_info": {"name": "Model", "id": "acme/model"},
        "eval_library": {"name": "Artificial Analysis", "version": "unknown"},
        "evaluation_results": [_result(m, s) for m, s in scores],
    }


def _metrics(record: dict) -> list[tuple[str, float]]:
    return [
        (r["metric_config"]["metric_id"], r["score_details"]["score"])
        for r in record["evaluation_results"]
    ]


def _own(counters) -> dict:
    return {k: v for k, v in counters.items() if k.startswith(FIX_ID) and v}


def test_an_all_zero_record_loses_its_performance_and_zero_prices():
    record = _record([
        (GPQA, 0.41), (BLENDED, 0.0), (INPUT, 0.0), (OUTPUT, 0.0),
        (SPEED, 0.0), (TTFT, 0.0), (TTFA, 0.0),
    ])
    before = copy.deepcopy(record)

    patched, events, counters = apply_fixes(record, CONFIG)

    assert record == before
    assert _metrics(patched) == [(GPQA, 0.41)]
    assert sorted((e.fix_id, e.pointer, e.old, e.new) for e in events) == [
        (FIX_ID, f"/evaluation_results/{i}", 0.0, None) for i in range(1, 7)
    ]
    assert _own(counters) == {
        f"{FIX_ID}:unmeasured_records": 1, f"{FIX_ID}:removed_results": 6,
    }


def test_an_unmeasured_record_keeps_a_positive_price():
    record = _record([
        (BLENDED, 0.0), (INPUT, 0.0), (OUTPUT, 0.3),
        (SPEED, 0.0), (TTFT, 0.0), (TTFA, 0.0),
    ])

    patched, _, _ = apply_fixes(record, CONFIG)

    assert _metrics(patched) == [(OUTPUT, 0.3)]


def test_a_zero_price_next_to_measured_performance_is_kept():
    record = _record([
        (BLENDED, 0.0), (INPUT, 0.0), (OUTPUT, 0.0),
        (SPEED, 268.5), (TTFT, 0.21), (TTFA, 0.21),
    ])

    patched, events, counters = apply_fixes(record, CONFIG)

    assert patched is None and events == []
    assert _own(counters) == {f"{FIX_ID}:kept_zero_price_measured": 3}


def test_a_zero_price_in_a_record_without_performance_is_kept():
    record = _record([(INPUT, 0.0), (OUTPUT, 0.0)])

    patched, events, counters = apply_fixes(record, CONFIG)

    assert patched is None and events == []
    assert _own(counters) == {f"{FIX_ID}:kept_zero_price_no_performance": 2}


def test_a_partly_zero_performance_triplet_is_kept_and_counted():
    record = _record([(INPUT, 0.0), (SPEED, 0.0), (TTFT, 0.4), (TTFA, 0.4)])

    patched, events, counters = apply_fixes(record, CONFIG)

    assert patched is None and events == []
    assert _own(counters) == {
        f"{FIX_ID}:kept_partial_zero_performance": 1,
        f"{FIX_ID}:kept_zero_price_measured": 1,
    }


def test_the_rule_runs_only_for_artificial_analysis():
    record = _record([(SPEED, 0.0), (TTFT, 0.0), (TTFA, 0.0)])

    _, events, _ = apply_fixes(record, "some-other-config")

    assert [e for e in events if e.fix_id == FIX_ID] == []


def test_removal_happens_after_writes_and_from_the_highest_index(monkeypatch):
    """A write another fix proposes for a later result lands on that result,
    though a removal before it moves it up."""
    from eval_card_backend.datafix import registry
    from eval_card_backend.datafix.core import PatchEvent

    class _WritesLast:
        fix_id = "writes_last"

        def apply(self, record):
            return None, [PatchEvent(
                fix_id=self.fix_id, evaluation_id=record["evaluation_id"],
                result_index=4, evaluation_result_id=None,
                pointer="/evaluation_results/4/score_details/details",
                old=None, new={"note": "kept"}, evidence="test",
            )], {}

    real = registry.fixes_for
    monkeypatch.setattr(
        registry, "fixes_for", lambda config: (*real(config), _WritesLast())
    )
    record = _record([
        (SPEED, 0.0), (TTFT, 0.0), (TTFA, 0.0), (INPUT, 0.0), (GPQA, 0.41),
    ])

    patched, _, _ = apply_fixes(record, CONFIG)

    assert patched["evaluation_results"] == [
        {**_result(GPQA, 0.41), "score_details": {"score": 0.41, "details": {"note": "kept"}}}
    ]


def _load(tmp_path, records, *, enabled: bool):
    root = tmp_path / ("on" if enabled else "off")
    write_eee_datastore(root, [
        (CONFIG, f"{i}.json", json.dumps(r)) for i, r in enumerate(records)
    ])
    table = eee_src.load_arrow_table(
        root, [CONFIG], hf_token=None, datafix_enabled=enabled,
        datafix_summary=datafix.DatafixSummary(),
    )
    return sorted(
        (row["evaluation_id"], r["metric_config"]["metric_id"])
        for row in table.to_pylist() for r in row["evaluation_results"]
    )


def test_stage_a_applies_the_rule_only_with_the_overlay_on(tmp_path):
    records = [
        _record([(GPQA, 0.41), (INPUT, 0.0), (SPEED, 0.0), (TTFT, 0.0), (TTFA, 0.0)], "aa/a/1"),
        _record([(INPUT, 0.0), (SPEED, 120.0), (TTFT, 0.3), (TTFA, 0.3)], "aa/b/1"),
    ]

    off = _load(tmp_path, records, enabled=False)
    on = _load(tmp_path, records, enabled=True)

    assert len(off) == 9
    assert on == sorted([
        ("aa/a/1", GPQA),
        ("aa/b/1", INPUT), ("aa/b/1", SPEED), ("aa/b/1", TTFT), ("aa/b/1", TTFA),
    ])
