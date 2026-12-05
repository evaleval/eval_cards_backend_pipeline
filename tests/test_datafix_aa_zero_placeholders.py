"""The 0.0 placeholders the Artificial Analysis adapter wrote for missing values.

The fixtures follow the shape the `artificial_analysis` cron adapter
writes: benchmark scores first, then prices, then the three median
performance fields.
"""
from __future__ import annotations

import copy
import json

from eval_card_backend import datafix
from eval_card_backend.datafix import aa_zero_placeholders, builders
from eval_card_backend.datafix.core import apply_fixes
from eval_card_backend.sources import eee as eee_src
from tests.eee_layout import write_eee_datastore

CONFIG = "artificial-analysis-llms"
FIX_ID = "aa_zero_placeholders"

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


def _record(
    scores: list[tuple[str, float]], evaluation_id: str = "aa/m/1", model_id: str = "acme/model",
) -> dict:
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
        "model_info": {"name": "Model", "id": model_id},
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


def _fix(patches: dict[str, list[str]]) -> aa_zero_placeholders.AaZeroPlaceholders:
    return aa_zero_placeholders.AaZeroPlaceholders({
        "source": {"revision": "deadbeef"}, "patches": patches, "_table_sha256": "x",
    })


def test_an_unmeasured_record_loses_its_performance_and_zero_prices():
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
        f"{FIX_ID}:removed:performance_zero": 3,
        f"{FIX_ID}:removed:price_zero_unmeasured_record": 3,
    }


def test_an_unmeasured_record_keeps_a_positive_price():
    record = _record([
        (BLENDED, 0.0), (INPUT, 0.0), (OUTPUT, 0.3),
        (SPEED, 0.0), (TTFT, 0.0), (TTFA, 0.0),
    ])

    patched, _, _ = apply_fixes(record, CONFIG)

    assert _metrics(patched) == [(OUTPUT, 0.3)]


def test_a_zero_price_of_a_model_priced_elsewhere_goes_even_next_to_measured_speed():
    record = _record([
        (BLENDED, 0.0), (INPUT, 0.0), (OUTPUT, 0.0),
        (SPEED, 39.5), (TTFT, 0.4), (TTFA, 0.4),
    ])
    fix = _fix({"aa/m/1": [BLENDED, INPUT, OUTPUT]})

    patched, events, counters = fix.apply(record)

    assert _metrics(patched) == [(SPEED, 39.5), (TTFT, 0.4), (TTFA, 0.4)]
    assert {e.evidence for e in events} == {"price_zero_priced_elsewhere"}
    assert counters == {f"{FIX_ID}:removed:price_zero_priced_elsewhere": 3}


def test_a_zero_price_the_model_states_in_every_record_is_kept():
    """Measured, or from the current endpoint with no performance fields."""
    fix = _fix({})
    measured = _record([(INPUT, 0.0), (OUTPUT, 0.0), (SPEED, 268.5), (TTFT, 0.2), (TTFA, 0.2)])
    priced_only = _record([(INPUT, 0.0), (OUTPUT, 0.0)])

    for record in (measured, priced_only):
        patched, events, counters = fix.apply(record)
        assert patched is None and events == []
        assert counters == {f"{FIX_ID}:kept_zero_price": 2}


def test_a_listed_price_that_is_no_longer_zero_is_kept_and_counted_stale():
    record = _record([(INPUT, 0.15), (SPEED, 40.0), (TTFT, 0.3), (TTFA, 0.3)])

    patched, events, counters = _fix({"aa/m/1": [INPUT]}).apply(record)

    assert patched is None and events == []
    assert counters == {f"{FIX_ID}:stale": 1}


def test_a_lone_zero_performance_field_is_removed_and_its_prices_are_not():
    record = _record([(INPUT, 0.0), (SPEED, 0.0), (TTFT, 0.4), (TTFA, 0.4)])

    patched, _, counters = _fix({}).apply(record)

    assert _metrics(patched) == [(INPUT, 0.0), (TTFT, 0.4), (TTFA, 0.4)]
    assert counters == {
        f"{FIX_ID}:removed:performance_zero": 1, f"{FIX_ID}:kept_zero_price": 1,
    }


def test_the_table_lists_zero_prices_of_models_priced_in_another_record(tmp_path):
    records = [
        # priced, then a measured record at 0.0: the 0.0 is listed
        _record([(INPUT, 0.16), (SPEED, 40.0), (TTFT, 0.3), (TTFA, 0.3)], "aa/g/1", "ibm/g"),
        _record([(INPUT, 0.0), (SPEED, 39.5), (TTFT, 0.3), (TTFA, 0.3)], "aa/g/2", "ibm/g"),
        # 0.0 in every record: nothing listed, reported as stated
        _record([(INPUT, 0.0), (SPEED, 268.5), (TTFT, 0.2), (TTFA, 0.2)], "aa/c/1", "cohere/c"),
        _record([(INPUT, 0.0)], "aa/c/2", "cohere/c"),
        # another model id with the same price component is not evidence
        _record([(INPUT, 0.0)], "aa/x/1", "spacexai/x"),
        _record([(INPUT, 0.3)], "aa/x/0", "xai/x"),
    ]
    write_eee_datastore(tmp_path, [
        (CONFIG, f"{i}.json", json.dumps(r)) for i, r in enumerate(records)
    ])

    table, diagnostics = builders.build_aa_zero_price_table(tmp_path, "deadbeef")

    assert table["patches"] == {"aa/g/2": [INPUT]}
    assert table["priced"] == {"ibm/g": {INPUT: "aa/g/1"}}
    assert table["key"] == "model_info.id"
    assert diagnostics["zero_everywhere"] == {
        "cohere/c": {INPUT: {"measured": 1, "no_performance": 1}},
        "spacexai/x": {INPUT: {"no_performance": 1}},
    }
    assert builders.build_aa_zero_price_table(tmp_path, "deadbeef")[0] == table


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


def _fact_ids(tmp_path, records, *, enabled: bool) -> dict[str, tuple[str, str]]:
    import duckdb

    from eval_card_backend.canonicalise import stages, udfs

    root = tmp_path / ("ids_on" if enabled else "ids_off")
    write_eee_datastore(root, [
        (CONFIG, f"{i}.json", json.dumps(r)) for i, r in enumerate(records)
    ])
    table = eee_src.load_arrow_table(
        root, [CONFIG], hf_token=None, datafix_enabled=enabled,
        datafix_summary=datafix.DatafixSummary(),
    )
    con = duckdb.connect()
    con.create_function(
        "fact_id_udf", udfs.fact_id_py, ["VARCHAR", "INTEGER"], "VARCHAR",
        null_handling="special",
    )
    con.register("eee_raw_arrow", table)
    con.execute("CREATE TABLE eee_raw AS SELECT * FROM eee_raw_arrow")
    stages.stage_b_explode_evaluation_results(con)
    return {
        fact_id: (evaluation_id, metric_id)
        for fact_id, evaluation_id, metric_id in con.execute(
            "SELECT fact_id, evaluation_id, metric_config.metric_id FROM results_exploded"
        ).fetchall()
    }


def test_removing_a_result_renames_no_other_fact(tmp_path):
    # The kept benchmark score sits after the removed results, so without
    # its source index it would move from index 4 to 0 and take the id of
    # the removed price.
    records = [
        _record([(BLENDED, 0.0), (SPEED, 0.0), (TTFT, 0.0), (TTFA, 0.0), (GPQA, 0.41)], "aa/a/1"),
        _record([(INPUT, 0.0), (SPEED, 120.0), (TTFT, 0.3), (TTFA, 0.3)], "aa/b/1"),
    ]
    for record in records:
        for result in record["evaluation_results"]:
            del result["evaluation_result_id"]

    off = _fact_ids(tmp_path, records, enabled=False)
    on = _fact_ids(tmp_path, records, enabled=True)

    assert set(on) < set(off)
    assert all(off[fact_id] == named for fact_id, named in on.items())
    assert sorted(on.values()) == sorted([
        ("aa/a/1", GPQA),
        ("aa/b/1", INPUT), ("aa/b/1", SPEED), ("aa/b/1", TTFT), ("aa/b/1", TTFA),
    ])
