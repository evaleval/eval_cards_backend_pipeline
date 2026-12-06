"""The 0.0 placeholders Artificial Analysis served for missing values.

The fixtures follow the shape the `artificial_analysis` cron adapter
writes: benchmark scores first, then prices, then the three median
performance fields.
"""
from __future__ import annotations

import copy
import gzip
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


OLD = "https://artificialanalysis.ai/api/v2/data/llms/models"
NEW = "https://artificialanalysis.ai/api/v2/language/models/free"


def _record(
    scores: list[tuple[str, float]], evaluation_id: str = "aa/m/1", model_id: str = "acme/model",
    *, day: str = "2026-09-19", endpoint: str = OLD, uuid: str = "00000000-0000-0000-0000-000000000001",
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
            "additional_details": {
                "cron_adapter": "artificial_analysis", "cron_run_date": day, "api_endpoint": endpoint,
            },
        },
        "model_info": {
            "name": "Model", "id": model_id,
            "additional_details": {"raw_model_id": uuid, "raw_model_slug": model_id.split("/")[-1]},
        },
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


def _fix(patches: dict[str, dict[str, str]], model_id: str = "acme/model"
         ) -> aa_zero_placeholders.AaZeroPlaceholders:
    return aa_zero_placeholders.AaZeroPlaceholders({
        "source": {"revision": "deadbeef"},
        "patches": {e: {"model_id": model_id, "prices": p} for e, p in patches.items()},
        "_table_sha256": "x",
    })


def test_zero_performance_goes_and_an_unlisted_zero_price_stays():
    """A record that measured nothing still states its prices: whether a 0.0
    price was the source's own is for the table to say."""
    record = _record([
        (GPQA, 0.41), (BLENDED, 0.0), (INPUT, 0.0), (OUTPUT, 0.3),
        (SPEED, 0.0), (TTFT, 0.0), (TTFA, 0.0),
    ])
    before = copy.deepcopy(record)

    patched, events, counters = _fix({}).apply(record)

    assert record == before
    assert _metrics(patched) == [(GPQA, 0.41), (BLENDED, 0.0), (INPUT, 0.0), (OUTPUT, 0.3)]
    assert sorted((e.pointer, e.old, e.new, e.evidence) for e in events) == [
        (f"/evaluation_results/{i}", 0.0, None, "performance_zero") for i in range(4, 7)
    ]
    assert counters == {
        f"{FIX_ID}:removed:performance_zero": 3, f"{FIX_ID}:kept_zero_price": 2,
    }


def test_a_listed_zero_price_goes_even_next_to_measured_speed():
    record = _record([
        (BLENDED, 0.0), (INPUT, 0.0), (OUTPUT, 0.0),
        (SPEED, 39.5), (TTFT, 0.4), (TTFA, 0.4),
    ])
    fix = _fix({"aa/m/1": {BLENDED: "provider_charges", INPUT: "provider_charges",
                           OUTPUT: "site_shows_no_zero"}})

    patched, events, counters = fix.apply(record)

    assert _metrics(patched) == [(SPEED, 39.5), (TTFT, 0.4), (TTFA, 0.4)]
    assert counters == {
        f"{FIX_ID}:removed:price_zero_provider_charges": 2,
        f"{FIX_ID}:removed:price_zero_site_shows_no_zero": 1,
    }


def test_a_listed_evaluation_id_of_another_model_keeps_its_zero_price():
    record = _record([(INPUT, 0.0), (SPEED, 40.0), (TTFT, 0.3), (TTFA, 0.3)])

    patched, events, counters = _fix(
        {"aa/m/1": {INPUT: "site_shows_no_zero"}}, model_id="acme/other"
    ).apply(record)

    assert patched is None and events == []
    assert counters == {f"{FIX_ID}:kept_zero_price": 1}


def test_a_listed_price_that_is_no_longer_zero_is_kept_and_counted_stale():
    record = _record([(INPUT, 0.15), (SPEED, 40.0), (TTFT, 0.3), (TTFA, 0.3)])

    patched, events, counters = _fix({"aa/m/1": {INPUT: "site_shows_no_zero"}}).apply(record)

    assert patched is None and events == []
    assert counters == {f"{FIX_ID}:stale": 1}


def test_a_lone_zero_performance_field_is_removed_and_its_prices_are_not():
    record = _record([(INPUT, 0.0), (SPEED, 0.0), (TTFT, 0.4), (TTFA, 0.4)])

    patched, _, counters = _fix({}).apply(record)

    assert _metrics(patched) == [(INPUT, 0.0), (TTFT, 0.4), (TTFA, 0.4)]
    assert counters == {
        f"{FIX_ID}:removed:performance_zero": 1, f"{FIX_ID}:kept_zero_price": 1,
    }


def _site(tmp_path, captures: dict[str, dict[str, tuple[str, float | None]]],
          host_rows: dict[str, list[tuple[str, float]]] | None = None):
    """Saved site pages, one per day: uuid -> (slug, input price), plus the
    host rows a page embeds: day -> [(model uuid, input price)]."""
    pages = tmp_path / "site"
    pages.mkdir()
    manifest = []
    for day, models in captures.items():
        body = "".join(
            json.dumps({"id": uuid, "slug": slug, "deprecated": False, "price1mInputTokens": price},
                       separators=(",", ":"))
            for uuid, (slug, price) in models.items()
        ) + "".join(
            json.dumps({"id": _uuid(100 + i), "deleted": False, "host_id": _uuid(200),
                        "model_id": model, "price_1m_input_tokens": price},
                       separators=(",", ":"))
            for i, (model, price) in enumerate((host_rows or {}).get(day, []))
        )
        name = f"{day}.html.gz"
        (pages / name).write_bytes(gzip.compress(f"<html>{body}</html>".encode()))
        manifest.append({"file": name, "captured_at": f"{day}T12:00:00Z", "url": f"https://example.org/{day}"})
    (pages / "captures.json").write_text(json.dumps(manifest))
    return builders.read_aa_site_captures(pages)


def _uuid(n: int) -> str:
    return f"00000000-0000-0000-0000-{n:012d}"


def test_the_table_lists_the_zero_prices_the_site_shows_were_not_zero(tmp_path):
    empty, priced, free, renamed, late, hosted, unhosted = (_uuid(n) for n in range(1, 8))
    captures = _site(tmp_path, {
        # Before the site shows a missing price: a 0 says nothing, but the
        # host rows show which models anyone offered.
        "2026-04-11": {empty: ("e", 0), hosted: ("h", 0), unhosted: ("u", 0)},
        "2026-06-30": {empty: ("e", 0)},
        "2026-08-01": {empty: ("e", None), priced: ("p", 0.3), free: ("f", 0), renamed: ("r", None)},
        "2026-08-20": {empty: ("e", None), priced: ("p", None), free: ("f", 0),
                       _uuid(9): ("r", None), late: ("l", None)},
    }, host_rows={"2026-04-11": [(hosted, 0), (free, 0.1)]})

    def zero(eid, mid, uuid, day="2026-08-10", endpoint=OLD):
        return _record([(INPUT, 0.0), (SPEED, 0.0), (TTFT, 0.0), (TTFA, 0.0)], eid, mid,
                       day=day, endpoint=endpoint, uuid=uuid)

    records = [
        zero("aa/e/1", "acme/e", empty),          # empty on both sides: listed
        zero("aa/p/1", "acme/p", priced),         # priced, then empty: listed
        zero("aa/f/1", "acme/f", free),           # the site states 0: kept
        zero("aa/r/1", "acme/r", renamed),        # found by slug after a new uuid: listed
        zero("aa/l/1", "acme/l", late),           # no capture before the record: kept
        zero("aa/u/0", "acme/u", unhosted, day="2026-04-11"),  # listed with no host that day: listed
        zero("aa/h/0", "acme/h", hosted, day="2026-04-11"),    # a host row states 0: kept
        zero("aa/e/0", "acme/e", empty, day="2026-06-09"),     # before 07-24, no host list that day: kept
        zero("aa/l/0", "acme/l", late, day="2026-04-11"),      # not on the page that day: kept
        zero("aa/e/2", "acme/e", empty, endpoint=NEW),      # current endpoint: kept
    ]
    write_eee_datastore(tmp_path / "eee", [
        (CONFIG, f"{i}.json", json.dumps(r)) for i, r in enumerate(records)
    ])

    table, diagnostics = builders.build_aa_zero_price_table(tmp_path / "eee", "deadbeef", captures)

    assert table["patches"] == {
        "aa/e/1": {"model_id": "acme/e", "prices": {INPUT: "site_shows_no_zero"}},
        "aa/p/1": {"model_id": "acme/p", "prices": {INPUT: "site_shows_no_zero"}},
        "aa/r/1": {"model_id": "acme/r", "prices": {INPUT: "site_shows_no_zero"}},
        "aa/u/0": {"model_id": "acme/u", "prices": {INPUT: "site_lists_no_host"}},
    }
    assert [c["day"] for c in table["site_captures"]] == [
        "2026-04-11", "2026-06-30", "2026-08-01", "2026-08-20",
    ]
    assert diagnostics["kept_zero_prices"] == {
        "current_endpoint": 1, "dated_before_the_site_shows_missing": 3,
        "no_capture_on_both_sides": 1, "site_shows_zero": 1,
    }
    assert builders.build_aa_zero_price_table(tmp_path / "eee", "deadbeef", captures)[0] == table

    # The next refresh adds current-endpoint records only: a positive price
    # and a 0.0 for models listed above. The listed results do not change and
    # the new 0.0 is kept.
    refreshed = records + [
        _record([(INPUT, 0.2)], "aa/e/3", "acme/e", day="2026-12-06", endpoint=NEW, uuid=empty),
        _record([(INPUT, 0.0)], "aa/p/3", "acme/p", day="2026-12-06", endpoint=NEW, uuid=priced),
    ]
    write_eee_datastore(tmp_path / "eee_next", [
        (CONFIG, f"{i}.json", json.dumps(r)) for i, r in enumerate(refreshed)
    ])
    next_table, next_diagnostics = builders.build_aa_zero_price_table(
        tmp_path / "eee_next", "deadbeef", captures
    )
    assert next_table == table
    assert next_diagnostics["kept_zero_prices"]["current_endpoint"] == 2


def test_the_table_lists_an_old_endpoint_zero_price_a_provider_charges_for(tmp_path):
    """A current-endpoint 0.0 is the source's own statement, so a provider's
    price does not list it."""
    phi = "9f873c2f-2c2d-4ccb-9e1b-71bf61b052be"
    records = [
        _record([(INPUT, 0.0), (SPEED, 45.0), (TTFT, 0.3), (TTFA, 0.3)], "aa/phi/1",
                "azure/phi-4-mini", day="2026-04-11", uuid=phi),
        _record([(INPUT, 0.0)], "aa/phi/2", "azure/phi-4-mini",
                day="2026-11-28", endpoint=NEW, uuid=phi),
    ]
    write_eee_datastore(tmp_path / "eee", [
        (CONFIG, f"{i}.json", json.dumps(r)) for i, r in enumerate(records)
    ])

    table, diagnostics = builders.build_aa_zero_price_table(tmp_path / "eee", "deadbeef", [])

    assert table["patches"] == {
        "aa/phi/1": {"model_id": "azure/phi-4-mini", "prices": {INPUT: "provider_charges"}},
    }
    assert diagnostics["kept_zero_prices"] == {"current_endpoint": 1}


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
        _result(INPUT, 0.0),
        {**_result(GPQA, 0.41), "score_details": {"score": 0.41, "details": {"note": "kept"}}},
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
        ("aa/a/1", GPQA), ("aa/a/1", INPUT),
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
        ("aa/a/1", BLENDED), ("aa/a/1", GPQA),
        ("aa/b/1", INPUT), ("aa/b/1", SPEED), ("aa/b/1", TTFT), ("aa/b/1", TTFA),
    ])
