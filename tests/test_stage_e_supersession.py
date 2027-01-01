"""Stage E supersession: a later cron run of a source replaces what earlier
runs said for the same slot, and nothing else."""
from __future__ import annotations

import copy

import duckdb

from tests.test_canonicalise_e2e import _assert_dedup_by_config_sums_to_row_counts
from tests.test_stage_e_invariants import _counts, _record, _run, _snapshot_meta


def _cron(record: dict, run: str, *, date: str | None = None) -> dict:
    """Stamp a record the way the cron stamps what it publishes."""
    record["source_metadata"]["additional_details"] = {
        "type_of_addition": "cron",
        "cron_adapter": "minibench",
        "cron_run_date": date or run,
        "cron_run_url": f"https://github.com/evaleval/every_eval_ever/actions/runs/{run}",
    }
    return record


def _scrape(evaluation_id: str, retrieved: str, score: float, run: str, **kw) -> dict:
    return _cron(_record(evaluation_id, retrieved, score), run, **kw)


def _with_org(record: dict, org: str) -> dict:
    record["source_metadata"]["source_organization_name"] = org
    return record


def _with_model(record: dict, model_id: str) -> dict:
    record["model_info"]["id"] = model_id
    record["model_info"]["name"] = model_id.split("/")[1]
    return record


def _with_second_temperature(record: dict, score: float) -> dict:
    """Add a second result for the same slot at another temperature, the
    way a source lists two runs of one model side by side."""
    second = copy.deepcopy(record["evaluation_results"][0])
    second["score_details"]["score"] = score
    second["generation_config"]["generation_args"]["temperature"] = 0.7
    record["evaluation_results"].append(second)
    return record


def _scores(out_dir) -> list[tuple]:
    path = out_dir / "fact_results.parquet"
    return duckdb.connect().execute(
        f"SELECT model_raw, evaluation_id, score FROM read_parquet('{path}') "
        f"ORDER BY model_raw, evaluation_id, score"
    ).fetchall()


def test_a_changed_value_in_a_later_run_replaces_the_earlier_runs(
    tmp_path, monkeypatch,
):
    """The source showed 0.6152 in two runs, then corrected it to 0.5675.
    The first run spelled the reporter differently, so the content pass keeps
    all three; pooled, the median would still be the old value. Only the
    latest run's row survives."""
    out_dir = _run(tmp_path, monkeypatch, [
        ("minibench", "apr.json", _with_org(
            _scrape("mb/gpt-4o/1", "2026-04-07T00:00:00Z", 0.6152, "1"),
            "Minibench")),
        ("minibench", "aug.json", _with_org(
            _scrape("mb/gpt-4o/2", "2026-08-13T00:00:00Z", 0.6152, "2"),
            "Minibench Foundation")),
        ("minibench", "dec.json", _with_org(
            _scrape("mb/gpt-4o/3", "2026-12-19T00:00:00Z", 0.5675, "3"),
            "Minibench Foundation")),
    ])
    assert _scores(out_dir) == [("openai/gpt-4o", "mb/gpt-4o/3", 0.5675)]

    snap = _snapshot_meta(out_dir)
    _assert_dedup_by_config_sums_to_row_counts(snap)
    assert snap["dedup_by_config"] == {"minibench": _counts(3, 3, 3, 1)}
    assert snap["row_counts"]["dropped_rows_superseded"] == 2

    view = out_dir / "eval_results_view.parquet"
    shown = duckdb.connect().execute(
        f"SELECT score FROM read_parquet('{view}')"
    ).fetchall()
    assert shown == [(0.5675,)]


def test_rows_one_run_lists_side_by_side_all_stay(tmp_path, monkeypatch):
    """The latest run lists the model twice, at two temperatures. Both are
    what the source says now, so both stay and still pool; the earlier run
    is replaced."""
    out_dir = _run(tmp_path, monkeypatch, [
        ("minibench", "old.json",
         _scrape("mb/gpt-4o/1", "2026-04-07T00:00:00Z", 0.5, "1")),
        ("minibench", "new.json", _with_second_temperature(
            _scrape("mb/gpt-4o/2", "2026-05-07T00:00:00Z", 0.6, "2"), 0.8)),
    ])
    assert _scores(out_dir) == [
        ("openai/gpt-4o", "mb/gpt-4o/2", 0.6),
        ("openai/gpt-4o", "mb/gpt-4o/2", 0.8),
    ]
    assert _snapshot_meta(out_dir)["row_counts"]["dropped_rows_superseded"] == 1


def test_a_slot_a_run_states_through_two_records_is_left_alone(
    tmp_path, monkeypatch,
):
    """One run published two records for the slot. The cron republishes only
    records whose content changed, so a later run that restates one of them
    says nothing about the other: no row of the slot is superseded."""
    out_dir = _run(tmp_path, monkeypatch, [
        ("minibench", "a.json",
         _scrape("mb/gpt-4o/a1", "2026-04-07T00:00:00Z", 0.5, "1")),
        ("minibench", "b.json",
         _scrape("mb/gpt-4o/b1", "2026-04-07T00:00:01Z", 0.7, "1")),
        ("minibench", "a2.json",
         _scrape("mb/gpt-4o/a2", "2026-05-07T00:00:00Z", 0.55, "2")),
    ])
    assert [s for _, _, s in _scores(out_dir)] == [0.5, 0.55, 0.7]
    assert _snapshot_meta(out_dir)["row_counts"]["dropped_rows_superseded"] == 0


def test_an_upload_outside_the_cron_never_supersedes(tmp_path, monkeypatch):
    """A record a contributor uploads by hand is one more report, not a new
    state of the leaderboard, so the earlier cron row stays beside it."""
    out_dir = _run(tmp_path, monkeypatch, [
        ("minibench", "cron.json",
         _scrape("mb/gpt-4o/1", "2026-04-07T00:00:00Z", 0.5, "1")),
        ("minibench", "manual.json",
         _record("mb/gpt-4o/manual", "2026-05-07T00:00:00Z", 0.9)),
    ])
    assert [s for _, _, s in _scores(out_dir)] == [0.5, 0.9]
    assert _snapshot_meta(out_dir)["row_counts"]["dropped_rows_superseded"] == 0


def test_an_older_upload_gives_way_to_a_later_cron_run(tmp_path, monkeypatch):
    """A backfill uploaded before the source was scheduled is an earlier
    statement of the same leaderboard; the first cron run replaces it."""
    out_dir = _run(tmp_path, monkeypatch, [
        ("minibench", "backfill.json",
         _record("mb/gpt-4o/backfill", "2026-04-07T00:00:00Z", 0.4)),
        ("minibench", "cron.json",
         _scrape("mb/gpt-4o/1", "2026-05-07T00:00:00Z", 0.5, "1")),
    ])
    assert [s for _, _, s in _scores(out_dir)] == [0.5]
    assert _snapshot_meta(out_dir)["row_counts"]["dropped_rows_superseded"] == 1


def test_a_slot_no_later_run_states_is_kept(tmp_path, monkeypatch):
    """The later run restates one model and not the other. Only the restated
    slot is replaced. The missing model may be withdrawn or merely unchanged
    (the cron skips unchanged records), so its row stays."""
    out_dir = _run(tmp_path, monkeypatch, [
        ("minibench", "a1.json",
         _scrape("mb/gpt-4o/1", "2026-04-07T00:00:00Z", 0.5, "1")),
        ("minibench", "b1.json", _with_model(
            _scrape("mb/gpt-4o-mini/1", "2026-04-07T00:00:00Z", 0.3, "1"),
            "openai/gpt-4o-mini")),
        ("minibench", "a2.json",
         _scrape("mb/gpt-4o/2", "2026-05-07T00:00:00Z", 0.6, "2")),
    ])
    assert _scores(out_dir) == [
        ("openai/gpt-4o", "mb/gpt-4o/2", 0.6),
        ("openai/gpt-4o-mini", "mb/gpt-4o-mini/1", 0.3),
    ]


def test_runs_without_a_url_are_told_apart_by_date(tmp_path, monkeypatch):
    """An adapter run outside GitHub Actions stamps no URL; its adapter and
    run date still name the run."""
    def no_url(record: dict) -> dict:
        del record["source_metadata"]["additional_details"]["cron_run_url"]
        return record

    out_dir = _run(tmp_path, monkeypatch, [
        ("minibench", "old.json", no_url(_scrape(
            "mb/gpt-4o/1", "2026-04-07T00:00:00Z", 0.5, "1", date="2026-04-07"))),
        ("minibench", "new.json", no_url(_scrape(
            "mb/gpt-4o/2", "2026-05-07T00:00:00Z", 0.6, "2", date="2026-05-07"))),
    ])
    assert [s for _, _, s in _scores(out_dir)] == [0.6]
