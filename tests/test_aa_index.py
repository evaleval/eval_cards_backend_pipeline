from datetime import datetime, timezone

import duckdb

from eval_card_backend.canonicalise import aa_index as aa, sidecars, stages


def epoch(day):
    return str(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def test_source_version_is_scoped_to_index_and_beats_archive_dates():
    db = duckdb.connect()
    db.execute("""
        CREATE TABLE results_resolved (
            source_config VARCHAR, benchmark_id VARCHAR, metric_qualifier VARCHAR,
            retrieved_timestamp VARCHAR, source_metadata STRUCT(additional_details MAP(VARCHAR,VARCHAR))
        )
    """)
    for source, bench, tag in [
        (aa.SOURCE, aa.INDEX, "v5.0.2"), (aa.SOURCE, aa.INDEX, None),
        (aa.SOURCE, "gpqa", "5"), ("paperswithcode", aa.INDEX, None),
    ]:
        db.execute("INSERT INTO results_resolved VALUES (?, ?, NULL, ?, ?)", [
            source, bench, epoch("2026-10-27"),
            {"additional_details": {"api_intelligence_index_version": tag}},
        ])
    aa.qualify_scores(db)
    rows = db.execute("SELECT metric_qualifier FROM results_resolved ORDER BY rowid").fetchall()
    assert rows == [("AA v5.0.2",), ("AA v4.3",), (None,), (aa.UNKNOWN,)]


def test_version_windows_do_not_extend_into_new_scrapes():
    for day, expected in [
        ("2026-09-04", "AA v4.1.1"), ("2026-09-05", "AA v4.2"),
        ("2026-09-07", "AA v4.2"), ("2026-09-08", "AA v4.3"),
        ("2026-10-28", "AA v5"), ("2026-11-05", aa.UNKNOWN),
    ]:
        assert aa.version_label(None, epoch(day)) == expected
    assert aa.version_label("n/a", epoch("2026-10-27")) == aa.UNKNOWN
    assert aa.version_label(None, None) == aa.UNKNOWN


def test_versions_remain_distinct_and_newest_is_primary_across_views():
    keys = ["score::AA v5.9", "score::AA v5.10", "score::AA version unknown"]
    metrics = [dict(key=k, models_count=n) for k, n in zip(keys, [150, 10, 300])]
    assert sidecars._pick_primary_metric_key(metrics) == keys[1]
    order = stages._page_metric_order_sql(
        base_metric="'score'", preferred_metric="'score'", metadata="NULL",
        models="n", rows="n", metric="k",
    )
    assert duckdb.sql(f"""
        SELECT k FROM (VALUES ('{keys[0]}', 150), ('{keys[1]}', 10), ('{keys[2]}', 300))
        AS m(k, n) ORDER BY {order}
    """).fetchone()[0] == keys[1]
    rows = {(aa.SOURCE, aa.INDEX): [(k, k, ["AA"]) for k in keys]}
    splits = sidecars._hierarchy_composite_slices(aa.SOURCE, aa.INDEX, [], rows, {})
    assert {s["key"]: s["metrics"][0]["key"] for s in splits} == {
        "AA v5.9": keys[0], "AA v5.10": keys[1], "AA version unknown": keys[2],
    }
