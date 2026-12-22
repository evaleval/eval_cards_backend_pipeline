"""Stage J — collection_context.json.

The sidecar pre-joins a curated collection's own published cells (its
no-feedback pick plus an assisted companion) with every other EEE measurement
of the same model on the same benchmark. Everything here is hand-built on a
bare DuckDB connection: the sidecar reads six tables and a curated YAML, which
is a far smaller surface than a pipeline run.

Fixture shape (one benchmark, `minibench`, official_task_count = 10):

  collection `test-study`   dated model ids, four protocol conditions on
                            model-a and four on model-b
  composite  `board`        a leaderboard, undated model ids, percent-scaled
                            scores over two harvests, scaffolds recorded
  composite  `aggregator`   a scaffold-less aggregator on a raw metric that
                            folds into the canonical one
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import duckdb
import pytest

from eval_card_backend.canonicalise import sidecars


COLLECTION = "test-study"
BENCHMARK = "minibench"
CONFIG = "minibench"
METRIC = "accuracy"
MAINTAINER_ORG = "bench-maintainer"
AGGREGATOR_ORG = "aggregator-org"
EXCLUDED_ORG = sorted(sidecars._CONTEXT_EXCLUDED_ORGS)[0]
OFFICIAL_TASK_COUNT = 10
SNAPSHOT = {"snapshot_id": "2026-04-30T00:00:00Z"}

MODEL_A_RAW = "vendor/model-a-20260101"     # dated, as the collection ships it
MODEL_B_RAW = "vendor/model-b-20260101"
MODEL_A_KEY = "vendor/model-a"              # undated, as the board ships it
MODEL_B_KEY = "vendor/model-b"

CURRENT_HARVEST = "200000.5"   # 1970-01-03
STALE_HARVEST = "1000.5"       # 1970-01-01


def _cond(feedback: str, variant: str) -> str:
    return json.dumps(
        {"feedback": feedback, "variant": variant},
        sort_keys=True, separators=(",", ":"),
    )


A_FULL = _cond("none", "full")
A_NARROW = _cond("none", "narrow")
A_UNKNOWN = _cond("unknown", "zz-most-trajectories")
A_FEEDBACK = _cond("answer_feedback", "zz-most-trajectories")
B1 = _cond("none", "a")
B2 = _cond("none", "b")
B3 = _cond("none", "c")
B4 = _cond("none", "d")

# (model_raw, protocol_condition, n_tasks, n_correct, extra trajectories on
# task 0). Extra trajectories move the tie-break without moving the task mean.
CONDITIONS = [
    (MODEL_A_RAW, A_FULL, 10, 6, 0),
    (MODEL_A_RAW, A_NARROW, 5, 4, 0),
    (MODEL_A_RAW, A_UNKNOWN, 10, 9, 10),
    (MODEL_A_RAW, A_FEEDBACK, 10, 8, 10),
    (MODEL_B_RAW, B1, 10, 5, 0),
    (MODEL_B_RAW, B2, 10, 7, 0),
    (MODEL_B_RAW, B3, 10, 4, 2),
    (MODEL_B_RAW, B4, 10, 3, 2),
]

AGG_KEY = {MODEL_A_RAW: MODEL_A_KEY, MODEL_B_RAW: MODEL_B_KEY}

# (model_aggregation_key, scaffold, published percent, harvest)
EXTERNAL = [
    (MODEL_A_KEY, "Alpha", 55.0, CURRENT_HARVEST),
    (MODEL_A_KEY, "Beta", 70.0, CURRENT_HARVEST),
    (MODEL_A_KEY, "Gamma", 61.0, STALE_HARVEST),      # delisted since
    (MODEL_B_KEY, "Alpha", 30.0, CURRENT_HARVEST),
    (MODEL_B_KEY, "Delta", 44.0, CURRENT_HARVEST),
]

# Scaffold-less aggregator rows: (model_aggregation_key, percent, harvest).
# model-a's 55.0 restates the board's Alpha entry; model-b's is its own point.
AGGREGATED = [
    (MODEL_A_KEY, 55.0, CURRENT_HARVEST),
    (MODEL_B_KEY, 38.0, CURRENT_HARVEST),
]


def _trajectory_rows(conditions=CONDITIONS, partial_credit=()):
    """One trajectory per task, plus `extra` duplicates of task 0. Scores are
    0/1 unless the (model, condition) is in `partial_credit`, where correct
    tasks score 0.5. The latter pins that source-specific score semantics are
    not rejected merely because `is_correct` has a different meaning."""
    rows = []
    for model_raw, condition, n_tasks, n_correct, extra in conditions:
        hit = 0.5 if (model_raw, condition) in partial_credit else 1.0
        for i in range(n_tasks):
            rows.append((model_raw, condition, f"t{i}",
                         hit if i < n_correct else 0.0, i < n_correct))
        for j in range(extra):
            rows.append((model_raw, condition, "t0",
                         hit if n_correct else 0.0, bool(n_correct)))
    return rows


def _published_score(rows, model_raw, condition) -> float:
    by_task: dict[str, list[float]] = {}
    for m, c, task, score, _ in rows:
        if m == model_raw and c == condition:
            by_task.setdefault(task, []).append(score)
    means = [sum(v) / len(v) for v in by_task.values()]
    return sum(means) / len(means)


def _build_con(
    *,
    conditions=CONDITIONS,
    external=EXTERNAL,
    aggregated=AGGREGATED,
    partial_credit=(),
    score_overrides: dict[tuple[str, str], float] | None = None,
    registry_metadata: str | None = None,
    maintainer_org: str = MAINTAINER_ORG,
    aggregator_org: str = AGGREGATOR_ORG,
):
    con = duckdb.connect()
    traj = _trajectory_rows(conditions, partial_credit)

    con.execute(
        "CREATE TABLE collection_trajectories_raw ("
        "collection_id VARCHAR, benchmark_raw VARCHAR, model_raw VARCHAR, "
        "task_id VARCHAR, protocol_condition VARCHAR, trajectory_idx INTEGER, "
        "score DOUBLE, is_correct BOOLEAN)"
    )
    for idx, (model_raw, condition, task, score, correct) in enumerate(traj):
        con.execute(
            "INSERT INTO collection_trajectories_raw VALUES (?,?,?,?,?,?,?,?)",
            [COLLECTION, CONFIG, model_raw, task, condition, idx, score, correct],
        )

    con.execute(
        "CREATE TABLE fact_results ("
        "collection_id VARCHAR, composite_slug VARCHAR, source_config VARCHAR, "
        "benchmark_key VARCHAR, metric_key VARCHAR, metric_key_effective VARCHAR, "
        "metric_kind VARCHAR, "
        "model_aggregation_key VARCHAR, model_raw VARCHAR, score DOUBLE, "
        "score_canonical DOUBLE, "
        "score_se DOUBLE, score_se_canonical DOUBLE, retrieved_timestamp VARCHAR, "
        "evaluation_timestamp VARCHAR, agent_scaffold_raw VARCHAR, "
        "org_id VARCHAR, protocol_condition VARCHAR, "
        # The context builder reads external points through the Stage J
        # headline map; every synthetic row here is a headline row.
        "fact_id VARCHAR AS (COALESCE(composite_slug, '') || '|' "
        "|| COALESCE(model_raw, '') || '|' "
        "|| COALESCE(agent_scaffold_raw, '') || '|' "
        "|| COALESCE(protocol_condition, '') || '|' "
        "|| COALESCE(CAST(score AS VARCHAR), '')))"
    )
    con.execute(
        "CREATE VIEW fact_headline AS "
        "SELECT fact_id, TRUE AS is_headline FROM fact_results"
    )
    overrides = score_overrides or {}
    for model_raw, condition, *_ in conditions:
        score = overrides.get(
            (model_raw, condition), _published_score(traj, model_raw, condition)
        )
        con.execute(
            "INSERT INTO fact_results VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [COLLECTION, COLLECTION, CONFIG, BENCHMARK, METRIC, METRIC,
             "accuracy", AGG_KEY[model_raw], model_raw, score, score, 0.04,
             0.04, "3000.0", "2026-03-01", None, "study-org", condition],
        )
    for model_key, scaffold, score, harvest in external:
        con.execute(
            "INSERT INTO fact_results VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [None, "board", "board", BENCHMARK, METRIC, METRIC, "accuracy",
             model_key, model_key, score, score / 100.0, 2.5, 0.025, harvest,
             "2026-02-01", scaffold, maintainer_org, None],
        )
    # An aggregator reporting a raw metric that folds into the canonical one,
    # with no scaffold provenance: matched on metric_key_effective.
    for model_key, score, harvest in aggregated:
        con.execute(
            "INSERT INTO fact_results VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [None, "aggregator", "aggregator", BENCHMARK, "raw-score", METRIC,
             "accuracy", model_key, model_key, score, score / 100.0, None,
             None, harvest, None, None, aggregator_org, None],
        )

    # eval_results_view: one row per protocol point the sidecar has to find
    # its verbatim protocol_condition in, plus the board's group classification.
    con.execute(
        "CREATE TABLE eval_results_view ("
        "composite_slug VARCHAR, benchmark_id VARCHAR, metric_id VARCHAR, "
        "metric_id_effective VARCHAR, "
        "model_key VARCHAR, protocol_condition VARCHAR, "
        "scale_conversion VARCHAR, is_headline BOOLEAN)"
    )
    for model_raw, condition, *_ in conditions:
        con.execute(
            "INSERT INTO eval_results_view VALUES (?,?,?,?,?,?,?,?)",
            [COLLECTION, BENCHMARK, METRIC, METRIC, AGG_KEY[model_raw],
             condition, "none", True],
        )
    for model_key in sorted({e[0] for e in external}):
        con.execute(
            "INSERT INTO eval_results_view VALUES (?,?,?,?,?,?,?,?)",
            ["board", BENCHMARK, METRIC, METRIC, model_key, None, "div100",
             True],
        )
    # The aggregator keeps its raw id in the view and folds to the canonical
    # one, exactly as llm-stats does in the warehouse.
    for model_key in sorted({a[0] for a in aggregated}):
        con.execute(
            "INSERT INTO eval_results_view VALUES (?,?,?,?,?,?,?,?)",
            ["aggregator", BENCHMARK, "raw-score", METRIC, model_key, None,
             "div100", True],
        )
    # A second metric on the board, carrying a DIFFERENT scale conversion.
    # Scale resolution must stay scoped to the metric under test.
    for model_key in sorted({e[0] for e in external}):
        con.execute(
            "INSERT INTO eval_results_view VALUES (?,?,?,?,?,?,?,?)",
            ["board", BENCHMARK, "calibration-error", "calibration-error",
             model_key, None, "none", True],
        )
    # A LOSING condition on the board's metric under test: a non-headline row
    # whose conversion class differs from the headline rows'. The scale gate
    # must ignore it — the points it guards are headline-only.
    for model_key in sorted({e[0] for e in external}):
        con.execute(
            "INSERT INTO eval_results_view VALUES (?,?,?,?,?,?,?,?)",
            ["board", BENCHMARK, METRIC, METRIC, model_key, None, "none",
             False],
        )

    if registry_metadata is None:
        registry_metadata = json.dumps({
            "official_task_count": OFFICIAL_TASK_COUNT,
            "maintainer_org_id": MAINTAINER_ORG,
        })
    con.execute(
        "CREATE TABLE benchmarks AS SELECT ? AS benchmark_id, "
        "? AS composite_slug, TRY_CAST(? AS JSON) AS registry_metadata",
        [BENCHMARK, COLLECTION, registry_metadata],
    )
    con.execute(
        "CREATE TABLE benchmark_catalog AS "
        "SELECT ? AS id, ? AS preferred_metric_id", [BENCHMARK, METRIC]
    )
    con.execute(
        "CREATE TABLE canonical_metrics AS SELECT ? AS id, "
        "CAST(NULL AS VARCHAR) AS metric_kind, CAST(0 AS DOUBLE) AS min_score, "
        "CAST(1 AS DOUBLE) AS max_score, FALSE AS lower_is_better", [METRIC]
    )
    con.execute(
        "CREATE TABLE models_view AS "
        "SELECT ? AS model_key, 'Model A' AS model_name "
        "UNION ALL SELECT ?, 'Model B'", [MODEL_A_KEY, MODEL_B_KEY]
    )
    con.execute(
        "CREATE TABLE composites AS "
        "SELECT 'board' AS composite_slug, 'The Board' AS composite_display_name "
        "UNION ALL SELECT 'aggregator', 'The Aggregator' "
        "UNION ALL SELECT ?, 'Test Study'", [COLLECTION]
    )
    return con


def _write_curated(tmp_path: Path, monkeypatch, *, has_trajectories=True,
                   aggregate="task_mean_score") -> None:
    path = tmp_path / "curated.yaml"
    path.write_text(
        f"{COLLECTION}:\n"
        f"  display_name: Test Study\n"
        f"  curated: true\n"
        f"  has_trajectories: {'true' if has_trajectories else 'false'}\n"
        f"  score_semantics:\n"
        f"    {CONFIG}: {{metric: accuracy, aggregate: {aggregate}}}\n"
    )
    monkeypatch.setenv("COLLECTIONS_CURATED_PATH", str(path))


def _write(con, tmp_path: Path, name: str = "out"):
    out = tmp_path / name
    out.mkdir(parents=True, exist_ok=True)
    return sidecars.write_collection_context(con, out, SNAPSHOT), out


def _entry(path: Path) -> dict:
    return json.loads(path.read_text())[COLLECTION][BENCHMARK]


# ---------------------------------------------------------------------------
# happy path
# ---------------------------------------------------------------------------


def test_a_losing_condition_with_another_class_does_not_drop_the_source(
    tmp_path, monkeypatch
):
    """The board publishes its metric under two conditions with different
    conversion classes; only one is headline. The gate reads headline rows
    only, so the board's points still reach the payload — gathering every
    view row would read as inconsistent and delete the whole source."""
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    classes = con.execute(
        """
        SELECT DISTINCT scale_conversion, is_headline
        FROM eval_results_view
        WHERE composite_slug = 'board' AND metric_id_effective = ?
        ORDER BY 1
        """,
        [METRIC],
    ).fetchall()
    assert classes == [("div100", True), ("none", False)]

    entry = _entry(_write(con, tmp_path)[0])
    assert {s["id"] for s in entry["context_sources"]} == {"aggregator", "board"}
    assert any(p["source"] == "The Board"
               for p in entry["models"][MODEL_A_KEY]["external"])


def test_external_se_comes_from_the_row_not_a_source_multiplier(
    tmp_path, monkeypatch
):
    """Canonical uncertainty is a per-row Stage D output. The sidecar reports
    `score_se_canonical` verbatim rather than re-deriving it from one
    source-wide factor, which would misconvert a mixed-class source."""
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    con.execute(
        "UPDATE fact_results SET score_se_canonical = 0.0123 "
        "WHERE composite_slug = 'board' AND agent_scaffold_raw = 'Beta'"
    )
    entry = _entry(_write(con, tmp_path)[0])
    beta = next(p for p in entry["models"][MODEL_A_KEY]["external"]
                if p["scaffold"] == "Beta")
    assert beta["score_se"] == 0.0123


def test_context_sidecar_shape(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    path, _ = _write(_build_con(), tmp_path)
    assert path is not None
    entry = _entry(path)

    assert entry["harvested_at"] == SNAPSHOT["snapshot_id"]
    assert entry["metric_id"] == METRIC
    assert set(entry) == {
        "harvested_at", "metric_id", "official_task_count", "context_sources",
        "context_source_display", "models_without_context",
        "models_without_assisted", "models",
    }
    assert entry["official_task_count"] == OFFICIAL_TASK_COUNT
    # The source set is every composite reporting the benchmark, not just the
    # maintainer's; display names ride along so the caption needs no join.
    assert entry["context_sources"] == [
        {"id": "aggregator", "display_name": "The Aggregator"},
        {"id": "board", "display_name": "The Board"},
    ]
    assert entry["context_source_display"] == "The Aggregator, The Board"
    assert entry["models_without_context"] == []
    assert sorted(entry["models"]) == [MODEL_A_KEY, MODEL_B_KEY]

    model_a = entry["models"][MODEL_A_KEY]
    assert model_a["display_name"] == "Model A"
    assert model_a["n_tasks"] == 10
    assert model_a["score_se"] == 0.04
    # one attempt per task, except task 0 in the unknown-feedback arm which
    # isn't the chosen condition
    assert (model_a["attempts_min"], model_a["attempts_max"]) == (1, 1)
    assert not any(key.startswith("band") for key in model_a)
    # external values are converted per each source's Stage J classification
    # (div100) and ordered score-desc; Gamma is a delisted board entry that
    # survives as a dated measurement, and the aggregator's 0.55 restatement of
    # Alpha is dropped as a re-report.
    assert [(p["scaffold"], p["score"]) for p in model_a["external"]] == [
        ("Beta", 0.7), ("Gamma", 0.61), ("Alpha", 0.55),
    ]
    assert model_a["external"][0]["run_date"] == "2026-02-01"
    assert model_a["external"][0]["score_se"] == 0.025
    assert model_a["external"][0]["source"] == "The Board"
    assert model_a["external"][0]["retrieved_at"] == "1970-01-03"

    # model-b keeps its own aggregator point: no scaffold, sourced, no SE
    unlabelled = [
        p for p in entry["models"][MODEL_B_KEY]["external"] if p["scaffold"] is None
    ]
    assert unlabelled == [{
        "scaffold": None, "source": "The Aggregator", "score": 0.38,
        "score_se": None, "run_date": None, "retrieved_at": "1970-01-03",
    }]


def test_assisted_companion_and_its_absence_are_both_reported(
    tmp_path, monkeypatch
):
    _write_curated(tmp_path, monkeypatch)
    path, _ = _write(_build_con(), tmp_path)
    entry = _entry(path)
    # model-a has a full-coverage answer-feedback arm, picked the same way as
    # the no-feedback one
    assert entry["models"][MODEL_A_KEY]["assisted"] == {
        "score": 0.8, "score_se": 0.04, "n_tasks": 10,
        "protocol_condition": A_FEEDBACK,
    }
    # model-b ran no assisted arm at all: named, with a null task count
    assert entry["models"][MODEL_B_KEY]["assisted"] is None
    assert entry["models_without_assisted"] == [
        {"display_name": "Model B", "n_tasks": None}
    ]


def test_assisted_below_coverage_is_kept_with_its_own_task_count(
    tmp_path, monkeypatch
):
    # model-a's assisted arm covers 5 of 10 tasks. Coverage is provenance, not
    # an eligibility gate, and the payload carries the exact task count.
    _write_curated(tmp_path, monkeypatch)
    conditions = [c for c in CONDITIONS if c[1] != A_FEEDBACK]
    conditions.append((MODEL_A_RAW, A_FEEDBACK, 5, 4, 10))
    path, _ = _write(_build_con(conditions=conditions), tmp_path)
    entry = _entry(path)
    assert entry["models"][MODEL_A_KEY]["assisted"]["n_tasks"] == 5
    assert "Model A" not in [
        m["display_name"] for m in entry["models_without_assisted"]
    ]
    # the no-feedback mark is untouched
    assert entry["models"][MODEL_A_KEY]["score"] == 0.6
    assert entry["models"][MODEL_A_KEY]["n_tasks"] == 10


def test_assisted_that_fails_an_integrity_gate_is_named_not_dropped_silently(
    tmp_path, monkeypatch, caplog
):
    # G3 still applies to the companion: a published score that will not
    # reproduce from its own released attempts is not rendered, and the model
    # is named rather than silently losing its second mark.
    _write_curated(tmp_path, monkeypatch)
    con = _build_con(score_overrides={(MODEL_A_RAW, A_FEEDBACK): 0.61})
    with caplog.at_level(logging.INFO, logger=sidecars.log.name):
        path, _ = _write(con, tmp_path)
    entry = _entry(path)
    assert entry["models"][MODEL_A_KEY]["assisted"] is None
    assert {"display_name": "Model A", "n_tasks": 10} in entry["models_without_assisted"]
    assert "no assisted mark" in caplog.text


def test_condition_selection_ties_and_unknown_exclusion(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    path, _ = _write(_build_con(), tmp_path)
    entry = _entry(path)

    # model-a: the fullest no-feedback arm wins over the narrower one, and
    # neither the unknown-feedback nor the answer-feedback arm competes even
    # though both carry twice the trajectories.
    assert entry["models"][MODEL_A_KEY]["protocol_condition"] == A_FULL
    assert entry["models"][MODEL_A_KEY]["score"] == 0.6
    # model-b: all four arms cover 10 tasks, so the trajectory count decides
    # (B3/B4 at 12) and the protocol string breaks the remaining tie.
    model_b = entry["models"][MODEL_B_KEY]
    assert model_b["protocol_condition"] == B3
    assert model_b["score"] == 0.4
    # B3's two extra trajectories both sit on task 0
    assert (model_b["attempts_min"], model_b["attempts_max"]) == (1, 3)


def test_aggregation_key_bridges_dated_and_undated_ids(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    path, _ = _write(_build_con(), tmp_path)
    entry = _entry(path)
    # the collection ships dated model ids and the board undated ones; both
    # land in one entry keyed by model_aggregation_key
    assert MODEL_A_RAW not in entry["models"]
    assert len(entry["models"][MODEL_A_KEY]["external"]) == 3


def test_output_is_byte_stable_across_runs(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    first, _ = _write(_build_con(), tmp_path, "run1")
    second, _ = _write(_build_con(), tmp_path, "run2")
    assert first.read_bytes() == second.read_bytes()


# ---------------------------------------------------------------------------
# currency
# ---------------------------------------------------------------------------


def test_currency_keeps_delisted_entries_with_their_own_date(
    tmp_path, monkeypatch
):
    _write_curated(tmp_path, monkeypatch)
    path, _ = _write(_build_con(), tmp_path)
    points = _entry(path)["models"][MODEL_A_KEY]["external"]
    # Gamma only appears in the older harvest. These are dated measurements,
    # not a live listing, so it stays — stamped with when it was last seen.
    by_scaffold = {p["scaffold"]: p for p in points}
    assert set(by_scaffold) == {"Alpha", "Beta", "Gamma"}
    assert by_scaffold["Gamma"]["retrieved_at"] < by_scaffold["Alpha"]["retrieved_at"]


def test_currency_keeps_only_the_latest_row_per_scaffold(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    # the board republished Alpha at a higher score in the current harvest
    external = [e for e in EXTERNAL if (e[0], e[1]) != (MODEL_A_KEY, "Alpha")]
    external += [
        (MODEL_A_KEY, "Alpha", 41.0, STALE_HARVEST),
        (MODEL_A_KEY, "Alpha", 55.0, CURRENT_HARVEST),
    ]
    path, _ = _write(_build_con(external=external), tmp_path)
    alpha = [
        p for p in _entry(path)["models"][MODEL_A_KEY]["external"]
        if p["scaffold"] == "Alpha"
    ]
    assert [p["score"] for p in alpha] == [0.55]


def test_distinct_scores_in_one_harvest_are_separate_points(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    baseline, _ = _write(_build_con(), tmp_path)
    before = [
        p["score"] for p in _entry(baseline)["models"][MODEL_A_KEY]["external"]
        if p["scaffold"] == "Alpha"
    ]
    external = list(EXTERNAL) + [(MODEL_A_KEY, "Alpha", 58.0, CURRENT_HARVEST)]
    path, _ = _write(_build_con(external=external), tmp_path)
    alpha = [
        p["score"] for p in _entry(path)["models"][MODEL_A_KEY]["external"]
        if p["scaffold"] == "Alpha"
    ]
    assert sorted(alpha) == sorted(before + [0.58])


def test_external_value_outside_unit_range_fails(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    external = [(m, s, v * 10, h) for m, s, v, h in EXTERNAL]
    with pytest.raises(RuntimeError, match=r"outside \[0, 1\]"):
        _write(_build_con(external=external), tmp_path)


# ---------------------------------------------------------------------------
# Integrity gates
# ---------------------------------------------------------------------------


def test_thin_no_feedback_cell_is_kept_with_its_task_count(
    tmp_path, monkeypatch
):
    _write_curated(tmp_path, monkeypatch)
    # model-b's only no-feedback arm now covers 5 of 10 tasks
    conditions = [c for c in CONDITIONS if c[0] != MODEL_B_RAW]
    conditions.append((MODEL_B_RAW, B1, 5, 3, 0))
    path, _ = _write(_build_con(conditions=conditions), tmp_path)
    entry = _entry(path)
    assert sorted(entry["models"]) == [MODEL_A_KEY, MODEL_B_KEY]
    assert entry["models"][MODEL_B_KEY]["n_tasks"] == 5
    assert entry["official_task_count"] == 10


def test_g3_recompute_mismatch_drops_one_model_not_the_bake(
    tmp_path, monkeypatch, caplog
):
    _write_curated(tmp_path, monkeypatch)
    con = _build_con(score_overrides={(MODEL_A_RAW, A_FULL): 0.61})
    with caplog.at_level(logging.WARNING, logger=sidecars.log.name):
        path, _ = _write(con, tmp_path)
    entry = _entry(path)
    assert sorted(entry["models"]) == [MODEL_B_KEY]
    assert "G3 recompute" in caplog.text


def test_is_correct_gap_does_not_drop_a_reproducible_score(
    tmp_path, monkeypatch
):
    _write_curated(tmp_path, monkeypatch)
    # model-a's correct tasks score 0.5, so task_mean_score is 0.30 while the
    # is_correct mean is 0.60. The declared score still reproduces exactly.
    con = _build_con(partial_credit={(MODEL_A_RAW, A_FULL)})
    path, _ = _write(con, tmp_path)
    entry = _entry(path)
    assert sorted(entry["models"]) == [MODEL_A_KEY, MODEL_B_KEY]
    assert entry["models"][MODEL_A_KEY]["score"] == 0.3


def test_models_without_context_lists_unmatched_models(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    # a third model with trajectories and a published cell but no board entry
    model_c_raw, model_c_key = "vendor/model-c-20260101", "vendor/model-c"
    AGG_KEY[model_c_raw] = model_c_key
    try:
        conditions = list(CONDITIONS) + [(model_c_raw, B1, 10, 6, 0)]
        con = _build_con(conditions=conditions)
        con.execute(
            "INSERT INTO models_view VALUES (?, 'Model C')", [model_c_key]
        )
        path, _ = _write(con, tmp_path)
    finally:
        AGG_KEY.pop(model_c_raw)
    entry = _entry(path)
    assert entry["models_without_context"] == ["Model C"]
    assert model_c_key not in entry["models"]


# ---------------------------------------------------------------------------
# fail-closed
# ---------------------------------------------------------------------------


def test_no_sidecar_without_curation(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch, has_trajectories=False)
    path, out = _write(_build_con(), tmp_path)
    assert path is None
    assert not (out / "collection_context.json").exists()


def test_no_sidecar_when_score_rule_is_not_recomputable(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch, aggregate="record_summary_mean")
    path, _ = _write(_build_con(), tmp_path)
    assert path is None


def test_missing_registry_metadata_warns_and_emits_nothing(
    tmp_path, monkeypatch, caplog
):
    _write_curated(tmp_path, monkeypatch)
    con = _build_con(registry_metadata=json.dumps(
        {"maintainer_org_id": MAINTAINER_ORG}
    ))
    with caplog.at_level(logging.WARNING, logger=sidecars.log.name):
        path, _ = _write(con, tmp_path)
    assert path is None
    assert "missing official_task_count" in caplog.text


def test_non_maintainer_sources_still_count(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    # the board is no longer the maintainer's: identity doesn't gate a source,
    # only data quality does
    path, _ = _write(_build_con(maintainer_org="someone-else"), tmp_path)
    entry = _entry(path)
    assert [s["id"] for s in entry["context_sources"]] == ["aggregator", "board"]


def test_quality_excluded_org_is_held_out(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    con = _build_con(aggregator_org=EXCLUDED_ORG)
    path, _ = _write(con, tmp_path)
    entry = _entry(path)
    assert [s["id"] for s in entry["context_sources"]] == ["board"]
    assert all(
        p["scaffold"] is not None
        for m in entry["models"].values() for p in m["external"]
    )


def test_rereport_drop_covers_a_near_miss_inside_the_window(
    tmp_path, monkeypatch
):
    # An aggregator restating a board entry rarely restates it to the bit. The
    # window, not just exact equality, is what collapses the two.
    _write_curated(tmp_path, monkeypatch)
    # 0.5503 vs the board's labelled 0.55: 0.0003 apart, inside the window.
    # Literal, not derived from the constant — a test that moves with the
    # value it pins would survive any change to it.
    inside = 55.03
    aggregated = [(MODEL_A_KEY, inside, CURRENT_HARVEST),
                  (MODEL_B_KEY, 38.0, CURRENT_HARVEST)]
    path, _ = _write(_build_con(aggregated=aggregated), tmp_path)
    entry = _entry(path)
    unlabelled = [p for p in entry["models"][MODEL_A_KEY]["external"]
                  if p["scaffold"] is None]
    assert unlabelled == []


def test_rereport_drop_keeps_a_point_outside_the_window(tmp_path, monkeypatch):
    # The real near-miss is 0.002 away (opus-4.5's 0.593 vs Letta Code's
    # 0.591): outside the window, so it stays as its own measurement.
    _write_curated(tmp_path, monkeypatch)
    # 0.552 vs the board's labelled 0.55: 0.002 apart, the same gap as the
    # real opus-4.5 near-miss, which must stay its own measurement.
    outside = 55.2
    aggregated = [(MODEL_A_KEY, outside, CURRENT_HARVEST),
                  (MODEL_B_KEY, 38.0, CURRENT_HARVEST)]
    path, _ = _write(_build_con(aggregated=aggregated), tmp_path)
    entry = _entry(path)
    unlabelled = [p for p in entry["models"][MODEL_A_KEY]["external"]
                  if p["scaffold"] is None]
    assert len(unlabelled) == 1
    assert unlabelled[0]["score"] == round(outside / 100, 6)


def test_official_task_count_is_context_not_an_eligibility_threshold(
    tmp_path, monkeypatch
):
    # Widening the registry denominator must not suppress thinner study cells.
    _write_curated(tmp_path, monkeypatch)
    registry = json.dumps({"official_task_count": 20})
    con = _build_con(registry_metadata=registry)
    path, _ = _write(con, tmp_path)
    entry = _entry(path)
    assert entry["official_task_count"] == 20
    assert entry["models"][MODEL_A_KEY]["n_tasks"] == 10
    assert entry["models"][MODEL_B_KEY]["n_tasks"] == 10

    # Larger cells retain their own counts against the same denominator.
    conditions = [
        (MODEL_A_RAW, A_FULL, 19, 12, 0),
        (MODEL_A_RAW, A_FEEDBACK, 19, 15, 0),
        (MODEL_B_RAW, B1, 19, 10, 0),
    ]
    con = _build_con(conditions=conditions, registry_metadata=registry)
    path, _ = _write(con, tmp_path)
    entry = _entry(path)
    assert entry["official_task_count"] == 20
    assert entry["models"][MODEL_A_KEY]["n_tasks"] == 19
    assert entry["models"][MODEL_A_KEY]["assisted"]["n_tasks"] == 19


def test_unlabelled_distinct_scores_are_separate_points(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    aggregated = [
        (MODEL_A_KEY, 33.3, CURRENT_HARVEST),
        (MODEL_A_KEY, 62.0, CURRENT_HARVEST),
        (MODEL_B_KEY, 38.0, CURRENT_HARVEST),
    ]
    path, _ = _write(_build_con(aggregated=aggregated), tmp_path)
    unlabelled = [
        p["score"] for p in _entry(path)["models"][MODEL_A_KEY]["external"]
        if p["scaffold"] is None
    ]
    assert sorted(unlabelled) == [0.333, 0.62]


def test_quality_holdout_survives_a_composite_that_spans_orgs(
    tmp_path, monkeypatch
):
    # A composite can carry rows from more than one org (`reward-bench` is
    # allenai + writer in the warehouse). Selecting the source on a clean org
    # must not carry the held-out org's rows in on its ticket.
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    con.execute(
        "INSERT INTO fact_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [None, "aggregator", "aggregator", BENCHMARK, "raw-score", METRIC,
         "accuracy", MODEL_B_KEY, MODEL_B_KEY, 99.0, 0.99, None, None,
         CURRENT_HARVEST, None, None, EXCLUDED_ORG, None],
    )
    path, _ = _write(con, tmp_path)
    entry = _entry(path)
    scores = [p["score"] for p in entry["models"][MODEL_B_KEY]["external"]]
    assert 0.99 not in scores
    assert scores == sorted(scores, reverse=True)


def test_scale_resolution_is_scoped_to_the_metric_under_test(
    tmp_path, monkeypatch
):
    # The board publishes a second metric on this benchmark under a different
    # scale conversion. Resolving scale across all of a composite's metrics
    # would read as inconsistent and drop the source (the real case is
    # scale-seal-hle/hle: accuracy div100, calibration-error none).
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    assert con.execute(
        "SELECT count(DISTINCT scale_conversion) FROM eval_results_view "
        "WHERE composite_slug = 'board'"
    ).fetchone()[0] > 1
    path, _ = _write(con, tmp_path)
    entry = _entry(path)
    assert "board" in [s["id"] for s in entry["context_sources"]]
    # div100 applied, not the other metric's 'none'
    assert 0.55 in [p["score"] for p in entry["models"][MODEL_A_KEY]["external"]]


def test_unparseable_harvest_stamp_sorts_oldest_instead_of_aborting(
    tmp_path, monkeypatch
):
    # ISO-8601 stamps exist in the warehouse; CAST would abort the whole bake.
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    con.execute(
        "UPDATE fact_results SET retrieved_timestamp = '2026-02-01T00:00:00Z' "
        "WHERE composite_slug = 'board' AND agent_scaffold_raw = 'Beta'"
    )
    path, _ = _write(con, tmp_path)
    entry = _entry(path)
    beta = [p for p in entry["models"][MODEL_A_KEY]["external"]
            if p["scaffold"] == "Beta"]
    # the unparseable row is the only one for its key, so it survives with no
    # retrieved_at rather than vanishing or aborting
    assert len(beta) == 1
    assert beta[0]["retrieved_at"] is None
    # a key that also has a parseable row is unaffected
    alpha = [p for p in entry["models"][MODEL_A_KEY]["external"]
             if p["scaffold"] == "Alpha"]
    assert alpha[0]["retrieved_at"] == "1970-01-03"


def test_unparseable_stamp_never_displaces_a_parseable_one(
    tmp_path, monkeypatch
):
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    # a second Gamma row: unparseable stamp, different score. The parseable
    # row must still win its key, and the pair must not read as ambiguous.
    con.execute(
        "INSERT INTO fact_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [None, "board", "board", BENCHMARK, METRIC, METRIC, "accuracy",
         MODEL_A_KEY, MODEL_A_KEY, 88.0, 0.88, 2.5, 0.025, "not-a-timestamp",
         "2026-02-01", "Gamma", MAINTAINER_ORG, None],
    )
    path, _ = _write(con, tmp_path)
    entry = _entry(path)
    gamma = [p for p in entry["models"][MODEL_A_KEY]["external"]
             if p["scaffold"] == "Gamma"]
    assert [p["score"] for p in gamma] == [0.61]


def test_assisted_protocol_condition_absent_from_the_view_fails(
    tmp_path, monkeypatch
):
    # the assisted string is emitted into the payload like the no-feedback one
    # and gets the same byte-identity guarantee
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    con.execute(
        "DELETE FROM eval_results_view WHERE protocol_condition = ?",
        [A_FEEDBACK],
    )
    with pytest.raises(RuntimeError, match="assisted protocol_condition"):
        _write(con, tmp_path)


def test_single_matched_model_fails_the_join_assertion(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    external = [e for e in EXTERNAL if e[0] == MODEL_A_KEY]
    aggregated = [a for a in AGGREGATED if a[0] == MODEL_A_KEY]
    with pytest.raises(RuntimeError, match="matched an external entry"):
        _write(_build_con(external=external, aggregated=aggregated), tmp_path)


def test_flagged_scale_conversion_excludes_the_source(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    con.execute(
        "UPDATE eval_results_view SET scale_conversion = 'flagged' "
        "WHERE composite_slug IN ('board', 'aggregator')"
    )
    path, _ = _write(con, tmp_path)
    assert path is None


def test_aggregator_scale_resolves_on_its_own_unfolded_metric_id(
    tmp_path, monkeypatch
):
    _write_curated(tmp_path, monkeypatch)
    # the aggregator's view rows keep metric_id='raw-score'; keying the scale
    # lookup on the canonical id would find nothing and drop the source
    path, _ = _write(_build_con(), tmp_path)
    entry = _entry(path)
    assert "aggregator" in [s["id"] for s in entry["context_sources"]]
    scores = [p["score"] for p in entry["models"][MODEL_B_KEY]["external"]
              if p["source"] == "The Aggregator"]
    assert scores == [0.38]


def test_protocol_condition_absent_from_the_view_fails(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    con.execute(
        "DELETE FROM eval_results_view WHERE protocol_condition = ?", [A_FULL]
    )
    with pytest.raises(RuntimeError, match="absent from eval_results_view"):
        _write(con, tmp_path)


def test_non_accuracy_metric_kind_emits_nothing(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    # the registry leaves metric_kind NULL, so the observed per-row kind is
    # what the gate reads
    con.execute("UPDATE fact_results SET metric_kind = 'elo'")
    path, _ = _write(con, tmp_path)
    assert path is None


def test_metric_without_unit_bounds_emits_nothing(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    con.execute("UPDATE canonical_metrics SET max_score = CAST(100 AS DOUBLE)")
    path, _ = _write(con, tmp_path)
    assert path is None


# ---------------------------------------------------------------------------
# same_model: a collection without trajectories
# ---------------------------------------------------------------------------
#
# The same bare connection with the trajectory table dropped. The collection
# has one headline cell per model on the view (A_FULL for model-a, B1 for
# model-b) and a losing judge reading for model-a that must never be the
# mark. The view rows carry the collection's own scores, as Stage J's do.

SAME_MODEL_TASK_COUNT = 2500
LOSING = _cond("none", "losing-judge")


def _write_same_model_curated(tmp_path: Path, monkeypatch, *,
                              cfg: str | None = None,
                              context_block: str | None = None,
                              has_trajectories: bool = False) -> Path:
    if cfg is None:
        cfg = (f"context_mode: same_model, "
               f"official_task_count: {SAME_MODEL_TASK_COUNT}")
    if context_block is None:
        context_block = f"\n    {BENCHMARK}: {{{cfg}}}"
    path = tmp_path / "curated.yaml"
    path.write_text(
        f"{COLLECTION}:\n"
        f"  display_name: Test Study\n"
        f"  curated: true\n"
        + ("  has_trajectories: true\n" if has_trajectories else "")
        + "  context_benchmarks:"
        + ("" if context_block.startswith("\n") else " ")
        + f"{context_block}\n"
    )
    monkeypatch.setenv("COLLECTIONS_CURATED_PATH", str(path))
    return path


def _add_fact(con, *, model_raw, condition, score, n_samples=10, se=0.03):
    con.execute(
        "INSERT INTO fact_results (collection_id, composite_slug, "
        "source_config, benchmark_key, metric_key, metric_key_effective, "
        "metric_kind, model_aggregation_key, model_raw, score, "
        "score_canonical, score_se, score_se_canonical, retrieved_timestamp, "
        "evaluation_timestamp, org_id, protocol_condition, n_samples) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [COLLECTION, COLLECTION, CONFIG, BENCHMARK, METRIC, METRIC,
         "accuracy", AGG_KEY[model_raw], model_raw, score, score, se, se,
         "3000.0", "2026-03-01", "study-org", condition, n_samples],
    )


def _build_same_model_con():
    con = _build_con(conditions=[
        (MODEL_A_RAW, A_FULL, 10, 6, 0),
        (MODEL_B_RAW, B1, 10, 5, 0),
    ])
    con.execute("DROP TABLE collection_trajectories_raw")
    con.execute("ALTER TABLE fact_results ADD COLUMN n_samples INTEGER")
    con.execute(
        "UPDATE fact_results SET n_samples = 10 WHERE collection_id = ?",
        [COLLECTION],
    )
    _add_fact(con, model_raw=MODEL_A_RAW, condition=LOSING, score=0.9)
    con.execute(
        "CREATE OR REPLACE VIEW fact_headline AS "
        "SELECT fact_id, protocol_condition IS DISTINCT FROM "
        f"'{LOSING}' AS is_headline FROM fact_results"
    )
    con.execute("ALTER TABLE eval_results_view ADD COLUMN collection_id VARCHAR")
    con.execute("ALTER TABLE eval_results_view ADD COLUMN score_canonical DOUBLE")
    con.execute(
        "ALTER TABLE eval_results_view ADD COLUMN score_se_canonical DOUBLE"
    )
    con.execute(
        "INSERT INTO eval_results_view (composite_slug, benchmark_id, "
        "metric_id, metric_id_effective, model_key, protocol_condition, "
        "scale_conversion, is_headline) VALUES (?,?,?,?,?,?,?,?)",
        [COLLECTION, BENCHMARK, METRIC, METRIC, MODEL_A_KEY, LOSING, "none",
         False],
    )
    con.execute(
        """
        UPDATE eval_results_view v SET
            collection_id = f.collection_id,
            score_canonical = f.score_canonical,
            score_se_canonical = f.score_se_canonical
        FROM fact_results f
        WHERE v.composite_slug = ? AND f.collection_id = ?
          AND f.model_aggregation_key = v.model_key
          AND f.protocol_condition = v.protocol_condition
        """,
        [COLLECTION, COLLECTION],
    )
    return con


def test_same_model_entry_from_headline_cells(tmp_path, monkeypatch):
    _write_same_model_curated(tmp_path, monkeypatch)
    path, _ = _write(_build_same_model_con(), tmp_path)
    entry = _entry(path)

    assert set(entry) == {
        "harvested_at", "metric_id", "official_task_count", "context_sources",
        "context_source_display", "models_without_context",
        "models_without_assisted", "models",
    }
    assert entry["harvested_at"] == SNAPSHOT["snapshot_id"]
    assert entry["metric_id"] == METRIC
    # from the config entry, not the registry entity
    assert entry["official_task_count"] == SAME_MODEL_TASK_COUNT
    assert entry["context_sources"] == [
        {"id": "aggregator", "display_name": "The Aggregator"},
        {"id": "board", "display_name": "The Board"},
    ]
    assert entry["models_without_context"] == []
    # no feedback arm was run, so no mark is missing from one
    assert entry["models_without_assisted"] == []

    # the headline cell, never the losing judge's 0.9
    assert entry["models"][MODEL_A_KEY] == {
        "display_name": "Model A",
        "score": 0.6,
        "score_se": 0.04,
        "n_tasks": 10,
        "attempts_min": 0,
        "attempts_max": 0,
        "protocol_condition": A_FULL,
        "assisted": None,
        "external": [
            {"scaffold": "Beta", "source": "The Board", "score": 0.7,
             "score_se": 0.025, "run_date": "2026-02-01",
             "retrieved_at": "1970-01-03"},
            {"scaffold": "Gamma", "source": "The Board", "score": 0.61,
             "score_se": 0.025, "run_date": "2026-02-01",
             "retrieved_at": "1970-01-01"},
            {"scaffold": "Alpha", "source": "The Board", "score": 0.55,
             "score_se": 0.025, "run_date": "2026-02-01",
             "retrieved_at": "1970-01-03"},
        ],
    }
    assert entry["models"][MODEL_B_KEY]["score"] == 0.5
    assert [p["score"] for p in entry["models"][MODEL_B_KEY]["external"]] == [
        0.44, 0.38, 0.3,
    ]


def test_same_model_reruns_under_one_condition_are_one_mark(
    tmp_path, monkeypatch
):
    """Two runs of model-a under A_FULL are two headline facts but one view
    cell (their median, with no single SE). The mark is that cell."""
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    _add_fact(con, model_raw=MODEL_A_RAW, condition=A_FULL, score=0.7)
    con.execute(
        "UPDATE eval_results_view SET score_canonical = 0.65, "
        "score_se_canonical = NULL WHERE composite_slug = ? "
        "AND protocol_condition = ?", [COLLECTION, A_FULL],
    )
    model_a = _entry(_write(con, tmp_path)[0])["models"][MODEL_A_KEY]
    assert (model_a["score"], model_a["score_se"], model_a["n_tasks"]) == (
        0.65, None, 10,
    )


def test_same_model_unscored_rerun_does_not_blank_the_count(
    tmp_path, monkeypatch
):
    """An unscored rerun under the headline condition is a headline fact the
    view leaves out of its value, so it leaves the count alone."""
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    _add_fact(con, model_raw=MODEL_A_RAW, condition=A_FULL, score=None,
              n_samples=None, se=None)
    model_a = _entry(_write(con, tmp_path)[0])["models"][MODEL_A_KEY]
    assert (model_a["score"], model_a["score_se"], model_a["n_tasks"]) == (
        0.6, 0.04, 10,
    )


def test_same_model_reruns_stating_different_counts_are_not_counted(
    tmp_path, monkeypatch
):
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    _add_fact(con, model_raw=MODEL_A_RAW, condition=A_FULL, score=0.7,
              n_samples=12)
    model_a = _entry(_write(con, tmp_path)[0])["models"][MODEL_A_KEY]
    assert model_a["n_tasks"] == 0


def test_same_model_unpublished_se_and_item_count_are_not_invented(
    tmp_path, monkeypatch
):
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    con.execute(
        "UPDATE fact_results SET n_samples = NULL WHERE model_raw = ?",
        [MODEL_B_RAW],
    )
    con.execute(
        "UPDATE eval_results_view SET score_se_canonical = NULL "
        "WHERE composite_slug = ? AND model_key = ?", [COLLECTION, MODEL_B_KEY],
    )
    model_b = _entry(_write(con, tmp_path)[0])["models"][MODEL_B_KEY]
    assert model_b["score_se"] is None
    # 0 is what the plot reads as "not counted" and leaves out of the label
    assert model_b["n_tasks"] == 0


def test_same_model_lists_a_model_nobody_else_measured(tmp_path, monkeypatch):
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    con.execute(
        "DELETE FROM fact_results WHERE collection_id IS NULL "
        "AND model_aggregation_key = ?", [MODEL_B_KEY],
    )
    entry = _entry(_write(con, tmp_path)[0])
    assert sorted(entry["models"]) == [MODEL_A_KEY]
    assert entry["models_without_context"] == ["Model B"]


def test_same_model_output_is_byte_stable(tmp_path, monkeypatch):
    _write_same_model_curated(tmp_path, monkeypatch)
    first, _ = _write(_build_same_model_con(), tmp_path, "one")
    second, _ = _write(_build_same_model_con(), tmp_path, "two")
    assert first.read_bytes() == second.read_bytes()


def test_same_model_metric_kind_is_read_off_the_collection_rows(
    tmp_path, monkeypatch
):
    """With the registry kind unset, the fallback reads the subject's own
    rows: other sources outnumbering it under a converter's generic label
    must not close the gate on a metric the collection measured as
    accuracy, and the reverse must not open it."""
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    con.execute(
        "UPDATE fact_results SET metric_kind = 'benchmark_score' "
        "WHERE collection_id IS NULL"
    )
    path, _ = _write(con, tmp_path, "generic-external")
    assert _entry(path)["metric_id"] == METRIC

    con.execute(
        "UPDATE fact_results SET metric_kind = CASE WHEN collection_id IS NULL "
        "THEN 'accuracy' ELSE 'benchmark_score' END"
    )
    path, _ = _write(con, tmp_path, "generic-subject")
    assert path is None


def _no_rows_on_benchmark(con):
    # the collection is in the run, on another benchmark only
    con.execute(
        "UPDATE fact_results SET benchmark_key = 'otherbench' "
        "WHERE collection_id = ?", [COLLECTION],
    )


def _non_accuracy_kind(con):
    con.execute("UPDATE fact_results SET metric_kind = 'calibration_error'")


def _lower_is_better_metric(con):
    con.execute("UPDATE canonical_metrics SET lower_is_better = TRUE")


def _no_rows_on_context_metric(con):
    # the registry states the kind, so the gate passes on no rows of its own
    con.execute("UPDATE canonical_metrics SET metric_kind = 'accuracy'")
    con.execute(
        "UPDATE fact_results SET metric_key = 'other', "
        "metric_key_effective = 'other' WHERE collection_id = ?", [COLLECTION],
    )


def _flagged_own_scale(con):
    con.execute(
        "UPDATE eval_results_view SET scale_conversion = 'flagged' "
        "WHERE composite_slug = ?", [COLLECTION],
    )


def _no_external_rows(con):
    con.execute("DELETE FROM fact_results WHERE collection_id IS NULL")


def _no_headline_cell(con):
    # headline cells that carry no canonical score: nothing to place
    con.execute(
        "UPDATE eval_results_view SET score_canonical = NULL "
        "WHERE composite_slug = ?", [COLLECTION],
    )


def _no_model_matched(con):
    con.execute(
        "UPDATE fact_results SET model_aggregation_key = 'vendor/someone-else' "
        "WHERE collection_id IS NULL"
    )


def _tables_missing(con):
    con.execute("DROP VIEW fact_headline")


SAME_MODEL_SKIPS = [
    (_no_rows_on_benchmark, "has no rows on the benchmark"),
    (_non_accuracy_kind, "no accuracy-like preferred metric"),
    (_lower_is_better_metric, "no accuracy-like preferred metric"),
    (_no_rows_on_context_metric, "no rows on the context metric"),
    (_flagged_own_scale, "no single usable scale conversion"),
    (_no_external_rows, "no other source reports minibench"),
    (_no_headline_cell, "no scored headline cell"),
    (_no_model_matched, "no other source reports any of its models: Model A, "
                        "Model B"),
    (_tables_missing, "tables are not on the connection"),
]


@pytest.mark.parametrize(("mutate", "reason"), SAME_MODEL_SKIPS,
                         ids=[m.__name__.strip("_") for m, _ in SAME_MODEL_SKIPS])
def test_same_model_skip_warns_on_a_subset_run(
    tmp_path, monkeypatch, caplog, mutate, reason
):
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    mutate(con)
    with caplog.at_level(logging.WARNING, logger=sidecars.log.name):
        path, _ = _write(con, tmp_path)
    assert path is None
    warnings = [r.getMessage() for r in caplog.records
                if r.levelno == logging.WARNING]
    assert any(
        f"{COLLECTION}/{BENCHMARK} is declared but emits no context" in w
        and reason in w
        for w in warnings
    ), warnings


@pytest.mark.parametrize(("mutate", "reason"), SAME_MODEL_SKIPS,
                         ids=[m.__name__.strip("_") for m, _ in SAME_MODEL_SKIPS])
def test_same_model_skip_raises_on_a_full_run(
    tmp_path, monkeypatch, mutate, reason
):
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    mutate(con)
    out = tmp_path / "strict"
    out.mkdir()
    with pytest.raises(RuntimeError, match=re.escape(reason)):
        sidecars.write_collection_context(con, out, SNAPSHOT, strict=True)


@pytest.mark.parametrize("strict", [False, True], ids=["subset", "full"])
def test_same_model_collection_absent_from_the_run_only_warns(
    tmp_path, monkeypatch, caplog, strict
):
    """Whether a collection may be missing from a run is the curated-entry
    guard's call, so a collection with no rows at all warns and is skipped
    on a full run too."""
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    con.execute("DELETE FROM fact_results WHERE collection_id = ?", [COLLECTION])
    out = tmp_path / "out"
    out.mkdir()
    with caplog.at_level(logging.WARNING, logger=sidecars.log.name):
        path = sidecars.write_collection_context(
            con, out, SNAPSHOT, strict=strict
        )
    assert path is None
    assert "the collection has no rows in this run" in caplog.text


def test_same_model_entry_passes_a_full_run(tmp_path, monkeypatch):
    _write_same_model_curated(tmp_path, monkeypatch)
    out = tmp_path / "strict"
    out.mkdir()
    path = sidecars.write_collection_context(
        _build_same_model_con(), out, SNAPSHOT, strict=True
    )
    assert sorted(_entry(path)["models"]) == [MODEL_A_KEY, MODEL_B_KEY]


def test_strict_leaves_the_trajectory_route_as_it_was(tmp_path, monkeypatch):
    """A trajectory benchmark whose gate closes still emits nothing quietly
    on a full run; only declared same_model contexts are held to it."""
    _write_curated(tmp_path, monkeypatch, aggregate="record_summary_mean")
    out = tmp_path / "strict"
    out.mkdir()
    assert sidecars.write_collection_context(
        _build_con(), out, SNAPSHOT, strict=True
    ) is None


def test_same_model_subject_score_outside_unit_range_fails(
    tmp_path, monkeypatch
):
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    con.execute(
        "UPDATE eval_results_view SET score_canonical = 60.0 "
        "WHERE composite_slug = ? AND protocol_condition = ?",
        [COLLECTION, A_FULL],
    )
    with pytest.raises(RuntimeError, match=r"outside \[0, 1\]"):
        _write(con, tmp_path)


def test_same_model_two_headline_cells_for_one_model_fail(tmp_path, monkeypatch):
    _write_same_model_curated(tmp_path, monkeypatch)
    con = _build_same_model_con()
    con.execute(
        "UPDATE eval_results_view SET is_headline = TRUE "
        "WHERE composite_slug = ? AND protocol_condition = ?",
        [COLLECTION, LOSING],
    )
    with pytest.raises(RuntimeError, match="2 headline cells"):
        _write(con, tmp_path)


SAME_MODEL_CONFIG_ERRORS = [
    ({"cfg": "context_mode: same_models, official_task_count: 10"},
     "context_mode='same_models' not in"),
    ({"cfg": "official_task_count: 10"}, "context_mode=None not in"),
    ({"cfg": "context_mode: [], official_task_count: 10"},
     "context_mode=\\[\\] not in"),
    ({"cfg": "context_mode: same_model"},
     "official_task_count must be a positive integer"),
    ({"cfg": "context_mode: same_model, official_task_count: 0"},
     "official_task_count must be a positive integer"),
    ({"cfg": "context_mode: same_model, official_task_count: true"},
     "official_task_count must be a positive integer"),
    ({"cfg": "context_mode: same_model, official_task_count: 10, metric: x"},
     "unknown same_model keys \\['metric'\\]"),
    ({"cfg": "context_mode: same_model, official_task_count: 10",
      "has_trajectories": True},
     "same_model is for collections without trajectories"),
    ({"context_block": "{}"}, "context_benchmarks must be a non-empty mapping"),
    ({"context_block": "[minibench]"},
     "context_benchmarks must be a non-empty mapping"),
    ({"context_block": "\n    minibench: same_model"},
     "context_benchmarks\\['minibench'\\] must be a mapping"),
    ({"context_block": "\n    null: {context_mode: same_model, "
                       "official_task_count: 10}"},
     "context_benchmarks keys must be non-empty strings"),
    ({"context_block": "\n    '  ': {context_mode: same_model, "
                       "official_task_count: 10}"},
     "context_benchmarks keys must be non-empty strings"),
]


@pytest.mark.parametrize(("kwargs", "message"), SAME_MODEL_CONFIG_ERRORS)
def test_same_model_config_errors_refuse_at_load(
    tmp_path, monkeypatch, kwargs, message
):
    from eval_card_backend.sources import collections as collections_src

    path = _write_same_model_curated(tmp_path, monkeypatch, **kwargs)
    with pytest.raises(ValueError, match=message):
        collections_src.load_curated(path)
    # the bake reads the same file and refuses the same way
    with pytest.raises(ValueError, match=message):
        _write(_build_same_model_con(), tmp_path)


def test_shipped_curated_file_declares_same_model_context_for_inesia_hle():
    from eval_card_backend.sources import collections as collections_src

    curated = collections_src.load_curated(collections_src.DEFAULT_CURATED_PATH)
    assert curated["inesia-evaluations"]["context_benchmarks"] == {
        "hle": {"context_mode": "same_model", "official_task_count": 2500},
    }


# ---------------------------------------------------------------------------
# run_date: the calendar date of each external point's stated run time
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-02-01", "2026-02-01"),
        ("1776628389.0", "2026-04-19"),
        ("1795661706", "2026-11-26"),
        ("1794915955.6828349", "2026-11-17"),
        ("2026-02-17T17:04:32.000Z", "2026-02-17"),
        ("2026-02-17T17:04:32Z", "2026-02-17"),
        ("2026-02-17T23:30:00-05:00", "2026-02-17"),
        ("2026-02-17T23:30:00.123456+02:00", "2026-02-17"),
        ("2026-02-17 17:04:32", "2026-02-17"),
        ("2026-02-17 17:04:32.5+00:00", "2026-02-17"),
        # passed through, never guessed
        ("2026-02", "2026-02"),
        ("1776628389000", "1776628389000"),
        ("999999999", "999999999"),
        ("2000000000", "2000000000"),
        ("sometime in March", "sometime in March"),
        (None, None),
    ],
)
def test_run_date_shapes(raw, expected):
    assert sidecars._context_run_date(raw) == expected


def test_epoch_run_date_reaches_the_payload_as_a_date(tmp_path, monkeypatch):
    _write_curated(tmp_path, monkeypatch)
    con = _build_con()
    con.execute(
        "UPDATE fact_results SET evaluation_timestamp = '1776628389.0' "
        "WHERE composite_slug = 'board'"
    )
    entry = _entry(_write(con, tmp_path)[0])
    dates = {p["run_date"] for p in entry["models"][MODEL_A_KEY]["external"]
             if p["source"] == "The Board"}
    assert dates == {"2026-04-19"}


def test_date_only_run_dates_are_byte_identical(tmp_path, monkeypatch):
    """Every external stamp in the fixture is already `YYYY-MM-DD` or NULL,
    so the payload must equal the one the raw strings would give."""
    _write_curated(tmp_path, monkeypatch)
    normalised, _ = _write(_build_con(), tmp_path, "normalised")
    monkeypatch.setattr(
        sidecars, "_context_run_date",
        lambda value: None if value is None else str(value),
    )
    raw, _ = _write(_build_con(), tmp_path, "raw")
    assert normalised.read_bytes() == raw.read_bytes()
