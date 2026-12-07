"""A reasoning-effort tier or thinking-token budget a source welds onto the
model name becomes the row's protocol point, so runs under different
conditions stay separate results of one model."""
from __future__ import annotations

import duckdb

from tests.test_stage_e_invariants import _record, _run


def _with_model(record: dict, model_id: str) -> dict:
    record["model_info"] = {**record["model_info"], "id": model_id}
    return record


def _rows(out_dir, table: str, columns: str) -> list[tuple]:
    return duckdb.connect().execute(
        f"SELECT {columns} FROM read_parquet('{out_dir / table}') ORDER BY score"
    ).fetchall()


def test_effort_tier_in_the_model_name_is_the_rows_protocol_point(tmp_path, monkeypatch):
    out_dir = _run(tmp_path, monkeypatch, [
        ("minibench", "base.json", _record("ev_base", "2026-05-02T00:00:00Z", 0.5)),
        ("minibench", "low.json", _with_model(
            _record("ev_low", "2026-05-02T00:00:00Z", 0.3), "openai/gpt-4o-low")),
        ("minibench", "high.json", _with_model(
            _record("ev_high", "2026-05-02T00:00:00Z", 0.9), "openai/gpt-4o-high")),
    ])
    facts = _rows(out_dir, "fact_results.parquet",
                  "model_raw, model_id, score, protocol_condition")
    assert facts == [
        ("openai/gpt-4o-low", "openai/gpt-4o", 0.3, '{"reasoning_effort":"low"}'),
        ("openai/gpt-4o", "openai/gpt-4o", 0.5, None),
        ("openai/gpt-4o-high", "openai/gpt-4o", 0.9, '{"reasoning_effort":"high"}'),
    ]
    # One display row per tier: the three scores are not pooled into one.
    view = _rows(out_dir, "eval_results_view.parquet", "model_id, score, protocol_condition")
    assert view == [
        ("openai/gpt-4o", 0.3, '{"reasoning_effort":"low"}'),
        ("openai/gpt-4o", 0.5, None),
        ("openai/gpt-4o", 0.9, '{"reasoning_effort":"high"}'),
    ]


def test_thinking_budget_in_the_model_name_is_the_rows_protocol_point(tmp_path, monkeypatch):
    out_dir = _run(tmp_path, monkeypatch, [
        ("minibench", "budget.json", _with_model(
            _record("ev_budget", "2026-05-02T00:00:00Z", 0.4), "openai/gpt-4o-thinking-16k")),
        ("minibench", "both.json", _with_model(
            _record("ev_both", "2026-05-02T00:00:00Z", 0.6), "openai/gpt-4o-thinking-16k-high")),
    ])
    assert _rows(out_dir, "fact_results.parquet",
                 "model_id, score, protocol_condition") == [
        ("openai/gpt-4o", 0.4, '{"reasoning_tokens":16000}'),
        ("openai/gpt-4o", 0.6, '{"reasoning_effort":"high","reasoning_tokens":16000}'),
    ]


class _ResultWithSetup:
    def __init__(self, result, run_setup):
        self._result = result
        self.run_setup = run_setup

    def __getattr__(self, name):
        return getattr(self._result, name)


class _SetupStatingResolver:
    """Stand-in for a resolver that reads an evaluation setup off a raw id:
    a raw id listed in `setups` resolves as its listed base id and reports
    the listed setup as `run_setup`. Every other call goes to the real
    resolver."""

    def __init__(self, resolver, setups):
        self._resolver = resolver
        self._setups = setups

    def __getattr__(self, name):
        return getattr(self._resolver, name)

    def resolve(self, raw, entity_type, source_config=None):
        if raw not in self._setups:
            return self._resolver.resolve(raw, entity_type, source_config)
        base, setup = self._setups[raw]
        return _ResultWithSetup(
            self._resolver.resolve(base, entity_type, source_config), setup
        )


def _state_setups(monkeypatch, setups):
    from eval_card_backend.sources import registry

    load = registry.load_resolver
    monkeypatch.setattr(
        registry, "load_resolver",
        lambda root: _SetupStatingResolver(load(root), setups),
    )


def test_evaluation_setup_in_the_model_name_joins_the_rows_protocol_point(
    tmp_path, monkeypatch,
):
    _state_setups(monkeypatch, {
        "openai/gpt-4o-default-fallback": ("openai/gpt-4o", {"fallback": "default"}),
        "openai/gpt-4o-high-w-tools": ("openai/gpt-4o-high", {"tools": "yes"}),
        "openai/gpt-4o-thinking-16k-no-tools": (
            "openai/gpt-4o-thinking-16k", {"tools": "no"}),
    })
    out_dir = _run(tmp_path, monkeypatch, [
        ("minibench", "base.json", _record("ev_base", "2026-05-02T00:00:00Z", 0.2)),
        ("minibench", "fallback.json", _with_model(
            _record("ev_fallback", "2026-05-02T00:00:00Z", 0.4),
            "openai/gpt-4o-default-fallback")),
        ("minibench", "tools.json", _with_model(
            _record("ev_tools", "2026-05-02T00:00:00Z", 0.6),
            "openai/gpt-4o-high-w-tools")),
        ("minibench", "budget.json", _with_model(
            _record("ev_budget", "2026-05-02T00:00:00Z", 0.8),
            "openai/gpt-4o-thinking-16k-no-tools")),
    ])
    expected = [
        ("openai/gpt-4o", 0.2, None),
        ("openai/gpt-4o", 0.4, '{"fallback":"default"}'),
        ("openai/gpt-4o", 0.6, '{"reasoning_effort":"high","tools":"yes"}'),
        ("openai/gpt-4o", 0.8, '{"reasoning_tokens":16000,"tools":"no"}'),
    ]
    assert _rows(out_dir, "fact_results.parquet",
                 "model_id, score, protocol_condition") == expected
    # One display row per setup: the four scores are not pooled into one.
    assert _rows(out_dir, "eval_results_view.parquet",
                 "model_id, score, protocol_condition") == expected


def test_a_collections_protocol_point_wins_over_the_stated_setup(tmp_path, monkeypatch):
    from tests.test_collections import (
        MODEL_ID,
        PROTOCOL_NONE,
        _canon,
        _run_pipeline,
        _write_curated_fixture,
        _write_study_eee,
        _write_vendor_fixture,
    )

    _state_setups(monkeypatch, {MODEL_ID: (MODEL_ID, {"tools": "yes"})})
    _write_study_eee(tmp_path / "eee")
    _write_vendor_fixture(tmp_path / "vendor_collections")
    _write_curated_fixture(tmp_path / "curated.yaml")
    out_dir = _run_pipeline(tmp_path, monkeypatch)
    facts = dict(duckdb.connect().execute(
        f"SELECT evaluation_id, protocol_condition "
        f"FROM read_parquet('{out_dir / 'fact_results.parquet'}')"
    ).fetchall())
    assert facts["minibench/model/a"] == _canon(PROTOCOL_NONE)
    assert facts["minibench/ordinary/1"] == '{"tools":"yes"}'
