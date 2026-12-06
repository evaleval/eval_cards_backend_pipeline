"""A stacked system whose name carries one component's size publishes no
size read from its name; a size the registry states still wins."""
from __future__ import annotations

import pytest

from eval_card_backend.canonicalise.resolution_hotfixes import _STACKED_SYSTEM_MODEL_KEYS
from tests.test_frontend_contract import _fixture_model_keys, _stage_g_and_models_view_over_cache

LISTED = "anthropic/aligner-2b_claude-3-opus-20240229"
CURATED = "moe-vie-h/moe-vie-h-14-llama-3.1-8b-42m-alignment"
UNLISTED = "acme/aligner-2b_claude-3-opus-20240229"


def test_the_exception_lists_four_stacked_systems():
    assert _STACKED_SYSTEM_MODEL_KEYS == {
        "anthropic/aligner-2b_claude-3-opus-20240229",
        "openai/aligner-2b_gpt-4-turbo-2024-04-09",
        "Qwen/aligner-2b_qwen1.5-72b-chat",
        "moe-vie-h/moe-vie-h-14-llama-3.1-8b-42m-alignment",
    }


def test_models_view_reads_no_size_from_a_stacked_system_name(fixture_corpus_build):
    first, second, third = _fixture_model_keys(fixture_corpus_build.cache_dir, 3)

    def set_models(con):
        for key in (LISTED, UNLISTED):
            con.execute(
                "UPDATE models SET display_name = ?, params_billions = NULL WHERE model_key = ?",
                [key.split("/")[1], key],
            )
        con.execute(
            "UPDATE models SET display_name = 'moe-vie-h-14-llama-3.1-8b-42m-alignment', "
            "params_billions = 11.6 WHERE model_key = ?",
            [CURATED],
        )

    con = _stage_g_and_models_view_over_cache(
        fixture_corpus_build.cache_dir,
        {first: LISTED, second: UNLISTED, third: CURATED}, set_models,
    )
    got = dict(con.execute(
        "SELECT model_key, params_billions FROM models_view WHERE model_key IN (?, ?, ?)",
        [LISTED, UNLISTED, CURATED],
    ).fetchall())
    assert got == {LISTED: None, UNLISTED: pytest.approx(2.0), CURATED: pytest.approx(11.6)}


def test_result_rows_read_no_size_from_a_stacked_system_name(fixture_corpus_build):
    from eval_card_backend.canonicalise import stages

    first, second, third = _fixture_model_keys(fixture_corpus_build.cache_dir, 3)

    def set_models(con):
        con.execute("UPDATE models SET params_billions = NULL WHERE model_key IN (?, ?)", [LISTED, UNLISTED])
        con.execute("UPDATE models SET params_billions = 11.6 WHERE model_key = ?", [CURATED])

    con = _stage_g_and_models_view_over_cache(
        fixture_corpus_build.cache_dir,
        {first: LISTED, second: UNLISTED, third: CURATED}, set_models,
    )
    con.execute("DROP TABLE eval_results_view")
    stages.stage_j_eval_results_view(con, "2026-04-30T00:00:00Z")
    got = dict(con.execute(
        "SELECT DISTINCT model_key, model_info.parameter_count FROM eval_results_view "
        "WHERE model_key IN (?, ?, ?)",
        [LISTED, UNLISTED, CURATED],
    ).fetchall())
    assert got == {LISTED: None, UNLISTED: "2B", CURATED: "11.6B"}
