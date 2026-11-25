"""Unit tests for `_derive_model_root_id` — the identity-preserving model
group walk on `canonical_models.model_group_id`.

Each case sets up a minimal `canonical_models` table directly on a DuckDB
connection (no registry fixture, no resolver), runs `_derive_model_root_id`,
and checks the resulting `model_group_id` column:

  - A model with no identity parent resolves to itself.
  - A registry-populated `model_group_id` is followed transitively and stops
    at a self-edge without climbing structural variant axes (`size`,
    `training_stage`, `tier`, `modality`).
  - When `model_group_id` is NULL, only same-org identity edges (`quantized`,
    `variant` on `axis in ('version', 'mode')`) in `parents` are followed.
  - Cycles in either edge kind terminate without infinite looping.
  - The non-identity axis gate refuses any poisoned table where distinct
    sizes, training stages, tiers, or modalities share a `model_group_id`.
"""
from __future__ import annotations

import json

import duckdb
import pytest

from eval_card_backend.canonicalise.stages import (
    _assert_model_groups_preserve_non_identity_axes,
    _derive_model_root_id,
)


_DDL = """
CREATE TABLE canonical_models (
    id              VARCHAR,
    org_id          VARCHAR,
    parents         VARCHAR,
    parent_model_id VARCHAR,
    model_group_id  VARCHAR
)
"""


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute(_DDL)
    yield c
    c.close()


def _root_of(con) -> dict[str, str]:
    rows = con.execute(
        "SELECT id, model_group_id FROM canonical_models"
    ).fetchall()
    return {r[0]: r[1] for r in rows}


def _edges(*items: dict) -> str:
    return json.dumps(list(items))


def test_orphan_models_are_their_own_root(con):
    """No parent of either kind -> root = self."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            ("openai/gpt-4o", "openai", "[]", None, None),
            ("anthropic/claude", "anthropic", "[]", None, None),
        ],
    )
    _derive_model_root_id(con)
    assert _root_of(con) == {
        "openai/gpt-4o": "openai/gpt-4o",
        "anthropic/claude": "anthropic/claude",
    }


def test_version_variant_chain_collapses_when_group_null(con):
    """Dated snapshot (`axis: version`) collapses to its same-org pointer."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            ("xai/grok-4", "xai", "[]", None, None),
            (
                "xai/grok-4-0407",
                "xai",
                _edges({"id": "xai/grok-4", "relationship": "variant", "axis": "version"}),
                "xai/grok-4",
                None,
            ),
        ],
    )
    _derive_model_root_id(con)
    assert _root_of(con) == {
        "xai/grok-4": "xai/grok-4",
        "xai/grok-4-0407": "xai/grok-4",
    }


def test_multi_hop_identity_chain_when_group_null(con):
    """Quantized -> version -> root chain collapses transitively within org."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            ("acme/m", "acme", "[]", None, None),
            (
                "acme/m-2025-01",
                "acme",
                _edges({"id": "acme/m", "relationship": "variant", "axis": "version"}),
                "acme/m",
                None,
            ),
            (
                "acme/m-2025-01-fp8",
                "acme",
                _edges({"id": "acme/m-2025-01", "relationship": "quantized"}),
                None,
                None,
            ),
        ],
    )
    _derive_model_root_id(con)
    assert _root_of(con) == {
        "acme/m": "acme/m",
        "acme/m-2025-01": "acme/m",
        "acme/m-2025-01-fp8": "acme/m",
    }


def test_size_and_training_stage_variants_never_collapse(con):
    """Llama 3 8B/70B and Llama 3.1 8B/70B/405B stay distinct model groups
    even when `parent_model_id` points up the structural family tree."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            ("meta-llama/llama-3", "meta", "[]", None, "meta-llama/llama-3"),
            (
                "meta-llama/Meta-Llama-3-8B",
                "meta",
                _edges({"id": "meta-llama/llama-3", "relationship": "variant", "axis": "size"}),
                "meta-llama/llama-3",
                "meta-llama/Meta-Llama-3-8B",
            ),
            (
                "meta-llama/Meta-Llama-3-70B",
                "meta",
                _edges({"id": "meta-llama/llama-3", "relationship": "variant", "axis": "size"}),
                "meta-llama/llama-3",
                "meta-llama/Meta-Llama-3-70B",
            ),
            (
                "meta/llama-3-8b-chat",
                "meta",
                _edges({
                    "id": "meta-llama/Meta-Llama-3-8B",
                    "relationship": "variant",
                    "axis": "training_stage",
                }),
                "meta-llama/Meta-Llama-3-8B",
                "meta/llama-3-8b-chat",
            ),
            (
                "meta/llama-3-70b-chat",
                "meta",
                _edges({
                    "id": "meta-llama/Meta-Llama-3-70B",
                    "relationship": "variant",
                    "axis": "training_stage",
                }),
                "meta-llama/Meta-Llama-3-70B",
                "meta/llama-3-70b-chat",
            ),
            (
                "meta/llama-3-70b-chat-turbo",
                "meta",
                _edges({"id": "meta/llama-3-70b-chat", "relationship": "quantized"}),
                None,
                "meta/llama-3-70b-chat",
            ),
        ],
    )
    _derive_model_root_id(con)
    assert _root_of(con) == {
        "meta-llama/llama-3": "meta-llama/llama-3",
        "meta-llama/Meta-Llama-3-8B": "meta-llama/Meta-Llama-3-8B",
        "meta-llama/Meta-Llama-3-70B": "meta-llama/Meta-Llama-3-70B",
        "meta/llama-3-8b-chat": "meta/llama-3-8b-chat",
        "meta/llama-3-70b-chat": "meta/llama-3-70b-chat",
        "meta/llama-3-70b-chat-turbo": "meta/llama-3-70b-chat",
    }


def test_null_group_still_refuses_size_stage_tier_modality_and_cross_org(con):
    """When `model_group_id` is NULL, non-identity axes and cross-org edges
    do not collapse into their parent."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            ("xai/grok-2", "xai", "[]", None, None),
            (
                "xai/grok-2-mini",
                "xai",
                _edges({"id": "xai/grok-2", "relationship": "variant", "axis": "tier"}),
                "xai/grok-2",
                None,
            ),
            (
                "xai/grok-2-vision",
                "xai",
                _edges({"id": "xai/grok-2", "relationship": "variant", "axis": "modality"}),
                "xai/grok-2",
                None,
            ),
            ("microsoft/phi-4", "microsoft", "[]", None, None),
            (
                "unsloth/phi-4-bnb-4bit",
                "unsloth",
                _edges({"id": "microsoft/phi-4", "relationship": "quantized"}),
                None,
                None,
            ),
            (
                "community/phi-4-v0.1",
                "community",
                _edges({"id": "microsoft/phi-4", "relationship": "variant", "axis": "version"}),
                "microsoft/phi-4",
                None,
            ),
        ],
    )
    _derive_model_root_id(con)
    assert _root_of(con) == {
        "xai/grok-2": "xai/grok-2",
        "xai/grok-2-mini": "xai/grok-2-mini",
        "xai/grok-2-vision": "xai/grok-2-vision",
        "microsoft/phi-4": "microsoft/phi-4",
        "unsloth/phi-4-bnb-4bit": "unsloth/phi-4-bnb-4bit",
        "community/phi-4-v0.1": "community/phi-4-v0.1",
    }


def test_quantization_root_followed(con):
    """llama-3-70b-int4 has a registry-set model_group_id pointing at
    the unquantized base. Walk lands at the base."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            ("meta/llama-3-70b", "meta", "[]", None, None),
            ("meta/llama-3-70b-int4", "meta", "[]", None, "meta/llama-3-70b"),
        ],
    )
    _derive_model_root_id(con)
    assert _root_of(con) == {
        "meta/llama-3-70b": "meta/llama-3-70b",
        "meta/llama-3-70b-int4": "meta/llama-3-70b",
    }


def test_self_group_id_stops_even_with_variant_parent(con):
    """A row whose registry `model_group_id` is self stays its own group root
    even when `parent_model_id` points at a family ancestor."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            ("anthropic/claude", "anthropic", "[]", None, "anthropic/claude"),
            (
                "anthropic/claude-sonnet",
                "anthropic",
                _edges({"id": "anthropic/claude", "relationship": "variant"}),
                "anthropic/claude",
                "anthropic/claude-sonnet",
            ),
        ],
    )
    _derive_model_root_id(con)
    assert _root_of(con) == {
        "anthropic/claude": "anthropic/claude",
        "anthropic/claude-sonnet": "anthropic/claude-sonnet",
    }


def test_self_loop_and_two_node_cycle_terminate(con):
    """Cycles in `model_group_id` or `parents` terminate without looping."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            ("loopy", "org", "[]", None, "loopy"),
            ("a", "org", "[]", None, "b"),
            ("b", "org", "[]", None, "a"),
        ],
    )
    _derive_model_root_id(con)
    assert _root_of(con) == {"loopy": "loopy", "a": "b", "b": "a"}


def test_dangling_group_id_preserved(con):
    """A `model_group_id` pointing at an absent id terminates there."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            ("orphan", "org", "[]", None, "ghost-root"),
        ],
    )
    _derive_model_root_id(con)
    assert _root_of(con) == {"orphan": "ghost-root"}


def test_gate_refuses_poisoned_size_or_stage_collapse(con):
    """Bad input: a registry table whose `model_group_id` collapses a `size`
    edge into its family root must be refused loudly."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            ("meta-llama/llama-3", "meta", "[]", None, "meta-llama/llama-3"),
            (
                "meta-llama/Meta-Llama-3-8B",
                "meta",
                _edges({"id": "meta-llama/llama-3", "relationship": "variant", "axis": "size"}),
                "meta-llama/llama-3",
                "meta-llama/llama-3",
            ),
        ],
    )
    with pytest.raises(ValueError, match="non-identity variant edge"):
        _assert_model_groups_preserve_non_identity_axes(con)


def test_gate_refuses_dangling_size_collapse(con):
    """Bad input: a poisoned row whose `model_group_id` collapses onto a
    dangling non-identity parent absent from `canonical_models` must still
    be refused."""
    con.executemany(
        "INSERT INTO canonical_models VALUES (?, ?, ?, ?, ?)",
        [
            (
                "meta-llama/Meta-Llama-3-8B",
                "meta",
                _edges({"id": "meta-llama/llama-3", "relationship": "variant", "axis": "size"}),
                "meta-llama/llama-3",
                "meta-llama/llama-3",
            ),
        ],
    )
    with pytest.raises(ValueError, match="non-identity variant edge"):
        _derive_model_root_id(con)


def test_empty_table_is_noop(con):
    """No rows -> helper returns cleanly, column stays empty."""
    _derive_model_root_id(con)
    assert _root_of(con) == {}


def test_pre_fix_v27_stage_cache_cannot_resume(tmp_path):
    """Caches built at schema version 27 (which may carry collapsed
    `model_group_id` values) must be refused on `--from-stage` restore."""
    from eval_card_backend.canonicalise.cache import (
        CACHE_SCHEMA_VERSION,
        STAGE_OUTPUTS,
        StageCache,
    )

    assert CACHE_SCHEMA_VERSION >= 28
    con = duckdb.connect()
    try:
        cache = StageCache(tmp_path, "snap")
        for table in STAGE_OUTPUTS["A"]:
            con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT 1 AS x")
        cache.write_stage(con, "A")
        (cache.dir / "_cache_schema.json").write_text(
            json.dumps({"cache_schema_version": 27})
        )
        with pytest.raises(RuntimeError, match="cache_schema_version=27"):
            cache.restore_through(con, "A")
    finally:
        con.close()

