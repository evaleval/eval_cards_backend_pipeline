"""Python UDF wrappers used by the canonicalisation pipeline.

These are thin adapters over `signals/`, plus DuckDB type-coercion concerns
(`_coerce_json` on JSON-typed UDF params is mandatory, otherwise DuckDB hands
the body a `str` and dict access silently misbehaves).

All UDFs live here so `resolver_setup.py` can import-and-register cleanly.
"""
from __future__ import annotations

import functools
import json
import re
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from eval_card_backend.signals.comparability import (
    compute_cross_party_divergence_py as _compute_cross_party,
)
from eval_card_backend.signals.comparability import (
    compute_variant_divergence_py as _compute_variant,
)
from eval_card_backend.metric_meta_hotfix import derive_metric_meta
from eval_card_backend.signals.completeness import compute_completeness_py
from eval_card_backend.signals.setup import (
    canonical_json,
    fact_id_py,
    variant_key_py,
)

# Public surface: every name `resolver_setup.py` reaches as `udfs.<name>` plus
# the run-time helpers `pipeline.run` calls. The two divergence Python entry
# points (`compute_cross_party_divergence_py`, `compute_variant_divergence_py`)
# are NOT re-exported — DuckDB consumes the `*_udf_body` wrappers below
# instead, and the bare Python functions are imported under aliases for
# internal use only. Keeping `__all__` accurate silences F401 on these
# deliberate re-exports without re-introducing the misleading entries.
__all__ = [
    "canonical_json",
    "compute_completeness_by_benchmark_py",
    "compute_completeness_py",
    "set_card_registry",
    "compute_cross_party_divergence_udf_body",
    "compute_variant_divergence_udf_body",
    "derive_metric_meta",
    "derive_metric_meta_udf_body",
    "fact_id_py",
    "log_resolver_summary",
    "make_dataset_scoped_benchmark_udfs",
    "make_resolver_udfs",
    "reset_resolver_counters",
    "variant_parent_id_py",
    "variant_key_py",
]

log = logging.getLogger(__name__)


# Benchmark card per canonical benchmark_id, parsed once per run. The card is
# benchmark-level; shipping it per fact row through the Stage E UDFs meant
# serialising and re-parsing a multi-kilobyte document 700k+ times and made
# the card the widest column of every fact-grain table.
_CARDS_BY_BENCHMARK: dict[str, Any] = {}


def set_card_registry(con) -> int:
    """(Re)load `cards_raw` (one card per non-NULL benchmark_id, the same
    rows Stage D used to join) into the per-run registry. A missing table
    leaves the registry empty, which is what a NULL card join produced."""
    _CARDS_BY_BENCHMARK.clear()
    try:
        rows = con.execute(
            "SELECT benchmark_id, to_json(card) FROM cards_raw "
            "WHERE benchmark_id IS NOT NULL"
        ).fetchall()
    except Exception as exc:  # CatalogException: no cards in this connection
        log.debug("card registry: cards_raw unavailable (%s)", exc)
        return 0
    for benchmark_id, card_json in rows:
        _CARDS_BY_BENCHMARK[benchmark_id] = (
            json.loads(card_json) if card_json is not None else None
        )
    return len(_CARDS_BY_BENCHMARK)


def compute_completeness_by_benchmark_py(
    benchmark_id: str | None,
    source_type: str | None,
    source_organization_name: str | None,
    evaluator_relationship: str | None,
    lifecycle_status: str | None,
    preregistration_url: str | None,
) -> Any:
    # Explicit parameters: DuckDB derives the UDF arity from the signature.
    return compute_completeness_py(
        _CARDS_BY_BENCHMARK.get(benchmark_id),
        source_type,
        source_organization_name,
        evaluator_relationship,
        lifecycle_status,
        preregistration_url,
    )


def variant_parent_id_py(parents_json: str | None) -> str | None:
    """Extract the first `variant` edge id from the registry's
    `canonical_models.parents` column. Returns the in-family parent id
    or NULL when no variant edge is present.
    Tolerant of NULL / empty / malformed input."""
    from eval_entity_resolver.canonical_store import (
        decode_parents,
        variant_parent_id,
    )

    return variant_parent_id(decode_parents(parents_json))


# ---------------------------------------------------------------------------
# Resolver counters (shared module state — populated as Stage C runs).
# ---------------------------------------------------------------------------

miss_counter: Counter[str] = Counter()
miss_examples: dict[str, Counter[str]] = defaultdict(Counter)

# Caller-declared entity types that resolve against another type's vocabulary
# but are counted on their own line. An LLM judge is a model and resolves like
# one, but it is not a model anyone is evaluating: counting its misses as
# evaluated-model misses made a run with three unregistered judges look like a
# run with three unidentified subjects, and hid real model misses behind them.
# A model id's namespace is resolved as an org for the model's developer; most
# are community uploaders the registry has no row for, so their misses are not
# evaluator-org misses either.
_COUNTED_SEPARATELY: dict[str, str] = {"judge_model": "model", "developer_org": "org"}
exception_seen: set[tuple[str, str]] = set()
exception_counter: Counter[tuple[str, str]] = Counter()


def reset_resolver_counters() -> None:
    miss_counter.clear()
    miss_examples.clear()
    exception_seen.clear()
    exception_counter.clear()


# Module-level handle so `log_resolver_summary` can report cache hit-rate.
_resolve_cache_info: Any = None


def _tokens(text: str) -> list[str]:
    """Lowercase word tokens of a metric label; separators and punctuation
    are dropped so "Macro-Accuracy" and "macro accuracy" agree. Unicode
    letters count, so a non-Latin label is not silently tokenless."""
    return re.findall(r"[^\W_]+", (text or "").lower())


def make_resolver_udfs(resolver, metric_catch_all_ids: frozenset = frozenset()):
    """Bind `resolver` into UDF closures. Resolver is a `eval_entity_resolver.Resolver`
    instance, but typed as object so this module imports nothing at import time.

    Stage C calls resolve_canonical_id and resolve_strategy with the same
    (raw, entity_type, source_config) per row; caching the underlying resolver
    call halves the work and lets repeated raws across rows (most rows share
    the same model_raw / benchmark_raw / etc.) hit cache.
    """
    # Cache the resolver result struct so both UDFs read from the same memo.
    # 16k entries comfortably covers our scale (a few hundred unique entities
    # × 5 entity types × ~50 source_configs); LRU evicts beyond that.
    @functools.lru_cache(maxsize=16384)
    def _resolve_cached(raw: str, entity_type: str | None, source_config: str | None):
        return resolver.resolve(raw, entity_type, source_config)

    global _resolve_cache_info
    _resolve_cache_info = _resolve_cached.cache_info

    def resolve_canonical_id_py(
        raw: str | None, entity_type: str | None, source_config: str | None
    ) -> str | None:
        if not raw or not isinstance(raw, str) or not raw.strip():
            return None
        lookup_type = _COUNTED_SEPARATELY.get(entity_type, entity_type)
        try:
            result = _resolve_cached(raw, lookup_type, source_config)
        except Exception as e:
            key = (entity_type or "?", type(e).__name__)
            exception_counter[key] += 1
            if key not in exception_seen:
                exception_seen.add(key)
                log.warning(
                    "resolver raised %s on %s (first occurrence): "
                    "raw=%r config=%r err=%s",
                    type(e).__name__, entity_type, raw, source_config, e,
                )
            return None
        if result.canonical_id is None:
            miss_counter[entity_type or "?"] += 1
            miss_examples[entity_type or "?"][raw] += 1
        return result.canonical_id

    def resolve_strategy_py(
        raw: str | None, entity_type: str | None, source_config: str | None
    ) -> str:
        if not raw or not isinstance(raw, str) or not raw.strip():
            return "no_match"
        try:
            return _resolve_cached(raw, entity_type, source_config).strategy
        except Exception:
            return "no_match"

    def resolve_leaf_id_py(
        raw: str | None, entity_type: str | None, source_config: str | None
    ) -> str | None:
        """Return `resolved_leaf_id` — the originally-matched canonical
        before any root-collapse. Equals `canonical_id` when no
        version/quantized chain is collapsed. Used by Stage J's model
        view to surface dated-snapshot release_date via leaf-coalesce
        even though the row's `model_id` is root-grain."""
        if not raw or not isinstance(raw, str) or not raw.strip():
            return None
        try:
            result = _resolve_cached(raw, entity_type, source_config)
        except Exception:
            return None
        return result.resolved_leaf_id

    def _resolve_field(field: str):
        """Build a UDF that surfaces one scalar field off the resolver's
        ResolutionResult for the resolved raw value. Used to thread the
        model-resolution-rework per-row provenance fields
        (`inference_platform`, `resolution_source`,
        `resolution_granularity`) from the resolver output into the
        producer's view layer without re-resolving. NULL-safe and
        exception-safe like the other resolver UDFs."""

        def _py(
            raw: str | None, entity_type: str | None, source_config: str | None
        ) -> str | None:
            if not raw or not isinstance(raw, str) or not raw.strip():
                return None
            try:
                result = _resolve_cached(raw, entity_type, source_config)
            except Exception:
                return None
            return getattr(result, field, None)

        return _py

    def resolve_protocol_condition_py(
        raw: str | None, entity_type: str | None, source_config: str | None
    ) -> str | None:
        """The run condition the raw id states: its effort tier, its
        thinking-token budget and its evaluation setup (`run_setup`, keyed
        by kind), as one canonical JSON object with sorted keys and absent
        keys left out. The setup kinds pass through as the resolver names
        them. NULL when the id states none."""
        if not raw or not isinstance(raw, str) or not raw.strip():
            return None
        try:
            result = _resolve_cached(raw, entity_type, source_config)
        except Exception:
            return None
        stated = {
            **(getattr(result, "run_setup", None) or {}),
            "reasoning_effort": getattr(result, "reasoning_effort", None),
            "reasoning_tokens": getattr(result, "reasoning_tokens", None),
        }
        stated = {k: v for k, v in stated.items() if v is not None}
        return canonical_json(stated) if stated else None

    resolve_inference_platform_py = _resolve_field("inference_platform")
    resolve_resolution_source_py = _resolve_field("resolution_source")
    resolve_resolution_granularity_py = _resolve_field("resolution_granularity")

    @functools.lru_cache(maxsize=4096)
    def _structured_metric_cached(raw_id: str, source_config: str | None):
        return resolver.resolve_structured_metric(
            raw_id, source_config, catch_all_ids=metric_catch_all_ids
        )

    def _structured_metric(raw_id: str | None, source_config: str | None):
        """The structured match for a namespaced `metric_config.metric_id`,
        or None. Shared by the id and qualifier UDFs so both read one
        decision.

        Fail-safe: with no catch-all flags in the registry data (a
        pre-catch-all revision), raw field names like `.score` and aggregate
        labels like `.overall` would outrank prose — so the pre-step disables
        itself outright rather than regress."""
        if not metric_catch_all_ids:
            return None
        if not raw_id or not isinstance(raw_id, str) or not raw_id.strip():
            return None
        try:
            return _structured_metric_cached(raw_id, source_config)
        except Exception:
            return None

    def resolve_metric_direct_py(
        raw_name: str | None, source_config: str | None
    ) -> str | None:
        """The record's own `metric_config.metric_name` tried as a metric
        alias, before any keyword extraction. A name the registry carries
        ("Macro Accuracy", "Median Win Rate", "Length-Controlled Win Rate")
        is more reliable than what the keyword extractor guesses from it
        (accuracy, win-rate, win-rate), which is how those became mis-merges.
        Returns NULL on a miss or on a catch-all hit (a bare "Score" says
        nothing), so Stage C falls through to extract_metric unchanged.

        Fail-safe like the structured pre-step: with no catch-all flags in
        the registry data this pre-step disables itself."""
        if not metric_catch_all_ids:
            return None
        if not raw_name or not isinstance(raw_name, str) or not raw_name.strip():
            return None
        try:
            result = _resolve_cached(raw_name, "metric", source_config)
        except Exception:
            return None
        if result.canonical_id is None or result.canonical_id in metric_catch_all_ids:
            return None
        return result.canonical_id

    def _name_refines(name: str, extracted: str) -> bool:
        """Does `name` say more than the keyword extraction found: every token
        of the keyword appears in the name, and the name has more ("Macro
        Accuracy" refines "Accuracy")."""
        name_tokens = set(_tokens(name))
        ext_tokens = set(_tokens(extracted))
        return bool(ext_tokens) and ext_tokens < name_tokens

    def metric_name_wins_py(
        metric_name: str | None,
        description: str | None,
        extracted: str | None,
        source_config: str | None,
    ) -> bool:
        """Should the record's own metric_name decide the metric, rather than
        what keyword extraction found in the description?

        The name wins when it resolves to a non-catch-all metric AND one of:
          - the record has no description (the name is the only signal);
          - extraction found nothing, or only a catch-all ("Score");
          - the name REFINES what extraction found: every token of the
            extracted keyword appears in the name ("Macro Accuracy" refines
            "Accuracy"), so the name is the more specific reading.
        Otherwise the description keeps winning, which covers the case where
        it is the more specific one ("Task success rate" beside metric_name
        "Success Rate"; "final_acc" beside "Accuracy")."""
        direct = resolve_metric_direct_py(metric_name, source_config)
        if direct is None:
            return False
        if not description or not isinstance(description, str) or not description.strip():
            return True
        if not extracted or not isinstance(extracted, str) or not extracted.strip():
            return True
        try:
            ext = _resolve_cached(extracted, "metric", source_config).canonical_id
        except Exception:
            return True
        if ext is None or ext in metric_catch_all_ids:
            return True
        if ext == direct:
            return False
        return _name_refines(metric_name, extracted)

    def metric_id_wins_py(
        metric_id: str | None,
        metric_text: str | None,
        extracted: str | None,
        source_config: str | None,
    ) -> bool:
        """Should the record's own undotted `metric_id` decide the metric,
        rather than a keyword extraction found inside `metric_text` (the
        description, else the name)?

        The id wins when it IS a registry metric id (spelled exactly, not an
        alias of one, and not a catch-all) and the keyword names a different
        specific metric: "the judge ranks the two outputs" beside `win-rate`,
        "mean average precision at rank 10" beside `map-at-10`. Whether the
        two metrics point the same way makes no difference: a keyword in a
        sentence is no better evidence when it happens to agree.

        The text keeps winning when it is the more specific statement:
          - the whole text, or the X of an "X on Y" text, is itself a metric
            name (`final_acc` beside `accuracy`; "Task success rate" beside
            `success-rate`; "Exact match on GSM8K" beside `accuracy`);
          - the keyword refines the id ("Length-Controlled Win Rate" beside
            `win-rate`), by the test `metric_name_wins` applies.
        A namespaced id is the structured pre-step's to read, and a keyword
        that is a catch-all or unknown is no competing metric.

        Fail-safe like the other pre-steps: off without catch-all flags."""
        if not metric_catch_all_ids:
            return False
        if not all(isinstance(v, str) and v.strip() for v in (metric_id, metric_text, extracted)):
            return False
        stated = metric_id.strip()
        if "." in stated or "/" in stated or stated in metric_catch_all_ids:
            return False
        try:
            if _resolve_cached(stated, "metric", source_config).canonical_id != stated:
                return False
            found = _resolve_cached(extracted, "metric", source_config).canonical_id
            if found is None or found == stated or found in metric_catch_all_ids:
                return False
            whole = metric_text.strip()
            for name in (whole, re.split(r"\s+on\s+", whole, maxsplit=1, flags=re.IGNORECASE)[0]):
                if resolver.resolve(
                    name, "metric", source_config, mode="exact"
                ).canonical_id is not None:
                    return False
        except Exception:
            return False
        return not _name_refines(extracted, stated)

    def metric_stated_catch_all_py(
        metric_name: str | None,
        metric_id: str | None,
        description: str | None,
        extracted: str | None,
        source_config: str | None,
    ) -> str | None:
        """The record's own catch-all metric statement, when that is all the
        record says and extraction only guessed.

        `extract_metric` passes a 2-3 word phrase through unchanged and cuts
        prose at " on ", in case the result is an alias ("Refusal Rate",
        "Equivalent (CoT)"). When the registry does not know the phrase it
        was a guess at free text: a slice label ("BBQ — Age") or the subject
        of a sentence ("MM-ClawBench evaluates models"), not a metric. If the
        record itself states a catch-all (its metric_name resolves to one,
        or its namespaced metric_id names exactly one and nothing else),
        that statement is the metric and this returns its spelling.

        NULL, so the extraction stands, for a description the registry
        recognises, for a single bare token (a harness metric key such as
        `final_stderr` or `mean` is the most specific thing the record
        says), and for a record that states no catch-all (a name the
        registry lacks is a gap to show, not a `score`).

        Fail-safe like the other pre-steps: off without catch-all flags."""
        if not metric_catch_all_ids:
            return None
        if not description or not isinstance(description, str) or not description.strip():
            return None
        if not extracted or not isinstance(extracted, str):
            return None
        if len(extracted.split()) < 2:
            return None
        try:
            if _resolve_cached(extracted, "metric", source_config).canonical_id is not None:
                return None
        except Exception:
            return None
        if metric_name and isinstance(metric_name, str) and metric_name.strip():
            try:
                named = _resolve_cached(metric_name, "metric", source_config).canonical_id
            except Exception:
                named = None
            if named in metric_catch_all_ids:
                return metric_name.strip()
            if named is not None:
                return None
        if not metric_id or not isinstance(metric_id, str) or not metric_id.strip():
            return None
        try:
            # No catch-all set passed: a lone catch-all segment is then
            # reported like any other single disclosed metric.
            stated = resolver.resolve_structured_metric(metric_id, source_config)
        except Exception:
            return None
        if stated is not None and stated.canonical_id in metric_catch_all_ids:
            return stated.matched_segment
        return None

    def metric_from_evaluation_name_py(
        evaluation_name: str | None,
        metric_id: str | None,
        metric_name: str | None,
        description: str | None,
        extracted: str | None,
        source_config: str | None,
        dataset_name: str | None,
    ) -> str | None:
        """The record's `evaluation_name`, when it is the only place the record
        names its metric.

        AlpacaEval's leaderboard records state no `metric_id` and no
        `metric_name`; the measurement is the row's name ("Win Rate",
        "Average Response Length") and the description is a sentence with no
        metric keyword in it, so extraction returns the catch-all for both and
        a win rate and a token count share one cell.

        Returns the name only when ALL hold:
          - the record has no `metric_id` and no `metric_name`;
          - it has a description, and extraction from it found only a
            catch-all, or a keyword the name refines by the same test
            `metric_name_wins` applies ("Discrete Win Rate" beside a
            description that only says "win rate");
          - the name resolves to a non-catch-all metric on the registry's
            exact or normalized tier (global aliases and those scoped to this
            row's source) — never a fuzzy or keyword match;
          - the name is not also a benchmark, nor a part of the dataset the
            row states.
        A name the registry flags as a catch-all (`Score`, `Average`) is
        never a specific metric, so it never wins here.
        NULL otherwise, so the row resolves exactly as it did."""
        if not metric_catch_all_ids:
            return None

        def _blank(value) -> bool:
            return not isinstance(value, str) or not value.strip()

        if _blank(evaluation_name) or not _blank(metric_id) or not _blank(metric_name):
            return None
        if _blank(description) or _blank(extracted):
            return None
        name = evaluation_name.strip()
        try:
            guessed = _resolve_cached(extracted, "metric", source_config).canonical_id
            named = resolver.resolve(name, "metric", source_config, mode="exact")
            if named.canonical_id is None or named.canonical_id in metric_catch_all_ids:
                return None
            if guessed not in metric_catch_all_ids and (
                guessed is None
                or guessed == named.canonical_id
                or not _name_refines(name, extracted)
            ):
                return None
            if named.strategy not in ("exact", "normalized"):
                return None
            if resolver.resolve(name, "benchmark", source_config, mode="exact").canonical_id:
                return None
            if resolver.match_benchmark_in_dataset(
                name, dataset_name, source_config, description
            ) is not None:
                return None
        except Exception:
            return None
        return name

    def resolve_structured_metric_id_py(
        raw_id: str | None, source_config: str | None
    ) -> str | None:
        """Positionless registry-membership resolution over the namespaced
        `metric_config.metric_id` segments (see
        Resolver.resolve_structured_metric_id). NULL on any miss/deferral
        so Stage C falls through to the extract_metric path."""
        match = _structured_metric(raw_id, source_config)
        return match.canonical_id if match is not None else None

    def resolve_structured_metric_qualifier_py(
        raw_id: str | None, source_config: str | None
    ) -> str | None:
        """The tail the structured metric match spelled after the segment
        that named the metric (`gpqa.accuracy.strict` -> `strict`). NULL
        when the id carries no tail, when the tail is only an aggregate
        marker, or when the whole id matched a registry alias.

        Stage D appends it to the metric key so scoring variants the source
        reports side by side stay separate observations instead of pooling
        into one median."""
        match = _structured_metric(raw_id, source_config)
        return match.qualifier if match is not None else None

    @functools.lru_cache(maxsize=4096)
    def _structured_benchmark_cached(
        raw_name: str, source_config: str | None, row_metric_id: str | None
    ):
        return resolver.resolve_structured_benchmark(
            raw_name, source_config, row_metric_id=row_metric_id
        )

    def _structured_benchmark(
        raw_name: str | None, source_config: str | None, row_metric_id: str | None
    ):
        """Segment-wise registry-membership resolution over a dotted
        `evaluation_name` (see Resolver.resolve_structured_benchmark). None
        on any miss so Stage C falls back to the clean_eval_name path.

        `row_metric_id` is the metric the row resolved to: a trailing segment
        that only an alias makes a metric is a metric tail only when that
        alias names it (`xstest.CD` on a `score` row is a category)."""
        if not raw_name or not isinstance(raw_name, str) or not raw_name.strip():
            return None
        try:
            return _structured_benchmark_cached(raw_name, source_config, row_metric_id)
        except Exception:
            return None

    def resolve_structured_benchmark_id_py(
        raw_name: str | None, source_config: str | None,
        row_metric_id: str | None = None,
    ) -> str | None:
        match = _structured_benchmark(raw_name, source_config, row_metric_id)
        return match.canonical_id if match is not None else None

    def resolve_structured_benchmark_raw_py(
        raw_name: str | None, source_config: str | None,
        row_metric_id: str | None = None,
    ) -> str | None:
        """The surface form the structured match recorded: the winning
        benchmark segment plus its subset segments. Carries the subset so
        `_apply_slice_key` still sees a per-subset raw."""
        match = _structured_benchmark(raw_name, source_config, row_metric_id)
        return match.benchmark_raw if match is not None else None

    def resolve_structured_benchmark_subset_py(
        raw_name: str | None, source_config: str | None,
        row_metric_id: str | None = None,
    ) -> str | None:
        """The REAL subset the structured match found, or NULL.

        A subset the registry claims as part of the benchmark's own name is
        not a subset of it: `polyglotoxicityprompts.….small_overall` resolves
        through an alias on the whole joined spelling, so the row measured the
        benchmark, while `mmlu.mmlu.anatomy` resolves on the segment and
        `anatomy` really is one subject of MMLU. This returns NULL for the
        first and `anatomy` for the second, which is what the value rule needs
        to tell a whole observation from a part. `benchmark_raw` keeps the
        full spelling for the display slice either way."""
        match = _structured_benchmark(raw_name, source_config, row_metric_id)
        if match is None or match.subset_is_identity:
            return None
        return match.subset

    def resolve_benchmark_observation_role_py(
        raw_name: str | None, source_config: str | None,
        benchmark_id: str | None, row_metric_id: str | None = None,
    ) -> str:
        """What the row is VERIFIED to have observed: `whole`, `part`, or
        `unknown`.

        The structured path answers for dotted names. A FLAT name (no dots,
        spaces: most of HELM) is read by the plain alias index instead, and
        one of its answers is a verification too: a byte-exact alias, scoped
        or global, is the registry stating that this spelling, as written,
        IS the benchmark it points at. `MMLU All Subjects` -> `mmlu` is such
        a statement, and the row is a whole observation of `mmlu`. A flat
        name that hits a slice child the same way (`Anatomy` scoped to HELM
        -> `mmlu-anatomy`) is the whole of that child's own cell, exactly as
        a structured `bfcl_v3.simple` is; relative to the parent it is a
        part, and it sits in the child's cell rather than the parent's.

        The exact hit has to land on the benchmark the row was RESOLVED to
        (`benchmark_id`): a later hotfix or slice promotion that moved the
        row to another canonical leaves the alias statement about a
        different benchmark, so the row stays `unknown`.

        `normalized` and fuzzy hits state that two spellings probably mean
        one benchmark and nothing about what the row measured; those rows
        stay `unknown` and pool exactly as they always have, the label just
        stops asserting something resolution never checked."""
        match = _structured_benchmark(raw_name, source_config, row_metric_id)
        if match is not None:
            return match.observation_role
        if not raw_name or not isinstance(raw_name, str) or benchmark_id is None:
            return "unknown"
        try:
            result = _resolve_cached(
                resolver.fallback_benchmark_raw(raw_name, source_config),
                "benchmark",
                source_config,
            )
        except Exception:
            return "unknown"
        if result.strategy == "exact" and result.canonical_id == benchmark_id:
            return "whole"
        return "unknown"

    return (
        resolve_canonical_id_py,
        resolve_strategy_py,
        resolve_leaf_id_py,
        resolve_inference_platform_py,
        resolve_protocol_condition_py,
        resolve_resolution_source_py,
        resolve_resolution_granularity_py,
        resolve_structured_metric_id_py,
        resolve_structured_metric_qualifier_py,
        resolve_structured_benchmark_id_py,
        resolve_structured_benchmark_raw_py,
        resolve_structured_benchmark_subset_py,
        resolve_benchmark_observation_role_py,
        resolve_metric_direct_py,
        metric_name_wins_py,
        metric_stated_catch_all_py,
        metric_from_evaluation_name_py,
        metric_id_wins_py,
    )


def make_dataset_scoped_benchmark_udfs(resolver):
    """`(resolve_benchmark_in_dataset, resolve_benchmark_in_dataset_evidence)`
    over `(row_name, dataset_name, source_config, description)`: the benchmark
    the row names inside the dataset the row states, and the evidence that
    placed it; each NULL for no opinion (see
    `Resolver.match_benchmark_in_dataset`)."""

    @functools.lru_cache(maxsize=16384)
    def _cached(row_name, dataset_name, source_config, description):
        return resolver.match_benchmark_in_dataset(
            row_name, dataset_name, source_config, description
        )

    def _match(row_name, dataset_name, source_config, description):
        if not isinstance(row_name, str) or not isinstance(dataset_name, str):
            return None
        if not isinstance(description, str):
            description = None
        return _cached(row_name, dataset_name, source_config, description)

    def resolve_benchmark_in_dataset_py(
        row_name: str | None, dataset_name: str | None,
        source_config: str | None, description: str | None,
    ) -> str | None:
        match = _match(row_name, dataset_name, source_config, description)
        return match.canonical_id if match is not None else None

    def resolve_benchmark_in_dataset_evidence_py(
        row_name: str | None, dataset_name: str | None,
        source_config: str | None, description: str | None,
    ) -> str | None:
        match = _match(row_name, dataset_name, source_config, description)
        return match.evidence if match is not None else None

    return resolve_benchmark_in_dataset_py, resolve_benchmark_in_dataset_evidence_py


def log_resolver_summary(top_n: int = 10) -> None:
    """End-of-run resolver summary. Called by `pipeline.run` after Stage I."""
    log.info("=== resolver summary ===")
    if _resolve_cache_info is not None:
        info = _resolve_cache_info()
        total = info.hits + info.misses
        rate = (info.hits / total) if total else 0.0
        log.info(
            "  resolve cache: %d calls, %d hits (%.1f%%), %d misses, %d entries",
            total, info.hits, rate * 100, info.misses, info.currsize,
        )
    if not miss_counter:
        log.info("  (no resolver misses)")
    for entity_type, count in miss_counter.most_common():
        examples = miss_examples[entity_type].most_common(top_n)
        sample_str = ", ".join(f"{raw!r}×{n}" for raw, n in examples)
        label = (
            f"{entity_type} (resolved as {_COUNTED_SEPARATELY[entity_type]})"
            if entity_type in _COUNTED_SEPARATELY
            else entity_type
        )
        log.info(
            "  %s: %d no_match across %d distinct raws — top: %s",
            label,
            count,
            len(miss_examples[entity_type]),
            sample_str,
        )
    if exception_counter:
        log.warning("--- resolver exceptions ---")
        for (entity_type, exc), count in exception_counter.most_common():
            log.warning("  %s/%s: %d occurrences", entity_type, exc, count)
    else:
        log.info("(no resolver exceptions)")


# ---------------------------------------------------------------------------
# DuckDB-friendly wrappers around the divergence UDFs.
# ---------------------------------------------------------------------------
#
# DuckDB hands STRUCT-list params over to Python as a list of dicts.
# `compute_variant_divergence_py` consumes that shape directly. The wrapper
# below converts the divergence dict (or None) into the STRUCT shape DuckDB
# expects: when None, every field is None.


def _empty_variant_struct() -> dict:
    return {
        "has_variant_divergence": None,
        "divergence_magnitude": None,
        "threshold_used": None,
        "threshold_basis": None,
        "differing_setup_fields": None,
    }


def _empty_cross_party_struct() -> dict:
    return {
        "has_cross_party_divergence": None,
        "divergence_magnitude": None,
        "threshold_used": None,
        "threshold_basis": None,
        "differing_setup_fields": None,
        "organization_count": None,
        "scores_by_organization": None,
    }


def compute_variant_divergence_udf_body(rows, metric_config) -> dict:
    rows = [dict(r) for r in rows] if rows else []
    out = _compute_variant(rows, metric_config)
    return out if out is not None else _empty_variant_struct()


def compute_cross_party_divergence_udf_body(rows, metric_config) -> dict:
    rows = [dict(r) for r in rows] if rows else []
    out = _compute_cross_party(rows, metric_config)
    return out if out is not None else _empty_cross_party_struct()


def derive_metric_meta_udf_body(
    eee_metric_config,
    registry_metric_kind,
    registry_metric_unit,
    registry_min_score,
    registry_max_score,
    registry_lower_is_better,
    metric_name,
    registry_score_type,
    benchmark_lower_is_better=None,
    registry_direction=None,
) -> dict:
    """DuckDB wrapper for `metric_meta_hotfix.derive_metric_meta`.

    The first arg arrives from DuckDB as a JSON string (the per-record EEE
    `metric_config` blob). Parse on entry per the JSON-UDF convention.
    """
    from eval_card_backend.signals.setup import _coerce_json
    parsed_mc = _coerce_json(eee_metric_config, caller="derive_metric_meta_udf")
    return derive_metric_meta(
        parsed_mc,
        registry_metric_kind,
        registry_metric_unit,
        registry_min_score,
        registry_max_score,
        registry_lower_is_better,
        metric_name,
        registry_score_type=registry_score_type,
        benchmark_lower_is_better=benchmark_lower_is_better,
        registry_direction=registry_direction,
    )


# A size token: digits and a `T`/`B`/`M` unit, not glued to letters, digits
# or a `.` on either side, so `A3B`, `BF16` and the fraction of `A2.5B` are
# never sizes. `_` counts as a delimiter. `10_7b` reads as 10.7B, `_` standing
# for the decimal point, unless the integer part itself follows a `_`
# (`v9_2_14B` is a version then 14B).
_PARAM_RE = re.compile(
    r"(?<![a-z0-9.])(?:(\d+)_(\d+)|(\d+(?:\.\d+)?))\s*([tmb])(?![a-z0-9])",
    re.IGNORECASE,
)
_PARAM_MULTIPLIERS = {"t": 1000, "b": 1, "m": 0.001}
# A count followed by what it counts is a data size or a training length
# (`50b-tokens`, `2.5b-data`, `0.35M fine-tuning`), never the model's size.
_DATA_COUNT_RE = re.compile(
    r"[\s_-]*(?:tokens?|toks|data|pairs|samples|images|words|steps?|iters?|iterations|fine[\s_-]?tuning)\b",
    re.IGNORECASE,
)
# A whole number glued to a word other than a `v` version, just before the
# `_` that precedes a whole size token: `lareneg1_78B` is 1.78B and
# `llama31_8B` is 8B, so the name does not say which. A `.` on either side
# rules out the decimal reading (`qwen3.8_27b`, `dolma3_8.9B`).
_GLUED_NUMBER_BEFORE_RE = re.compile(r"(?<![vV\d.])(?<=[A-Za-z])\d+_$")


def extract_params_billions_py(model_name: str | None) -> float | None:
    """Best-effort parameter count extraction from a model name string.

    Only the part after the last `/` is read: the namespace names an org
    (`1024m/PHI-4-Hindi`). A `B`/`T` token wins over an `M` token (`7B ...
    1M` is a 7B model with a 1M-token context), and a token set off by
    spaces or hyphens wins over one touching a `_` (`8B-...-Iter1_bt_2b` is
    8B). An `M` token of exactly 1 is the context tag (`1M`), not a size. A
    count followed by `tokens`, `data`, `pairs`, `steps`, `fine-tuning`
    and the like is a data size or a training length.
    A whole token after `<word><whole number>_` is not read: the number may
    be its integer part (`lareneg1_78B`) or a version (`llama31_8B`).
    """
    if not model_name:
        return None
    name = model_name.rsplit("/", 1)[-1]
    ranked: dict[tuple[bool, bool], list[float]] = {}
    for match in _PARAM_RE.finditer(name):
        unit = match.group(4).lower()
        follows_underscore = match.start() > 0 and name[match.start() - 1] == "_"
        if match.group(1) is not None and not follows_underscore:
            value = float(f"{match.group(1)}.{match.group(2)}")
            touches_underscore = False
        else:
            value = float(match.group(2) if match.group(1) is not None else match.group(3))
            touches_underscore = match.group(1) is not None or follows_underscore
        touches_underscore = touches_underscore or name[match.end():match.end() + 1] == "_"
        if value == 0 or (unit == "m" and value == 1):
            continue
        if _DATA_COUNT_RE.match(name, match.end()):
            continue
        if (follows_underscore and "." not in match.group(0)
                and _GLUED_NUMBER_BEFORE_RE.search(name, 0, match.start())):
            continue
        ranked.setdefault((unit != "m", not touches_underscore), []).append(
            value * _PARAM_MULTIPLIERS[unit]
        )
    for rank in ((True, True), (True, False), (False, True), (False, False)):
        if ranked.get(rank):
            return ranked[rank][-1]
    return None


_BENCHMARK_PRIORITY_TIERS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (10, re.compile(r"\b(?:swe[\-_]?bench|terminal[\-_]?bench|tau[\-_]?bench|agent|browsecomp)\b", re.I)),
    (9,  re.compile(r"\b(?:gpqa|mmlu[\-_]?pro|mmlu|bbh|ifeval|math|aime|gsm8k|minerva)\b", re.I)),
    (8,  re.compile(r"\b(?:humaneval|livecodebench|mbpp|codecontests|apps)\b", re.I)),
    (7,  re.compile(r"\b(?:mmmu|seed[\-_]?bench|vision|vqa|multimodal)\b", re.I)),
    (6,  re.compile(r"\b(?:mt[\-_]?bench|arena[\-_]?hard|alpacaeval|reward[\-_]?bench|truthfulqa)\b", re.I)),
    (5,  re.compile(r"\b(?:fairness|bias|safety|toxic|harmful|robust|privacy)\b", re.I)),
)


def benchmark_priority_py(benchmark_key: str | None) -> int:
    """Return priority tier (higher = more important). Default 0."""
    if not benchmark_key:
        return 0
    for tier, pattern in _BENCHMARK_PRIORITY_TIERS:
        if pattern.search(benchmark_key):
            return tier
    return 0


_KNOWN_ISSUES_PATH = (
    Path(__file__).resolve().parent.parent / "registry" / "benchmark_known_issues.json"
)


def _normalise_ki(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _load_known_issues() -> dict[str, str]:
    if not _KNOWN_ISSUES_PATH.exists():
        return {}
    raw = json.loads(_KNOWN_ISSUES_PATH.read_text(encoding="utf-8"))
    return {
        _normalise_ki(key): json.dumps(entries)
        for key, entries in raw.get("issues", {}).items()
    }


# Built at import and never mutated. DuckDB calls the lookup from several
# worker threads at once, so an index filled on first call is visible to the
# other threads while it is still empty.
_KNOWN_ISSUES_INDEX: dict[str, str] = _load_known_issues()


def lookup_known_issues_py(benchmark_id: str | None, display_name: str | None) -> str | None:
    """Return JSON array of known issues for a benchmark, or NULL."""
    idx = _KNOWN_ISSUES_INDEX
    if not idx:
        return None
    for candidate in (benchmark_id, display_name):
        if not candidate:
            continue
        key = _normalise_ki(candidate)
        if key in idx:
            return idx[key]
    return None
