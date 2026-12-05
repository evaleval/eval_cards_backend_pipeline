"""Register the resolver and all helper UDFs against a DuckDB connection.

Single entry point: `register_udfs(con, resolver)`. Idempotent — re-registering
a UDF on an existing connection raises, so callers should use a fresh
connection per pipeline run.
"""
from __future__ import annotations

import inspect

from eval_entity_resolver.eee import extract_metric

from eval_card_backend import metric_meta_hotfix, slugs
from eval_card_backend.canonicalise import evalcard_tags, udfs


# Resolver methods the UDFs call, with the arguments this pipeline passes.
_REQUIRED_RESOLVER_API = {
    "resolve_structured_benchmark": ("row_metric_id",),
    "match_benchmark_in_dataset": (
        "row_name", "dataset_name", "source_config", "description",
    ),
}


def require_resolver_api(resolver) -> None:
    """Refuse a resolver that lacks a method or argument the UDFs call.

    The structured UDFs swallow resolver exceptions so one bad name never
    stops a bake; an older resolver would therefore fail on every row and
    silently turn that resolution off. Checked once, before the UDFs are
    registered."""
    missing = []
    for method, args in _REQUIRED_RESOLVER_API.items():
        probe = getattr(resolver, method, None)
        params = inspect.signature(probe).parameters if callable(probe) else {}
        missing += [f"{method}({arg}=...)" for arg in args if arg not in params]
    if missing:
        raise RuntimeError(
            f"{type(resolver).__module__}.{type(resolver).__name__} lacks "
            f"{', '.join(missing)}. The eval-entity-resolver installed is older "
            "than this pipeline: install it from an eval-entity-registry commit "
            "that has them (locally the sibling checkout; in CI the RESOLVER_REF "
            "that the registry data manifest's seed_git_sha names)."
        )


def register_udfs(con, resolver, metric_catch_all_ids: frozenset = frozenset()) -> None:
    (
        resolve_canonical_id_py,
        resolve_strategy_py,
        resolve_leaf_id_py,
        resolve_inference_platform_py,
        resolve_reasoning_effort_py,
        resolve_reasoning_tokens_py,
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
    ) = udfs.make_resolver_udfs(resolver, metric_catch_all_ids)

    con.create_function(
        "metric_from_evaluation_name", metric_from_evaluation_name_py,
        ["VARCHAR"] * 7, "VARCHAR",
        null_handling="special",
    )

    con.create_function(
        "metric_stated_catch_all", metric_stated_catch_all_py,
        ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )

    con.create_function(
        "resolve_metric_direct", resolve_metric_direct_py,
        ["VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "metric_name_wins", metric_name_wins_py,
        ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR"], "BOOLEAN",
        null_handling="special",
    )

    con.create_function(
        "resolve_canonical_id", resolve_canonical_id_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "resolve_strategy", resolve_strategy_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "resolve_leaf_id", resolve_leaf_id_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    # Model-resolution-rework per-row provenance: surfaced off the
    # resolver's ResolutionResult so each fact/view row can carry the
    # serving platform and the resolution provenance/granularity.
    con.create_function(
        "resolve_inference_platform", resolve_inference_platform_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "resolve_reasoning_effort", resolve_reasoning_effort_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "resolve_reasoning_tokens", resolve_reasoning_tokens_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "BIGINT",
        null_handling="special",
    )
    con.create_function(
        "resolve_resolution_source", resolve_resolution_source_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "resolve_resolution_granularity", resolve_resolution_granularity_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    # Structured metric-id pre-step: positionless registry-membership
    # resolution over the namespaced metric_config.metric_id segments,
    # consulted before the extract_metric flatten.
    con.create_function(
        "resolve_structured_metric_id", resolve_structured_metric_id_py,
        ["VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    # The tail of the same match: the scoring variant spelled after the
    # metric segment, which keeps side-by-side variants apart in Stage J.
    con.create_function(
        "resolve_structured_metric_qualifier",
        resolve_structured_metric_qualifier_py,
        ["VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    # Structured benchmark pre-step: the benchmark-side counterpart, probing
    # the dotted evaluation_name's segments against the benchmark vocabulary
    # instead of concatenating them. The third argument is the metric the row
    # resolved to, which decides whether an alias-only tail is a metric.
    con.create_function(
        "resolve_structured_benchmark_id", resolve_structured_benchmark_id_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "resolve_structured_benchmark_raw", resolve_structured_benchmark_raw_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "resolve_structured_benchmark_subset",
        resolve_structured_benchmark_subset_py,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    # The same match read as an observation role — whole / part / unknown.
    # A name the structured path could not read is a whole only when a
    # byte-exact alias names the benchmark the row resolved to (third
    # argument); otherwise it is recorded as unread. The fourth is the row's
    # metric, as for the structured pre-step.
    con.create_function(
        "resolve_benchmark_observation_role",
        resolve_benchmark_observation_role_py,
        ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    # The row's benchmark read inside its own stated dataset
    # (`source_data.dataset_name`), which outranks the folder-scoped and
    # global aliases when it has an opinion.
    in_dataset_id, in_dataset_evidence = udfs.make_dataset_scoped_benchmark_udfs(resolver)
    con.create_function(
        "resolve_benchmark_in_dataset", in_dataset_id,
        ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "resolve_benchmark_in_dataset_evidence", in_dataset_evidence,
        ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "clean_eval_name_udf",
        resolver.fallback_benchmark_raw,
        ["VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "extract_metric_udf",
        lambda v: extract_metric(v) if isinstance(v, str) else None,
        ["VARCHAR"], "VARCHAR",
        null_handling="special",
    )

    con.create_function(
        "fact_id_udf", udfs.fact_id_py,
        ["VARCHAR", "INTEGER"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "variant_key_udf", udfs.variant_key_py,
        ["JSON"], "VARCHAR",
        null_handling="special",
    )
    # `canonical_models.parents` is a JSON list of typed edges
    # (`{id, relationship}`). Take first `variant` edge and flatten.
    # TODO this will break for merged models
    con.create_function(
        "variant_parent_id_udf", udfs.variant_parent_id_py,
        ["VARCHAR"], "VARCHAR",
        null_handling="special",
    )

    # JSON-typed UDF params arrive from DuckDB as serialised strings; parse
    # before canonical_json json.dumps's the input, otherwise the result is
    # doubly encoded.
    from eval_card_backend.signals.setup import _coerce_json

    con.create_function(
        "canonical_json_udf",
        lambda v: udfs.canonical_json(_coerce_json(v, caller="canonical_json_udf")),
        ["JSON"], "VARCHAR",
        null_handling="special",
    )

    completeness_struct_type = (
        "STRUCT(completeness_score DOUBLE, total_fields_evaluated INTEGER, "
        "populated_count DOUBLE, missing_required_fields VARCHAR[], "
        'partial_fields STRUCT(field_path VARCHAR, score DOUBLE, '
        "populated_subitems INTEGER, total_subitems INTEGER)[])"
    )
    # Per-row completeness UDF. Card is benchmark-level (JOINed at Stage D);
    # the next three args are the row's source_metadata; the last two are
    # reserved evalcards fields (NULL today, columns reserved for future use).
    con.create_function(
        "compute_completeness_udf", udfs.compute_completeness_py,
        ["JSON", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR"],
        completeness_struct_type,
        null_handling="special",
    )
    # Stage E variant: the card comes from the per-run registry
    # (`udfs.set_card_registry`) by benchmark_id instead of riding on every
    # fact row.
    con.create_function(
        "compute_completeness_by_benchmark_udf",
        udfs.compute_completeness_by_benchmark_py,
        ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR"],
        completeness_struct_type,
        null_handling="special",
    )

    from eval_card_backend.canonicalise.benchpress_relationship import benchpress_relationship

    con.create_function(
        "benchpress_relationship_udf", benchpress_relationship,
        ["VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )

    # Group-level signal UDFs. `differing_setup_fields` is a list of
    # STRUCT(field, "values"); the UDF body produces those structs directly.
    group_row_type = (
        'STRUCT(fact_id VARCHAR, evaluation_id VARCHAR, score DOUBLE, '
        "generation_args VARCHAR, evaluator_relationship VARCHAR, "
        "source_organization_name VARCHAR)"
    )
    metric_cfg_type = (
        "STRUCT(metric_kind VARCHAR, metric_unit VARCHAR, "
        "min_score DOUBLE, max_score DOUBLE)"
    )
    variant_out_type = (
        "STRUCT(has_variant_divergence BOOLEAN, divergence_magnitude DOUBLE, "
        "threshold_used DOUBLE, threshold_basis VARCHAR, "
        'differing_setup_fields STRUCT(field VARCHAR, "values" JSON)[])'
    )
    cross_out_type = (
        "STRUCT(has_cross_party_divergence BOOLEAN, divergence_magnitude DOUBLE, "
        "threshold_used DOUBLE, threshold_basis VARCHAR, "
        'differing_setup_fields STRUCT(field VARCHAR, "values" JSON)[], '
        "organization_count INTEGER, "
        "scores_by_organization MAP(VARCHAR, DOUBLE))"
    )
    con.create_function(
        "compute_variant_divergence_udf",
        udfs.compute_variant_divergence_udf_body,
        [f"{group_row_type}[]", metric_cfg_type], variant_out_type,
        null_handling="special",
    )
    con.create_function(
        "compute_cross_party_divergence_udf",
        udfs.compute_cross_party_divergence_udf_body,
        [f"{group_row_type}[]", metric_cfg_type], cross_out_type,
        null_handling="special",
    )

    # Per-row metric-meta resolver. Both `canonical_metrics` (registry) and
    # the per-record `metric_config` (EEE) are sparse for kind/unit, so
    # Stage D can't read either directly. The UDF runs a layered chain
    # (registry → EEE → heuristic → default) and returns the five resolved
    # fields plus per-row provenance for kind and unit.
    metric_meta_out_type = (
        "STRUCT(metric_kind VARCHAR, metric_unit VARCHAR, "
        "min_score DOUBLE, max_score DOUBLE, lower_is_better BOOLEAN, "
        "lower_is_better_source VARCHAR, "
        "metric_kind_provenance VARCHAR, metric_unit_provenance VARCHAR)"
    )
    con.create_function(
        "derive_metric_meta_udf",
        udfs.derive_metric_meta_udf_body,
        [
            "JSON",      # eee_metric_config (per-record blob)
            "VARCHAR",   # registry_metric_kind   (today: NULL)
            "VARCHAR",   # registry_metric_unit   (today: NULL)
            "DOUBLE",    # registry_min_score
            "DOUBLE",    # registry_max_score
            "BOOLEAN",   # registry_lower_is_better
            "VARCHAR",   # metric_name (drives the regex heuristic)
            "VARCHAR",   # registry_score_type (binary|continuous|levels — feeds proportion-shape heuristic)
            "BOOLEAN",   # benchmark_lower_is_better (the benchmark's override)
        ],
        metric_meta_out_type,
        null_handling="special",
    )

    # View-layer slug UDFs. Producer-owned, RFC 3986 percent-encoded.
    con.create_function(
        "url_encode_udf", slugs.url_encode,
        ["VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "metric_summary_id_udf", slugs.metric_summary_id,
        ["VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    con.create_function(
        "is_summary_score_udf", slugs.is_summary_score,
        ["VARCHAR", "VARCHAR", "VARCHAR"], "BOOLEAN",
        null_handling="special",
    )

    # Producer-owned benchmark tagging (17-tag vocabulary, replaces
    # the old 5-bucket categorise_benchmark_udf). Returns a
    # JSON-encoded VARCHAR array of tags.
    con.create_function(
        "resolve_benchmark_tags_udf", evalcard_tags.resolve_benchmark_tags_json,
        ["VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )

    con.create_function(
        "extract_params_billions_udf", udfs.extract_params_billions_py,
        ["VARCHAR"], "DOUBLE",
        null_handling="special",
    )
    con.create_function(
        "classify_metric_group_udf", metric_meta_hotfix.classify_metric_group,
        ["VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )

    con.create_function(
        "lookup_known_issues_udf", udfs.lookup_known_issues_py,
        ["VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )

    con.create_function(
        "benchmark_priority_udf", udfs.benchmark_priority_py,
        ["VARCHAR"], "INTEGER",
        null_handling="special",
    )
