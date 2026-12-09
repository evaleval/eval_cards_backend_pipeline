"""Canonicalisation pipeline orchestrator.

End-to-end flow:
  1. Resolve upstream snapshots (EEE, registry, cards) — fetch if missing.
  2. Preflight: hard-fail on empty EEE / empty registry; warn on missing cards.
  3. Build a DuckDB connection, register the resolver + helper UDFs.
  4. Load all three sources into in-memory tables (Stages A–B).
  5. Resolve identity (Stage C), flatten + JOIN dims (D), per-row signals (E),
     group signals (F), dim materialisation (G), completeness (H).
  6. Emit parquets (Stage I) + snapshot_meta.json sidecar.
  7. Print resolver / coercion / row-count summary.

Stage caching: each stage's terminal output tables are written to
`<cache_root>/<snapshot>/<table>.parquet` after the stage runs (unless
`no_cache=True`). When `from_stage=X` is set, the orchestrator restores
cached outputs for prior stages and starts compute at X. When `to_stage=Y`
is set, the orchestrator stops after Y (no warehouse emit, no snapshot
meta sidecar — the cache dir is the result). See
`canonicalise/cache.py` for the per-stage table contract.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import duckdb

from eval_card_backend.canonicalise.sidecars import _json_finite
from eval_card_backend.canonicalise import sidecars, stages, udfs
from eval_card_backend.canonicalise.cache import (
    STAGE_ORDER,
    StageCache,
    _make_snapshot_id,
    _snapshot_dir_name,
    discover_latest_snapshot,
    normalize_snapshot_id,
    validate_letter,
)
from eval_card_backend import datafix
from eval_card_backend.canonicalise.resolver_setup import (
    register_udfs,
    require_resolver_api,
)
from eval_card_backend.config import (
    BENCHMARK_METADATA_DATASET_REPO,
    EEE_DATASET_REPO,
    EEE_GATED_PRIVATE_DATASET_REPO,
    EEE_PRIVATE_DATASET_REPO,
    ENTITY_REGISTRY_DATASET_REPO,
    IGNORED_CONFIGS,
    Settings,
)
from eval_card_backend.metric_meta_hotfix import (
    log_metric_meta_summary,
    reset_provenance_counter,
)
from eval_card_backend.signals.setup import (
    log_json_coerce_summary,
    reset_json_coerce_counter,
)
from eval_card_backend.sources import (
    benchmark_cards,
    collections as collections_src,
    eee,
    registry as registry_src,
)
from eval_card_backend.sources._revision_cache import is_hand_built

log = logging.getLogger(__name__)

PRIVATE_BUILD_MARKER = "PRIVATE_BUILD"
BUILD_COMPLETE_FILE = "BUILD_COMPLETE.json"


def _hf_dataset_snapshot(
    repo_id: str, hf_token: str | None, revision: str | None = None
) -> dict | None:
    """Return ``{sha, last_modified}`` for an HF dataset repo, or None on
    failure. Used to stamp every snapshot with the upstream revision pins
    so consumers can answer "is this run consuming stale registry data?"
    without re-querying HF after the fact.

    ``revision`` must be the same pin the source was downloaded at: querying
    HEAD here while the download honoured an older pin stamps a revision the
    run never consumed. None = HEAD (unpinned sources).

    `last_modified` is ISO-8601 (HF's API serialises ``datetime`` → str
    when it goes through the JSON path; we canonicalise here).
    """
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        info = api.dataset_info(repo_id, revision=revision, token=hf_token)
        last_modified = getattr(info, "last_modified", None)
        if last_modified is not None and not isinstance(last_modified, str):
            # `huggingface_hub` returns a tz-aware datetime; ISO-8601 it
            # so manifest.json round-trips cleanly through any consumer.
            last_modified = last_modified.isoformat()
        return {"sha": info.sha, "last_modified": last_modified}
    except Exception as exc:
        # Don't fail the whole snapshot for a missing revision sidecar entry,
        # but DO surface the failure — bad repo id, auth issue, and network
        # blip all surface as `null` in snapshot_meta.json otherwise. Type +
        # message is enough; the full traceback is noisy on benign 503s.
        log.warning("hf_dataset_snapshot lookup failed for %s: %s: %s",
                    repo_id, type(exc).__name__, exc)
        return None


_SHA_RE = re.compile(r"\A[0-9a-f]{40}\Z")


def _upstream_pin(
    repo_id: str,
    *,
    pinned: str | None,
    cached: str | None,
    hf_token: str | None,
    hand_built: bool = False,
) -> dict:
    """One `upstream_pins` entry, stamped at the revision the run consumed.

    `revision_source` says how that revision was established:
      - ``"pin"``        an explicit ``*_REVISION`` env pin, which the
                         download honoured.
      - ``"hand-built"`` pinned, but the directory holds a hand-built tree
                         which the loader keeps as is. No revision was read,
                         so ``sha`` is null and the Hub is not asked: the
                         pin names what the run was asked to read, not what
                         it read.
      - ``"local_cache"`` unpinned: the revision the on-disk snapshot was
                         downloaded at, read back from the cache's own
                         metadata. Unpinned runs reuse the cache without
                         downloading, so this — not HEAD — is what was read.
      - ``"unknown"``    unpinned and no revision is known: the cache carries
                         no record, or the tree is hand-built (any record a
                         stray download left in it does not describe what
                         was read). We stamp ``sha: null``: a HEAD lookup
                         here would name a revision the run never read,
                         which is what this field exists to rule out.
    """
    if hand_built:
        return {
            "repo_id": repo_id, "sha": None, "last_modified": None,
            "revision_source": "hand-built" if pinned else "unknown",
        }
    revision = pinned or cached
    source = "pin" if pinned else ("local_cache" if cached else "unknown")
    if revision is None:
        return {
            "repo_id": repo_id, "sha": None, "last_modified": None,
            "revision_source": source,
        }
    info = _hf_dataset_snapshot(repo_id, hf_token, revision=revision)
    if info is None:
        # Offline / auth failure: the consumed revision is still known, just
        # not when it was last modified. Only stamp it when it is a commit
        # sha — a branch or tag pin doesn't name a fixed revision.
        return {
            "repo_id": repo_id,
            "sha": revision if _SHA_RE.match(revision) else None,
            "last_modified": None,
            "revision_source": source,
        }
    return {"repo_id": repo_id, **info, "revision_source": source}


def _hf_revision(repo_id: str, hf_token: str | None) -> str | None:
    """Backward-compatible scalar-SHA helper. Prefer `_hf_dataset_snapshot`
    for new call sites that also want `last_modified`."""
    info = _hf_dataset_snapshot(repo_id, hf_token)
    return info["sha"] if info else None


def _metric_catch_all_ids(registry_root: Path) -> frozenset:
    """Metric ids the registry flags as no-information buckets
    (`metadata: {"catch_all": true}` in canonical_metrics). Consumed by the
    structured metric-id resolution UDF: a catch-all segment hit defers to
    the description path instead of winning."""
    import json

    import pandas as pd

    root = Path(registry_root)
    # Flat layout first, then the per-table subdirectory layout, mirroring
    # taxonomy.load_families_from_parquet; a nested-only snapshot must not
    # silently switch both metric pre-steps off.
    path = next(
        (p for p in (root / "canonical_metrics.parquet",
                     root / "canonical_metrics" / "part-0.parquet") if p.exists()),
        None,
    )
    if path is None:
        return frozenset()
    df = pd.read_parquet(path, columns=["id", "metadata"])
    ids = set()
    for mid, meta in zip(df["id"], df["metadata"]):
        try:
            if isinstance(meta, str) and meta and json.loads(meta).get("catch_all"):
                ids.add(mid)
        except (ValueError, AttributeError):
            continue
    return frozenset(ids)


def preflight(
    eee_root: Path | None, registry_root: Path | None, cards_root: Path | None
) -> None:
    errors: list[str] = []

    if (
        eee_root is None
        or not any((eee_root / "data").rglob("*.json"))
    ):
        errors.append(
            f"EEE source empty/missing at {eee_root}/data (HF download failed?). "
            f"Set EEE_REFRESH_SNAPSHOT=1 to force re-download."
        )

    aliases = (
        registry_src.aliases_path(registry_root) if registry_root else None
    )
    if aliases is None or not aliases.exists():
        errors.append(
            f"Registry alias store missing under {registry_root}. "
            f"Pull evaleval/entity-registry-data."
        )
    else:
        # File present but the alias parquet may be empty (cold-start
        # registry). Reading it via DuckDB avoids pulling a pandas dep here
        # for a one-shot row count.
        import duckdb as _duckdb
        try:
            alias_count = _duckdb.connect().execute(
                f"SELECT COUNT(*) FROM read_parquet('{aliases}')"
            ).fetchone()[0]
        except Exception as exc:
            errors.append(
                f"Registry alias store at {aliases} unreadable: "
                f"{type(exc).__name__}: {exc}"
            )
        else:
            if alias_count == 0:
                errors.append(
                    f"Registry alias store at {aliases} is empty. "
                    f"Cold-start registry? Seed before running canonicalisation."
                )

    if cards_root is None or not Path(cards_root).exists():
        log.warning(
            "AutoBenchmarkCards source missing at %s — proceeding without "
            "card content. card_present will be false on every benchmark.",
            cards_root,
        )

    if errors:
        for err in errors:
            log.error(err)
        raise SystemExit("Preflight failed; see errors above.")


def run(
    settings: Settings,
    *,
    configs: list[str] | None = None,
    config_limit: int | None = None,
    snapshot_id: str | None = None,
    warehouse_dir: str | None = None,
    registry_local_dir: str | None = None,
    skip_preflight: bool = False,
    cache_root: str | Path = ".cache/canonicalise",
    no_cache: bool = False,
    from_stage: str | None = None,
    to_stage: str | None = None,
    taxonomy_seed_dir: str | Path | None = None,
) -> Path | None:
    """Run the canonicalisation pipeline. Returns the snapshot output directory,
    or `None` when `to_stage` cuts the run off before Stage I (no warehouse
    emit; the cache dir is the result).

    `warehouse_dir` and `registry_local_dir` override the values from
    `settings` for callers (typically tests) that need an isolated path
    without mutating env vars.

    `from_stage` / `to_stage` are stage letters (A, B, C, D, E, F, G, I) that
    bracket the slice to execute. `from_stage` skips earlier stages and
    restores their cached outputs; `to_stage` stops after that stage. When
    `from_stage` is set without `snapshot_id`, the orchestrator picks the
    latest snapshot directory under `cache_root`.
    """
    if from_stage is not None:
        from_stage = validate_letter(from_stage, label="from_stage")
    if to_stage is not None:
        to_stage = validate_letter(to_stage, label="to_stage")
    if from_stage and to_stage and STAGE_ORDER.index(from_stage) > STAGE_ORDER.index(to_stage):
        raise ValueError(
            f"from_stage={from_stage!r} comes after to_stage={to_stage!r}"
        )

    if from_stage and not snapshot_id:
        snapshot_id = discover_latest_snapshot(cache_root)
        if not snapshot_id:
            raise FileNotFoundError(
                f"--from-stage={from_stage} but no snapshot found under "
                f"{cache_root}. Run without --from-stage first to populate the cache."
            )
        log.info("from_stage=%s → using latest cache snapshot %s", from_stage, snapshot_id)

    snapshot_id = normalize_snapshot_id(snapshot_id) if snapshot_id else _make_snapshot_id()
    log.info("snapshot_id = %s", snapshot_id)

    if warehouse_dir is None:
        warehouse_dir = settings.warehouse_dir
    if registry_local_dir is None:
        registry_local_dir = settings.registry_local_dir

    # 1. fetch snapshots — cheap no-ops when local data is already on disk;
    # always called so the resolver can load the alias store regardless of
    # which stages run.
    eee_root = eee.ensure_snapshot(
        settings.eee_local_dir, settings.hf_token, settings.refresh_eee,
        revision=settings.eee_revision,
    )
    # The processed private extract is touched only when the toggle is on.
    # Off, no request goes to its repo and public member records remain
    # ordinary EEE input.
    private_collections_dir: Path | None = None
    private_revision: str | None = None
    private_collection_ids: frozenset[str] = frozenset()
    if settings.include_private_eee:
        private_collections_dir, private_revision = (
            collections_src.ensure_private_collections(
                settings.eee_private_local_dir, settings.hf_token,
                settings.refresh_eee, revision=settings.eee_private_revision,
            )
        )
        private_collection_ids = frozenset(
            json.loads(p.read_text(encoding="utf-8"))["collection_id"]
            for p in sorted(private_collections_dir.glob("*/manifest.json"))
        )
        log.info(
            "private collections from %s at %s (revision=%s): %s",
            EEE_PRIVATE_DATASET_REPO, private_collections_dir,
            private_revision, sorted(private_collection_ids),
        )
    gated_private_collections_dir: Path | None = None
    gated_private_revision: str | None = None
    gated_private_collection_ids: frozenset[str] = frozenset()
    if settings.include_gated_private_eee:
        gated_private_collections_dir, gated_private_revision = (
            collections_src.ensure_private_collections(
                settings.eee_gated_private_local_dir,
                settings.hf_token,
                settings.refresh_eee,
                revision=settings.eee_gated_private_revision,
                repo_id=EEE_GATED_PRIVATE_DATASET_REPO,
                gated=True,
            )
        )
        gated_private_collection_ids = frozenset(
            json.loads(p.read_text(encoding="utf-8"))["collection_id"]
            for p in sorted(gated_private_collections_dir.glob("*/manifest.json"))
        )
        log.info(
            "gated private collections from %s at %s (revision=%s): %s",
            EEE_GATED_PRIVATE_DATASET_REPO,
            gated_private_collections_dir,
            gated_private_revision,
            sorted(gated_private_collection_ids),
        )
    overlap_ids = private_collection_ids & gated_private_collection_ids
    if overlap_ids:
        raise RuntimeError(
            f"duplicate collection_id across production private and gated private "
            f"channels: {sorted(overlap_ids)}"
        )
    all_private_collection_ids = private_collection_ids | gated_private_collection_ids

    # Enforce strict separation between gated pre-release and public build roots:
    # a gated build stamps PRIVATE_BUILD into its cache and warehouse roots,
    # and public builds refuse any root carrying that marker.
    is_gated_private_build = gated_private_collections_dir is not None
    cache_marker = Path(cache_root) / PRIVATE_BUILD_MARKER
    warehouse_marker = Path(warehouse_dir) / PRIVATE_BUILD_MARKER
    if is_gated_private_build:
        if not no_cache:
            Path(cache_root).mkdir(parents=True, exist_ok=True)
            cache_marker.write_text(
                f"gated_private_collections={','.join(sorted(gated_private_collection_ids))}\n",
                encoding="utf-8",
            )
        Path(warehouse_dir).mkdir(parents=True, exist_ok=True)
        warehouse_marker.write_text(
            f"gated_private_collections={','.join(sorted(gated_private_collection_ids))}\n",
            encoding="utf-8",
        )
    else:
        if cache_marker.exists():
            raise RuntimeError(
                f"refusing public build against PRIVATE_BUILD cache root {cache_root}. "
                f"Use a clean public cache root."
            )
        if warehouse_marker.exists():
            raise RuntimeError(
                f"refusing public build against PRIVATE_BUILD warehouse root {warehouse_dir}. "
                f"Use a clean public warehouse root."
            )

    active = collections_src.active_collections(
        settings.include_private_eee,
        allow_zero_private_members=settings.eee_private_allow_zero_members,
        loaded_gated_private_ids=gated_private_collection_ids,
    )
    cache = StageCache(
        cache_root, snapshot_id, enabled=not no_cache,
        source_state={
            "include_private_eee": settings.include_private_eee,
            "eee_private_allow_zero_members": (
                settings.eee_private_allow_zero_members
            ),
            "eee_private_revision": private_revision,
            "include_gated_private_eee": settings.include_gated_private_eee,
            "eee_gated_private_revision": gated_private_revision,
            "gated_private_collections": sorted(gated_private_collection_ids),
        },
    )
    cards_root = benchmark_cards.ensure_snapshot(
        settings.benchmark_metadata_local_dir,
        settings.hf_token,
        settings.refresh_benchmark_metadata,
        revision=settings.benchmark_metadata_revision,
    )
    registry_root = registry_src.ensure_snapshot(
        registry_local_dir, settings.hf_token,
        force_refresh=settings.refresh_registry,
        revision=settings.registry_revision,
    )
    # Display overrides live in the registry snapshot; the sidecar writers
    # must read them from the tree this run loaded, not a fixed path.
    sidecars.set_registry_root(registry_root)

    runs_stage_a = (from_stage in (None, "A"))
    if not skip_preflight and runs_stage_a:
        preflight(eee_root, registry_root, cards_root)

    # Config list + cards are only needed when Stage A actually runs. A
    # resume that names a selection of its own still resolves it, so the
    # cache can be checked against what the operator asked for; `None`
    # means this run states no selection and accepts the cached one.
    chosen: list[str] = []
    cards: dict = {}
    selected: list[str] | None = None
    if runs_stage_a:
        chosen = _select_configs(eee_root, settings, configs, config_limit)
        selected = sorted(chosen)
        cards = benchmark_cards.load_cards(cards_root) if cards_root else {}
    elif configs is not None or config_limit is not None:
        selected = sorted(_select_configs(eee_root, settings, configs, config_limit))

    # What Stage A was (or would have been) fed. Stamped into the cache
    # marker and checked before any restore, so a resumed run can't run
    # later stages over records loaded from a different upstream revision,
    # a different config selection, or a different datafix overlay.
    cache.stage_a_inputs = {
        "eee_revision": settings.eee_revision or eee.cached_revision(eee_root),
        "configs": selected,
        "datafix_enabled": settings.datafix_enabled,
        "datafix_fingerprint": datafix.fingerprint(),
    }

    # 2. DuckDB + UDFs
    con, db_dir = _connect_duckdb()
    udfs.reset_resolver_counters()
    reset_json_coerce_counter()
    reset_provenance_counter()
    eee.reset_drop_counter()
    # One account of what the overlay does, belonging to this run.
    datafix_accounting = datafix.DatafixSummary()

    # Load aliases and canonical metadata as one bundle. Constructing
    # Resolver(alias_store) alone silently disables leaf/lineage enrichment.
    # HF index attestation remains deliberately excluded here because the
    # service policy may override curated aliases with unregistered HF ids.
    resolver = registry_src.load_resolver(registry_root)
    metric_catch_all_ids = _metric_catch_all_ids(registry_root)
    if not metric_catch_all_ids:
        log.warning(
            "structured metric-id resolution DISABLED: registry data at %s "
            "carries no catch_all metric flags (pre-catch-all revision?). "
            "Metric resolution falls back to description extraction only.",
            registry_root,
        )
    require_resolver_api(resolver)
    register_udfs(con, resolver, metric_catch_all_ids)

    # Restore cached prior outputs when starting mid-pipeline. Each table
    # gets DROP-CREATE'd from its parquet so the connection has the same
    # shape it would have had after running the prior stages from scratch.
    if from_stage and from_stage != "A":
        prior = STAGE_ORDER[STAGE_ORDER.index(from_stage) - 1]
        restored = cache.restore_through(con, prior)
        log.info(
            "from_stage=%s — restored %d cached table(s) from %s: %s",
            from_stage, len(restored), cache.dir, restored,
        )
        # A full build has dropped these by the time it reaches `from_stage`.
        for letter in STAGE_ORDER[: STAGE_ORDER.index(from_stage)]:
            _release_tables(con, _SUPERSEDED_AFTER.get(letter, ()))

        # The records in eee_raw were loaded by an earlier run; only that
        # run knows what it was fed and what the overlay did to it. Adopt
        # its account rather than reporting zeros, or a narrower set of
        # inputs, for data this run never read.
        cache.stage_a_inputs = cache.cached_stage_a_inputs()
        cached_datafix = cache.cached_datafix_summary()
        if cached_datafix is not None:
            datafix_accounting.restore(cached_datafix)
            cache.datafix_summary = cached_datafix

        # Guard: a cache written before the collection adapter existed
        # restores fragment-laden exploded tables with the collection
        # tables silently missing — fail loudly rather than republish the
        # fragments. Only applies when the restored slice includes the
        # adapter's stage (B); a from-stage B run re-runs the adapter.
        if STAGE_ORDER.index(from_stage) > STAGE_ORDER.index("B"):
            collections_src.assert_cache_has_collections(
                con,
                private_collections_dir,
                gated_private_collections_dir,
            )
        # The composite_config_map cache is one of stage A's outputs. A 0-row
        # restoration means a prior run wrote an empty map (e.g. taxonomy
        # seed dir was missing) — and silently restoring it now would
        # propagate that corruption into every downstream stage's
        # composite_slug / composite_display_name fallbacks. Fail fast and
        # tell the operator to refresh stage A.
        if "composite_config_map" in restored:
            ccm_rows = con.execute(
                "SELECT COUNT(*) FROM composite_config_map"
            ).fetchone()[0]
            if ccm_rows == 0:
                raise RuntimeError(
                    f"composite_config_map restored from cache at {cache.dir} "
                    f"has 0 rows. A prior run wrote a corrupt cache (most likely "
                    f"because the taxonomy seed dir was missing at that time). "
                    f"Re-run with --from-stage A to rebuild the cache from "
                    f"composites.yaml / families.yaml, or wipe the snapshot "
                    f"directory under {cache.root}."
                )
            ccm_cols = {
                r[1] for r in con.execute(
                    "PRAGMA table_info('composite_config_map')"
                ).fetchall()
            }
            if "specificity" not in ccm_cols:
                raise RuntimeError(
                    f"composite_config_map restored from cache at {cache.dir} "
                    f"predates the composite-partition schema (missing the "
                    f"org_token/source_slug/specificity columns). Re-run with "
                    f"--from-stage A to rebuild it, or wipe the snapshot "
                    f"directory under {cache.root}."
                )

    # ---- Stage execution ----
    n_eee: int | None = None
    n_cards: int | None = None
    n_exploded: int | None = None
    n_synth_collisions: int | None = None
    stage_e_stats: stages.StageEStats | None = None
    out_dir: Path | None = None

    from_idx = STAGE_ORDER.index(from_stage) if from_stage else 0
    to_idx = STAGE_ORDER.index(to_stage) if to_stage else len(STAGE_ORDER) - 1

    for stage_idx, letter in enumerate(STAGE_ORDER):
        if stage_idx < from_idx:
            continue
        if stage_idx > to_idx:
            break

        if letter == "A":
            log.info("Stage A: loading sources …")
            n_eee = stages.stage_a_load_eee(
                con, eee.iter_arrow_tables(
                    eee_root, chosen, settings.hf_token,
                    datafix_enabled=settings.datafix_enabled,
                    datafix_summary=datafix_accounting,
                )
            )
            cache.datafix_summary = datafix_accounting.as_dict(
                enabled=settings.datafix_enabled
            )
            stages.stage_a_record_drops(con, eee.drop_breakdown())
            log.info("  loaded %d EEE records (validated)", n_eee)
            _log_datafix_summary(cache.datafix_summary)
            n_cards = stages.stage_a_load_cards(con, cards)
            log.info("  loaded %d cards", n_cards)
            dim_paths = registry_src.open_dim_paths(registry_root)
            stages.stage_a_load_registry(
                con, dim_paths, registry_root=registry_root,
                taxonomy_seed_dir=Path(taxonomy_seed_dir) if taxonomy_seed_dir else None,
            )
            log.info("  registry dims loaded: %s", sorted(dim_paths))
            # Backfill the registry's unset open_weights from the Hub before
            # any dim is built from canonical_models. Opt out with
            # HF_OPENNESS_PROBE=0 (offline runs, or to pin a bake to exactly
            # what the registry states).
            if os.environ.get("HF_OPENNESS_PROBE", "1") != "0":
                stages.stage_a_backfill_open_weights(
                    con,
                    hf_token=settings.hf_token,
                    cache_path=Path(cache_root) / "hf_openness.json",
                )
        elif letter == "B":
            n_exploded = stages.stage_b_explode_evaluation_results(con)
            n_synth_collisions = stages.stage_b_count_synth_id_collisions(con)
            log.info(
                "Stage B: exploded %d evaluation_results rows (synth-id collisions: %d)",
                n_exploded, n_synth_collisions,
            )
            if n_synth_collisions > 0:
                log.warning(
                    "Stage B: %d synthesised evaluation_result_id(s) collided with "
                    "real EEE-supplied ids; downstream fact_id is no longer 1:1.",
                    n_synth_collisions,
                )
            # Collection adapters (collections spec): drop member
            # fragment rows and inject the vendored synthetic results
            # before Stage C so they flow through resolution, folds, and
            # hotfixes like any upstream row. Part of Stage B so the
            # cached `results_exploded` is post-adapter.
            collections_src.apply_vendor_collections(
                con, eee_root=eee_root, eee_revision=settings.eee_revision,
                private_collections_dir=private_collections_dir,
                private_revision=private_revision,
                gated_private_collections_dir=gated_private_collections_dir,
                gated_private_revision=gated_private_revision,
                strict_membership=(configs is None and config_limit is None),
                allow_zero_private_members=(
                    settings.eee_private_allow_zero_members
                ),
            )
            # After the adapters, so the rows they inject are checked too.
            stages.assert_result_keys_unique(con, "results_exploded", "Stage B")
        elif letter == "C":
            log.info("Stage C: resolving identities …")
            stages.stage_c_resolve_identities(con)
            # New-record guard: every public record matching an adapted
            # study source_name must be listed in that extract's manifest.
            collections_src.assert_no_member_leak(con)
        elif letter == "D":
            log.info("Stage D: flattening + joining dims …")
            # Curated-collection detach assertion is strict only on full
            # runs; a --configs/--config-limit subset legitimately omits a
            # collection's configs.
            stages.stage_d_join_dims_and_flatten(
                con,
                strict_collections=(configs is None and config_limit is None),
                include_private=settings.include_private_eee,
                allow_zero_private_members=(
                    settings.eee_private_allow_zero_members
                ),
                loaded_gated_private_ids=gated_private_collection_ids,
            )
        elif letter == "E":
            stage_e_stats = stages.stage_e_per_row_signals(
                con,
                strict_composites=(configs is None and config_limit is None),
                exempt_composites=active.exempt_composites,
            )
            log.info(
                "Stage E: %d rows in, %d rows out "
                "(dropped %d no_score, %d sentinel, %d fact_id collision, "
                "%d re-emitted observation)",
                stage_e_stats.pre, stage_e_stats.post,
                stage_e_stats.n_dropped_no_score,
                stage_e_stats.n_dropped_sentinel,
                stage_e_stats.n_dropped_dedup,
                stage_e_stats.n_dropped_content_dedup,
            )
        elif letter == "F":
            log.info("Stage F: group signals …")
            stages.stage_f_group_signals(con, snapshot_id)
        elif letter == "G":
            # Per-row completeness is computed in Stage E, so Stage G can
            # derive `card_missing_count` from fact_results inline.
            log.info("Stage G: dim materialisation …")
            stages.stage_g_materialise_dim_tables(con, snapshot_id)
        elif letter == "I":
            out_dir = Path(warehouse_dir) / _snapshot_dir_name(snapshot_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / BUILD_COMPLETE_FILE).unlink(missing_ok=True)
            log.info("Stage I: emitting parquets to %s", out_dir)
            stages.stage_i_emit_warehouse_parquets(con, out_dir, snapshot_id)
        elif letter == "J":
            log.info("Stage J: building view layer …")
            stages.stage_j_eval_results_view(
                con, snapshot_id, eee_revision=settings.eee_revision,
                unlinked_collections=all_private_collection_ids,
            )
            # Must precede the views that read from eval_results_view, and
            # the parquet emit at the end of this branch.
            stages.stage_j_scoring_mode(con)
            stages.stage_j_reproducibility(con)
            stages.stage_j_models_view(con, snapshot_id)
            stages.stage_j_evals_view(con, snapshot_id)
            stages.stage_j_merged_evals_view(con, snapshot_id)
            stages.stage_j_saturation(con)
            # Re-anchor out_dir when --from-stage J skips Stage I; the
            # warehouse path is deterministic from snapshot_id so we can
            # always recompute it.
            if out_dir is None:
                out_dir = Path(warehouse_dir) / _snapshot_dir_name(snapshot_id)
                out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / BUILD_COMPLETE_FILE).unlink(missing_ok=True)
            log.info("Stage J: emitting view parquets to %s", out_dir)
            stages.stage_j_emit_view_parquets(con, out_dir, snapshot_id)

        cache.write_stage(con, letter)

        # Release tables no later stage reads. The stage cache above holds
        # them on disk, so --from-stage keeps working; this keeps the peak
        # from being the sum of every fact-grain table since Stage A. Row
        # counts the snapshot meta needs are captured before the drop.
        if letter == "D":
            if n_eee is None:
                n_eee = _table_count(con, "eee_raw")
            if n_exploded is None:
                n_exploded = _table_count(con, "results_exploded")
            if n_synth_collisions is None and n_exploded is not None:
                n_synth_collisions = stages.stage_b_count_synth_id_collisions(con)
            if not chosen:
                chosen = _configs_from_eee_raw(con)
        if letter == "F" and stage_e_stats is None:
            stage_e_stats = _recover_stage_e_stats(con)
        _release_tables(con, _RELEASE_AFTER.get(letter, ()))
        _release_tables(con, _SUPERSEDED_AFTER.get(letter, ()))
        _log_memory(f"after stage {letter}")

    # When --to-stage cuts the run off before warehouse emit, the cache dir
    # is the result. Skip snapshot_meta and final summaries that depend on
    # post-Stage-F state we may not have.
    if out_dir is None:
        log.info(
            "to_stage=%s — skipping warehouse emit; cache dir is the result: %s",
            to_stage, cache.dir,
        )
        udfs.log_resolver_summary()
        log_json_coerce_summary()
        log_metric_meta_summary(log)
        eee.log_drop_summary()
        _close_duckdb(con, db_dir)
        return None

    # Recover row counts and configs list from cached tables when they
    # weren't computed in this run (i.e. earlier stages were restored from
    # cache rather than rerun). The tables themselves are still in the
    # connection.
    n_eee = n_eee if n_eee is not None else _table_count(con, "eee_raw")
    n_cards = n_cards if n_cards is not None else _table_count(con, "cards_raw")
    n_exploded = (
        n_exploded if n_exploded is not None else _table_count(con, "results_exploded")
    )
    if n_synth_collisions is None and n_exploded is not None:
        try:
            n_synth_collisions = stages.stage_b_count_synth_id_collisions(con)
        except duckdb.CatalogException:
            log.warning(
                "results_exploded missing; synthesised_id_collisions = None"
            )
    # When Stage E was restored from cache rather than re-run, recover row
    # counts from the cached tables (see `_recover_stage_e_stats`) so
    # `snapshot_meta.row_counts` stays accurate across `--from-stage F+`
    # reruns instead of zeroing out real signals.
    if stage_e_stats is None:
        stage_e_stats = _recover_stage_e_stats(con)
    if not chosen:
        chosen = _configs_from_eee_raw(con)

    # 12. Snapshot meta sidecar
    j_in_slice = STAGE_ORDER.index("J") in range(from_idx, to_idx + 1)
    collection_adapter_accounting = _collection_adapter_accounting(con)
    meta = _build_snapshot_meta(
        snapshot_id=snapshot_id,
        chosen=chosen,
        settings=settings,
        n_eee=n_eee,
        n_cards=n_cards,
        n_exploded=n_exploded,
        n_synth_collisions=n_synth_collisions,
        stage_e_stats=stage_e_stats,
        n_unit_inconsistent=stages.count_unit_inconsistent_groups(con),
        stage_a_drops=stages.read_stage_a_drops(con),
        datafix_summary=datafix_accounting.as_dict(enabled=settings.datafix_enabled),
        view_layer_emitted=j_in_slice,
        eee_root=eee_root,
        registry_root=registry_root,
        cards_root=cards_root,
        private_revision=private_revision,
        gated_private_revision=gated_private_revision,
        n_fact_results=_table_count(con, "fact_results"),
        collection_adapter_accounting=collection_adapter_accounting,
        gated_private_collection_ids=gated_private_collection_ids,
    )
    # Same non-finite wire form as every other sidecar (nothing in the meta
    # carries a registry float today; the invariant is what matters).
    (out_dir / "snapshot_meta.json").write_text(json.dumps(_json_finite(meta), indent=2))

    # View-layer JSON sidecars (manifest, headline, hierarchy). Only emitted
    # when Stage J was in the executed slice — the consumers all key off
    # the view tables, which only exist on the connection then.
    if j_in_slice:
        sidecars.write_manifest(con, out_dir, meta)
        sidecars.write_headline(con, out_dir, meta)
        sidecars.write_hierarchy(con, out_dir, meta)
        sidecars.write_comparison_index(con, out_dir, meta)
        sidecars.write_benchmark_index(con, out_dir, meta)
        sidecars.write_peer_ranks(con, out_dir, meta)
        sidecars.write_organizations(con, out_dir, meta)
        sidecars.write_collections(con, out_dir, meta)
        context_path = sidecars.write_collection_context(con, out_dir, meta)
        panels_path = sidecars.write_collection_panels(con, out_dir, meta)
        # Written last, only after Stage J and every sidecar succeeded, so a
        # partial or interrupted build is never mistaken for publishable.
        (out_dir / BUILD_COMPLETE_FILE).write_text(
            json.dumps(
                {"snapshot_id": snapshot_id, "stages": list(STAGE_ORDER)},
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        log.info(
            "Stage J: wrote sidecars (manifest, headline, hierarchy, "
            "comparison tables, benchmark_index, peer-ranks, organizations, "
            "collections%s%s) to %s",
            ", collection_context" if context_path else "",
            ", collection_panels" if panels_path else "",
            out_dir,
        )

    # 13. Summaries
    udfs.log_resolver_summary()
    log_json_coerce_summary()
    log_metric_meta_summary(log)
    eee.log_drop_summary()
    _log_canonicalisation_summary(con, stage_e_stats.post)
    _log_memory("end of run")
    _close_duckdb(con, db_dir)

    return out_dir


def _select_configs(
    eee_root: Path,
    settings: Settings,
    configs: list[str] | None,
    config_limit: int | None,
) -> list[str]:
    """Resolve the EEE configs we'll process: discover, filter by user
    selection, drop unconditionally-ignored configs, then truncate to
    `config_limit` if set. `IGNORED_CONFIGS` applies even when a user
    explicitly passes the config name via `--configs` — these are not
    user-overridable.
    """
    all_configs = eee.discover_configs(eee_root, settings.hf_token)
    if configs is not None:
        wanted = set(configs)
        chosen = [c for c in all_configs if c in wanted]
    else:
        chosen = list(all_configs)
    excluded = [c for c in chosen if c in IGNORED_CONFIGS]
    if excluded:
        log.warning(
            "ignoring %d configs (upstream_data_quality): %s",
            len(excluded), excluded,
        )
        chosen = [c for c in chosen if c not in IGNORED_CONFIGS]
    if config_limit is not None:
        chosen = chosen[:config_limit]
    log.info(
        "running over %d / %d configs: %s",
        len(chosen), len(all_configs), chosen[:10],
    )
    return chosen


def _build_snapshot_meta(
    *,
    snapshot_id: str,
    chosen: list[str],
    settings: Settings,
    n_eee: int | None,
    n_cards: int | None,
    n_exploded: int | None,
    n_synth_collisions: int | None,
    stage_e_stats: stages.StageEStats,
    n_unit_inconsistent: int | None,
    stage_a_drops: list[dict],
    datafix_summary: dict,
    view_layer_emitted: bool,
    eee_root: Path | None,
    registry_root: Path | None,
    cards_root: Path | None,
    private_revision: str | None = None,
    gated_private_revision: str | None = None,
    n_fact_results: int | None = None,
    collection_adapter_accounting: dict[str, dict] | None = None,
    gated_private_collection_ids: frozenset[str] = frozenset(),
) -> dict:
    """Assemble `snapshot_meta.json` payload. Pure data: doesn't touch
    DuckDB. The HF-revision lookups talk to HF's HTTP API and are best-
    effort (see `_hf_revision`). `n_fact_results` is the materialised
    `fact_results` row count, checked against the Stage E dedup stats;
    None falls back to Stage E's own survivor count.
    """
    tables: list[str] = [
        "fact_results.parquet",
        "benchmarks.parquet",
        "composites.parquet",
        "families.parquet",
        "models.parquet",
        "canonical_metrics.parquet",
    ]
    sidecars: list[str] = []
    if view_layer_emitted:
        tables += [
            "eval_results_view.parquet",
            "models_view.parquet",
            "evals_view.parquet",
            "merged_evals_view.parquet",
            "comparison_evals.parquet",
            "comparison_metrics.parquet",
            "comparison_scores.parquet",
        ]
        sidecars = [
            "manifest.json", "headline.json", "hierarchy.json",
            "benchmark_index.json", "peer-ranks.json", "collections.json",
        ]

    # Single HTTP call per upstream — captures both sha and last_modified
    # so manifest.json can surface "registry parquet was last refreshed
    # at <ts>; this snapshot's run consumed it" without a follow-up query.
    # The revision queried is the one the run consumed: the pin when set,
    # else what the reused local cache actually holds (see `_upstream_pin`).
    eee_pin = _upstream_pin(
        EEE_DATASET_REPO,
        pinned=settings.eee_revision,
        cached=eee.cached_revision(eee_root),
        hf_token=settings.hf_token,
        hand_built=eee_root is not None and eee.is_hand_built(eee_root),
    )
    registry_pin = _upstream_pin(
        ENTITY_REGISTRY_DATASET_REPO,
        pinned=settings.registry_revision,
        cached=registry_src.cached_revision(registry_root),
        hf_token=settings.hf_token,
        hand_built=registry_root is not None and is_hand_built(registry_root),
    )
    cards_pin = _upstream_pin(
        BENCHMARK_METADATA_DATASET_REPO,
        pinned=settings.benchmark_metadata_revision,
        cached=benchmark_cards.cached_revision(cards_root),
        hf_token=settings.hf_token,
        hand_built=cards_root is not None and is_hand_built(cards_root),
    )

    upstream_pins = {
        "eee_datastore": eee_pin,
        "entity_registry": registry_pin,
        "benchmark_metadata": cards_pin,
    }
    if settings.include_private_eee:
        upstream_pins["eee_private"] = _upstream_pin(
            EEE_PRIVATE_DATASET_REPO,
            pinned=settings.eee_private_revision,
            cached=private_revision,
            hf_token=settings.hf_token,
            # ensure_private_collections returns no commit only for a
            # hand-built dir, which it keeps as is.
            hand_built=private_revision is None,
        )
    if settings.include_gated_private_eee:
        upstream_pins["eee_gated_private"] = _upstream_pin(
            EEE_GATED_PRIVATE_DATASET_REPO,
            pinned=settings.eee_gated_private_revision,
            cached=gated_private_revision,
            hf_token=settings.hf_token,
            hand_built=gated_private_revision is None,
        )

    row_counts = {
        "eee_records": n_eee,
        "exploded_results": n_exploded,
        "fact_results_pre_drop": stage_e_stats.pre,
        "fact_results": stage_e_stats.post,
        "dropped_rows_no_score": stage_e_stats.n_dropped_no_score,
        "dropped_rows_sentinel": stage_e_stats.n_dropped_sentinel,
        "dropped_rows_dedup": stage_e_stats.n_dropped_dedup,
        "dropped_rows_content_dedup": stage_e_stats.n_dropped_content_dedup,
        "dropped_eee_records_stage_a": sum(d["count"] for d in stage_a_drops),
        "cards": n_cards,
        "comparability_groups_metric_unit_inconsistent": n_unit_inconsistent,
        "synthesised_id_collisions": n_synth_collisions,
    }
    dedup_totals = stages.dedup_by_config_totals(stage_e_stats.dedup_by_config)
    return {
        "snapshot_id": snapshot_id,
        "generated_at": _make_snapshot_id(),
        "configs": chosen,
        "eee_revision": eee_pin["sha"],
        "registry_revision": registry_pin["sha"],
        "cards_revision": cards_pin["sha"],
        # Structured upstream-pin records — same data as the *_revision
        # scalars plus last_modified and revision_source. Consumed by
        # `write_manifest` so the warehouse manifest carries enough info to
        # diagnose stale-input runs without re-querying HF.
        "upstream_pins": upstream_pins,
        "collection_adapter_accounting": collection_adapter_accounting or {},
        "gated_private_collections": sorted(gated_private_collection_ids),
        "curated_path_overridden": bool(os.environ.get("COLLECTIONS_CURATED_PATH")),
        "tables": tables,
        "sidecars": sidecars,
        # Not a row count: this is what the datafix overlay corrected in the
        # raw records before any of those counts were taken.
        "datafix": datafix_summary,
        "row_counts": row_counts,
        "dedup_by_config": stage_e_stats.dedup_by_config,
        "dedup_by_config_totals": dedup_totals,
        "dedup_by_config_consistent": _dedup_by_config_consistent(
            n_fact_results if n_fact_results is not None else stage_e_stats.post,
            dedup_totals,
        ),
        "stage_a_drops": stage_a_drops,
    }


def _dedup_by_config_consistent(
    n_fact_results: int, totals: dict[str, int] | None,
) -> bool | None:
    """Whether the rows actually materialised in `fact_results` match the
    content-pass survivors summed over `stage_e_dedup_stats`; None when the
    per-config breakdown is unknown. The two are counted independently and
    must agree exactly, so a mismatch (corrupt output or a cache from
    another generation) stops the snapshot before it is described."""
    if totals is None:
        return None
    if n_fact_results != totals["after_content_pass"]:
        raise stages.StageEInvariantError(
            f"fact_results has {n_fact_results} rows but stage_e_dedup_stats "
            f"after_content_pass sums to {totals['after_content_pass']}; the "
            f"materialised tables and the Stage E stats disagree"
        )
    return True


def _collection_adapter_accounting(con) -> dict[str, dict]:
    """Adapter checks and final collection row counts for operator review."""
    try:
        rows = con.execute(
            "SELECT collection_id, members_total, members_present, "
            "members_absent, members_absent_nonzero, expected_drop, dropped, "
            "injected, private_revision "
            "FROM collection_adapter_accounting ORDER BY collection_id"
        ).fetchall()
    except duckdb.CatalogException:
        return {}

    accounting: dict[str, dict] = {}
    for row in rows:
        collection_id = row[0]
        if collection_id in accounting:
            raise RuntimeError(
                f"duplicate adapter accounting for collection {collection_id}"
            )
        accounting[collection_id] = {
            "members_total": row[1],
            "members_present": row[2],
            "members_absent": row[3],
            "members_absent_nonzero": row[4],
            "expected_drop": row[5],
            "dropped": row[6],
            "injected": row[7],
            "private_revision": row[8],
            "fact_results": _collection_row_count(
                con, "fact_results", collection_id
            ),
            "eval_results_view": _collection_row_count(
                con, "eval_results_view", collection_id
            ),
        }
    return accounting


def _collection_row_count(con, table: str, collection_id: str) -> int | None:
    try:
        return con.execute(
            f"SELECT count(*) FROM {table} WHERE collection_id = ?",
            [collection_id],
        ).fetchone()[0]
    except duckdb.CatalogException:
        return None


def _log_datafix_summary(summary: dict) -> None:
    if not summary.get("enabled"):
        log.info("  datafix overlay disabled (EEE_DATAFIX=0)")
        return
    for fix_id, block in sorted(summary.get("fixes", {}).items()):
        log.info(
            "  datafix %s: %d record(s), %d result(s) patched (%s)",
            fix_id, block.get("records_patched", 0), block.get("results_patched", 0),
            ", ".join(
                f"{key}={value}"
                for key, value in sorted(block.items())
                if key not in {"records_patched", "results_patched"}
            ),
        )


def _table_count(con, table: str) -> int | None:
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    except duckdb.CatalogException:
        log.warning("table %s not present in connection; row count = None", table)
        return None


# Tables no later stage reads, dropped once the stage cache has written
# them. Last read sites: eee_raw / results_exploded / results_resolved in
# Stage D's collection keys; fact_results_staging in Stage E; the signaled
# and grouped tables in Stage F.
_RELEASE_AFTER: dict[str, tuple[str, ...]] = {
    "D": ("eee_raw", "results_exploded", "results_resolved"),
    "E": ("fact_results_staging",),
    "F": (
        "fact_results_signaled",
        "fact_results_grouped",
        "fact_results_grouped_annotated",
    ),
}

# Stage A tables that a Stage G table replaces for every later reader:
# benchmark_catalog is canonical_benchmarks plus the parents Stage G
# synthesises, and the families dim is built from family_membership plus
# the singleton families. Dropped after Stage G so that a later stage
# reading the Stage A table fails in every full build instead of quietly
# losing those rows.
_SUPERSEDED_AFTER: dict[str, tuple[str, ...]] = {
    "G": ("canonical_benchmarks", "family_membership"),
}


def _connect_duckdb() -> tuple[duckdb.DuckDBPyConnection, Path]:
    """Open a file-backed DuckDB in a private temp dir so the buffer manager
    can page tables out under `memory_limit` instead of growing until the
    host kills the process. `CANONICALISE_MEMORY_LIMIT` (e.g. `10GB`) sets
    the limit and `CANONICALISE_DUCKDB_THREADS` the worker count; unset
    leaves DuckDB's defaults. The dir is removed by `_close_duckdb`.

    The session time zone is UTC. DuckDB otherwise starts in the zone of
    the machine, and any TIMESTAMPTZ cast or date part would then differ
    between a laptop and CI."""
    import tempfile

    db_dir = Path(tempfile.mkdtemp(prefix="canonicalise-duckdb-"))
    con = duckdb.connect(str(db_dir / "canonicalise.duckdb"))
    con.execute("SET TimeZone = 'UTC'")
    con.execute(f"SET temp_directory = '{db_dir / 'tmp'}'")
    limit = os.environ.get("CANONICALISE_MEMORY_LIMIT")
    if limit:
        con.execute(f"SET memory_limit = '{limit}'")
    threads = os.environ.get("CANONICALISE_DUCKDB_THREADS")
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    log.info(
        "duckdb: file-backed at %s, memory_limit=%s, threads=%s",
        db_dir,
        con.execute("SELECT current_setting('memory_limit')").fetchone()[0],
        con.execute("SELECT current_setting('threads')").fetchone()[0],
    )
    return con, db_dir


def _close_duckdb(con, db_dir: Path) -> None:
    import shutil

    try:
        con.close()
    finally:
        shutil.rmtree(db_dir, ignore_errors=True)


def _release_tables(con, tables: tuple[str, ...]) -> None:
    for table in tables:
        con.execute(f"DROP TABLE IF EXISTS {table}")
    if tables:
        log.info("  released %s", ", ".join(tables))


def _log_memory(where: str) -> None:
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024  # Linux reports KiB
    log.info("  memory: peak RSS so far %.1f GB (%s)", peak / 1e9, where)


def _configs_from_eee_raw(con) -> list[str]:
    try:
        return [
            r[0] for r in con.execute(
                "SELECT DISTINCT source_config FROM eee_raw "
                "WHERE source_config IS NOT NULL ORDER BY source_config"
            ).fetchall()
        ]
    except duckdb.CatalogException:
        log.warning("eee_raw missing; snapshot_meta.configs = []")
        return []


def _recover_stage_e_stats(con) -> "stages.StageEStats":
    """Row counts for `snapshot_meta.row_counts` when Stage E was restored
    from cache rather than run. No-score and sentinel counts are pure SQL
    against `fact_results_staging`; both dedup drops come from the cached
    `stage_e_dedup_stats`, the same table a fresh run reads. Without it the
    dedup breakdowns are unknown and stay None or zero rather than being
    re-derived by another formula."""
    pre_count = _table_count(con, "fact_results_staging")
    post_count = _table_count(con, "fact_results_signaled")
    dedup_by_config = stages.read_stage_e_dedup_stats(con)
    totals = stages.dedup_by_config_totals(dedup_by_config)
    n_no_score = None
    n_sentinel = None
    n_dedup = None
    n_content_dedup = None
    if pre_count is not None:
        n_no_score = con.execute(
            "SELECT count(*) FROM fact_results_staging WHERE score IS NULL"
        ).fetchone()[0]
        n_sentinel = con.execute(
            f"SELECT count(*) FROM fact_results_staging "
            f"WHERE score IS NOT NULL "
            f"AND ({stages._SENTINEL_DROP_PREDICATE})"
        ).fetchone()[0]
        if totals is not None:
            n_dedup = (
                pre_count - n_no_score - n_sentinel - totals["after_fact_id_pass"]
            )
            n_content_dedup = (
                totals["after_fact_id_pass"] - totals["after_content_pass"]
            )
    return stages.StageEStats(
        pre=pre_count if pre_count is not None else 0,
        n_dropped_no_score=n_no_score if n_no_score is not None else 0,
        n_dropped_sentinel=n_sentinel if n_sentinel is not None else 0,
        n_dropped_dedup=n_dedup if n_dedup is not None else 0,
        n_dropped_content_dedup=(
            n_content_dedup if n_content_dedup is not None else 0
        ),
        post=post_count if post_count is not None else 0,
        dedup_by_config=dedup_by_config,
    )


def _log_canonicalisation_summary(con, fact_count: int) -> None:
    log.info("=== canonicalisation summary ===")
    log.info("  fact_results rows: %d", fact_count)
    if fact_count == 0:
        log.warning("  fact_results is EMPTY — investigate before downstream use")
        return
    row = con.execute(
        f"""
        SELECT
            COUNT(*) FILTER (WHERE model_id IS NULL)        AS unresolved_model,
            COUNT(*) FILTER (WHERE benchmark_id IS NULL)    AS unresolved_benchmark,
            COUNT(*) FILTER (WHERE metric_id IS NULL)       AS unresolved_metric,
            COUNT(*) FILTER (WHERE org_id IS NULL)          AS unresolved_org,
            COUNT(*) FILTER (WHERE harness_id IS NULL)      AS unresolved_harness,
            COUNT(*) FILTER (WHERE score_scale_anomaly)     AS score_scale_anomalies,
            COUNT(DISTINCT (model_id, benchmark_id, metric_id))
                FILTER (WHERE model_id IS NOT NULL
                        AND benchmark_id IS NOT NULL
                        AND metric_id IS NOT NULL)          AS resolved_groups,
            COUNT(DISTINCT comparability_group_id)
                FILTER (WHERE comparability_status = 'ok')  AS assessable_groups,
            COUNT(DISTINCT comparability_group_id)
                FILTER (WHERE comparability_status = 'mixed_scale')
                                                            AS mixed_scale_groups,
            COUNT(DISTINCT comparability_group_id)
                FILTER (WHERE comparability_status = 'no_bounds')
                                                            AS no_bounds_groups,
            COUNT(DISTINCT comparability_group_id)
                FILTER (WHERE variant_divergence_threshold IS NOT NULL)
                                                            AS variant_eligible,
            COUNT(DISTINCT comparability_group_id)
                FILTER (WHERE cross_party_divergence_threshold IS NOT NULL)
                                                            AS cross_eligible,
            COUNT(DISTINCT comparability_group_id)
                FILTER (WHERE has_variant_divergence)       AS variant_pos,
            COUNT(DISTINCT comparability_group_id)
                FILTER (WHERE has_cross_party_divergence)   AS cross_pos,
            COUNT(*)            FILTER (WHERE completeness_score IS NOT NULL) AS bc_n,
            {stages.order_free_avg_sql("completeness_score")} AS bc_mean,
            MIN(completeness_score) FILTER (WHERE completeness_score IS NOT NULL) AS bc_min,
            MAX(completeness_score) FILTER (WHERE completeness_score IS NOT NULL) AS bc_max
        FROM fact_results
        """
    ).fetchone()
    (
        unresolved_model, unresolved_benchmark, unresolved_metric,
        unresolved_org, unresolved_harness, score_scale_anomalies,
        resolved_groups, assessable_groups, mixed_scale_groups,
        no_bounds_groups, variant_eligible, cross_eligible,
        variant_pos, cross_pos, bc_n, bc_mean, bc_min, bc_max,
    ) = row
    log.info(
        "  unresolved: model=%d benchmark=%d metric=%d org=%d harness=%d",
        unresolved_model, unresolved_benchmark, unresolved_metric,
        unresolved_org, unresolved_harness,
    )
    log.info("  score_scale_anomalies: %d", score_scale_anomalies)
    log.info("  resolved (m,b,metric) groups: %d", resolved_groups)
    # Assessability is the group's comparability_status, not the presence of a
    # threshold: a group can be `ok` and still carry no threshold when the
    # signal itself does not apply (one row, one reporting org).
    log.info(
        "  comparability groups: assessable=%d mixed_scale=%d no_bounds=%d",
        assessable_groups, mixed_scale_groups, no_bounds_groups,
    )
    log.info("  variant-divergence eligible groups: %d", variant_eligible)
    log.info("  cross-party-divergence eligible groups: %d", cross_eligible)
    log.info("  variant-divergence groups: %d", variant_pos)
    log.info("  cross-party-divergence groups: %d", cross_pos)
    if bc_n:
        log.info(
            "  completeness (per-row): n=%d mean=%.3f min=%.3f max=%.3f",
            bc_n, bc_mean or 0.0, bc_min or 0.0, bc_max or 0.0,
        )
    no_card = con.execute(
        "SELECT COUNT(*) FROM benchmarks WHERE card_present = FALSE"
    ).fetchone()[0]
    log.info("  benchmarks without AutoBenchmarkCard: %d", no_card)

    # Card resolution stats: how many cards loaded, how many resolved to a
    # canonical benchmark_id, how many remain orphan (resolver couldn't match).
    # Operator-visible signal that the cards corpus is or isn't tracking the
    # registry's canonical names.
    cards_total = con.execute("SELECT COUNT(*) FROM cards_raw").fetchone()[0]
    cards_resolved = con.execute(
        "SELECT COUNT(*) FROM cards_raw WHERE benchmark_id IS NOT NULL"
    ).fetchone()[0]
    cards_orphan = cards_total - cards_resolved
    log.info(
        "  cards: total=%d resolved=%d orphan=%d", cards_total, cards_resolved, cards_orphan
    )

    # Canonical-id collapse detection: one canonical_id absorbing many
    # distinct raw forms is usually a registry-side parent-collapse pathology
    # — e.g. MMLU subtasks (Abstract Algebra, Philosophy, ...) all aliased to
    # parent `mmlu`. Loss of granularity is silent in the warehouse; this
    # surfaces it for registry-alias backfill triage. Threshold is intentionally
    # coarse — small collapses (2-3 raws) are normal casing/whitespace noise.
    _log_canonical_collapse_summary(con)


_COLLAPSE_THRESHOLD = 5


def _log_canonical_collapse_summary(con) -> None:
    log.info("  canonical-id collapse (>%d distinct raws):", _COLLAPSE_THRESHOLD)
    any_found = False
    for entity, raw_col, id_col in [
        ("model", "model_raw", "model_id"),
        ("benchmark", "benchmark_raw", "benchmark_id"),
        ("metric", "metric_raw", "metric_id"),
        ("org", "org_raw", "org_id"),
        ("harness", "harness_raw", "harness_id"),
    ]:
        rows = con.execute(
            f"""
            SELECT {id_col} AS canonical_id, COUNT(DISTINCT {raw_col}) AS n_raws
            FROM fact_results
            WHERE {id_col} IS NOT NULL
            GROUP BY 1
            HAVING n_raws > {_COLLAPSE_THRESHOLD}
            ORDER BY n_raws DESC
            LIMIT 5
            """
        ).fetchall()
        if rows:
            any_found = True
            top = ", ".join(f"{cid}×{n}" for cid, n in rows)
            log.info("    %s: %s", entity, top)
    if not any_found:
        log.info("    (none)")


run_pipeline = run  # alias for callers
