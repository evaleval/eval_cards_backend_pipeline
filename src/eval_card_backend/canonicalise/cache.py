"""Stage-output cache: COPY TO Parquet + CREATE TABLE AS read_parquet.

Each stage's terminal output tables are written to
`<root>/<snapshot_dir_name>/<table>.parquet` after the stage runs. When a
later run uses `--from-stage X`, the orchestrator loads the cached parquets
back into the in-memory DuckDB connection so stages earlier than X don't
have to recompute.

Stage outputs are declared as a static mapping (`STAGE_OUTPUTS`). Stages
that produce intermediate tables (e.g. F's `fact_results_grouped_annotated`)
don't appear here — only the table the *next* stage reads from.

The marker file also records what Stage A was fed (upstream revision,
selected configs, datafix overlay state) and the datafix summary that run
produced. A `--from-stage` run checks the inputs before restoring
anything, so cached records built under one overlay can never be resumed
into a run configured for another, and reports the restored summary
instead of zeros for data it did not re-read.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

# Fingerprint of the table shapes and semantics this code writes into a stage
# cache. Bump whenever a stage's cached output gains, loses, or re-types a
# column, or changes table semantics in a way that makes pre-bump caches unsafe
# to resume into downstream stages.
CACHE_SCHEMA_VERSION = 40

_SCHEMA_MARKER = "_cache_schema.json"
# Which EEE sources the cached tables were built from (private-source toggle
# and the private revision). A resume must match it exactly.
_SOURCES_MARKER = "_cache_sources.json"

# Ordered stage letters. 'H' was removed when completeness moved per-row.
STAGE_ORDER: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "I", "J")

# Per-stage output tables. The list defines what the cache writes after the
# stage runs and what gets restored when --from-stage skips it.
STAGE_OUTPUTS: dict[str, tuple[str, ...]] = {
    "A": (
        "eee_raw",
        # What the loader rejected; snapshot_meta.json reports it.
        "stage_a_drops",
        "cards_raw",
        "canonical_orgs",
        "canonical_models",
        "canonical_benchmarks",
        "canonical_metrics",
        "benchmark_metric_folds",
        "canonical_composites",
        "canonical_families",
        "eval_harnesses",
        "aliases",
        "composite_config_map",
        "family_membership",
        "slice_promotions",
    ),
    "B": (
        "results_exploded",
        # Collection-adapter outputs (collections spec): created empty
        # when no vendored collection applies, so the cache shape is stable.
        "collection_member_ids",
        "collection_protocol_map",
        "collection_merge_map",
        "collection_study_slugs",
        "collection_adapter_accounting",
        "collection_trajectories_raw",
        "collection_panels_raw",
    ),
    # board_categories: Stage J's categories for community Kaggle boards, and
    # which boards were removed from results_resolved.
    "C": ("results_resolved", "board_categories"),
    "D": ("fact_results_staging", "collection_keys"),
    "E": ("fact_results_signaled", "stage_e_dedup_stats"),
    "F": ("fact_results",),
    "G": (
        # canonical_benchmarks plus the parents Stage G synthesises; what
        # Stage J and the sidecars read in its place.
        "benchmark_catalog",
        "benchmarks", "composites", "families", "models",
    ),
    "I": (),  # Stage I writes the warehouse parquets; nothing in-memory to cache.
    "J": ("eval_results_view", "models_view", "evals_view", "merged_evals_view",
          # fact-grain headline map; the sidecars read it after Stage J
          "fact_headline",
          # saturation index per pool; the sidecars read the benchmark grains
          "saturation_values"),
}


# ---------------------------------------------------------------------------
# Snapshot-id encode / decode triad. Format invariant: canonical ISO form is
# `YYYY-MM-DDTHH:MM:SSZ` (no microseconds, UTC, trailing Z). Filesystem-safe
# dir form replaces `:` with `-`. DuckDB only accepts the canonical ISO form
# as a TIMESTAMP literal, so any user-supplied dir-form id has to be normalised
# back before it reaches the SQL layer. Discovery walks the cache root and
# decodes dir-form names to ISO via the same translation. Keep all three
# helpers together: a format change in one demands matching changes in the
# others.
# ---------------------------------------------------------------------------


def _make_snapshot_id() -> str:
    """Mint a fresh ISO-form snapshot id, second precision, UTC."""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _snapshot_dir_name(snapshot_id: str) -> str:
    """ISO → filesystem-safe directory name."""
    return snapshot_id.replace(":", "-")


def normalize_snapshot_id(snapshot_id: str) -> str:
    """Coerce a user-supplied snapshot id to canonical ISO form.

    Operators copy directory names (`2026-05-03T00-00-00Z`) from the
    cache/warehouse into `--snapshot-id`. Pass it through verbatim and
    DuckDB rejects the timestamp literal mid-pipeline. Restore `:` in the
    time portion so both dir-form and ISO-form work the same.
    """
    if "T" not in snapshot_id:
        return snapshot_id
    date_part, _, time_part = snapshot_id.partition("T")
    return f"{date_part}T{time_part.replace('-', ':', 2)}"


def validate_letter(letter: str, *, label: str) -> str:
    upper = letter.upper()
    if upper not in STAGE_ORDER:
        raise ValueError(
            f"{label}={letter!r} not a recognised stage; "
            f"valid: {', '.join(STAGE_ORDER)}"
        )
    return upper


class StageCache:
    """Read/write per-stage parquet caches for a given snapshot.

    `enabled=False` makes writes a no-op while leaving reads available.
    Used by the `--no-cache` flag for runs that don't want the side-effect.

    `source_state` (when given) is stamped next to the cached tables and
    must match on restore: tables built with the private EEE source on can
    never be resumed by a run with it off, or at another private revision.
    """

    def __init__(
        self,
        root: Path | str,
        snapshot_id: str,
        enabled: bool = True,
        source_state: dict | None = None,
    ) -> None:
        self.root = Path(root)
        self.snapshot_id = snapshot_id
        self.enabled = enabled
        self.source_state = source_state
        self._dir = self.root / _snapshot_dir_name(snapshot_id)
        # Stamped into the marker alongside the schema version. Set by the
        # orchestrator before the first write_stage; carried forward
        # unchanged when Stage A was restored rather than re-run.
        self.stage_a_inputs: dict | None = None
        self.datafix_summary: dict | None = None

    @property
    def dir(self) -> Path:
        return self._dir

    def _path(self, table: str) -> Path:
        return self._dir / f"{table}.parquet"

    def has_table(self, table: str) -> bool:
        return self._path(table).exists()

    @property
    def _marker_path(self) -> Path:
        return self._dir / _SCHEMA_MARKER

    def _write_schema_version(self) -> None:
        payload = {"cache_schema_version": CACHE_SCHEMA_VERSION}
        if self.stage_a_inputs is not None:
            payload["stage_a_inputs"] = self.stage_a_inputs
        if self.datafix_summary is not None:
            payload["datafix_summary"] = self.datafix_summary
        # Sibling temp file + rename: a reader never sees a half-written
        # marker, and an interrupted write leaves the previous one intact.
        tmp = self._marker_path.with_name(f".{_SCHEMA_MARKER}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
        os.replace(tmp, self._marker_path)

    def _clear_schema_version(self) -> None:
        self._marker_path.unlink(missing_ok=True)

    def _read_marker(self) -> dict:
        try:
            return json.loads(self._marker_path.read_text())
        except (OSError, ValueError):
            return {}

    def cached_stage_a_inputs(self) -> dict | None:
        return self._read_marker().get("stage_a_inputs")

    def cached_datafix_summary(self) -> dict | None:
        return self._read_marker().get("datafix_summary")

    def assert_stage_a_inputs(self, current: dict) -> None:
        """Fail fast when the cached Stage A output was built from other inputs.

        Only keys this run actually knows are compared, and `None` is how a
        run says it does not know one: a `--from-stage J` run that selects
        no configs and restates no upstream pin is checked on the overlay
        alone. A key whose value is stated is always compared, so a resume
        that does name a config selection has to name the cached one --
        including the empty selection, which is a statement of its own.
        """
        if not self._dir.exists():
            return
        cached = self.cached_stage_a_inputs()
        if cached is None:
            raise RuntimeError(
                f"stage cache at {self._dir} records no Stage A inputs; it was "
                f"written by a pipeline that predates the input fingerprint, so "
                f"there is no way to tell what the cached records were built "
                f"from. Re-run from Stage A (drop --from-stage, or pass "
                f"--from-stage A) to rebuild the cache."
            )
        differing = [
            f"{key}: cache has {cached.get(key)!r}, this run has {value!r}"
            for key, value in current.items()
            if value is not None and cached.get(key) != value
        ]
        if differing:
            raise RuntimeError(
                f"stage cache at {self._dir} was built from different Stage A "
                f"inputs ({'; '.join(differing)}). Resuming would mix records "
                f"loaded under one configuration into stages running under "
                f"another. Re-run from Stage A (drop --from-stage, or pass "
                f"--from-stage A), or use a cache root of its own."
            )

    def assert_datafix_summary(self) -> None:
        """Fail fast when the cache records inputs but no account of the overlay.

        Stage A is always part of a restore, and only the run that read the
        records knows what the overlay filled in them. A marker carrying the
        inputs but no usable summary would let a resumed run publish patched
        records under an empty overlay report.
        """
        if not self._dir.exists() or self.cached_stage_a_inputs() is None:
            return
        summary = self.cached_datafix_summary()
        if (
            isinstance(summary, dict)
            and "enabled" in summary
            and isinstance(summary.get("fixes"), dict)
        ):
            return
        raise RuntimeError(
            f"stage cache at {self._dir} records Stage A inputs but no usable "
            f"datafix summary ({summary!r}). Only the run that read the raw "
            f"records knows what the overlay filled in them, so resuming would "
            f"report an overlay this run never ran. Re-run from Stage A (drop "
            f"--from-stage, or pass --from-stage A) to rebuild the cache."
        )

    def assert_sources_match(self) -> None:
        if self.source_state is None or not self._dir.exists():
            return
        try:
            found = json.loads((self._dir / _SOURCES_MARKER).read_text())
        except (OSError, ValueError):
            found = None
        if found == self.source_state:
            return
        raise RuntimeError(
            f"stage cache at {self._dir} was written with EEE sources "
            f"{found!r}, but this run uses {self.source_state!r} "
            f"(EEE_INCLUDE_PRIVATE, EEE_PRIVATE_REVISION or "
            f"EEE_PRIVATE_ALLOW_ZERO_MEMBERS differ). Cached "
            f"tables cannot cross a private-source change. Re-run from Stage A "
            f"or use another snapshot id."
        )

    def _prune_after(self, stage_letter: str) -> list[str]:
        """Delete cached outputs of every stage AFTER `stage_letter`.

        A rebuild that stops at Stage D inside an existing snapshot dir would
        otherwise leave E..J parquets from the previous generation behind, and
        a later `--from-stage` run would restore that mixture.
        """
        dropped: list[str] = []
        for stage in STAGE_ORDER[STAGE_ORDER.index(stage_letter) + 1:]:
            for table in STAGE_OUTPUTS[stage]:
                path = self._path(table)
                if path.exists():
                    path.unlink()
                    dropped.append(table)
        return dropped

    def assert_schema_current(self) -> None:
        """Fail fast when the on-disk cache was written by a pipeline whose
        stage-output shapes differ from this one's.

        A cache dir with no marker predates the fingerprint entirely, so it is
        treated as stale rather than trusted.
        """
        if not self._dir.exists():
            return
        try:
            found = json.loads(self._marker_path.read_text())["cache_schema_version"]
        except (OSError, ValueError, KeyError):
            found = None
        if found == CACHE_SCHEMA_VERSION:
            return
        raise RuntimeError(
            f"stage cache at {self._dir} declares cache_schema_version="
            f"{found!r}, but this pipeline writes {CACHE_SCHEMA_VERSION}. "
            f"The cached stage outputs have a different column shape and "
            f"cannot be resumed from. Re-run from Stage A (drop --from-stage, "
            f"or pass --from-stage A) to rebuild the cache."
        )

    def write_table(self, con, table: str) -> None:
        """Write one table's parquet. Deliberately does NOT stamp the schema
        marker — only a completed `write_stage` may do that, so an interrupted
        write can never leave a blessed but incomplete cache dir."""
        if not self.enabled:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._path(table)
        # Single-statement COPY; ZSTD matches Stage I's warehouse output
        # so cache and warehouse files compress comparably.
        con.execute(
            f"COPY (SELECT * FROM {table}) TO '{path}' "
            f"(FORMAT PARQUET, COMPRESSION ZSTD)"
        )

    def load_table(self, con, table: str) -> None:
        path = self._path(table)
        if not path.exists():
            raise FileNotFoundError(
                f"cache miss: {table} not in {self._dir}; "
                f"re-run without --from-stage or pass --snapshot-id <id> "
                f"of a snapshot that has it."
            )
        # DROP first so a re-run against the same connection doesn't duplicate.
        con.execute(f"DROP TABLE IF EXISTS {table}")
        con.execute(
            f"CREATE TABLE {table} AS SELECT * FROM read_parquet('{path}')"
        )

    def cached_tables(self) -> set[str]:
        if not self._dir.exists():
            return set()
        return {p.stem for p in self._dir.glob("*.parquet")}

    def write_stage(self, con, stage_letter: str) -> None:
        """Write this stage's outputs, then bless the dir.

        Order matters: later stages' stale parquets go first, the marker is
        stamped last. An interrupted run therefore leaves an unmarked (and so
        unusable) cache rather than one that looks current.
        """
        if not self.enabled:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        self._clear_schema_version()
        dropped = self._prune_after(stage_letter)
        if dropped:
            log.info(
                "stage cache: stage %s rewrite dropped %d stale later-stage "
                "table(s): %s", stage_letter, len(dropped), sorted(dropped),
            )
        for table in STAGE_OUTPUTS[stage_letter]:
            self.write_table(con, table)
        if self.source_state is not None:
            (self._dir / _SOURCES_MARKER).write_text(
                json.dumps(self.source_state, sort_keys=True)
            )
        self._write_schema_version()

    def restore_through(self, con, last_stage: str) -> list[str]:
        """Restore every cached output table for stages A .. last_stage.

        Returns the list of restored tables for logging.

        Every table STAGE_OUTPUTS declares for A..last_stage must be on
        disk. A missing one means the cache was written by a pipeline with
        a different STAGE_OUTPUTS layout, or by a run that died mid-write;
        either way restoring the survivors would silently mix generations,
        so fail here with an actionable message instead of surfacing a
        `CatalogException: table not found` deep inside a later stage.
        """
        self.assert_schema_current()
        if self.stage_a_inputs is not None:
            self.assert_stage_a_inputs(self.stage_a_inputs)
        self.assert_datafix_summary()
        self.assert_sources_match()
        wanted: list[tuple[str, str]] = []
        for stage in STAGE_ORDER:
            wanted.extend((stage, table) for table in STAGE_OUTPUTS[stage])
            if stage == last_stage:
                break
        missing = [f"{stage}:{table}" for stage, table in wanted
                   if not self.has_table(table)]
        if missing:
            raise RuntimeError(
                f"stage cache at {self._dir} is incomplete for stages "
                f"A..{last_stage}: missing {', '.join(missing)}. The cache "
                f"was written by a different STAGE_OUTPUTS layout or by an "
                f"interrupted run. Re-run from Stage A (drop --from-stage, "
                f"or pass --from-stage A) to rebuild it."
            )
        restored: list[str] = []
        for _, table in wanted:
            self.load_table(con, table)
            restored.append(table)
        return restored


def discover_latest_snapshot(root: Path | str) -> str | None:
    """Return the most-recent snapshot id under `root`, or None if none exist.

    Snapshots are subdirectories whose names round-trip via
    `_snapshot_dir_name`. Lexical-max sort works because the directory
    names sort the same way as the timestamps they encode (ISO-8601 with
    hyphens).
    """
    root_path = Path(root)
    if not root_path.exists():
        return None
    candidates = sorted(
        (p.name for p in root_path.iterdir() if p.is_dir()),
        reverse=True,
    )
    if not candidates:
        return None
    return normalize_snapshot_id(candidates[0])
