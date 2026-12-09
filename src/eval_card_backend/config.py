from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

# src/eval_card_backend/config.py -> repo root. Same anchor the other
# repo-relative data paths already use (see `sources/collections.py`).
REPO_ROOT = Path(__file__).resolve().parents[2]

# Env-overridable for testing against a fork/mirror. The same repo serves
# both the snapshot download and the eee_record_url deep-links.
EEE_DATASET_REPO = os.environ.get("EEE_DATASET_REPO", "evaleval/EEE_datastore")
# Private dataset holding processed collection extracts
# (`collections/<name>/{manifest.json,results.parquet,trajectories.parquet}`).
# Read only when `EEE_INCLUDE_PRIVATE=1`; with the toggle off nothing in the
# pipeline touches this repo or its local directory, and public aggregate
# member records remain ordinary input.
EEE_PRIVATE_DATASET_REPO = os.environ.get(
    "EEE_PRIVATE_DATASET_REPO", "evaleval/aisi-inference-scaling-data"
)
# Gated pre-release processed collection extracts (`collections/<name>/...`).
# Read only when `EEE_INCLUDE_GATED_PRIVATE=1`; off by default and unset in
# production workflows, and snapshots built with it are refused by the
# warehouse publisher until the dataset joins `PUBLIC_UPSTREAM_REPOS`.
EEE_GATED_PRIVATE_DATASET_REPO = os.environ.get(
    "EEE_GATED_PRIVATE_DATASET_REPO",
    "evaleval/collab-euaio_harmful-manipulations-2026",
)
BENCHMARK_METADATA_DATASET_REPO = "evaleval/auto-benchmarkcards"
ENTITY_REGISTRY_DATASET_REPO = "evaleval/entity-registry-data"

# Allowlist of upstream HF repos permitted in publishable snapshots.
PUBLIC_UPSTREAM_REPOS: frozenset[str] = frozenset({
    "evaleval/EEE_datastore",
    "evaleval/entity-registry-data",
    "evaleval/auto-benchmarkcards",
    "evaleval/aisi-inference-scaling-data",
})

# Anchored at the repo root, not the launch directory. These were plain
# relative strings, so a bake started from a subdirectory silently forked a
# second empty cache (and a second warehouse) next to itself instead of
# reusing the repo's. CI runs from the repo root, so the resolved paths are
# unchanged there. Paths given explicitly (the env vars below, --warehouse-dir,
# --registry-local-dir) are still honoured exactly as given.
DEFAULT_EEE_LOCAL_DIR = str(REPO_ROOT / ".cache" / "eee_datastore")
# Separate from the public snapshot dir so a public cache (and the CI cache
# of it) never holds private files.
DEFAULT_EEE_PRIVATE_LOCAL_DIR = str(REPO_ROOT / ".cache" / "eee_private")
DEFAULT_EEE_GATED_PRIVATE_LOCAL_DIR = str(
    REPO_ROOT / ".cache" / "eee_gated_private"
)
DEFAULT_BENCHMARK_METADATA_LOCAL_DIR = str(REPO_ROOT / ".cache" / "auto_benchmarkcards")
DEFAULT_REGISTRY_LOCAL_DIR = str(REPO_ROOT / ".cache" / "entity_registry")
DEFAULT_WAREHOUSE_DIR = str(REPO_ROOT / "warehouse")

# Configs unconditionally excluded due to upstream data-quality issues.
# Filter applies even when a user explicitly passes the config name via
# --configs — these are not user-overridable.
#
# alphaxiv: paper-checkpoint leaderboard publishes models without proper
# developer/org attribution (`unknown__<x>` patterns); causes systematic
# provenance/resolution noise. Re-include when upstream cleans up.
IGNORED_CONFIGS: frozenset[str] = frozenset({"alphaxiv"})

_COMMIT_SHA_RE = re.compile(r"\A[0-9a-f]{40}\Z")


def _private_revision_from_env(var_name: str = "EEE_PRIVATE_REVISION") -> str | None:
    value = os.environ.get(var_name) or None
    if value is not None and not _COMMIT_SHA_RE.match(value):
        raise ValueError(
            f"{var_name}={value!r} is not a 40-character commit sha. "
            f"The pin must name an immutable commit (branches and tags are "
            f"rejected)."
        )
    return value


@dataclass(frozen=True)
class Settings:
    hf_token: str | None
    eee_local_dir: str
    benchmark_metadata_local_dir: str
    registry_local_dir: str
    warehouse_dir: str
    refresh_eee: bool
    refresh_benchmark_metadata: bool
    refresh_registry: bool
    # Optional upstream revision pins (HF dataset commit SHA, branch, or tag).
    # When set, the source is downloaded at that exact revision instead of
    # latest HEAD. None = latest (default, unchanged behaviour). Used to run
    # the pipeline against a known upstream state so code changes can be
    # validated in isolation from upstream data changes (separate "did my
    # code change the output" from "did the data change").
    eee_revision: str | None
    benchmark_metadata_revision: str | None
    registry_revision: str | None
    # Opt-in metadata fills; raw upstream records remain the default.
    datafix_enabled: bool = False
    # Processed private collection extract (see EEE_PRIVATE_DATASET_REPO). Off
    # by default. `eee_private_revision` must be a commit sha when set; unset
    # resolves HEAD to a sha once per run. This pin is independent of the
    # public EEE datastore revision.
    include_private_eee: bool = False
    eee_private_allow_zero_members: bool = False
    eee_private_revision: str | None = None
    eee_private_local_dir: str = DEFAULT_EEE_PRIVATE_LOCAL_DIR
    # Gated pre-release processed collection extract (see
    # EEE_GATED_PRIVATE_DATASET_REPO). Off by default and never publishable to
    # the public warehouse while gated.
    include_gated_private_eee: bool = False
    eee_gated_private_revision: str | None = None
    eee_gated_private_local_dir: str = DEFAULT_EEE_GATED_PRIVATE_LOCAL_DIR

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            hf_token=os.environ.get("HF_TOKEN"),
            eee_local_dir=(
                os.environ.get("EEE_LOCAL_DATASET_DIR") or DEFAULT_EEE_LOCAL_DIR
            ),
            benchmark_metadata_local_dir=(
                os.environ.get("BENCHMARK_METADATA_LOCAL_DIR")
                or DEFAULT_BENCHMARK_METADATA_LOCAL_DIR
            ),
            registry_local_dir=(
                os.environ.get("ENTITY_REGISTRY_LOCAL_DIR") or DEFAULT_REGISTRY_LOCAL_DIR
            ),
            warehouse_dir=(
                os.environ.get("WAREHOUSE_DIR") or DEFAULT_WAREHOUSE_DIR
            ),
            refresh_eee=os.environ.get("EEE_REFRESH_SNAPSHOT") == "1",
            refresh_benchmark_metadata=(
                os.environ.get("BENCHMARK_METADATA_REFRESH") == "1"
            ),
            refresh_registry=os.environ.get("ENTITY_REGISTRY_REFRESH") == "1",
            eee_revision=os.environ.get("EEE_REVISION") or None,
            benchmark_metadata_revision=(
                os.environ.get("BENCHMARK_METADATA_REVISION") or None
            ),
            registry_revision=os.environ.get("ENTITY_REGISTRY_REVISION") or None,
            datafix_enabled=os.environ.get("EEE_DATAFIX") == "1",
            include_private_eee=os.environ.get("EEE_INCLUDE_PRIVATE") == "1",
            eee_private_allow_zero_members=(
                os.environ.get("EEE_PRIVATE_ALLOW_ZERO_MEMBERS") == "1"
            ),
            eee_private_revision=_private_revision_from_env(),
            eee_private_local_dir=(
                os.environ.get("EEE_PRIVATE_LOCAL_DATASET_DIR")
                or DEFAULT_EEE_PRIVATE_LOCAL_DIR
            ),
            include_gated_private_eee=(
                os.environ.get("EEE_INCLUDE_GATED_PRIVATE") == "1"
            ),
            eee_gated_private_revision=_private_revision_from_env(
                "EEE_GATED_PRIVATE_REVISION"
            ),
            eee_gated_private_local_dir=(
                os.environ.get("EEE_GATED_PRIVATE_LOCAL_DATASET_DIR")
                or DEFAULT_EEE_GATED_PRIVATE_LOCAL_DIR
            ),
        )
