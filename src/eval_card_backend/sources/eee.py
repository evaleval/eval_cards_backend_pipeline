"""Snapshot and read access for `evaleval/EEE_datastore`.

Reads the upstream `data/` tree directly:
    <local_dir>/data/<benchmark>/<developer>/<model>/<uuid>.json
    <local_dir>/.eee_file_listing.json   (written by ensure_snapshot)

Aggregate records are exactly the `*.json` files under `data/`; their
`*_samples.jsonl` instance companions are never downloaded (~GBs). The
config (benchmark) of a record is the first path segment under `data/`.

Index: the flat view, rebuilt daily upstream from `data/`
(`flat/latest_manifest.json` -> `entries_path` = `flat/manifests/
sha256_*/entries.jsonl`, one row per object with `legacy_path`,
`object_path`, `sha256`, `size_bytes`, `benchmark`, `record_type`). At the
pinned sha the descriptor and the row file are fetched once, the row file
is checked against `entries_sha256` / `entries_size_bytes`, and the
`record_type == "aggregate"` rows give the aggregate list keyed by
`legacy_path` plus a sha256 per object. Objects are downloaded from
`legacy_path` (same bytes as `object_path`), so the on-disk layout stays
the `data/` tree above. The datastore's root `manifest.json` is a frozen
artifact (entries stop in June 2026) and is never read. When the flat
descriptor is absent at the sha the loader falls back to enumerating the
repo tree (`list_repo_files`) with no sha256 map.

The flat rebuild lags data merges by up to a day and its descriptor names
no source commit, so `ensure_snapshot` compares `created_at` with the
most recent commit touching `data/` (falling back to the repo commit date):
when `data/` moved after `created_at`, it warns and falls back to the live
`data/` tree listing so newly merged or edited records are included without
stale sha256 mismatches.

`ensure_snapshot` builds the index once (at the pinned revision, or HEAD
resolved to a single sha so all files come from one consistent commit),
persists it to `.eee_file_listing.json` (`{"revision", "paths",
"sha256": {path: sha}}`), then tops up: an object on disk whose sha256
matches the index is kept; a missing or mismatching one is (re)downloaded
and verified. A revision pin change therefore re-fetches only changed
objects; nothing on disk is ever deleted. Re-runs reuse the stored listing
without network. New upstream data flows in only via `EEE_REFRESH_SNAPSHOT=1`,
a revision pin change, or force_refresh.

`load_arrow_table` is the typed loader for Stage A: walks records,
validates each via the vendored Pydantic models (the upstream contract
from `every_eval_ever`), pads + casts to the derived `pa.Schema`, and
returns one Arrow table. Records that fail at any of the three gates
(read, validate, cast) are counted in a module-level drop counter and
the first occurrence per (config, reason) is logged. The aggregate
surfaces at end of run via `log_drop_summary`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import subprocess
import tarfile
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache, partial
from itertools import groupby, islice
from multiprocessing import get_context
from operator import itemgetter
from pathlib import Path
from typing import Any, Iterable, Iterator

import pyarrow as pa
from huggingface_hub import HfApi, constants as hf_constants, hf_hub_download
from huggingface_hub.hf_api import RepoFile
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError

from eval_card_backend.config import EEE_DATASET_REPO, IGNORED_CONFIGS
from eval_card_backend.sources._revision_cache import (
    cache_revision_ok as _cache_revision_ok,
    clear_cache_revision as _clear_cache_revision,
    has_sentinel as _has_sentinel,
    hf_download_commit as _hf_download_commit,
    log_hand_built as _log_hand_built,
    refuse_hand_built_refresh as _refuse_hand_built_refresh,
    write_cache_revision as _write_cache_revision,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Drop counter — first-occurrence-per-key logging keeps a 30k-record run from
# flooding stderr while still surfacing every distinct failure mode.
# ---------------------------------------------------------------------------

_drop_counter: Counter[tuple[str, str]] = Counter()
_drop_first_seen: dict[tuple[str, str], str] = {}


def reset_drop_counter() -> None:
    _drop_counter.clear()
    _drop_first_seen.clear()


def log_drop_summary() -> None:
    if not _drop_counter:
        return
    log.warning("--- Stage A EEE record drops ---")
    by_config: dict[str, Counter[str]] = {}
    for (cfg, reason), count in _drop_counter.items():
        by_config.setdefault(cfg, Counter())[reason] += count
    for cfg in sorted(by_config):
        breakdown = ", ".join(
            f"{reason}={n}" for reason, n in by_config[cfg].most_common()
        )
        total = sum(by_config[cfg].values())
        log.warning("  config=%s: %d dropped (%s)", cfg, total, breakdown)


def drop_breakdown() -> list[dict]:
    """Per-(config, reason) drop counts with the first path seen for each,
    sorted for a stable `snapshot_meta.json`."""
    return [
        {
            "config": cfg,
            "reason": reason,
            "count": count,
            "first_path": _drop_first_seen.get((cfg, reason)),
        }
        for (cfg, reason), count in sorted(_drop_counter.items())
    ]


def _record_drop(config: str, reason: str, path: str, detail: str | None = None) -> None:
    key = (config, reason)
    _drop_counter[key] += 1
    if key not in _drop_first_seen:
        _drop_first_seen[key] = path
        suffix = f": {detail}" if detail else ""
        log.warning(
            "Stage A: %s on %s (first occurrence; subsequent counted)%s",
            reason, path, suffix,
        )


# ---------------------------------------------------------------------------
# File enumeration — aggregates are `data/**/*.json`; `*_samples.jsonl`
# companions fall out on the extension alone.
# ---------------------------------------------------------------------------

_DATA_PREFIX = "data/"
_LISTING_PATH = ".eee_file_listing.json"
_FLAT_MANIFEST = "flat/latest_manifest.json"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _is_aggregate_path(path: str) -> bool:
    return path.startswith(_DATA_PREFIX) and path.endswith(".json")


def _config_of(path: str) -> str:
    return path.split("/")[1]


# Parsed listing memo — keyed on (resolved path, mtime_ns, size) so the
# per-config callers below don't reread the listing ~100 times per run.
_listing_cache: dict[tuple[str, int, int], dict[str, Any]] = {}


def _read_listing_file(listing_path: Path) -> dict[str, Any]:
    """Parsed listing with `paths` and a (possibly empty) `sha256` map.

    Listings written before the sha map existed carry only `revision` and
    `paths`; they load with an empty map, which means "unverifiable".
    """
    st = listing_path.stat()
    key = (str(listing_path.resolve()), st.st_mtime_ns, st.st_size)
    if key not in _listing_cache:
        payload = json.loads(listing_path.read_text(encoding="utf-8"))
        payload.setdefault("sha256", {})
        _listing_cache[key] = payload
    return _listing_cache[key]


def cached_revision(local_dir: Path | None) -> str | None:
    """The EEE revision the snapshot on disk was downloaded at, or None.

    `ensure_snapshot` resolves HEAD to a concrete sha before listing and
    records it in the listing file, so this is truthful for unpinned runs
    too. None for hand-built trees: a listing file in a tree with the
    sentinel was left by a stray download and does not describe it.
    """
    if local_dir is None or _has_sentinel(Path(local_dir)):
        return None
    listing = Path(local_dir) / _LISTING_PATH
    if not listing.exists():
        return None
    try:
        return json.loads(listing.read_text(encoding="utf-8")).get("revision")
    except (ValueError, OSError):
        return None


def _local_paths(local_dir: Path) -> list[str]:
    """Aggregate paths known to a local snapshot dir.

    The listing file written by `ensure_snapshot` is authoritative when
    present, unless the tree carries the sentinel; otherwise (e.g.
    hand-built test fixtures) fall back to walking `data/` on disk.
    """
    listing = Path(local_dir) / _LISTING_PATH
    if listing.exists() and not _has_sentinel(Path(local_dir)):
        return _read_listing_file(listing)["paths"]
    data_root = Path(local_dir) / "data"
    if not data_root.is_dir():
        return []
    return [
        p.relative_to(local_dir).as_posix()
        for p in data_root.rglob("*.json")
    ]


# ---------------------------------------------------------------------------
# Remote index — one flat descriptor + row-file fetch per (repo, revision)
# per process, so the remote view is frozen for the run.
# ---------------------------------------------------------------------------

_index_cache: dict[tuple[str, str], tuple[list[str], dict[str, str]]] = {}
_info_cache: dict[tuple[str, str], Any] = {}


def _dataset_info(hf_token: str | None, revision: str | None) -> Any:
    key = (EEE_DATASET_REPO, revision or "HEAD")
    if key not in _info_cache:
        try:
            info = HfApi().dataset_info(
                EEE_DATASET_REPO, revision=revision, token=hf_token
            )
        except Exception as exc:
            raise RuntimeError(
                f"EEE revision lookup failed for {EEE_DATASET_REPO}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        _info_cache[key] = info
        # HEAD resolves to a sha; the same answer serves lookups at that sha.
        _info_cache.setdefault((EEE_DATASET_REPO, info.sha), info)
    return _info_cache[key]


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_index_file(
    filename: str, hf_token: str | None, revision: str | None
) -> Path | None:
    """Fetch an index file into the HF hub cache; None if absent at `revision`."""
    try:
        cached = hf_hub_download(
            repo_id=EEE_DATASET_REPO,
            filename=filename,
            repo_type="dataset",
            revision=revision,
            token=hf_token,
        )
    except EntryNotFoundError:
        return None
    except Exception as exc:
        raise RuntimeError(
            f"EEE download failed for {filename}: {type(exc).__name__}: {exc}"
        ) from exc
    return Path(cached)


def _parse_iso(ts: Any) -> datetime | None:
    if not isinstance(ts, str):
        return None
    try:
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _flat_index(
    descriptor: dict[str, Any], hf_token: str | None, revision: str | None
) -> tuple[list[str], dict[str, str]]:
    """Aggregate `legacy_path`s + sha256 from the flat row file the descriptor names."""
    entries_path = descriptor.get("entries_path")
    if not isinstance(entries_path, str):
        raise RuntimeError(f"EEE {_FLAT_MANIFEST} has no entries_path (keys={sorted(descriptor)})")
    local = _download_index_file(entries_path, hf_token, revision)
    if local is None:
        raise RuntimeError(
            f"EEE flat row file {entries_path} named by {_FLAT_MANIFEST} is absent "
            f"at revision={revision or 'HEAD'}"
        )
    expected_size = descriptor.get("entries_size_bytes")
    actual_size = local.stat().st_size
    if isinstance(expected_size, int) and actual_size != expected_size:
        raise RuntimeError(
            f"EEE flat row file {entries_path} size mismatch: expected "
            f"{expected_size} bytes, got {actual_size}"
        )
    expected_sha = descriptor.get("entries_sha256")
    if isinstance(expected_sha, str):
        actual_sha = _sha256_of(local)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"EEE flat row file {entries_path} sha256 mismatch: expected "
                f"{expected_sha}, got {actual_sha}"
            )

    paths: list[str] = []
    sha_map: dict[str, str] = {}
    n_rows = n_other = 0
    with local.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            n_rows += 1
            row = json.loads(line)
            legacy = row.get("legacy_path")
            if row.get("record_type") != "aggregate" or not (
                isinstance(legacy, str) and _is_aggregate_path(legacy)
            ):
                n_other += 1
                continue
            paths.append(legacy)
            if isinstance(row.get("sha256"), str):
                sha_map[legacy] = row["sha256"]
    paths.sort()
    log.info(
        "EEE flat index %s: %d rows, %d aggregate objects (%d with sha256), "
        "%d non-aggregate rows skipped",
        entries_path, n_rows, len(paths), len(sha_map), n_other,
    )
    return paths, sha_map


def _data_last_modified(
    hf_token: str | None, revision: str | None
) -> datetime | None:
    """Timestamp of the most recent commit touching `data/` at `revision`.

    Using `data/`'s own commit date avoids false-positive lag on flat-rebuild
    commits (whose `flat/` upload commits land minutes after `created_at`) or
    non-data updates such as README/viewer parquet refreshes. Falls back to
    the repository-level commit date when path commit metadata is unavailable.
    """
    api = HfApi()
    get_paths_info = getattr(api, "get_paths_info", None)
    if callable(get_paths_info):
        try:
            infos = get_paths_info(
                EEE_DATASET_REPO,
                paths=["data"],
                repo_type="dataset",
                revision=revision,
                expand=True,
                token=hf_token,
            )
            for info in infos:
                last_commit = getattr(info, "last_commit", None)
                date = getattr(last_commit, "date", None)
                if isinstance(date, datetime):
                    return date
        except Exception as exc:  # noqa: BLE001 — fall back to repo commit timestamp
            log.debug("EEE data/ commit date lookup skipped: %s", exc)
    try:
        return getattr(_dataset_info(hf_token, revision), "last_modified", None)
    except RuntimeError as exc:
        log.info("EEE commit date lookup skipped: %s", exc)
        return None


def _log_flat_lag(
    descriptor: dict[str, Any], hf_token: str | None, revision: str | None, n_paths: int | None
) -> bool:
    """Log flat-view freshness and return True when `data/` moved after `created_at`."""
    created = _parse_iso(descriptor.get("created_at"))
    declared = descriptor.get("aggregate_file_count")
    committed = _data_last_modified(hf_token, revision)
    if committed is not None and committed.tzinfo is None:
        committed = committed.replace(tzinfo=timezone.utc)
    derived_note = f" (derived {n_paths})" if n_paths is not None else ""
    log.info(
        "EEE flat view: created_at=%s aggregate_file_count=%s%s "
        "pinned commit=%s data_modified=%s",
        descriptor.get("created_at"), declared, derived_note, revision or "HEAD",
        committed.isoformat() if committed else "unknown",
    )
    if created is None or committed is None:
        return False
    if created < committed:
        hours = (committed - created).total_seconds() / 3600
        log.warning(
            "flat index lags the latest data/ commit by %.1f hours; falling back to "
            "live repo tree listing at %s so newly merged or edited records "
            "are included without stale sha256 mismatches",
            hours, revision or "HEAD",
        )
        return True
    return False


def _list_repo_tree_paths(hf_token: str | None, revision: str | None) -> list[str]:
    api = HfApi()
    list_repo_tree = getattr(api, "list_repo_tree", None)
    try:
        if callable(list_repo_tree):
            files = [
                entry.rfilename
                for entry in list_repo_tree(
                    EEE_DATASET_REPO,
                    path_in_repo="data",
                    recursive=True,
                    repo_type="dataset",
                    revision=revision,
                    token=hf_token,
                )
                if isinstance(entry, RepoFile)
            ]
        else:
            files = api.list_repo_files(
                EEE_DATASET_REPO,
                repo_type="dataset",
                revision=revision,
                token=hf_token,
            )
    except Exception as exc:
        raise RuntimeError(
            f"EEE file listing failed for {EEE_DATASET_REPO}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    n_samples = sum(
        1 for f in files
        if f.startswith(_DATA_PREFIX) and f.endswith("_samples.jsonl")
    )
    paths = sorted(f for f in files if _is_aggregate_path(f))
    log.info(
        "EEE repo tree: %d aggregate objects, %d instance files skipped",
        len(paths), n_samples,
    )
    return paths


def _remote_index(
    hf_token: str | None, revision: str | None
) -> tuple[list[str], dict[str, str]]:
    """Aggregate paths + sha256 map at `revision` (None = HEAD of main).

    Uses the flat descriptor + verified row file when current at `revision`;
    falls back to the live repo tree listing (with no stale sha256 map) when
    the flat descriptor is absent or predates the commit.
    """
    key = (EEE_DATASET_REPO, revision or "HEAD")
    if key in _index_cache:
        return _index_cache[key]

    descriptor_path = _download_index_file(_FLAT_MANIFEST, hf_token, revision)
    if descriptor_path is None:
        log.warning(
            "EEE flat descriptor %s missing at revision=%s; falling back to "
            "repo tree listing (no sha256 verification possible)",
            _FLAT_MANIFEST, revision or "HEAD",
        )
        paths, sha_map = _list_repo_tree_paths(hf_token, revision), {}
    else:
        descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
        if _log_flat_lag(descriptor, hf_token, revision, None):
            paths, sha_map = _list_repo_tree_paths(hf_token, revision), {}
        else:
            paths, sha_map = _flat_index(descriptor, hf_token, revision)

    _index_cache[key] = (paths, sha_map)
    return _index_cache[key]


def _remote_paths(hf_token: str | None, revision: str | None = None) -> list[str]:
    return _remote_index(hf_token, revision)[0]


# ---------------------------------------------------------------------------
# Snapshot sync
# ---------------------------------------------------------------------------


def _write_listing(
    target: Path, hf_token: str | None, revision: str | None
) -> None:
    """(Re)build the index at `revision` (HEAD resolved to a sha) and persist it."""
    # Resolve HEAD to one SHA so the listing and every downloaded file
    # come from the same upstream commit even if a merge lands mid-run.
    resolved = revision if revision is not None else _dataset_info(hf_token, None).sha
    log.info(
        "indexing EEE data/ tree of %s (revision=%s) …", EEE_DATASET_REPO, resolved,
    )
    paths, sha_map = _remote_index(hf_token, resolved)
    (target / _LISTING_PATH).write_text(
        json.dumps({"revision": resolved, "paths": paths, "sha256": sha_map}),
        encoding="utf-8",
    )
    if revision is None:
        # A marker left by an earlier pinned run would otherwise vouch for a
        # cache whose listing now names a different revision.
        _clear_cache_revision(target)
    else:
        _write_cache_revision(target, revision)
    log.info(
        "EEE listing: %d aggregate objects (%d verifiable) at revision=%s",
        len(paths), len(sha_map), resolved,
    )


def is_hand_built(local_dir: Path) -> bool:
    """True when `local_dir` is the corpus itself, not a download: it carries
    the `.hand_built` sentinel, or holds a data/ tree without our listing
    file (e.g. test fixtures). Its records were read as is, at no revision."""
    target = Path(local_dir)
    return _has_sentinel(target) or (
        not (target / _LISTING_PATH).exists()
        and any((target / "data").rglob("*.json"))
    )


# The hub counts every file fetch against a resolver quota per 5-minute
# window. A pin move that adds more files than the quota allows gets 429s
# partway through, and the hub client's own retries give up after about
# 20 seconds. Two defences work together:
#   1. When a sync needs >= `_BULK_GIT_THRESHOLD` files, pull the commit in
#      one shallow `GIT_LFS_SKIP_SMUDGE=1 git fetch --depth 1` packfile
#      (aggregate JSONs are regular git blobs, not LFS) instead of issuing
#      thousands of individual resolver API calls.
#   2. For small deltas (or any files git couldn't satisfy, e.g. LFS), fall
#      back to `hf_hub_download` with a shared cooldown gate honouring
#      `Retry-After` so worker threads pause together instead of thundering-
#      herd retrying on 429.
_RATE_LIMIT_WAIT_SECONDS = 60
_RATE_LIMIT_MAX_WAITS = 12
_BULK_GIT_THRESHOLD = 100
_DOWNLOAD_MAX_WORKERS = 8
_LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


def _is_rate_limited(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    return isinstance(exc, HfHubHTTPError) and getattr(response, "status_code", None) == 429


def _rate_limit_wait_seconds(exc: Exception) -> float:
    """Honour numeric `Retry-After` when present, else `_RATE_LIMIT_WAIT_SECONDS`."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    raw = headers.get("Retry-After") if headers else None
    if raw is not None:
        try:
            parsed = float(str(raw).strip())
            if parsed > 0:
                return min(max(parsed, 1.0), 300.0)
        except ValueError:
            pass
    return float(_RATE_LIMIT_WAIT_SECONDS)


class _RateLimitGate:
    """Shared cooldown across download threads when the hub returns HTTP 429."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resume_at = 0.0

    def wait_if_needed(self) -> None:
        with self._lock:
            remaining = self._resume_at - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)

    def backoff(self, wait_seconds: float) -> None:
        if wait_seconds <= 0:
            return
        with self._lock:
            target = time.monotonic() + wait_seconds
            if target > self._resume_at:
                self._resume_at = target
        self.wait_if_needed()


def _eee_repo_url() -> str:
    return f"{hf_constants.ENDPOINT}/datasets/{EEE_DATASET_REPO}"


def _bulk_git_fetch(
    target: Path,
    pending: list[str],
    rev: str,
    hf_token: str | None,
    sha_map: dict[str, str],
) -> set[str]:
    """Fetch `pending` aggregate JSONs at `rev` in a single shallow git packfile.

    Returns the subset of `pending` paths written and verified under `target`.
    Never raises — any failure logs a warning and returns the paths already
    extracted (usually empty) so the caller falls back to `hf_hub_download`.
    """
    if not pending or hf_constants.HF_HUB_OFFLINE:
        return set()
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    if hf_token:
        credential = base64.b64encode(f"hf:{hf_token}".encode()).decode()
        env |= {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.extraHeader",
            "GIT_CONFIG_VALUE_0": f"Authorization: Basic {credential}",
        }
    fetched: set[str] = set()
    pending_set = set(pending)
    roots = sorted({p.split("/", 1)[0] for p in pending})
    made_dirs: set[Path] = set()
    try:
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".eee-git-fetch-") as tmp:
            repo = Path(tmp) / "repo.git"
            repo.mkdir()

            def git(*args: str, timeout: int = 300) -> str:
                return subprocess.run(
                    ["git", "-C", str(repo), *args],
                    env=env,
                    check=True,
                    capture_output=True,
                    timeout=timeout,
                ).stdout.decode("utf-8", errors="replace")

            log.info(
                "EEE bulk git fetch: pulling %d changed/missing files at revision=%s in one packfile …",
                len(pending), rev,
            )
            git("init", "--bare", "-q")
            git("fetch", "-q", "--depth", "1", _eee_repo_url(), rev, timeout=600)
            # Stream `data/` straight from the packfile via `git archive` rather
            # than passing 160k individual pathspecs to `git checkout` (whose
            # O(tree * pathspecs) matching times out on large corpora).
            proc = subprocess.Popen(
                ["git", "-C", str(repo), "archive", "--format=tar", "FETCH_HEAD", "--", *roots],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            try:
                assert proc.stdout is not None and proc.stderr is not None
                with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1 << 20) as tar:
                    while (member := tar.next()) is not None:
                        tar.members.clear()
                        if not member.isfile():
                            continue
                        rel = member.name.lstrip("./")
                        if rel not in pending_set:
                            continue
                        stream = tar.extractfile(member)
                        if stream is None:
                            continue
                        raw = stream.read()
                        if raw[: len(_LFS_POINTER)] == _LFS_POINTER:
                            continue
                        expected = sha_map.get(rel)
                        if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
                            continue
                        dst = target / rel
                        parent = dst.parent
                        if parent not in made_dirs:
                            parent.mkdir(parents=True, exist_ok=True)
                            made_dirs.add(parent)
                        dst.write_bytes(raw)
                        fetched.add(rel)
                stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
                rc = proc.wait(timeout=60)
                if rc != 0:
                    raise RuntimeError(f"git archive exited {rc}: {stderr_text}")
            finally:
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
    except Exception as exc:  # noqa: BLE001 — fall back to per-file hub fetch
        log.warning(
            "EEE bulk git fetch fell back to per-file hub download (%s: %s)",
            type(exc).__name__, exc,
        )
    if fetched:
        log.info(
            "EEE bulk git fetch extracted %d/%d files in one packfile",
            len(fetched), len(pending),
        )
    return fetched


def ensure_snapshot(
    local_dir: str,
    hf_token: str | None,
    force_refresh: bool,
    revision: str | None = None,
) -> Path:
    target = Path(local_dir).resolve()
    # A hand-built tree IS the corpus, and a network fetch into the caller's
    # directory would be wrong. force_refresh re-indexes a tree without the
    # sentinel and is refused for one with it.
    _refuse_hand_built_refresh(target, "EEE", force_refresh)
    if not force_refresh and is_hand_built(target):
        _log_hand_built(log, "EEE", target, revision)
        return target
    target.mkdir(parents=True, exist_ok=True)
    listing_path = target / _LISTING_PATH

    # Re-index when forced, when nothing is indexed yet, or when the pin no
    # longer matches the marker. A stale cache is not deleted: the listing is
    # rewritten at the new revision and the top-up below replaces only the
    # objects whose content actually changed.
    if (
        force_refresh
        or not listing_path.exists()
        or not _cache_revision_ok(target, revision)
    ):
        _write_listing(target, hf_token, revision)

    listing = _read_listing_file(listing_path)
    rev = listing["revision"]
    sha_map: dict[str, str] = listing["sha256"]
    wanted = [
        p for p in listing["paths"] if _config_of(p) not in IGNORED_CONFIGS
    ]
    n_ignored = len(listing["paths"]) - len(wanted)
    log.info(
        "EEE listing: %d aggregate objects kept, %d ignored-config rows skipped",
        len(wanted), n_ignored,
    )

    # First pass (local only): identify what is already valid on disk vs what
    # needs fetching so large deltas can be satisfied in one git packfile.
    def _needs_fetch(filename: str) -> str:
        """kept | missing | stale for one object."""
        local = target / filename
        if not local.exists():
            return "missing"
        expected = sha_map.get(filename)
        if expected is not None:
            return "kept" if _sha256_of(local) == expected else "stale"
        fetched_at = _hf_download_commit(target, filename)
        if (
            fetched_at is None
            or not _SHA_RE.match(rev or "")
            or fetched_at == rev
        ):
            return "kept"
        return "stale"

    outcomes: Counter[str] = Counter()
    pending_kind: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=_DOWNLOAD_MAX_WORKERS) as pool:
        for filename, state in zip(wanted, pool.map(_needs_fetch, wanted)):
            if state == "kept":
                outcomes["kept"] += 1
            else:
                pending_kind[filename] = state

    pending = list(pending_kind)
    if len(pending) >= _BULK_GIT_THRESHOLD:
        git_fetched = _bulk_git_fetch(target, pending, rev, hf_token, sha_map)
        for filename in git_fetched:
            outcomes["downloaded" if pending_kind[filename] == "missing" else "replaced"] += 1
        pending = [p for p in pending if p not in git_fetched]

    gate = _RateLimitGate()

    def _fetch(filename: str) -> None:
        for waits in range(_RATE_LIMIT_MAX_WAITS + 1):
            gate.wait_if_needed()
            try:
                hf_hub_download(
                    repo_id=EEE_DATASET_REPO,
                    filename=filename,
                    repo_type="dataset",
                    revision=rev,
                    local_dir=str(target),
                    token=hf_token,
                )
                return
            except Exception as exc:
                if _is_rate_limited(exc) and waits < _RATE_LIMIT_MAX_WAITS:
                    wait_s = _rate_limit_wait_seconds(exc)
                    log.warning(
                        "EEE download rate-limited (429) for %s; waiting %.0fs "
                        "(wait %d of %d)", filename, wait_s,
                        waits + 1, _RATE_LIMIT_MAX_WAITS,
                    )
                    gate.backoff(wait_s)
                    continue
                raise RuntimeError(
                    f"EEE download failed for {filename}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

    def _verify(filename: str) -> None:
        expected = sha_map.get(filename)
        if expected is None:
            return
        actual = _sha256_of(target / filename)
        if actual != expected:
            raise RuntimeError(
                f"EEE sha256 mismatch for {filename} after download at "
                f"revision={rev}: expected {expected}, got {actual}"
            )

    def _download_one(filename: str) -> str:
        _fetch(filename)
        _verify(filename)
        return "downloaded" if pending_kind[filename] == "missing" else "replaced"

    if pending:
        with ThreadPoolExecutor(max_workers=_DOWNLOAD_MAX_WORKERS) as pool:
            outcomes.update(pool.map(_download_one, pending))

    fetched = outcomes["downloaded"] + outcomes["replaced"]
    if fetched:
        log.info(
            "EEE snapshot ready at %s: %d kept, %d downloaded, %d replaced",
            target, outcomes["kept"], outcomes["downloaded"], outcomes["replaced"],
        )
    else:
        log.info(
            "EEE snapshot already present at %s (%d objects verified/kept) — "
            "skipping download", target, outcomes["kept"],
        )
    return target


def discover_configs(local_dir: Path | None, hf_token: str | None) -> list[str]:
    if local_dir is not None:
        paths = _local_paths(Path(local_dir))
    else:
        paths = _remote_paths(hf_token)
    return sorted({_config_of(p) for p in paths})


def list_json_files(
    config: str, local_dir: Path | None, hf_token: str | None
) -> list[str]:
    """Return repo-relative JSON paths (e.g. `data/<config>/<dev>/<model>/<uuid>.json`)."""
    if local_dir is not None:
        paths = _local_paths(Path(local_dir))
    else:
        paths = _remote_paths(hf_token)
    return sorted(p for p in paths if _config_of(p) == config)


def read_record(
    dataset_path: str, local_dir: Path | None, hf_token: str | None
) -> dict[str, Any]:
    if local_dir is not None:
        return json.loads((Path(local_dir) / dataset_path).read_text(encoding="utf-8"))

    cached = hf_hub_download(
        repo_id=EEE_DATASET_REPO,
        filename=dataset_path,
        repo_type="dataset",
        token=hf_token,
    )
    return json.loads(Path(cached).read_text(encoding="utf-8"))


def iter_records(
    config: str, local_dir: Path | None, hf_token: str | None
) -> Iterator[tuple[str, dict[str, Any]]]:
    for path in list_json_files(config, local_dir, hf_token):
        yield path, read_record(path, local_dir, hf_token)


# ---------------------------------------------------------------------------
# Typed loader — replaces the old temp-JSONL + read_json_auto pattern.
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _arrow_table_schema() -> tuple[pa.Schema, pa.Schema]:
    from eval_card_backend.schemas.eee_arrow import derive_pyarrow_schema

    base_schema = derive_pyarrow_schema()
    # Schema for what the table actually holds = upstream contract +
    # pipeline-injected provenance columns.
    table_schema = pa.schema(
        list(base_schema)
        + [
            pa.field("source_config", pa.string(), nullable=False),
            pa.field("_record_path", pa.string(), nullable=False),
            # The source index of each kept result when the datafix overlay
            # removed some; NULL when the record keeps every result.
            pa.field("_result_source_index", pa.list_(pa.int32()), nullable=True),
        ]
    )
    return base_schema, table_schema


def load_arrow_table(
    eee_root: Path | None,
    configs: Iterable[str],
    hf_token: str | None,
    datafix_enabled: bool = False,
    datafix_summary: Any | None = None,
) -> pa.Table:
    """Read EEE records, validate via Pydantic, cast to a typed Arrow table.

    Convenience wrapper over `iter_arrow_tables` that concatenates every
    config into one table. `pipeline.run` uses the iterator directly so only
    one config's rows are in Python memory at a time.
    """
    _, table_schema = _arrow_table_schema()
    tables = [t for _, t in iter_arrow_tables(
        eee_root, configs, hf_token, datafix_enabled=datafix_enabled,
        datafix_summary=datafix_summary,
    )]
    if not tables:
        return pa.Table.from_pylist([], schema=table_schema)
    return pa.concat_tables(tables)


def iter_arrow_tables(
    eee_root: Path | None,
    configs: Iterable[str],
    hf_token: str | None,
    datafix_enabled: bool = False,
    datafix_summary: Any | None = None,
) -> Iterator[tuple[str, pa.Table]]:
    """Yield (config, typed Arrow table) per config, validating via Pydantic.

    The schema is derived from the vendored JSON Schema; see
    `schemas/eee_arrow.py` for the translation rules. Two extra columns are
    appended for downstream stages: `source_config` (config name) and
    `_record_path` (relative path of the source JSON).

    Records that fail (read error, non-dict, pydantic validation, pa cast)
    are dropped; the per-(config, reason) counter is updated and the first
    occurrence per key is logged. Caller should `reset_drop_counter()`
    before invocation and `log_drop_summary()` after.

    Configs with zero kept records yield nothing.
    """
    from eval_card_backend import datafix

    workers = int(os.environ.get("EEE_VALIDATION_WORKERS", "1"))
    if workers < 1:
        raise ValueError("EEE_VALIDATION_WORKERS must be positive")
    batch_size = int(os.environ.get("CANONICALISE_BATCH_ROWS", "50000"))
    accounting = datafix_summary if datafix_summary is not None else datafix.DatafixSummary()
    if batch_size < 1:
        raise ValueError("CANONICALISE_BATCH_ROWS must be positive")
    parallel = workers > 1 and eee_root is not None
    configs = tuple(configs)
    if not configs:
        return
    paths_by_config: dict[str, list[str]] = defaultdict(list)
    paths = _local_paths(eee_root) if eee_root is not None else _remote_paths(hf_token)
    for path in paths:
        paths_by_config[_config_of(path)].append(path)

    def chunks():
        chunk_size = min(512, batch_size) if parallel else batch_size
        for cfg in configs:
            files = sorted(paths_by_config[cfg])
            log.info("Stage A: loading config %s (%d records) …", cfg, len(files))
            for i in range(0, len(files), chunk_size):
                yield cfg, files[i:i + chunk_size]

    read_chunk = partial(_load_record_chunk, eee_root,
                         hf_token if eee_root is None else None, datafix_enabled)
    pool = None
    try:
        if parallel:
            # Each validator is already a process. Avoid an Arrow pool per core
            # inside each one; DuckDB and Arrow in the parent keep their own limits.
            pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                                       initializer=pa.set_cpu_count, initargs=(1,))
            results = _ordered_worker_results(pool, read_chunk, chunks(), workers)
        else:
            results = map(read_chunk, chunks())
        for cfg, batches in groupby(results, key=itemgetter(0)):
            kept = 0
            for _, table, summary, drops in batches:
                accounting.merge(summary)
                for reason, path, detail in drops:
                    _record_drop(cfg, reason, path, detail)
                if table.num_rows:
                    kept += table.num_rows
                    yield cfg, table
            log.info("Stage A: %s done — kept %d / %d", cfg, kept, len(paths_by_config[cfg]))
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)


def _ordered_worker_results(pool, read_chunk, chunks, workers):
    # Consume in path order to preserve first-drop reporting and keep at most
    # one pending Arrow batch per worker, even when the consumer is slow.
    pending = deque(pool.submit(read_chunk, chunk) for chunk in islice(chunks, workers))
    while pending:
        result = pending.popleft().result()
        chunk = next(chunks, None)
        if chunk is not None:
            pending.append(pool.submit(read_chunk, chunk))
        yield result


def _load_record_chunk(
    eee_root: Path | None, hf_token: str | None, datafix_enabled: bool,
    chunk: tuple[str, list[str]],
):
    from pydantic import ValidationError

    from eval_card_backend import datafix
    from eval_card_backend.schemas.eee_arrow import pad_record_for_cast
    from eval_card_backend.schemas.eee_types import EvaluationLog

    base_schema, table_schema = _arrow_table_schema()
    accounting = datafix.DatafixSummary()
    cfg, paths = chunk
    apply_datafix = datafix_enabled and datafix.covers(cfg)
    rows = []
    drops = []
    for path in paths:
        try:
            rec = read_record(path, eee_root, hf_token)
        except Exception as exc:
            drops.append((f"read_error:{type(exc).__name__}", path, str(exc)))
            continue
        if not isinstance(rec, dict):
            drops.append(("not_a_dict", path, f"type={type(rec).__name__}"))
            continue
        try:
            EvaluationLog.model_validate(rec)
        except ValidationError as exc:
            # Surface the first error path, not the full multi-error blob —
            # keeps the log line bounded.
            first = exc.errors()[0] if exc.errors() else {}
            loc = ".".join(str(p) for p in first.get("loc", []))
            msg = first.get("msg", "")
            drops.append(("validation_error", path, f"{loc}: {msg}"))
            continue
        except Exception as exc:
            drops.append((f"validation_error:{type(exc).__name__}", path, str(exc)))
            continue

        source_index = None
        if apply_datafix:
            patched, events, _ = datafix.apply_fixes(
                rec, cfg, summary=accounting
            )
            if events:
                try:
                    EvaluationLog.model_validate(patched)
                except Exception as exc:
                    # The overlay produced something the upstream contract
                    # rejects, which is our bug, not bad input. Never silently drop
                    # a record the unpatched version validated.
                    raise RuntimeError(
                        f"patch_invalid: datafix overlay produced an invalid "
                        f"record for {path}: {type(exc).__name__}: {exc}"
                    ) from exc
                source_index = datafix.surviving_result_indices(rec, events)
                rec = patched

        padded = pad_record_for_cast(rec, base_schema)
        padded["source_config"] = cfg
        padded["_record_path"] = path
        padded["_result_source_index"] = source_index
        rows.append(padded)
    try:
        table = pa.Table.from_pylist(rows, schema=table_schema)
    except Exception as exc:
        raise RuntimeError(
            f"pyarrow cast failed on {len(rows)} validated records "
            f"of config {cfg}: {type(exc).__name__}: {exc}"
        ) from exc
    return cfg, table, accounting, drops
