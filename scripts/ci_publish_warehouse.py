"""CI helper: upload the latest warehouse snapshot to a HF dataset.

Reads `HF_TARGET_DATASET` (e.g. `evaleval/card_backend`) and
`HF_TOKEN` from env. Picks the most-recent snapshot under `warehouse/`
and uploads it twice:

  - `warehouse/<snapshot_id>/` — immutable historical pin; consumers that
    want reproducibility set `SNAPSHOT_URL=.../warehouse/<id>`.
  - `warehouse/latest/` — mirror of the same snapshot, refreshed every
    run, so the frontend can fetch from a stable URL without knowing the
    snapshot ID. `delete_patterns="*"` makes the latest/ contents
    replace rather than accumulate across runs.

Idempotent: re-running over an existing snapshot path no-ops the
timestamped upload; the latest/ upload always rewrites.

Shrink guard: before the first upload the new `snapshot_meta.json` is
compared with the published `warehouse/latest/snapshot_meta.json` on three
measures (`row_counts.eee_records`, `row_counts.fact_results`, number of
`configs`). If any new value is below 90% of the published one, or the
published file is missing or unreadable, nothing is uploaded and the script
exits non-zero. `ALLOW_SNAPSHOT_SHRINK=1` publishes anyway, and that
snapshot becomes the baseline for the next run. The guard stops a grossly
smaller snapshot replacing the published one; it does not inspect records.

`--check-only` runs the guard, prints the comparison and uploads nothing.
`HF_TOKEN` is optional in that mode when the target dataset is public.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from eval_card_backend.config import PUBLIC_UPSTREAM_REPOS  # noqa: E402

PUBLISHED_META_PATH = "warehouse/latest/snapshot_meta.json"
SHRINK_THRESHOLD = 0.9

WAREHOUSE_DIR = REPO_ROOT / "warehouse"
COMMITTED_CURATED_PATH = REPO_ROOT / "collections_curated.yaml"
REQUIRED_UPSTREAM_PIN_KEYS: frozenset[str] = frozenset({
    "eee_datastore",
    "entity_registry",
    "benchmark_metadata",
})

# HF throttles the LFS preupload endpoint under bursty load (merge + Space
# rebuild + other syncs), returning 429. huggingface_hub's built-in backoff
# gives up after ~5 tries in ~25s, which a multi-minute throttle outlasts.
# Retry the whole upload_folder on 429 with a longer backoff; upload_folder is
# idempotent (already-uploaded files no-op on preupload) so re-calling is safe.
_RETRY_BACKOFF_SECONDS = (30, 60, 120, 240, 300)


def _upload_with_retry(api: HfApi, **kwargs) -> None:
    for attempt, delay in enumerate((*_RETRY_BACKOFF_SECONDS, None)):
        try:
            api.upload_folder(**kwargs)
            return
        except HfHubHTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status != 429 or delay is None:
                raise
            print(
                f"HF 429 on {kwargs.get('path_in_repo')} "
                f"(attempt {attempt + 1}); retrying in {delay}s.",
                file=sys.stderr,
            )
            time.sleep(delay)


def _measures(meta: dict) -> dict[str, int | None]:
    row_counts = meta.get("row_counts")
    if not isinstance(row_counts, dict):
        row_counts = {}
    configs = meta.get("configs")
    return {
        "eee_records": row_counts.get("eee_records"),
        "fact_results": row_counts.get("fact_results"),
        "configs": len(configs) if isinstance(configs, list) else None,
    }


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def compare_snapshots(new_meta: dict, published_meta: dict) -> tuple[bool, str]:
    """Return (ok, report). The report names all three new/published pairs."""
    new = _measures(new_meta)
    published = _measures(published_meta)
    ok = True
    lines = []
    for name, pub in published.items():
        cur = new[name]
        if not _is_count(pub):
            verdict = "FAIL (published value unreadable)"
            ok = False
        elif not _is_count(cur):
            verdict = "FAIL (new value missing)"
            ok = False
        elif cur < SHRINK_THRESHOLD * pub:
            verdict = f"FAIL (below {SHRINK_THRESHOLD:.0%} of published)"
            ok = False
        else:
            verdict = "ok"
        lines.append(f"  {name}: new={cur} published={pub} {verdict}")
    return ok, "\n".join(lines)


def _fetch_published_meta(api: HfApi, target: str) -> dict:
    path = api.hf_hub_download(
        repo_id=target,
        filename=PUBLISHED_META_PATH,
        repo_type="dataset",
    )
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("published snapshot_meta.json is not a JSON object")
    return meta


def shrink_guard(api: HfApi, target: str, latest: Path, *, allow_shrink: bool) -> bool:
    """Compare `latest` with the published snapshot; True means publish may go ahead."""
    problem = None
    try:
        new_meta = json.loads((latest / "snapshot_meta.json").read_text(encoding="utf-8"))
        if not isinstance(new_meta, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        new_meta = None
        problem = f"cannot read {latest / 'snapshot_meta.json'}: {exc}"

    if new_meta is not None:
        try:
            published_meta = _fetch_published_meta(api, target)
        except EntryNotFoundError:
            problem = f"hf://{target}/{PUBLISHED_META_PATH} does not exist"
        except Exception as exc:  # noqa: BLE001 - any download or parse error blocks
            problem = (
                f"cannot read hf://{target}/{PUBLISHED_META_PATH}: "
                f"{type(exc).__name__}: {exc}"
            )
        else:
            ok, report = compare_snapshots(new_meta, published_meta)
            report = (
                f"{latest.name} against published "
                f"{published_meta.get('snapshot_id')}\n{report}"
            )
            if ok:
                print(f"Shrink guard passed: {report}")
                return True
            problem = report

    if allow_shrink:
        print(f"Shrink guard overridden (ALLOW_SNAPSHOT_SHRINK=1): {problem}")
        return True
    print(
        f"Shrink guard failed: {problem}\n"
        "Nothing was uploaded. Set ALLOW_SNAPSHOT_SHRINK=1 to publish anyway.",
        file=sys.stderr,
    )
    return False


def _committed_curated_keys(path: Path, *, from_git_ref: str | None = None) -> tuple[set[str], set[str]]:
    import yaml

    if from_git_ref is not None:
        rel = path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"{from_git_ref}:{rel}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ValueError(
                f"cannot read committed {rel} from git ref {from_git_ref!r}: {proc.stderr.strip()}"
            )
        raw_text = proc.stdout
    else:
        if not path.exists():
            raise ValueError(f"curated allowlist {path} does not exist")
        raw_text = path.read_text(encoding="utf-8")

    data = yaml.safe_load(raw_text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    publishable: set[str] = set()
    gated: set[str] = set()
    for cid, entry in data.items():
        ps = entry.get("private_source") if isinstance(entry, dict) else None
        if isinstance(ps, dict) and ps.get("gated") is True:
            gated.add(cid)
        else:
            publishable.add(cid)
    return publishable, gated


def publish_safety_guard(
    latest: Path,
    *,
    committed_curated_path: Path | None = None,
    git_ref: str | None = "HEAD",
) -> tuple[bool, list[str]]:
    """Fail-closed publishability checks that never yield to ALLOW_SNAPSHOT_SHRINK.

    Refuses any snapshot that is incomplete, carries a PRIVATE_BUILD marker,
    lacks verified public upstream pins, used a non-default curated YAML,
    omits or fails privacy fields, lacks `collections.json`, contains
    local-private collections, or lists curated collections absent from
    committed `collections_curated.yaml`.
    """
    reasons: list[str] = []
    curated_yaml = committed_curated_path or COMMITTED_CURATED_PATH
    effective_git_ref = git_ref if committed_curated_path is None else None

    if (latest.parent / "PRIVATE_BUILD").exists() or (latest / "PRIVATE_BUILD").exists():
        reasons.append("warehouse root carries PRIVATE_BUILD marker")

    if os.environ.get("COLLECTIONS_CURATED_PATH"):
        reasons.append("COLLECTIONS_CURATED_PATH is set in environment")

    meta_path = latest / "snapshot_meta.json"
    meta: dict | None = None
    try:
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            reasons.append("snapshot_meta.json is not a JSON object")
        else:
            meta = loaded
    except (OSError, ValueError) as exc:
        reasons.append(f"cannot read {meta_path}: {exc}")

    complete_path = latest / "BUILD_COMPLETE.json"
    if not complete_path.exists():
        reasons.append("BUILD_COMPLETE.json is missing (incomplete build)")
    else:
        try:
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            if not isinstance(complete, dict):
                reasons.append("BUILD_COMPLETE.json is not a JSON object")
            elif meta is not None and complete.get("snapshot_id") != meta.get("snapshot_id"):
                reasons.append(
                    f"BUILD_COMPLETE.json snapshot_id {complete.get('snapshot_id')!r} "
                    f"!= snapshot_meta.json {meta.get('snapshot_id')!r}"
                )
        except (OSError, ValueError) as exc:
            reasons.append(f"cannot read {complete_path}: {exc}")

    if meta is not None:
        curated_overridden = meta.get("curated_path_overridden")
        if curated_overridden is not False:
            reasons.append(
                f"snapshot_meta.json curated_path_overridden must be false "
                f"(got {curated_overridden!r})"
            )
        gated_priv = meta.get("gated_private_collections")
        if not isinstance(gated_priv, list):
            reasons.append(
                f"snapshot_meta.json gated_private_collections must be a list "
                f"(got {gated_priv!r})"
            )
        elif gated_priv:
            reasons.append(
                f"snapshot_meta.json lists gated_private_collections: {gated_priv!r}"
            )

        pins = meta.get("upstream_pins")
        if not isinstance(pins, dict) or not pins:
            reasons.append("snapshot_meta.json upstream_pins is missing or empty")
        else:
            missing_pins = sorted(REQUIRED_UPSTREAM_PIN_KEYS - set(pins.keys()))
            if missing_pins:
                reasons.append(
                    f"snapshot_meta.json upstream_pins missing required keys: {missing_pins}"
                )
            for name, entry in sorted(pins.items()):
                if not isinstance(entry, dict):
                    reasons.append(f"upstream_pins[{name!r}] is not an object")
                    continue
                if entry.get("revision_source") != "pin":
                    reasons.append(
                        f"upstream_pins[{name!r}].revision_source="
                        f"{entry.get('revision_source')!r} != 'pin'"
                    )
                sha = entry.get("sha")
                if not isinstance(sha, str) or not sha.strip():
                    reasons.append(f"upstream_pins[{name!r}].sha is missing or empty")
                repo_id = entry.get("repo_id")
                if repo_id not in PUBLIC_UPSTREAM_REPOS:
                    reasons.append(
                        f"upstream_pins[{name!r}].repo_id={repo_id!r} "
                        f"is outside public allowlist"
                    )

    collections_path = latest / "collections.json"
    if not collections_path.exists():
        reasons.append("collections.json is missing (cannot verify curated/private collections)")
    else:
        try:
            collections = json.loads(collections_path.read_text(encoding="utf-8"))
            if not isinstance(collections, dict):
                reasons.append("collections.json is not a JSON object")
            else:
                committed, gated_committed = _committed_curated_keys(
                    curated_yaml, from_git_ref=effective_git_ref
                )
                local_flagged = sorted(
                    cid
                    for cid, entry in collections.items()
                    if isinstance(entry, dict)
                    and (
                        entry.get("local_only") is True
                        or entry.get("gated") is True
                        or entry.get("private") is True
                        or cid in gated_committed
                    )
                )
                if local_flagged:
                    reasons.append(
                        f"collections.json contains gated/private entries: {local_flagged}"
                    )
                curated_keys = {
                    cid
                    for cid, entry in collections.items()
                    if isinstance(entry, dict) and entry.get("curated")
                }
                extra = sorted(curated_keys - committed)
                if extra:
                    reasons.append(
                        f"collections.json contains curated keys not in "
                        f"{curated_yaml.name}: {extra}"
                    )
        except (OSError, ValueError) as exc:
            reasons.append(f"cannot validate {collections_path}: {exc}")

    return (not reasons), reasons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="run the shrink guard, print the comparison and upload nothing",
    )
    args = parser.parse_args(argv)

    target = os.environ.get("HF_TARGET_DATASET")
    token = os.environ.get("HF_TOKEN") or None
    allow_shrink = os.environ.get("ALLOW_SNAPSHOT_SHRINK") == "1"
    if not target:
        print("HF_TARGET_DATASET unset; refusing to upload.", file=sys.stderr)
        return 1
    if not token and not args.check_only:
        print("HF_TOKEN unset; refusing to upload.", file=sys.stderr)
        return 1

    warehouse = WAREHOUSE_DIR
    if not warehouse.exists():
        print(f"No warehouse dir at {warehouse}; nothing to publish.", file=sys.stderr)
        return 1

    snapshots = sorted(d for d in warehouse.iterdir() if d.is_dir())
    if not snapshots:
        print("warehouse/ has no snapshot subdirectories.", file=sys.stderr)
        return 1
    latest = snapshots[-1]

    safe, reasons = publish_safety_guard(latest)
    if not safe:
        print(
            "Publish safety guard failed:\n"
            + "\n".join(f"  - {r}" for r in reasons)
            + "\nNothing was uploaded.",
            file=sys.stderr,
        )
        return 1

    api = HfApi(token=token)
    if not shrink_guard(api, target, latest, allow_shrink=allow_shrink):
        return 1
    if args.check_only:
        print(f"--check-only: nothing uploaded for {latest.name}.")
        return 0

    _upload_with_retry(
        api,
        folder_path=str(latest),
        path_in_repo=f"warehouse/{latest.name}",
        repo_id=target,
        repo_type="dataset",
        commit_message=f"snapshot {latest.name}",
    )
    print(f"Uploaded {latest.name} → hf://{target}/warehouse/{latest.name}")

    _upload_with_retry(
        api,
        folder_path=str(latest),
        path_in_repo="warehouse/latest",
        repo_id=target,
        repo_type="dataset",
        commit_message=f"refresh latest → {latest.name}",
        delete_patterns="*",
    )
    print(f"Refreshed hf://{target}/warehouse/latest → {latest.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
