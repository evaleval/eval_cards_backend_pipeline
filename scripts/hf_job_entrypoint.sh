#!/usr/bin/env bash
# Entrypoint executed inside a Hugging Face Job container by
# `scripts/ci_run_hf_job.py`.
#
# Clones the pinned pipeline and entity-registry commits, restores the
# open-weights verdict cache from `$HF_TARGET_DATASET`, runs canonicalisation,
# emits `snapshot_meta.json` on stdout (so the GitHub Actions orchestrator can
# upload it as an artifact for `sync-alert.yml`), and publishes (or compares
# in `--check-only` mode).
set -euo pipefail

: "${PIPELINE_REPO:=https://github.com/evaleval/eval_cards_backend_pipeline.git}"
: "${PIPELINE_REF:?PIPELINE_REF must be set}"
: "${REGISTRY_REPO:=https://github.com/evaleval/eval-entity-registry.git}"
: "${RESOLVER_REF:?RESOLVER_REF must be set}"
: "${EEE_REVISION:?EEE_REVISION must be set}"
: "${ENTITY_REGISTRY_REVISION:?ENTITY_REGISTRY_REVISION must be set}"
: "${HF_TARGET_DATASET:=evaleval/card_backend}"
: "${PUBLISH:=1}"
: "${ALLOW_SNAPSHOT_SHRINK:=0}"

if ! command -v git >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends git ca-certificates >/dev/null
fi

WORK_ROOT="/tmp/eval-card-sync"
rm -rf "$WORK_ROOT"
mkdir -p "$WORK_ROOT"
cd "$WORK_ROOT"

echo "[hf-job] cloning pipeline ${PIPELINE_REPO} @ ${PIPELINE_REF}"
git init -q pipeline
git -C pipeline fetch -q --depth 1 "$PIPELINE_REPO" "$PIPELINE_REF"
git -C pipeline checkout -q FETCH_HEAD

echo "[hf-job] cloning entity-registry ${REGISTRY_REPO} @ ${RESOLVER_REF}"
git init -q eval-entity-registry
git -C eval-entity-registry fetch -q --depth 1 "$REGISTRY_REPO" "$RESOLVER_REF"
git -C eval-entity-registry checkout -q FETCH_HEAD

cd "$WORK_ROOT/pipeline"
export EVALCARD_REGISTRY_SEED_DIR="$WORK_ROOT/eval-entity-registry/seed"

python3 scripts/ci_install_resolver.py
uv sync --no-dev

# Restore open-weights verdict cache from target dataset so unchanged models
# don't re-hit the Hub (~2,100 lookups) on every fresh container.
OPENNESS_CACHE=".cache/canonicalise/hf_openness.json"
OPENNESS_REMOTE="cache/hf_openness.json"
mkdir -p "$(dirname "$OPENNESS_CACHE")"
uv run python - <<'PY'
import os, shutil
from pathlib import Path
from huggingface_hub import hf_hub_download

target = os.environ["HF_TARGET_DATASET"]
token = os.environ.get("HF_TOKEN") or None
dest = Path(".cache/canonicalise/hf_openness.json")
try:
    cached = hf_hub_download(
        repo_id=target,
        filename="cache/hf_openness.json",
        repo_type="dataset",
        token=token,
    )
    shutil.copyfile(cached, dest)
    print(f"[hf-job] restored openness cache ({dest.stat().st_size} bytes)")
except Exception as exc:
    print(f"[hf-job] no remote openness cache yet ({type(exc).__name__}); starting fresh")
PY
BEFORE_OPENNESS_SHA="$(sha256sum "$OPENNESS_CACHE" 2>/dev/null | awk '{print $1}' || true)"

# Stage a full local copy of EEE_datastore's `data/` tree directly inside the
# HF Job via a single shallow sparse git checkout (GIT_LFS_SKIP_SMUDGE=1 skips
# multi-GB *_samples.jsonl LFS blobs and `flat/` duplicate objects). Writing
# `.eee_file_listing.json` + `.pinned_revision` lets `canonicalise` run 100%
# locally on the job's CPU with zero Hub listing/download API calls while still
# stamping `EEE_REVISION` accurately in `snapshot_meta.json`.
EEE_DIR="$WORK_ROOT/eee-datastore"
echo "[hf-job] cloning EEE_datastore data/ @ ${EEE_REVISION}"
mkdir -p "$EEE_DIR"
git -C "$EEE_DIR" init -q
git -C "$EEE_DIR" sparse-checkout init --cone
git -C "$EEE_DIR" sparse-checkout set data
GIT_AUTH_ARGS=()
if [ -n "${HF_TOKEN:-}" ]; then
  GIT_AUTH_B64="$(printf 'hf:%s' "$HF_TOKEN" | base64 | tr -d '\n')"
  GIT_AUTH_ARGS=(-c "http.extraHeader=Authorization: Basic ${GIT_AUTH_B64}")
fi
GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0 \
  git -C "$EEE_DIR" "${GIT_AUTH_ARGS[@]+"${GIT_AUTH_ARGS[@]}"}" fetch -q --depth 1 \
  "https://huggingface.co/datasets/evaleval/EEE_datastore" "$EEE_REVISION"
GIT_LFS_SKIP_SMUDGE=1 git -C "$EEE_DIR" checkout -q FETCH_HEAD

uv run python - "$EEE_DIR" "$EEE_REVISION" <<'PY'
import json, sys
from pathlib import Path

LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"
eee_dir = Path(sys.argv[1])
rev = sys.argv[2]
data_dir = eee_dir / "data"
paths: list[str] = []
n_lfs = 0
for p in data_dir.rglob("*.json"):
    if not p.is_file():
        continue
    rel = p.relative_to(eee_dir).as_posix()
    paths.append(rel)
    if p.stat().st_size < 256 and p.read_bytes()[: len(LFS_PREFIX)] == LFS_PREFIX:
        p.unlink()
        n_lfs += 1
paths.sort()
(eee_dir / ".eee_file_listing.json").write_text(
    json.dumps({"revision": rev, "paths": paths, "sha256": {}}),
    encoding="utf-8",
)
(eee_dir / ".pinned_revision").write_text(rev + "\n", encoding="utf-8")
print(f"[hf-job] staged {len(paths)} local EEE aggregate JSONs at {rev} ({n_lfs} LFS pointers deferred)")
PY

export EEE_LOCAL_DATASET_DIR="$EEE_DIR"
export EEE_REFRESH_SNAPSHOT=0

echo "[hf-job] starting canonicalise (CANONICALISE_MEMORY_LIMIT=${CANONICALISE_MEMORY_LIMIT:-unset})"
uv run eval-card-backend canonicalise --warehouse warehouse

SNAPSHOT_META="$(find warehouse -mindepth 2 -maxdepth 2 -name snapshot_meta.json -print -quit)"
if [ -z "$SNAPSHOT_META" ]; then
  echo "[hf-job] canonicalise completed without snapshot_meta.json" >&2
  exit 1
fi
echo "::EVALCARD_SNAPSHOT_META_B64_BEGIN::"
base64 < "$SNAPSHOT_META" | tr -d '\n'
echo
echo "::EVALCARD_SNAPSHOT_META_B64_END::"

if [ "$PUBLISH" = "1" ]; then
  uv run python scripts/ci_publish_warehouse.py
  AFTER_OPENNESS_SHA="$(sha256sum "$OPENNESS_CACHE" 2>/dev/null | awk '{print $1}' || true)"
  if [ -n "$AFTER_OPENNESS_SHA" ] && [ "$AFTER_OPENNESS_SHA" != "$BEFORE_OPENNESS_SHA" ]; then
    uv run python - <<'PY'
import os
from huggingface_hub import HfApi

target = os.environ["HF_TARGET_DATASET"]
token = os.environ.get("HF_TOKEN") or None
HfApi(token=token).upload_file(
    path_or_fileobj=".cache/canonicalise/hf_openness.json",
    path_in_repo="cache/hf_openness.json",
    repo_id=target,
    repo_type="dataset",
    commit_message="Update open-weights verdict cache",
)
print("[hf-job] updated remote openness cache")
PY
  fi
else
  uv run python scripts/ci_publish_warehouse.py --check-only
fi
