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

echo "[hf-job] starting canonicalise (CANONICALISE_MEMORY_LIMIT=${CANONICALISE_MEMORY_LIMIT:-unset})"
uv run eval-card-backend canonicalise --warehouse warehouse

SNAPSHOT_META="$(find warehouse -mindepth 2 -maxdepth 2 -name snapshot_meta.json -print -quit)"
if [ -n "$SNAPSHOT_META" ] && [ -f "$SNAPSHOT_META" ]; then
  echo "::EVALCARD_SNAPSHOT_META_B64_BEGIN::"
  base64 -w 0 "$SNAPSHOT_META" 2>/dev/null || base64 "$SNAPSHOT_META" | tr -d '\n'
  echo ""
  echo "::EVALCARD_SNAPSHOT_META_B64_END::"
fi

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
