#!/usr/bin/env bash
# Entrypoint executed inside a Hugging Face Job container by
# `scripts/ci_run_hf_job.py`.
#
# Clones the pinned pipeline and entity-registry commits, restores the
# verdict caches from `$HF_TARGET_DATASET`, runs canonicalisation,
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

# Restore the saved verdicts from the target dataset, so a fresh container
# doesn't look up again what an earlier build settled: which models have open
# weights (~2,100 Hub lookups) and the category a language model gave each
# benchmark (paid calls). benchmark_audits.json holds the reviews last read, for
# a day when a review site cannot be.
CACHE_DIR=".cache/canonicalise"
VERDICT_CACHES=(hf_openness.json benchmark_categories.json benchmark_audits.json)
mkdir -p "$CACHE_DIR"
uv run python - "$CACHE_DIR" "${VERDICT_CACHES[@]}" <<'PY'
import os, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

for name in sys.argv[2:]:
    dest = Path(sys.argv[1]) / name
    try:
        cached = hf_hub_download(
            repo_id=os.environ["HF_TARGET_DATASET"],
            filename=f"cache/{name}",
            repo_type="dataset",
            token=os.environ.get("HF_TOKEN") or None,
        )
        shutil.copyfile(cached, dest)
        print(f"[hf-job] restored {name} ({dest.stat().st_size} bytes)")
    except Exception as exc:
        print(f"[hf-job] no remote {name} yet ({type(exc).__name__}); starting fresh")
PY
BEFORE_DIR="$(mktemp -d)"
cp -r "$CACHE_DIR/." "$BEFORE_DIR"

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

# Benchmarks nothing else categorises are put to a language model, billed to
# the evaleval organisation. A build with no new benchmark makes no call.
export ASK_BENCHMARK_CATEGORIES=1

# Read the published benchmark reviews again, so a new or changed one shows.
export REFRESH_BENCHMARK_AUDITS=1

# A fresh HF container publishes the warehouse and discards local stage checkpoints.
uv run python scripts/hf_canonicalise.py --warehouse warehouse --no-cache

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
  for name in "${VERDICT_CACHES[@]}"; do
    if [ ! -f "$CACHE_DIR/$name" ] || cmp -s "$CACHE_DIR/$name" "$BEFORE_DIR/$name"; then
      continue
    fi
    uv run python - "$CACHE_DIR/$name" "cache/$name" <<'PY'
import os, sys
from huggingface_hub import HfApi

HfApi(token=os.environ.get("HF_TOKEN") or None).upload_file(
    path_or_fileobj=sys.argv[1],
    path_in_repo=sys.argv[2],
    repo_id=os.environ["HF_TARGET_DATASET"],
    repo_type="dataset",
    commit_message=f"Update {sys.argv[2]}",
)
print(f"[hf-job] updated {sys.argv[2]}")
PY
  done
else
  uv run python scripts/ci_publish_warehouse.py --check-only
fi
