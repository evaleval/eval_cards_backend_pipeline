#!/usr/bin/env bash
# CI helper: start the Sync Pipeline when the entity registry has published
# data that the published snapshot was not built from.
#
# The registry data changes only when its manifest's `content_hash` changes;
# hub-stats index uploads add commits without changing it, so commits alone
# would rebuild for nothing. The snapshot records the registry commit it read
# in `warehouse/latest/manifest.json` (upstream_pins.entity_registry.sha).
#
# Starts at most one run per registry publish: it does nothing while a Sync
# Pipeline run is queued or running, or when a run already started after the
# registry's head commit (a failed run is reported by Sync Alert, not retried
# here). A registry pin (repo variable ENTITY_REGISTRY_REVISION holding a sha)
# turns it off, since the pipeline would not read the new data.
#
# Inputs (env): GH_TOKEN, GITHUB_REPOSITORY; optional HF_TOKEN,
# PINNED_ENTITY_REGISTRY_REVISION, DRY_RUN=1 (report only).
set -euo pipefail

REGISTRY_REPO="evaleval/entity-registry-data"
SNAPSHOT_REPO="${HF_TARGET_DATASET:-evaleval/card_backend}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
SYNC_WORKFLOW="sync.yml"

fetch() {
  local args=(--fail --silent --show-error --location --globoff
    --retry 5 --retry-delay 5 --retry-connrefused --max-time 60)
  if [ -n "${HF_TOKEN:-}" ]; then
    args+=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi
  curl "${args[@]}" "$1"
}

registry_hash_at() {
  fetch "${HF_ENDPOINT}/datasets/${REGISTRY_REPO}/resolve/$1/manifest.json" | jq -r '.content_hash // empty'
}

pin="${PINNED_ENTITY_REGISTRY_REVISION:-}"
if [[ "$pin" =~ ^[[:space:]]*[0-9a-f]{40}[[:space:]]*$ ]]; then
  echo "::notice::ENTITY_REGISTRY_REVISION pins the registry; not starting a run."
  exit 0
fi

head_json="$(fetch "${HF_ENDPOINT}/api/datasets/${REGISTRY_REPO}/commits/main" | jq '.[0]')"
head_sha="$(jq -r '.id // empty' <<<"$head_json")"
head_date="$(jq -r '.date // empty' <<<"$head_json")"
used_sha="$(fetch "${HF_ENDPOINT}/datasets/${SNAPSHOT_REPO}/resolve/main/warehouse/latest/manifest.json" \
  | jq -r '.upstream_pins.entity_registry.sha // empty')"
if [ -z "$head_sha" ] || [ -z "$head_date" ] || [ -z "$used_sha" ]; then
  echo "::error::could not read the registry head (${head_sha:-?}) or the snapshot's registry pin (${used_sha:-?})"
  exit 1
fi

head_hash="$(registry_hash_at "$head_sha")"
used_hash="$(registry_hash_at "$used_sha")"
echo "registry head ${head_sha} (${head_date}) content_hash=${head_hash}"
echo "snapshot read ${used_sha} content_hash=${used_hash}"
if [ -z "$head_hash" ] || [ -z "$used_hash" ]; then
  echo "::error::a registry manifest has no content_hash"
  exit 1
fi
if [ "$head_hash" = "$used_hash" ]; then
  echo "The published snapshot was built from the current registry data."
  exit 0
fi

runs="$(gh api "repos/${GITHUB_REPOSITORY}/actions/workflows/${SYNC_WORKFLOW}/runs?branch=main&per_page=20" \
  | jq '.workflow_runs')"
active="$(jq '[.[] | select(.status != "completed")] | length' <<<"$runs")"
if [ "$active" -gt 0 ]; then
  echo "::notice::A Sync Pipeline run is queued or running; it reads the registry head."
  exit 0
fi
# ISO-8601 UTC timestamps compare correctly as strings once both use the
# same form, so normalise the HF date (milliseconds) to seconds.
head_date_s="$(date -u -d "$head_date" +%Y-%m-%dT%H:%M:%SZ)"
since="$(jq --arg t "$head_date_s" '[.[] | select(.created_at >= $t)] | length' <<<"$runs")"
if [ "$since" -gt 0 ]; then
  echo "::notice::A Sync Pipeline run already started after this registry publish; not starting another."
  exit 0
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "Would start ${SYNC_WORKFLOW} on main (dry run)."
  exit 0
fi
gh workflow run "$SYNC_WORKFLOW" --repo "$GITHUB_REPOSITORY" --ref main
echo "Started ${SYNC_WORKFLOW} on main for registry data ${head_hash}."
