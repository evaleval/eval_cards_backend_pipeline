#!/usr/bin/env bash
# CI helper: start the Sync Pipeline when the entity registry has published
# data that the published snapshot was not built from.
#
# The registry data changes only when its manifest's publish identity
# (schema_version, content_hash, resolver_tree_sha, seed_tree_sha: the keys
# its publisher compares before skipping an upload) changes. Hub-stats index
# uploads add commits without changing the manifest, so commits alone would
# rebuild for nothing. The snapshot records the registry commit it read in
# `warehouse/latest/manifest.json` (upstream_pins.entity_registry.sha).
#
# Starts at most one run per registry publish: it does nothing while a Sync
# Pipeline run is queued or running, or when a run that could publish already
# started after the commit that published the current registry data (a failed
# run is reported by Sync Alert, not retried here). Manual runs with publish
# off do not count, since they leave the published snapshot as it was. A
# registry pin (repo variable ENTITY_REGISTRY_REVISION holding a sha) turns it
# off, since the pipeline would not read the new data.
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

# Prints the publish identity at a registry commit as compact JSON, or
# nothing when that commit has no manifest or the manifest no content_hash.
registry_identity_at() {
  fetch "${HF_ENDPOINT}/datasets/${REGISTRY_REPO}/resolve/$1/manifest.json" \
    | jq -c 'select(.content_hash // "" | length > 0)
             | {schema_version, content_hash, resolver_tree_sha, seed_tree_sha}'
}

pin="${PINNED_ENTITY_REGISTRY_REVISION:-}"
if [[ "$pin" =~ ^[[:space:]]*[0-9a-f]{40}[[:space:]]*$ ]]; then
  echo "::notice::ENTITY_REGISTRY_REVISION pins the registry; not starting a run."
  exit 0
fi

commits="$(fetch "${HF_ENDPOINT}/api/datasets/${REGISTRY_REPO}/commits/main")"
head_sha="$(jq -r '.[0].id // empty' <<<"$commits")"
used_sha="$(fetch "${HF_ENDPOINT}/datasets/${SNAPSHOT_REPO}/resolve/main/warehouse/latest/manifest.json" \
  | jq -r '.upstream_pins.entity_registry.sha // empty')"
if [ -z "$head_sha" ] || [ -z "$used_sha" ]; then
  echo "::error::could not read the registry head (${head_sha:-?}) or the snapshot's registry pin (${used_sha:-?})"
  exit 1
fi

head_identity="$(registry_identity_at "$head_sha")"
used_identity="$(registry_identity_at "$used_sha")"
echo "registry head ${head_sha}: ${head_identity}"
echo "snapshot read ${used_sha}: ${used_identity}"
if [ -z "$head_identity" ] || [ -z "$used_identity" ]; then
  echo "::error::a registry manifest has no content_hash"
  exit 1
fi
if [ "$head_identity" = "$used_identity" ]; then
  echo "The published snapshot was built from the current registry data."
  exit 0
fi

# The publish is the oldest of the consecutive newest commits that carry the
# head's identity; index uploads after it move the head but not the data.
# Looks back at most MAX_WALK commits; older publishes are dated by the last
# one read, which only makes the check below stricter.
MAX_WALK=20
publish_sha="$head_sha"
publish_date="$(jq -r '.[0].date // empty' <<<"$commits")"
count="$(jq 'length' <<<"$commits")"
for ((i = 1; i < count && i < MAX_WALK; i++)); do
  sha="$(jq -r --argjson i "$i" '.[$i].id // empty' <<<"$commits")"
  [ -n "$sha" ] || break
  identity="$(registry_identity_at "$sha" 2>/dev/null || true)"
  [ "$identity" = "$head_identity" ] || break
  publish_sha="$sha"
  publish_date="$(jq -r --argjson i "$i" '.[$i].date // empty' <<<"$commits")"
done
if [ -z "$publish_date" ]; then
  echo "::error::registry commit ${publish_sha} has no date"
  exit 1
fi
echo "current registry data published in ${publish_sha} (${publish_date})"

runs="$(gh api "repos/${GITHUB_REPOSITORY}/actions/workflows/${SYNC_WORKFLOW}/runs?branch=main&per_page=20" \
  | jq '.workflow_runs')"
active="$(jq '[.[] | select(.status != "completed")] | length' <<<"$runs")"
if [ "$active" -gt 0 ]; then
  echo "::notice::A Sync Pipeline run is queued or running; it reads the registry head."
  exit 0
fi
# Parse UTC ISO-8601 timestamps (with optional fractional seconds or ±00:00)
# to epoch seconds in jq so both sides share one parser across OSes.
UTC_EPOCH_JQ='sub("(\\.[0-9]+)?([+-]00:00|Z)$"; "Z") | fromdateiso8601'
if ! publish_epoch="$(jq -rn --arg d "$publish_date" "\$d | ${UTC_EPOCH_JQ}" 2>/dev/null)"; then
  echo "::error::could not parse registry commit date: ${publish_date}"
  exit 1
fi
CHECK_ONLY_STEP="Compare snapshot with the published one (publish is off)"
recent_run_ids="$(jq -r --argjson t "$publish_epoch" \
  ".[] | select((.created_at | ${UTC_EPOCH_JQ}) >= \$t) | .id" <<<"$runs")"
for run_id in $recent_run_ids; do
  # A run counts unless it reached the check-only step, so a publishing run
  # that failed before its publish step still counts.
  check_only="$(gh api "repos/${GITHUB_REPOSITORY}/actions/runs/${run_id}/jobs?per_page=100" \
    | jq --arg step "$CHECK_ONLY_STEP" \
      '[.jobs[].steps[]? | select(.name == $step and .conclusion != null and .conclusion != "skipped")] | length')"
  if [ "$check_only" -eq 0 ]; then
    echo "::notice::Sync Pipeline run ${run_id} already started after this registry publish; not starting another."
    exit 0
  fi
  echo "Sync Pipeline run ${run_id} only compared (publish off); it does not count."
done

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "Would start ${SYNC_WORKFLOW} on main (dry run)."
  exit 0
fi
gh workflow run "$SYNC_WORKFLOW" --repo "$GITHUB_REPOSITORY" --ref main
echo "Started ${SYNC_WORKFLOW} on main for registry data published in ${publish_sha}."
