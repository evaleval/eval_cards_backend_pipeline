"""CI orchestrator: run canonicalisation + publish inside a Hugging Face Job.

Submits a Hugging Face Job on higher-memory CPU hardware (default `cpu-xl`,
32 vCPU / 124 GB RAM; configurable via `HF_JOB_FLAVOR` up to `cpu-performance`
256 GB as the corpus grows), streams its logs live, extracts
`snapshot_meta.json` back into `warehouse/hf-job/snapshot_meta.json` for
downstream GitHub Actions steps (`Summarise collection adapter accounting`,
`Upload snapshot_meta as run artifact`, `ci_sync_alert.sh`), and cancels the
remote job if this process receives SIGINT/SIGTERM.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable
import base64
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

DEFAULT_IMAGE = "ghcr.io/astral-sh/uv:python3.11-bookworm"
DEFAULT_NAMESPACE = "evaleval"
DEFAULT_FLAVOR = "cpu-xl"
DEFAULT_TIMEOUT = "2h"

# Safe DuckDB memory limit per HF CPU flavor (leaves headroom for Python/Arrow/OS).
FLAVOR_MEMORY_LIMITS: dict[str, str] = {
    "cpu-basic": "10GB",
    "cpu-upgrade": "22GB",
    "cpu-xl": "90GB",
    "cpu-performance": "180GB",
}

META_BEGIN = "::EVALCARD_SNAPSHOT_META_B64_BEGIN::"
META_END = "::EVALCARD_SNAPSHOT_META_B64_END::"

TERMINAL_STAGES = {"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "DELETED"}


def memory_limit_for_flavor(flavor: str, explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    return FLAVOR_MEMORY_LIMITS.get(flavor, "22GB")


def build_bootstrap_command(entrypoint_script: str) -> list[str]:
    """Pass `scripts/hf_job_entrypoint.sh` inline (base64) so the job always
    executes the exact entrypoint from this checkout before cloning."""
    encoded = base64.b64encode(entrypoint_script.encode("utf-8")).decode("ascii")
    return [
        "bash",
        "-lc",
        f"printf '%s' '{encoded}' | base64 -d > /tmp/hf_job_entrypoint.sh && bash /tmp/hf_job_entrypoint.sh",
    ]


def build_job_env(*, publish: bool, flavor: str, environ: dict[str, str]) -> dict[str, str]:
    required = ("EEE_REVISION", "ENTITY_REGISTRY_REVISION", "RESOLVER_REF")
    missing = [name for name in required if not environ.get(name)]
    if missing:
        raise ValueError(f"missing required environment variables: {', '.join(missing)}")

    pipeline_ref = environ.get("PIPELINE_REF") or environ.get("GITHUB_SHA") or "main"
    repo_slug = environ.get("GITHUB_REPOSITORY") or "evaleval/eval_cards_backend_pipeline"
    pipeline_repo = environ.get("PIPELINE_REPO") or f"https://github.com/{repo_slug}.git"

    return {
        "PIPELINE_REPO": pipeline_repo,
        "PIPELINE_REF": pipeline_ref,
        "EEE_REVISION": environ["EEE_REVISION"],
        "ENTITY_REGISTRY_REVISION": environ["ENTITY_REGISTRY_REVISION"],
        "RESOLVER_REF": environ["RESOLVER_REF"],
        "HF_TARGET_DATASET": environ.get("HF_TARGET_DATASET", "evaleval/card_backend"),
        "EEE_INCLUDE_PRIVATE": environ.get("EEE_INCLUDE_PRIVATE", "1"),
        "EEE_PRIVATE_REVISION": environ.get("EEE_PRIVATE_REVISION", ""),
        "BENCHMARK_METADATA_REVISION": environ.get("BENCHMARK_METADATA_REVISION", ""),
        "EEE_DATAFIX": environ.get("EEE_DATAFIX", "1"),
        "EEE_VALIDATION_WORKERS": environ.get("EEE_VALIDATION_WORKERS") or "1",
        "CANONICALISE_MEMORY_LIMIT": memory_limit_for_flavor(
            flavor, environ.get("CANONICALISE_MEMORY_LIMIT")
        ),
        "CANONICALISE_BATCH_ROWS": environ.get("CANONICALISE_BATCH_ROWS", "200000"),
        "PUBLISH": "1" if publish else "0",
        "ALLOW_SNAPSHOT_SHRINK": environ.get("ALLOW_SNAPSHOT_SHRINK", "0"),
    }


def extract_snapshot_meta(lines: Iterable[str], *, echo: bool = False) -> dict[str, Any] | None:
    """Decode a complete metadata block and optionally relay ordinary job output."""
    chunks: list[str] | None = None
    meta = None
    for entry in lines:
        for line in entry.splitlines():
            marker = line.strip()
            if marker == META_BEGIN:
                chunks = []
            elif marker == META_END:
                if chunks:
                    parsed = json.loads(base64.b64decode("".join(chunks), validate=True))
                    if not isinstance(parsed, dict):
                        raise ValueError("snapshot metadata must be a JSON object")
                    meta = parsed
                chunks = None
            elif chunks is not None:
                chunks.append(marker)
            elif echo:
                print(line, flush=True)
    return meta


def write_step_summary(
    summary_path: Path | None,
    *,
    job_id: str,
    job_url: str,
    flavor: str,
    memory_limit: str,
    publish: bool,
) -> None:
    if summary_path is None:
        return
    mode = "publish" if publish else "check-only"
    block = (
        "\n## Hugging Face Job\n\n"
        "| Field | Value |\n"
        "| --- | --- |\n"
        f"| Job | [`{job_id}`]({job_url}) |\n"
        f"| Hardware flavor | `{flavor}` (`CANONICALISE_MEMORY_LIMIT={memory_limit}`) |\n"
        f"| Mode | `{mode}` |\n"
    )
    with summary_path.open("a", encoding="utf-8") as fh:
        fh.write(block)


def run_sync_on_hf_job(
    *,
    api: HfApi,
    publish: bool,
    flavor: str,
    namespace: str,
    timeout: str,
    image: str,
    environ: dict[str, str],
    entrypoint_path: Path,
    meta_output_path: Path,
    poll_interval_seconds: float = 10.0,
) -> int:
    hf_token = environ.get("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN is required to launch a Hugging Face Job")

    env = build_job_env(publish=publish, flavor=flavor, environ=environ)
    command = build_bootstrap_command(entrypoint_path.read_text(encoding="utf-8"))

    job = api.run_job(
        image=image,
        command=command,
        env=env,
        secrets={"HF_TOKEN": hf_token},
        flavor=flavor,  # type: ignore[arg-type]
        timeout=timeout,
        namespace=namespace,
        labels={"pipeline": "eval-cards-sync", "mode": "publish" if publish else "check-only"},
    )
    job_id = job.id
    job_url = getattr(job, "url", None) or f"https://huggingface.co/jobs/{namespace}/{job_id}"
    print(f"[ci_run_hf_job] launched HF Job {job_id} ({flavor}) -> {job_url}", flush=True)

    summary_env = environ.get("GITHUB_STEP_SUMMARY")
    write_step_summary(
        Path(summary_env) if summary_env else None,
        job_id=job_id,
        job_url=job_url,
        flavor=flavor,
        memory_limit=env["CANONICALISE_MEMORY_LIMIT"],
        publish=publish,
    )

    cancelled = {"value": False}

    def _handle_signal(signum: int, _frame: Any) -> None:
        if cancelled["value"]:
            return
        cancelled["value"] = True
        print(f"[ci_run_hf_job] received signal {signum}; cancelling HF Job {job_id}", file=sys.stderr, flush=True)
        try:
            api.cancel_job(job_id=job_id, namespace=namespace)
        except Exception as exc:  # noqa: BLE001
            print(f"[ci_run_hf_job] cancel_job failed: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(128 + signum)

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
    except ValueError:
        # Running outside the main thread (e.g. inside a test harness).
        prev_int = prev_term = None

    meta = None
    try:
        try:
            meta = extract_snapshot_meta(
                api.fetch_job_logs(job_id=job_id, namespace=namespace, follow=True),
                echo=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[ci_run_hf_job] log stream ended early ({type(exc).__name__}: {exc}); "
                "polling job status …",
                file=sys.stderr,
                flush=True,
            )

        # Wait for terminal job status (the log stream can close just before
        # final status transitions to COMPLETED/ERROR).
        while True:
            info = api.inspect_job(job_id=job_id, namespace=namespace)
            stage = str(getattr(info.status, "stage", "") or "").upper()
            if stage in TERMINAL_STAGES:
                break
            time.sleep(poll_interval_seconds)
    finally:
        if prev_int is not None:
            signal.signal(signal.SIGINT, prev_int)
        if prev_term is not None:
            signal.signal(signal.SIGTERM, prev_term)

    if meta is None:
        try:
            meta = extract_snapshot_meta(
                api.fetch_job_logs(job_id=job_id, namespace=namespace, follow=False)
            )
        except Exception as exc:
            print(f"[ci_run_hf_job] could not recover metadata from the completed log: {exc}",
                  file=sys.stderr, flush=True)
    if meta is not None:
        meta_output_path.parent.mkdir(parents=True, exist_ok=True)
        meta_output_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"[ci_run_hf_job] wrote snapshot metadata -> {meta_output_path}", flush=True)

    stage = str(getattr(info.status, "stage", "") or "").upper()
    message = getattr(info.status, "message", None)
    if stage != "COMPLETED":
        print(
            f"[ci_run_hf_job] HF Job {job_id} ended with stage={stage}"
            + (f" ({message})" if message else "")
            + f" — see {job_url}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    if meta is None:
        print(f"[ci_run_hf_job] HF Job completed but its snapshot metadata is missing: {job_url}",
              file=sys.stderr, flush=True)
        return 1

    print(f"[ci_run_hf_job] HF Job {job_id} completed successfully.", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--publish", action="store_true", help="Canonicalise and publish snapshot.")
    mode.add_argument("--check-only", action="store_true", help="Canonicalise and compare without uploading.")
    parser.add_argument("--flavor", default=None, help="HF Job hardware flavor (default: cpu-xl).")
    parser.add_argument("--namespace", default=None, help="HF Jobs namespace (default: evaleval).")
    parser.add_argument("--timeout", default=None, help="HF Job timeout (default: 2h).")
    parser.add_argument("--image", default=None, help="Container image (default: uv python3.11-bookworm).")
    parser.add_argument(
        "--meta-output",
        default="warehouse/hf-job/snapshot_meta.json",
        help="Path where extracted snapshot_meta.json will be written.",
    )
    args = parser.parse_args(argv)

    env = dict(os.environ)
    flavor = (args.flavor or env.get("HF_JOB_FLAVOR") or DEFAULT_FLAVOR).strip()
    namespace = (args.namespace or env.get("HF_JOB_NAMESPACE") or DEFAULT_NAMESPACE).strip()
    timeout = (args.timeout or env.get("HF_JOB_TIMEOUT") or DEFAULT_TIMEOUT).strip()
    image = (args.image or env.get("HF_JOB_IMAGE") or DEFAULT_IMAGE).strip()
    entrypoint = Path(__file__).resolve().parent / "hf_job_entrypoint.sh"

    api = HfApi(token=env.get("HF_TOKEN") or None)
    return run_sync_on_hf_job(
        api=api,
        publish=bool(args.publish),
        flavor=flavor,
        namespace=namespace,
        timeout=timeout,
        image=image,
        environ=env,
        entrypoint_path=entrypoint,
        meta_output_path=Path(args.meta_output),
    )


if __name__ == "__main__":
    raise SystemExit(main())
