"""Unit tests for `scripts/ci_run_hf_job.py`."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ci_run_hf_job as runner  # noqa: E402


class _FakeHfApi:
    def __init__(self, *, logs: list[str], stages: list[str], message: str | None = None):
        self.logs = logs
        self.archived_logs = logs
        self.log_requests = []
        self.stages = list(stages)
        self.message = message
        self.run_calls: list[dict] = []
        self.cancel_calls: list[tuple[str, str]] = []

    def run_job(self, **kwargs):
        self.run_calls.append(kwargs)
        return SimpleNamespace(
            id="job-12345",
            url=f"https://huggingface.co/jobs/{kwargs['namespace']}/job-12345",
        )

    def fetch_job_logs(self, *, job_id: str, namespace: str, follow: bool = False):
        self.log_requests.append(follow)
        yield from self.logs if follow else self.archived_logs

    def inspect_job(self, *, job_id: str, namespace: str):
        stage = self.stages.pop(0) if len(self.stages) > 1 else self.stages[0]
        return SimpleNamespace(status=SimpleNamespace(stage=stage, message=self.message))

    def cancel_job(self, *, job_id: str, namespace: str):
        self.cancel_calls.append((job_id, namespace))


BASE_ENV = {
    "HF_TOKEN": "hf_test_secret",
    "EEE_REVISION": "a" * 40,
    "ENTITY_REGISTRY_REVISION": "b" * 40,
    "RESOLVER_REF": "c" * 40,
    "GITHUB_SHA": "d" * 40,
    "GITHUB_REPOSITORY": "evaleval/eval_cards_backend_pipeline",
    "HF_TARGET_DATASET": "evaleval/card_backend",
}


def test_memory_limit_scales_by_flavor_and_honours_explicit_override():
    assert runner.memory_limit_for_flavor("cpu-basic") == "10GB"
    assert runner.memory_limit_for_flavor("cpu-upgrade") == "22GB"
    assert runner.memory_limit_for_flavor("cpu-xl") == "90GB"
    assert runner.memory_limit_for_flavor("cpu-performance") == "180GB"
    assert runner.memory_limit_for_flavor("cpu-upgrade", "16GB") == "16GB"


def test_run_sync_on_hf_job_streams_logs_extracts_meta_and_writes_summary(tmp_path):
    meta_payload = {"snapshot_id": "2026-12-08T18-00-00Z", "row_counts": {"eee_records": 100}}
    meta_b64 = base64.b64encode(json.dumps(meta_payload).encode()).decode()
    api = _FakeHfApi(
        logs=[
            "[hf-job] starting canonicalise\n",
            f"{runner.META_BEGIN}\n",
            f"{meta_b64}\n",
            f"{runner.META_END}\n",
            "[hf-job] published\n",
        ],
        stages=["RUNNING", "COMPLETED"],
    )
    entrypoint = tmp_path / "entry.sh"
    entrypoint.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    summary = tmp_path / "summary.md"
    meta_out = tmp_path / "warehouse" / "hf-job" / "snapshot_meta.json"

    rc = runner.run_sync_on_hf_job(
        api=api,
        publish=True,
        flavor="cpu-xl",
        namespace="evaleval",
        timeout="2h",
        image=runner.DEFAULT_IMAGE,
        environ={**BASE_ENV, "GITHUB_STEP_SUMMARY": str(summary), "EEE_VALIDATION_WORKERS": "4"},
        entrypoint_path=entrypoint,
        meta_output_path=meta_out,
        poll_interval_seconds=0.0,
    )

    assert rc == 0
    assert api.log_requests == [True]
    assert len(api.run_calls) == 1
    call = api.run_calls[0]
    assert call["flavor"] == "cpu-xl"
    assert call["namespace"] == "evaleval"
    assert call["secrets"] == {"HF_TOKEN": "hf_test_secret"}
    assert "HF_TOKEN" not in call["env"]
    assert call["env"]["CANONICALISE_MEMORY_LIMIT"] == "90GB"
    assert call["env"]["PUBLISH"] == "1"
    assert call["env"]["EEE_VALIDATION_WORKERS"] == "4"
    assert json.loads(meta_out.read_text(encoding="utf-8")) == meta_payload
    summary_text = summary.read_text(encoding="utf-8")
    assert "https://huggingface.co/jobs/evaleval/job-12345" in summary_text
    assert "`cpu-xl`" in summary_text


def test_run_sync_on_hf_job_returns_nonzero_on_error_stage(tmp_path):
    api = _FakeHfApi(logs=["boom\n"], stages=["ERROR"], message="OOMKilled")
    entrypoint = tmp_path / "entry.sh"
    entrypoint.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")

    rc = runner.run_sync_on_hf_job(
        api=api,
        publish=False,
        flavor="cpu-upgrade",
        namespace="evaleval",
        timeout="2h",
        image=runner.DEFAULT_IMAGE,
        environ=BASE_ENV,
        entrypoint_path=entrypoint,
        meta_output_path=tmp_path / "meta.json",
        poll_interval_seconds=0.0,
    )

    assert rc == 1
    assert api.run_calls[0]["env"]["PUBLISH"] == "0"


def test_build_job_env_requires_resolved_revisions():
    with pytest.raises(ValueError, match="EEE_REVISION"):
        runner.build_job_env(publish=True, flavor="cpu-upgrade", environ={})


@pytest.mark.parametrize("complete_archive", [True, False])
def test_early_log_eof_replays_archive_and_requires_a_complete_frame(tmp_path, complete_archive):
    payload = {"snapshot_id": "check-only", "row_counts": {"fact_results": 17}}
    encoded = base64.b64encode(json.dumps(payload).encode()).decode()
    # Even a decodable payload is incomplete until the writer closes the block.
    api = _FakeHfApi(logs=[runner.META_BEGIN, encoded], stages=["RUNNING", "COMPLETED"])
    api.archived_logs = [runner.META_BEGIN, encoded[:8], encoded[8:]]
    if complete_archive:
        api.archived_logs.append(runner.META_END)
    entrypoint = tmp_path / "entry.sh"
    entrypoint.write_text("true")
    target = tmp_path / "warehouse" / "hf-job" / "snapshot_meta.json"

    rc = runner.run_sync_on_hf_job(
        api=api, publish=False, flavor="cpu-xl", namespace="evaleval", timeout="2h",
        image=runner.DEFAULT_IMAGE, environ=BASE_ENV, entrypoint_path=entrypoint,
        meta_output_path=target, poll_interval_seconds=0,
    )

    assert api.log_requests == [True, False]
    if complete_archive:
        assert rc == 0
        assert json.loads(target.read_text()) == payload
    else:
        assert rc == 1
        assert not target.exists()
