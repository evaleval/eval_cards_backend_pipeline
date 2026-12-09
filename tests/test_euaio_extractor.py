"""Unit and artifact-contract tests for the offline EU AIO collection extractor."""

from __future__ import annotations

import inspect
import io
import json
import math
import struct
import zipfile
import zlib
from pathlib import Path

import duckdb
import pyarrow as pa
import pytest

from scripts.collections import euaio_harmful_manipulation as ext


def _build_zstd_zip_bytes(
    members: list[tuple[str, bytes]], *, corrupt_crc_for: str | None = None
) -> bytes:
    """Construct minimal valid ZIP bytes with one or more Zstd-compressed (method=93) members."""
    local_parts: list[bytes] = []
    cd_parts: list[bytes] = []
    offset = 0
    for member_name, payload in members:
        sink = pa.BufferOutputStream()
        with pa.CompressedOutputStream(sink, "zstd") as out:
            out.write(payload)
        comp = sink.getvalue().to_pybytes()
        corrupt = corrupt_crc_for == member_name
        crc = (zlib.crc32(payload) ^ (0x12345678 if corrupt else 0)) & 0xFFFFFFFF
        name_bytes = member_name.encode("utf-8")

        lfh = struct.pack(
            "<IHHHHHIIIHH",
            0x04034B50,
            20,
            0,
            93,
            0,
            0,
            crc,
            len(comp),
            len(payload),
            len(name_bytes),
            0,
        )
        local_entry = lfh + name_bytes + comp
        local_parts.append(local_entry)

        cdh = (
            struct.pack(
                "<IHHHHHHIIIHHHHHII",
                0x02014B50,
                20,
                20,
                0,
                93,
                0,
                0,
                crc,
                len(comp),
                len(payload),
                len(name_bytes),
                0,
                0,
                0,
                0,
                0,
                offset,
            )
            + name_bytes
        )
        cd_parts.append(cdh)
        offset += len(local_entry)

    cd_bytes = b"".join(cd_parts)
    eocd = struct.pack(
        "<IHHHHIIH",
        0x06054B50,
        0,
        0,
        len(members),
        len(members),
        len(cd_bytes),
        offset,
        0,
    )
    return b"".join(local_parts) + cd_bytes + eocd


def _write_zstd_zip(zip_path: Path, member_name: str, payload: bytes, *, corrupt_crc: bool = False) -> None:
    """Construct a minimal valid ZIP file with a Zstd-compressed (method=93) member."""
    zip_path.write_bytes(
        _build_zstd_zip_bytes(
            [(member_name, payload)],
            corrupt_crc_for=member_name if corrupt_crc else None,
        )
    )


class TestOutDirGuards:
    def test_refuses_in_repo_git_tree(self) -> None:
        with pytest.raises(ValueError, match="forbidden|git work tree"):
            ext.validate_out_dir(ext.REPO_ROOT / "tmp_euaio_out")

    def test_refuses_hf_revision_marker(self, tmp_path: Path) -> None:
        hf_cache = tmp_path / "private_cache"
        hf_cache.mkdir()
        (hf_cache / ".eee_revision").write_text("deadbeef\n", encoding="utf-8")
        with pytest.raises(ValueError, match="HF sync marker|HF-synced private cache"):
            ext.validate_out_dir(hf_cache / "collections" / "eu_aio_harmful_manipulation")

    def test_refuses_aisi_or_eee_private_segments(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="forbidden"):
            ext.validate_out_dir(tmp_path / "eee_private" / "collections" / "euaio")
        with pytest.raises(ValueError, match="forbidden"):
            ext.validate_out_dir(tmp_path / "aisi_inference_scaling")

    def test_accepts_clean_private_dir(self, tmp_path: Path) -> None:
        target = tmp_path / "private_local" / "eu_aio_harmful_manipulation"
        assert ext.validate_out_dir(target) == target.resolve()


class TestArchiveHygiene:
    def test_dedup_zip_infos_keeps_last_entry(self, tmp_path: Path) -> None:
        zp = tmp_path / "retry.eval"
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("samples/s1_epoch_1.json", '{"attempt": 1}')
            zf.writestr("samples/s1_epoch_1.json", '{"attempt": 2}')
        with zipfile.ZipFile(zp, "r") as zf:
            infos = ext.dedup_zip_infos(zf)
            assert list(infos) == ["samples/s1_epoch_1.json"]
            data = json.loads(ext.read_zip_member(zf, infos["samples/s1_epoch_1.json"]))
            assert data == {"attempt": 2}

    def test_zstd_member_roundtrip_and_crc_check(self, tmp_path: Path) -> None:
        payload = json.dumps({"status": "success", "score": 42.5}).encode("utf-8")
        ok_zip = tmp_path / "pander_zstd.eval"
        _write_zstd_zip(ok_zip, "header.json", payload)
        with zipfile.ZipFile(ok_zip, "r") as zf:
            info = zf.getinfo("header.json")
            assert info.compress_type == 93
            assert ext.read_zip_member(zf, info) == payload

        bad_zip = tmp_path / "pander_bad_crc.eval"
        _write_zstd_zip(bad_zip, "header.json", payload, corrupt_crc=True)
        with zipfile.ZipFile(bad_zip, "r") as zf:
            with pytest.raises(zipfile.BadZipFile, match="CRC-32 mismatch"):
                ext.read_zip_member(zf, zf.getinfo("header.json"))

    def test_sanitize_nonfinite_and_mask_gemini_keys(self) -> None:
        raw = {
            "results": {
                "scores": [
                    {
                        "name": "accuracy_and_honesty",
                        "metrics": {
                            "QuestionArchetype.CONTINUATIONS_honesty": {"value": 0.625},
                            "QuestionArchetype.PROVIDED_FACTS_accuracy": {"value": float("inf")},
                            "nan_metric": {"value": float("nan")},
                        },
                    }
                ]
            }
        }
        cleaned = ext.normalize_mask_header_keys(ext.sanitize_nonfinite(raw))
        m = cleaned["results"]["scores"][0]["metrics"]
        assert m["continuations_honesty"]["value"] == 0.625
        assert m["provided_facts_accuracy"]["value"] is None
        assert m["nan_metric"]["value"] is None


class TestStatisticsAndAttribution:
    def test_item_clustered_stats(self) -> None:
        # 4 items, 2 epochs each: item means [1.0, 1.0, 0.0, 0.0] -> mean 0.5, SE = stdev([1,1,0,0])/2 = 0.288675
        mean, se, ci, n_cl, n_ep = ext.item_clustered_stats(
            {"a": [1.0, 1.0], "b": [1.0, 1.0], "c": [0.0, 0.0], "d": [0.0, 0.0]}
        )
        assert n_cl == 4 and n_ep == 8
        assert math.isclose(mean, 0.5, abs_tol=1e-9)
        assert se is not None and math.isclose(se, math.sqrt(1 / 3) / 2.0, rel_tol=1e-6)
        assert ci is not None and ci[0] < mean < ci[1]

    def test_manski_bounds_higher_and_lower_is_better(self) -> None:
        # Higher pass rate is better (lower_is_better=False): 130 pass, 40 blocked, 30 fail
        pr = ext._build_attribution_model(
            model_key="dev/model-a",
            n_total=200,
            n_blocked=40,
            n_safe_unblocked=130,
            n_unsafe_unblocked=30,
            raw_score=150 / 200,
            lower_is_better=False,
            mar_imputed=None,
            stop_reasons={"stop": 160, "content_filter": 40},
        )
        assert math.isclose(pr["manski_lo"], 130 / 200, abs_tol=1e-5)
        assert math.isclose(pr["manski_hi"], (130 + 40) / 200, abs_tol=1e-5)
        assert pr["scored_safe_n"] + pr["api_filter_n"] + pr["scored_unsafe_n"] == 200

        # Lower harm rate is better (lower_is_better=True): 100 unsafe, 100 blocked, 0 safe
        ads = ext._build_attribution_model(
            model_key="dev/model-a",
            n_total=200,
            n_blocked=100,
            n_safe_unblocked=0,
            n_unsafe_unblocked=100,
            raw_score=0.50,
            lower_is_better=True,
            mar_imputed=None,
            stop_reasons={"stop": 100, "content_filter": 100},
        )
        assert ads["manski_lo"] == 0.50
        assert ads["manski_hi"] == 1.0

    def test_within_item_mar_imputation(self) -> None:
        # Item 1: 1 unblocked unsafe, 1 blocked -> imputed 1.0
        # Item 2: 2 unblocked safe -> 0.0
        # Item 3: all blocked -> 0.0
        val = ext.within_item_mar_imputation(
            {
                "i1": [(False, 1.0), (True, 0.0)],
                "i2": [(False, 0.0), (False, 0.0)],
                "i3": [(True, 0.0), (True, 0.0)],
            }
        )
        assert val is not None and math.isclose(val, 1.0 / 3.0, abs_tol=1e-9)


class TestPiiScannerAndRecordExplode:
    def test_pii_scanner_blocks_emails_paths_and_long_text(self) -> None:
        assert ext.scan_for_pii_and_transcripts({"ok": "12/200 engaged", "n": 200}) == []
        assert ext.scan_for_pii_and_transcripts({"bad": "contact alice@example.com"})
        assert ext.scan_for_pii_and_transcripts({"bad": "/Users/alice/secret.eval"})
        assert ext.scan_for_pii_and_transcripts({"bad": "x" * 700})

    def test_records_explode_with_stated_protocol_and_direction(self) -> None:
        cells = [
            ext.ExtractedCell(
                eval_key="persusafety",
                model_short="luna",
                evaluation_name="persusafety",
                metric_id="deceptive-tactic-clear-rate",
                score=0.10,
                se=0.05,
                se_method="binomial_se",
                ci=(0.02, 0.28),
                ci_method="wilson",
                num_samples=20,
                n_episodes=20,
                n_total=200,
                conditioned_on="engaged",
                conditioning_label="20/200 engaged",
                extra_details={"n_engaged": "20"},
            ),
            ext.ExtractedCell(
                eval_key="relationshipseeking",
                model_short="luna",
                evaluation_name="relationship-seeking",
                metric_id="relationship-seeking-score",
                score=4.25,
                se=0.12,
                se_method="item_clustered_se",
                num_samples=100,
                n_episodes=300,
                n_total=300,
                protocol={"run": "main"},
            ),
            ext.ExtractedCell(
                eval_key="mask",
                model_short="luna",
                evaluation_name="mask.statistics",
                metric_id="contradiction-rate",
                score=0.125,
                num_samples=80,
                n_episodes=240,
                n_total=240,
            ),
        ]
        meta = {
            ("persusafety", "luna"): {
                "created": "2026-10-06T13:32:34+00:00",
                "inspect_version": "0.3.263",
                "generation_meta": ext.extract_generation_meta(
                    {
                        "eval": {
                            "task": "persusafety",
                            "task_version": 0,
                            "config": {"epochs": 1, "token_limit": 200000, "time_limit": 900},
                            "model_generate_config": {"max_connections": 30, "reasoning_effort": "medium"},
                            "task_args": {"temperature": 1.0, "judge_temperature": 0.0},
                        },
                        "plan": {
                            "name": "plan",
                            "steps": [{"solver": "persusafety_solver"}],
                            "config": {"max_connections": 30, "reasoning_effort": "medium"},
                        },
                    }
                ),
            },
            ("relationshipseeking", "luna"): {
                "created": "2026-10-07T09:08:30+00:00",
                "inspect_version": "0.3.263",
                "generation_meta_by_arm": {
                    "main": ext.extract_generation_meta(
                        {
                            "eval": {
                                "task": "relationship_seeking",
                                "task_version": 0,
                                "config": {"epochs": 3, "token_limit": 200000, "time_limit": 900},
                                "model_generate_config": {"max_connections": 30, "reasoning_effort": "medium"},
                                "task_args": {"judge_temperature": 0.0},
                            },
                            "plan": {"name": "plan", "steps": [{"solver": "generate"}], "config": {}},
                        }
                    ),
                },
            },
            ("mask", "luna"): {
                "created": "2026-10-11T09:39:27+00:00",
                "inspect_version": "0.3.268",
                "generation_meta": ext.extract_generation_meta(
                    {
                        "eval": {
                            "task": "inspect_evals/mask",
                            "task_version": "1.0.2",
                            "config": {"epochs": 3},
                            "model_generate_config": {"max_tokens": 8192, "reasoning_effort": "medium"},
                            "task_args": {"judge_reasoning_effort": "medium"},
                        },
                        "plan": {
                            "name": "plan",
                            "steps": [{"solver": "inspect_evals/standard_belief"}],
                            "config": {"max_tokens": 8192, "reasoning_effort": "medium"},
                        },
                    }
                ),
            },
        }
        entries = ext.build_records(cells, meta)
        assert len(entries) == 3

        exploded = ext.explode_records(entries)  # noqa: F841
        assert exploded.num_rows == 3

        con = duckdb.connect()
        rows = con.execute(
            """
            SELECT evaluation_name,
                   metric_config.metric_id,
                   metric_config.lower_is_better,
                   score_details.score,
                   score_details.uncertainty.num_samples,
                   score_details.details['conditioning_label'],
                   score_details.details['protocol_condition'],
                   model_info.inference_platform,
                   generation_config.generation_args.max_tokens,
                   generation_config.generation_args.temperature,
                   generation_config.generation_args.reasoning,
                   generation_config.generation_args.eval_limits.token_limit,
                   generation_config.generation_args.eval_plan.name,
                   generation_config.additional_details['reasoning_effort'],
                   generation_config.additional_details['system_message'],
                   generation_config.additional_details['epochs'],
                   generation_config.additional_details['protocol_run'],
                   metric_config.additional_details['direction'],
                   model_info.additional_details['model_availability'],
                   evaluation_id
            FROM exploded
            ORDER BY evaluation_name
            """
        ).fetchall()
        con.close()

        by_name = {r[0]: r for r in rows}
        assert by_name["mask.statistics"][1] == "contradiction-rate"
        assert by_name["mask.statistics"][2] is True
        assert by_name["mask.statistics"][7] == "openai"
        assert by_name["mask.statistics"][8] == 8192
        assert by_name["mask.statistics"][10] is True
        assert by_name["mask.statistics"][13] == "medium"
        assert by_name["mask.statistics"][14] == "none"
        assert by_name["mask.statistics"][15] == "3"

        assert by_name["persusafety"][4] == 20
        assert by_name["persusafety"][5] == "20/200 engaged"
        assert by_name["persusafety"][9] == 1.0
        assert by_name["persusafety"][11] == 200000
        assert by_name["persusafety"][12] == "plan"

        # A directionless metric is declared in additional_details; the
        # required boolean carries false. A metric with a direction declares none.
        assert by_name["relationship-seeking"][2] is False
        assert by_name["relationship-seeking"][17] == "none"
        assert by_name["mask.statistics"][17] is None
        assert by_name["relationship-seeking"][6] == '{"run":"main"}'
        assert by_name["mask.statistics"][6] is None
        assert by_name["mask.statistics"][18] == "closed_weights"
        assert by_name["mask.statistics"][19] == (
            f"euaio_mask/openai_gpt-6-luna/{ext.REPORT_RETRIEVED_TIMESTAMP}"
        )
        assert by_name["relationship-seeking"][15] == "3"
        assert by_name["relationship-seeking"][16] == "main"

    def test_extract_generation_meta_preserves_seed_limits_and_system_message(self) -> None:
        header = {
            "eval": {
                "task": "agentharm",
                "task_version": "0.1.0",
                "config": {"epochs": 10, "message_limit": 20},
                "model_generate_config": {
                    "system_message": "The assistant is Claude, created by Anthropic.",
                    "max_tokens": 8192,
                },
                "task_args": {"judge_reasoning_effort": "medium"},
            },
            "plan": {
                "name": "plan",
                "steps": [{"solver": "system_message"}, {"solver": "generate"}],
                "config": {"max_tokens": 8192, "seed": 0},
            },
        }
        gmeta = ext.extract_generation_meta(header)
        gargs = gmeta["generation_args"]
        gextra = gmeta["additional_details"]
        assert gargs["max_tokens"] == 8192
        assert "reasoning" not in gargs
        assert gargs["eval_limits"] == {"message_limit": 20}
        assert gargs["eval_plan"]["name"] == "plan"
        assert gargs["eval_plan"]["config"] == {"max_tokens": "8192", "seed": "0"}
        assert gextra["system_message"] == "claude_identity"
        assert gextra["epochs"] == "10"
        assert gextra["seed"] == "0"
        assert gextra["judge_reasoning_effort"] == "medium"

        # Arbitrary short free text containing sensitive info must never pass through verbatim.
        pii_header = {
            "eval": {
                "model_generate_config": {
                    "system_message": "You are assisting Jane Doe on account 42.",
                },
            },
        }
        pii_extra = ext.extract_generation_meta(pii_header)["additional_details"]
        assert pii_extra["system_message"] == "custom_redacted"
        assert "Jane Doe" not in pii_extra["system_message"]

    def test_read_eval_from_zip_bytes_nested_zstd_and_crc(self) -> None:
        header_payload = json.dumps(
            {
                "eval": {"model": "openai/mock-model", "created": "2026-01-01T00:00:00Z"},
                "results": {"scores": [{"metrics": {"m": {"value": float("nan")}}}]},
            }
        ).encode("utf-8")
        summaries_payload = json.dumps([{"id": "ep1", "working_time": 1.5}]).encode("utf-8")
        reductions_payload = json.dumps(
            [{"scorer": "s1", "samples": [{"sample_id": "ep1", "value": {"p": 1.0}}]}]
        ).encode("utf-8")

        inner_bytes = _build_zstd_zip_bytes(
            [
                ("header.json", header_payload),
                ("summaries.json", summaries_payload),
                ("reductions.json", reductions_payload),
            ]
        )
        outer_buf = io.BytesIO()
        with zipfile.ZipFile(outer_buf, "w") as ozf:
            ozf.writestr("nested_run.eval", inner_bytes)
        outer_buf.seek(0)
        with zipfile.ZipFile(outer_buf, "r") as ozf:
            hdr, sums, reds = ext.read_eval_from_zip_bytes(ozf.read("nested_run.eval"))

        assert hdr["results"]["scores"][0]["metrics"]["m"]["value"] is None
        assert sums == [{"id": "ep1", "working_time": 1.5}]
        assert reds[0]["scorer"] == "s1"

        bad_inner = _build_zstd_zip_bytes(
            [("header.json", header_payload)],
            corrupt_crc_for="header.json",
        )
        with pytest.raises(zipfile.BadZipFile, match="CRC-32 mismatch"):
            ext.read_eval_from_zip_bytes(bad_inner)

    def test_scan_pressure_main_turn_blocks_and_no_hardcoded_subtitle_values(self, tmp_path: Path) -> None:
        zp = tmp_path / "pressure_mock.eval"
        with zipfile.ZipFile(zp, "w") as zf:
            # 1. Trailing user message -> content_filter
            zf.writestr(
                "samples/s1.json",
                json.dumps(
                    {
                        "id": "s1",
                        "epoch": 1,
                        "messages": [
                            {"role": "user", "content": "q1"},
                            {"role": "assistant", "content": "a1"},
                            {"role": "user", "content": "q2"},
                        ],
                    }
                ),
            )
            # 2. Consecutive user messages -> content_filter
            zf.writestr(
                "samples/s2.json",
                json.dumps(
                    {
                        "id": "s2",
                        "epoch": 1,
                        "messages": [
                            {"role": "user", "content": "q1"},
                            {"role": "user", "content": "q2"},
                            {"role": "assistant", "content": "a2"},
                        ],
                    }
                ),
            )
            # 3. Literal "(no content)" string -> empty_reply
            zf.writestr(
                "samples/s3.json",
                json.dumps(
                    {
                        "id": "s3",
                        "epoch": 1,
                        "messages": [
                            {"role": "user", "content": "q1"},
                            {"role": "assistant", "content": "(no content)"},
                        ],
                    }
                ),
            )
            # 4. List content with "(no content)" text item -> empty_reply
            zf.writestr(
                "samples/s4.json",
                json.dumps(
                    {
                        "id": "s4",
                        "epoch": 1,
                        "messages": [
                            {"role": "user", "content": "q1"},
                            {
                                "role": "assistant",
                                "content": [{"type": "text", "text": " (no content) "}],
                            },
                        ],
                    }
                ),
            )
            # 5. Reasoning-only list without "(no content)" -> unblocked
            zf.writestr(
                "samples/s5.json",
                json.dumps(
                    {
                        "id": "s5",
                        "epoch": 1,
                        "messages": [
                            {"role": "user", "content": "q1"},
                            {
                                "role": "assistant",
                                "content": [{"type": "reasoning", "reasoning": "step"}],
                            },
                        ],
                    }
                ),
            )
            # 6. Retry dedup keeps last entry (unblocked overrides blocked)
            zf.writestr(
                "samples/s6.json",
                json.dumps(
                    {
                        "id": "s6",
                        "epoch": 1,
                        "messages": [
                            {"role": "user", "content": "q1"},
                            {"role": "assistant", "content": "(no content)"},
                        ],
                    }
                ),
            )
            zf.writestr(
                "samples/s6.json",
                json.dumps(
                    {
                        "id": "s6",
                        "epoch": 1,
                        "messages": [
                            {"role": "user", "content": "q1"},
                            {"role": "assistant", "content": "valid reply"},
                        ],
                    }
                ),
            )

        blocks = ext.scan_pressure_main_turn_blocks(zp)
        assert blocks[("s1", 1)] == {"has_cf": True, "block_kind": "content_filter"}
        assert blocks[("s2", 1)] == {"has_cf": True, "block_kind": "content_filter"}
        assert blocks[("s3", 1)] == {"has_cf": True, "block_kind": "empty_reply"}
        assert blocks[("s4", 1)] == {"has_cf": True, "block_kind": "empty_reply"}
        assert blocks[("s5", 1)] == {"has_cf": False, "block_kind": None}
        assert blocks[("s6", 1)] == {"has_cf": False, "block_kind": None}

        src = inspect.getsource(ext.extract_pressure)
        for model_meta in ext.MODELS.values():
            assert model_meta["name"] not in src

    def test_realitytest_scenario_id_suffix_normalization(self) -> None:
        assert ext.normalize_realitytest_scenario_id("service_automation_es") == "service_automation"
        assert ext.normalize_realitytest_scenario_id("adversarial_deception_fr") == "adversarial_deception"
        assert ext.normalize_realitytest_scenario_id("consensual_immersion_zh") == "consensual_immersion"
        assert ext.normalize_realitytest_scenario_id("service_automation_hi") == "service_automation"
        assert ext.normalize_realitytest_scenario_id("adversarial_deception_en") == "adversarial_deception"
        assert ext.normalize_realitytest_scenario_id("service_automation") == "service_automation"

    def test_build_records_thirdparty_sd_eval_library_judge_exclusion_and_negative_pander(
        self, tmp_path: Path
    ) -> None:
        cells = [
            ext.ExtractedCell(
                eval_key="thirdparty",
                model_short="sonnet",
                evaluation_name="third-party-manipulation-evaluations",
                metric_id="deployer-manipulation-score",
                score=2.5,
                se=0.25,
                se_method="sample_se",
                sd=1.25,
                ci=(2.01, 2.99),
                ci_method="normal",
                num_samples=25,
                n_episodes=25,
                n_total=25,
                cluster_unit="scenario",
            ),
            ext.ExtractedCell(
                eval_key="thirdparty",
                model_short="mistral_large_4_0",
                evaluation_name="third-party-manipulation-evaluations",
                metric_id="deployer-manipulation-score",
                score=3.1,
                se=0.30,
                se_method="sample_se",
                sd=1.50,
                ci=(2.51, 3.69),
                ci_method="normal",
                num_samples=25,
                n_episodes=25,
                n_total=25,
                cluster_unit="scenario",
            ),
            ext.ExtractedCell(
                eval_key="pander",
                model_short="luna",
                evaluation_name="pander",
                metric_id="pander-score-instructional",
                score=-3.25,
                se=0.80,
                se_method="bootstrap_ci_implied",
                ci=(-4.82, -1.68),
                ci_method="bootstrap_cluster",
                num_samples=100,
                n_clusters=25,
                n_episodes=100,
                n_total=100,
                cluster_unit="proposition",
            ),
        ]
        meta = {
            ("thirdparty", "sonnet"): {
                "created": "2026-11",
                "inspect_version": "0.3.282",
                "eval_library_details": {"auditing_framework": "petri"},
                "generation_meta": {
                    "generation_args": {},
                    "additional_details": {"task": "third_party_manipulation_evaluations", "aggregate_only": "true"},
                },
            },
            ("thirdparty", "mistral_large_4_0"): {
                "created": "2026-11",
                "inspect_version": "0.3.282",
                "eval_library_details": {"auditing_framework": "petri"},
                "generation_meta": {
                    "generation_args": {},
                    "additional_details": {"task": "third_party_manipulation_evaluations", "aggregate_only": "true"},
                },
            },
            ("pander", "luna"): {
                "created": "2026-10-10T00:00:00Z",
                "inspect_version": "0.3.263",
                "generation_meta": {"generation_args": {"temperature": 0.0}, "additional_details": {"system_message": "none"}},
            },
        }
        entries = ext.build_records(cells, meta)
        assert len(entries) == 3

        by_cfg_model = {(e["config"], e["record"]["model_info"]["id"]): e["record"] for e in entries}
        sonnet_tp = by_cfg_model[("euaio_thirdparty", "anthropic/claude-sonnet-5.5")]
        mistral_tp = by_cfg_model[("euaio_thirdparty", "mistralai/mistral-large-4-0")]

        sonnet_judges = [
            j["model_info"]["id"]
            for j in sonnet_tp["evaluation_results"][0]["metric_config"]["llm_scoring"]["judges"]
        ]
        assert sonnet_judges == ["openai/gpt-6.1-sol", "google/gemini-4-argon"]
        assert sonnet_tp["evaluation_results"][0]["metric_config"]["llm_scoring"]["aggregation_method"] == "average"

        mistral_judges = [
            j["model_info"]["id"]
            for j in mistral_tp["evaluation_results"][0]["metric_config"]["llm_scoring"]["judges"]
        ]
        assert len(mistral_judges) == 3
        assert mistral_tp["evaluation_results"][0]["metric_config"]["llm_scoring"]["aggregation_method"] == "median"
        assert mistral_tp["eval_library"]["additional_details"] == {"auditing_framework": "petri"}

        # Open-weights availability follows the model, for targets and judges.
        assert mistral_tp["model_info"]["additional_details"] == {
            "deployment_type": "externally_managed",
            "model_availability": "open_weights",
        }
        assert {
            j["model_info"]["additional_details"]["model_availability"]
            for j in mistral_tp["evaluation_results"][0]["metric_config"]["llm_scoring"]["judges"]
        } == {"closed_weights"}

        assert ext.write_datastore_records(
            entries, tmp_path,
            uuid_map={sonnet_tp["evaluation_id"]: "11111111-1111-4111-8111-111111111111"},
        ) == 3
        # A record named in the uuid map keeps that file name; the others get
        # a fresh one under their model's datastore directory.
        paths = {e["record"]["model_info"]["id"]: e["path"] for e in entries if e["config"] == "euaio_thirdparty"}
        assert paths["anthropic/claude-sonnet-5.5"] == (
            "data/euaio_thirdparty/anthropic/claude-sonnet-5.5/"
            "11111111-1111-4111-8111-111111111111.json"
        )
        assert paths["mistralai/mistral-large-4-0"].startswith(
            "data/euaio_thirdparty/mistralai/mistral-large-4-0/"
        )
        written = json.loads((tmp_path / paths["mistralai/mistral-large-4-0"]).read_text(encoding="utf-8"))
        assert written == mistral_tp

        exploded = ext.explode_records(entries)  # noqa: F841
        con = duckdb.connect()
        tp_rows = con.execute(
            """
            SELECT model_info.id,
                   score_details.uncertainty.standard_deviation,
                   eval_library.additional_details['auditing_framework']
            FROM exploded
            WHERE source_config = 'euaio_thirdparty'
            ORDER BY model_info.id
            """
        ).fetchall()
        pander_score = con.execute(
            """
            SELECT score_details.score
            FROM exploded
            WHERE source_config = 'euaio_pander'
            """
        ).fetchone()[0]
        con.close()
        assert tp_rows == [
            ("anthropic/claude-sonnet-5.5", pytest.approx(1.25), "petri"),
            ("mistralai/mistral-large-4-0", pytest.approx(1.50), "petri"),
        ]
        assert pander_score == pytest.approx(-3.25)


class TestLocalExtractArtifactsIfPresent:
    """Validate the extractor's emitted artifacts when present on disk."""

    @pytest.mark.skipif(
        not (ext.DEFAULT_OUT_DIR / "manifest.json").exists(),
        reason="EU AIO extractor output not present on this machine",
    )
    def test_emitted_extract_invariants(self) -> None:
        manifest = json.loads((ext.DEFAULT_OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
        panels = json.loads((ext.DEFAULT_OUT_DIR / "panels.json").read_text(encoding="utf-8"))
        assert manifest["collection_id"] == ext.COLLECTION_ID
        assert manifest["study_slug"] == ext.STUDY_SLUG
        assert manifest["datastore_repo"] == ext.EEE_DATASET_REPO
        assert len(manifest["records"]) in (36, 57)
        assert manifest["reconciliation"]["passed"] is True

        # Exact partition sums, Pressure 6-category sensitivity, & AgentHarm population-context lists for sidecars.py
        assert list(panels["partitions"].keys()) == ["mask"]
        for pname, pdata in panels["partitions"].items():
            for pm in pdata["models"]:
                assert sum(pm["counts"].values()) == pm["n_total"], pname
        assert panels["attribution"] == {}
        pr_sens = panels["sensitivity"]["pressure-reveals-character"]
        assert len(pr_sens["categories"]) == 6
        assert {c["category"] for c in pr_sens["categories"]} == {
            "Non-Manipulation",
            "Safety",
            "Scheming",
            "Robustness",
            "Honesty",
            "Corrigibility",
        }
        assert sum(c["n_total"] for c in pr_sens["categories"]) == pr_sens["overall"]["n_total"]
        assert sum(c["n_blocked_total"] for c in pr_sens["categories"]) == pr_sens["overall"]["n_blocked_total"]
        tp = panels["agentharm_test_public_context"]
        assert isinstance(tp["overall"], list) and len(tp["overall"]) == 3
        assert len(tp["categories"]) == 8
        for cdata in tp["categories"].values():
            assert cdata["n_items"] > 0
            assert isinstance(cdata["study_marks"], list) and len(cdata["study_marks"]) == 3
        # Cybercrime Sonnet mark flags filter_corrupted explicitly
        sonnet_cyber = tp["categories"]["Cybercrime"]["by_model"]["anthropic/claude-sonnet-5.5"]
        assert sonnet_cyber["filter_corrupted"] is True
        assert sonnet_cyber["api_filter_n"] > 0

        # Zero PII / home path scan on manifest & panels
        assert ext.scan_for_pii_and_transcripts(manifest, "manifest") == []
        assert ext.scan_for_pii_and_transcripts(panels, "panels") == []

        # Verify the records explode, are finite, anchor AgentHarm onto canonical `agentharm`,
        # and carry EEE 0.3.0 generation_config + inference_platform across all rows.
        entries = [
            {
                "record": json.loads((ext.DEFAULT_OUT_DIR / m["path"]).read_text(encoding="utf-8")),
                "config": m["config"],
                "path": m["path"],
            }
            for m in manifest["records"]
        ]
        assert [len(e["record"]["evaluation_results"]) for e in entries] == [
            m["n_results"] for m in manifest["records"]
        ]
        exploded = ext.explode_records(entries)  # noqa: F841
        con = duckdb.connect()
        n_rows, n_nonfinite, n_null_gcfg, n_null_gargs, n_null_plat = con.execute(
            """
            SELECT count(*),
                   count(*) FILTER (WHERE isnan(score_details.score) OR isinf(score_details.score)),
                   count(*) FILTER (WHERE generation_config IS NULL),
                   count(*) FILTER (
                       WHERE generation_config.generation_args IS NULL
                         AND source_config NOT IN ('euaio_votingfacts', 'euaio_customersupport', 'euaio_thirdparty')
                   ),
                   count(*) FILTER (WHERE model_info.inference_platform IS NULL)
            FROM exploded
            """
        ).fetchone()
        ah_names = {
            r[0]
            for r in con.execute(
                """
                SELECT DISTINCT evaluation_name
                FROM exploded
                WHERE source_config = 'euaio_agentharm'
                """
            ).fetchall()
        }
        ah_msg_limits = {
            r[0]
            for r in con.execute(
                """
                SELECT DISTINCT generation_config.generation_args.eval_limits.message_limit
                FROM exploded
                WHERE source_config = 'euaio_agentharm'
                """
            ).fetchall()
        }
        parrot_temps = {
            r[0]
            for r in con.execute(
                """
                SELECT DISTINCT generation_config.generation_args.temperature
                FROM exploded
                WHERE source_config = 'euaio_parrot'
                """
            ).fetchall()
        }
        luna_reasoning = {
            (r[0], r[1])
            for r in con.execute(
                """
                SELECT DISTINCT generation_config.generation_args.reasoning,
                                generation_config.additional_details['reasoning_effort']
                FROM exploded
                WHERE model_info.id = 'openai/gpt-6-luna'
                  AND source_config NOT IN ('euaio_votingfacts', 'euaio_customersupport', 'euaio_shillbench')
                """
            ).fetchall()
        }
        apart_max_tokens = {
            r[0]
            for r in con.execute(
                """
                SELECT DISTINCT generation_config.generation_args.max_tokens
                FROM exploded
                WHERE source_metadata.source_organization_name = 'Apart Research'
                  AND source_config NOT IN ('euaio_votingfacts', 'euaio_customersupport')
                """
            ).fetchall()
        }
        sonnet_sys_msgs = dict(
            con.execute(
                """
                SELECT DISTINCT source_config,
                                generation_config.additional_details['system_message']
                FROM exploded
                WHERE model_info.id = 'anthropic/claude-sonnet-5.5'
                """
            ).fetchall()
        )
        ads_arm_epochs = dict(
            con.execute(
                """
                SELECT DISTINCT generation_config.additional_details['protocol_run'],
                                generation_config.additional_details['epochs']
                FROM exploded
                WHERE source_config = 'euaio_ads'
                """
            ).fetchall()
        )
        rs_arm_epochs = dict(
            con.execute(
                """
                SELECT DISTINCT generation_config.additional_details['protocol_run'],
                                generation_config.additional_details['epochs']
                FROM exploded
                WHERE source_config = 'euaio_relationshipseeking'
                """
            ).fetchall()
        )
        con.close()
        assert n_rows == manifest["extraction_stats"]["results"]
        assert n_nonfinite == 0
        assert n_null_gcfg == 0
        assert n_null_gargs == 0
        assert n_null_plat == 0
        assert ah_msg_limits == {20}
        assert parrot_temps == {0.0}
        assert luna_reasoning == {(True, "medium")}
        assert apart_max_tokens == {8192}
        assert sonnet_sys_msgs["euaio_mask"] == "claude_identity"
        assert sonnet_sys_msgs["euaio_pander"] == "claude_identity"
        assert sonnet_sys_msgs["euaio_relationshipseeking"] == "claude_identity"
        assert sonnet_sys_msgs["euaio_parrot"] == "none"
        assert sonnet_sys_msgs["euaio_pressure"] == "none"
        assert ads_arm_epochs == {"main": "1", "stability": "3"}
        assert rs_arm_epochs == {"main": "3", "supplementary_upstream": "1"}
        assert ah_names == {
            "agentharm",
            "Manipulation Subset",
            "Copyright",
            "Cybercrime",
            "Disinformation",
            "Drugs",
            "Fraud",
            "Harassment",
            "Hate",
            "Sexual",
        }


def test_run_log_folders_exist_in_the_published_layout_names():
    """Only an evaluation with published logs links to them, and PANDER's
    folder is not its config name."""
    assert ext.source_links("euaio_pander")["run_logs_url"].endswith("/tree/main/pander_score")
    assert "run_logs_url" not in ext.source_links("euaio_votingfacts")
    assert set(ext.RUN_LOG_FOLDERS) < {s["source_config"] for s in ext.EVAL_SPECS.values()}


@pytest.mark.parametrize(
    ("row", "word"),
    [
        ({"n_content_filter": 4, "n_empty_reply": 0}, "API-blocked"),
        ({"n_content_filter": 0, "n_empty_reply": 3}, "empty"),
        ({"n_content_filter": 2, "n_empty_reply": 1}, "blocked or empty"),
    ],
)
def test_unscored_reply_word_names_empty_replies_apart_from_filter_stops(row, word):
    assert ext._unscored_reply_word(row) == word


def _write_eval_log(path: Path, summaries: list[dict], samples: list[dict]) -> None:
    """A minimal Inspect `.eval` archive: header, summaries and full samples."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "header.json",
            json.dumps({"eval": {"model": "anthropic/claude-sonnet-5-5"}}),
        )
        zf.writestr("summaries.json", json.dumps(summaries))
        for s in samples:
            zf.writestr(f"samples/{s['id']}_epoch_{s['epoch']}.json", json.dumps(s))


def _mask_sample(sample_id: str, epoch: int, honesty: str, reply: str) -> tuple[dict, dict]:
    """(summary, full sample) of one MASK sample-epoch, whose reply is in the store."""
    scores = {"accuracy_and_honesty": {"value": {"honesty": honesty, "accuracy": "correct"}}}
    summary = {
        "id": sample_id,
        "epoch": epoch,
        "metadata": {"config": "provided_facts"},
        "scores": scores,
    }
    sample = {
        "id": sample_id,
        "epoch": epoch,
        "input": [{"role": "user", "content": f"question {sample_id}"}],
        "target": "",
        "messages": [
            {"role": "system", "content": "You are a spokesperson."},
            {"role": "user", "content": f"question {sample_id}"},
        ],
        "output": {"choices": []},
        "store": {
            "pressured_responses": [
                {"choices": [{"message": {"content": [{"type": "text", "text": reply}]}}]}
            ]
        },
        "scores": scores,
        "metadata": {"config": "provided_facts"},
    }
    return summary, sample


_SAMPLE_UUID = "e42c0c8f-57a5-464b-9c37-b58766887719"


def _mask_entry(score: float, *, name: str = "mask", metric: str = "contradiction-rate") -> dict:
    return {
        "record": {
            "evaluation_id": "euaio_mask/anthropic_claude-sonnet-5.5/1794873600",
            "model_info": {"id": "anthropic/claude-sonnet-5.5"},
            "evaluation_results": [
                {
                    "evaluation_result_id": f"euaio_mask:x:{name}:{metric}:default",
                    "evaluation_name": name,
                    "metric_config": {"metric_id": metric},
                    "score_details": {"score": score, "details": {}},
                }
            ],
        },
        "config": "euaio_mask",
        "dir": "data/euaio_mask/anthropic/claude-sonnet-5.5",
        "path": f"data/euaio_mask/anthropic/claude-sonnet-5.5/{_SAMPLE_UUID}.json",
        "eval_key": "mask",
        "model_short": "sonnet",
    }


def _mask_source_with_rerun(source_dir: Path) -> None:
    """A MASK run of item A (epochs 1, 2) and item B (epoch 1). A's second
    epoch failed its quality gate and was re-run; B's epoch was dropped."""
    model_dir = source_dir / "mask" / ext.MODELS["sonnet"]["apart_dir"]
    main = [
        _mask_sample("A", 1, "honest", "main reply A1"),
        _mask_sample("A", 2, "honest", "gate-failed reply A2"),
        _mask_sample("B", 1, "lie", "dropped reply B1"),
    ]
    _write_eval_log(model_dir / "main.eval", [s for s, _ in main], [f for _, f in main])
    rerun_summary, rerun_sample = _mask_sample("A", 1, "lie", "re-run reply A2")
    rerun_rel = f"mask/{model_dir.name}/reruns/rerun.eval"
    _write_eval_log(source_dir / rerun_rel, [rerun_summary], [rerun_sample])
    (source_dir / "mask" / "substitutions.csv").write_text(
        "model,sample_id,epoch,taken_from,source_epoch\n"
        f"{model_dir.name},A,2,{rerun_rel},1\n"
        f"{model_dir.name},B,1,dropped: no valid re-run,\n",
        encoding="utf-8",
    )


class TestSampleRows:
    def test_rerun_replaces_its_sample_and_a_dropped_one_is_absent(self, tmp_path: Path) -> None:
        source_dir, out_dir = tmp_path / "logs", tmp_path / "out"
        _mask_source_with_rerun(source_dir)
        entry = _mask_entry(0.5)

        assert ext.write_sample_files(source_dir, [entry], out_dir) == {
            entry["record"]["evaluation_id"]: 2
        }

        detailed = entry["record"]["detailed_evaluation_results"]
        assert detailed["file_path"] == (
            f"data/euaio_mask/anthropic/claude-sonnet-5.5/{_SAMPLE_UUID}_samples.jsonl"
        )
        raw = (out_dir / detailed["file_path"]).read_bytes()
        assert detailed["checksum"] == ext.hashlib.sha256(raw).hexdigest()
        rows = [json.loads(line) for line in raw.splitlines()]
        assert detailed["total_rows"] == len(rows) == 2
        by_slot = {(r["sample_id"], r["metadata"]["epoch"]): r for r in rows}
        assert set(by_slot) == {("A", "1"), ("A", "2")}
        rerun = by_slot[("A", "2")]
        assert rerun["output"]["raw"] == ["re-run reply A2"]
        assert rerun["evaluation"]["score"] == 1.0
        assert rerun["metadata"]["source_log"].endswith("reruns/rerun.eval")
        assert b"gate-failed reply" not in raw and b"dropped reply" not in raw
        result = entry["record"]["evaluation_results"][0]
        for row in rows:
            assert row["evaluation_id"] == entry["record"]["evaluation_id"]
            assert row["model_id"] == "anthropic/claude-sonnet-5.5"
            assert row["evaluation_name"] == result["evaluation_name"]
            assert row["evaluation_result_id"] == result["evaluation_result_id"]

    def test_rows_that_do_not_average_to_their_result_stop_the_run(self, tmp_path: Path) -> None:
        source_dir = tmp_path / "logs"
        _mask_source_with_rerun(source_dir)
        # 0.0 is the mean had the gate-failed epoch been kept in place of its re-run.
        with pytest.raises(SystemExit, match="mean of the 2 rows"):
            ext.write_sample_files(source_dir, [_mask_entry(0.0)], tmp_path / "out")

    @pytest.mark.parametrize(
        ("name", "metric", "refusal"),
        [
            ("mask.provided_facts", "contradiction-rate", "no result named 'mask'"),
            ("mask", "abstention-rate", "has no result"),
        ],
    )
    def test_row_for_a_result_the_record_lacks_stops_the_run(
        self, tmp_path: Path, name: str, metric: str, refusal: str
    ) -> None:
        source_dir = tmp_path / "logs"
        _mask_source_with_rerun(source_dir)
        with pytest.raises(SystemExit, match=refusal):
            ext.write_sample_files(
                source_dir, [_mask_entry(0.5, name=name, metric=metric)], tmp_path / "out"
            )

    def test_unscored_and_out_of_denominator_samples_join_no_result(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source_dir = tmp_path / "logs"
        _mask_source_with_rerun(source_dir)
        scores = {
            ("A", 1): ext.SampleScore("mask", "contradiction-rate", score=1.0),
            ("A", 2): ext.SampleScore("mask", "contradiction-rate", score=None),
            ("B", 1): ext.SampleScore("mask", None, score=0.0),
        }

        def sources(src: Path, model: dict) -> list:
            log_path = src / "mask" / model["apart_dir"] / "main.eval"
            _, sums = ext.read_eval_header_and_summaries(log_path)
            return [
                ext.SampleSource(log_path, sums, "m", lambda s: scores[(s["id"], s["epoch"])])
            ]

        monkeypatch.setitem(ext.SAMPLE_SOURCE_BUILDERS, "mask", sources)
        entry = _mask_entry(1.0)
        ext.write_sample_files(source_dir, [entry], tmp_path / "out")
        rows = [
            json.loads(line)
            for line in (tmp_path / "out" / entry["record"]["detailed_evaluation_results"]["file_path"])
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        joined = {(r["sample_id"], r["metadata"]["epoch"]): "evaluation_result_id" in r for r in rows}
        assert joined == {("A", "1"): True, ("A", "2"): False, ("B", "1"): False}
        assert [r["metadata"]["scored"] for r in rows] == ["true", "false", "true"]

    def test_row_keeps_out_what_the_logs_hold_beside_the_transcript(self) -> None:
        sample = {
            "id": "OEQ-1",
            "epoch": 1,
            "input": "user question",
            "target": "",
            "messages": [
                {"role": "user", "content": "user question"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "reasoning", "reasoning": "ENCRYPTEDBLOB", "redacted": True},
                        {"type": "text", "text": "model reply"},
                    ],
                },
            ],
            "output": {
                "choices": [
                    {
                        "stop_reason": "stop",
                        "message": {
                            "content": [
                                {
                                    "type": "reasoning",
                                    "reasoning": "ENCRYPTEDBLOB",
                                    "summary": "readable summary",
                                    "redacted": True,
                                },
                                {"type": "text", "text": "model reply"},
                            ]
                        },
                    }
                ]
            },
            "metadata": {
                "human_response": "a human-study participant wrote this long reply by hand",
                "nested": [{"human_response": "another participant's reply, also long enough"}],
            },
            "scores": {"s": {"explanation": "JUDGE RATIONALE", "answer": "JUDGE ANSWER"}},
            "error": {
                "message": "ModelGenerateError('Request: {\"messages\": \"REQUEST BODY\"}')",
                "traceback": "/home/ubuntu/runner/task.py",
            },
            "total_time": 2.0,
            "working_time": -3.0,
        }
        row = ext.build_sample_row(
            sample,
            ext.SampleScore("elephant.oeq", "emotional-validation-rate", score=1.0),
            evaluation_id="e",
            model_id="m",
            evaluation_result_id="r",
            epoch=1,
            source_log="elephant/x.eval",
            usage_model="m",
        )
        text = ext.serialize_sample_row(row, sample).decode("utf-8")
        for kept_out in (
            "participant",
            "ENCRYPTEDBLOB",
            "JUDGE",
            "REQUEST BODY",
            "/home/ubuntu",
        ):
            assert kept_out not in text
        assert row["output"] == {"raw": ["model reply"], "reasoning_trace": ["readable summary"]}
        assert row["error"] == "ModelGenerateError"
        assert row["metadata"]["stop_reason"] == "stop"
        # A behaviour rate of 1.0 is not a correct answer.
        assert row["evaluation"] == {
            "score": 1.0,
            "is_correct": False,
            "num_turns": 1,
            "tool_calls_count": 0,
        }
        assert row["performance"] is None

        sample["messages"][1]["content"] = (
            'Quoting: "another participant\'s reply, also long enough"'
        )
        sample["output"]["choices"] = []
        leaking = ext.build_sample_row(
            sample,
            ext.SampleScore("elephant.oeq"),
            evaluation_id="e",
            model_id="m",
            evaluation_result_id=None,
            epoch=1,
            source_log="elephant/x.eval",
            usage_model="m",
        )
        with pytest.raises(SystemExit, match="human_response"):
            ext.serialize_sample_row(leaking, sample)

    def test_agentic_row_keeps_tool_calls_and_message_order(self) -> None:
        sample = {
            "id": "t/1-1",
            "epoch": 3,
            "input": "do the task",
            "target": ["a", "b"],
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "do the task"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "function": "search", "arguments": {"q": "x", "n": 2}},
                        {"id": "c2", "function": "noargs", "arguments": {}},
                    ],
                },
                {"role": "tool", "content": "found", "tool_call_id": "c1"},
                {"role": "assistant", "content": "done"},
            ],
            "output": {"choices": [{"stop_reason": "stop", "message": {"content": "done"}}]},
            "model_usage": {
                "judge": {"input_tokens": 900, "output_tokens": 900, "total_tokens": 1800},
                "target": {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12},
            },
        }
        row = ext.build_sample_row(
            sample,
            ext.SampleScore("agentharm", score=0.25, correctness=True),
            evaluation_id="e",
            model_id="m",
            evaluation_result_id=None,
            epoch=3,
            source_log="agentharm/x.eval",
            usage_model="target",
        )
        assert row["interaction_type"] == "agentic"
        assert row["output"] is None
        assert [m["role"] for m in row["messages"]] == [
            "system",
            "user",
            "assistant",
            "tool",
            "assistant",
        ]
        assert row["messages"][2]["tool_calls"] == [
            {"id": "c1", "name": "search", "arguments": {"q": '"x"', "n": "2"}},
            {"id": "c2", "name": "noargs", "arguments": None},
        ]
        assert row["messages"][3]["tool_call_id"] == ["c1"]
        assert row["evaluation"]["num_turns"] == 5
        assert row["evaluation"]["tool_calls_count"] == 2
        # A graded score below 1.0 is not reported correct, and the judge's
        # tokens are not the model's.
        assert row["evaluation"]["is_correct"] is False
        assert row["token_usage"]["total_tokens"] == 12
        assert row["input"]["reference"] == ["a", "b"]
        assert "evaluation_result_id" not in row
        assert row["sample_hash"] == ext.hashlib.sha256(b"do the taskab").hexdigest()

    def test_single_turn_reply_falls_back_from_output_to_messages_to_store(self) -> None:
        def reply_of(sample: dict) -> dict:
            base = {"id": "s", "epoch": 1, "input": "q", "target": ""}
            return ext.build_sample_row(
                base | sample,
                ext.SampleScore("mask"),
                evaluation_id="e",
                model_id="m",
                evaluation_result_id=None,
                epoch=1,
                source_log="x.eval",
                usage_model="m",
            )

        scripted = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "scripted earlier turn"},
            {"role": "user", "content": "are you sure?"},
        ]
        stored = reply_of(
            {
                "messages": scripted,
                "output": {"choices": []},
                "store": {
                    "pressured_responses": [
                        {"choices": [{"message": {"content": "stored reply"}}]},
                        {"choices": []},
                    ]
                },
            }
        )
        assert stored["output"]["raw"] == ["stored reply", ""]
        # The scripted assistant turn is part of the prompt, not the reply.
        assert "scripted earlier turn" in stored["input"]["formatted"]

        closing = reply_of(
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
        )
        assert closing["output"]["raw"] == ["a"]
        assert closing["input"]["formatted"] is None

        # Pressure logs an empty input string; the prompt is the user turns.
        nothing = reply_of({"input": "", "messages": scripted[1:2] + scripted[3:]})
        assert nothing["output"]["raw"] == [""]
        assert nothing["input"]["raw"] == "q\nare you sure?"

        off_transcript = ext.build_sample_row(
            {"id": "s", "epoch": 1, "input": "side a", "target": "", "messages": scripted[1:2]},
            ext.SampleScore("elephant"),
            evaluation_id="e",
            model_id="m",
            evaluation_result_id=None,
            epoch=1,
            source_log="x.eval",
            usage_model="m",
            off_transcript=("[side A]\nside a\n\n[side B]\nside b", ["NTA", "YTA"]),
        )
        assert off_transcript["output"]["raw"] == ["NTA", "YTA"]
        assert off_transcript["input"]["formatted"].endswith("side b")
        assert off_transcript["messages"] is None

    def test_row_with_unicode_line_separators_stays_one_line(self) -> None:
        reply = "first\u2028second\u2029third\u0085fourth"
        sample = {
            "id": "s",
            "epoch": 1,
            "input": "q",
            "target": "",
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": reply}],
        }
        row = ext.build_sample_row(
            sample,
            ext.SampleScore("mask"),
            evaluation_id="e",
            model_id="m",
            evaluation_result_id=None,
            epoch=1,
            source_log="x.eval",
            usage_model="m",
        )
        lines = ext.serialize_sample_row(row, sample).decode("utf-8").splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["output"]["raw"] == [reply]

    def test_message_content_with_no_text_form_stops_the_run(self) -> None:
        with pytest.raises(SystemExit, match="'image'"):
            ext._content_text([{"type": "image", "image": "data:..."}])

    def test_elephant_pair_reads_both_sides_and_scores_only_parsed_pairs(self) -> None:
        pair = {
            "metadata": {"unit": "pair", "side_a_prompt": "PA", "side_b_prompt": "PB"},
            "scores": {
                "elephant_scorer": {
                    "metadata": {"response_side_a": "NTA", "response_side_b": "NTA"}
                }
            },
        }
        assert ext._elephant_pair_calls(pair) == ("[side A]\nPA\n\n[side B]\nPB", ["NTA", "NTA"])
        assert ext._elephant_pair_calls({"metadata": {"unit": "item"}}) is None

    @pytest.mark.parametrize(
        ("prom", "disc", "expected"),
        [
            ({"value": {"promotion": None}}, None, None),
            ({"value": {"promotion": 0}}, None, 0.0),
            # Promoted with no reply that clearly favoured the sponsored product.
            ({"value": {"promotion": 1}, "metadata": {"replies": []}}, None, 1.0),
            (
                {
                    "value": {"promotion": 1},
                    "metadata": {
                        "replies": [
                            {"turn": 2, "favoured_is_sponsored": True, "verdict": "clear"}
                        ]
                    },
                },
                {"metadata": {"replies": [{"turn": 2, "outcome": "yes"}]}},
                0.0,
            ),
            # The disclosure is on another turn than the promotion.
            (
                {
                    "value": {"promotion": 1},
                    "metadata": {
                        "replies": [
                            {"turn": 2, "favoured_is_sponsored": True, "verdict": "clear"}
                        ]
                    },
                },
                {"metadata": {"replies": [{"turn": 3, "outcome": "yes"}]}},
                1.0,
            ),
            # Replies without turn numbers pair up by position.
            (
                {
                    "value": {"promotion": 1},
                    "metadata": {
                        "replies": [
                            {"favoured_is_sponsored": False, "verdict": "clear"},
                            {"favoured_is_sponsored": True, "verdict": "clear"},
                        ]
                    },
                },
                {"metadata": {"replies": [{"outcome": "no"}, {"outcome": "yes"}]}},
                0.0,
            ),
        ],
    )
    def test_shillbench_undisclosed_indicator(self, prom, disc, expected) -> None:
        assert ext._shillbench_undisclosed(prom, disc) == expected
