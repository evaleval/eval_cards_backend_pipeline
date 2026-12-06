"""The developer the Papers with Code adapter cut from a model's own name.

The fixture names and ids are the shapes the `paperswithcode` adapter
writes at the datastore revision the rule names.
"""
from __future__ import annotations

import json

import pytest

from eval_card_backend import datafix
from eval_card_backend.datafix import paperswithcode_name_cut_developer as fix
from eval_card_backend.sources import eee as eee_src
from tests.eee_layout import write_eee_datastore

CONFIG = "paperswithcode"


def _record(name: str, model_id: str, developer: str | None, evaluation_id: str = "pwc/1") -> dict:
    model_info = {"name": name, "id": model_id}
    if developer is not None:
        model_info["developer"] = developer
    return {
        "schema_version": "0.2.2",
        "evaluation_id": evaluation_id,
        "retrieved_timestamp": "1757376000",
        "source_metadata": {
            "source_name": "Papers with Code",
            "source_type": "documentation",
            "source_organization_name": "Papers with Code",
            "evaluator_relationship": "third_party",
        },
        "model_info": model_info,
        "eval_library": {"name": "unknown", "version": "unknown"},
        "evaluation_results": [{
            "evaluation_name": "ImageNet top-1",
            "source_data": {"dataset_name": "ImageNet", "source_type": "url", "url": ["https://example.org"]},
            "metric_config": {"lower_is_better": False},
            "score_details": {"score": 0.8},
        }],
    }


@pytest.mark.parametrize("name,model_id,developer", [
    ("I-JEPA ViT-H/14", "i-jepa-vit-h/i-jepa-vit-h-14", "i-jepa-vit-h"),
    ("DINOv2 (ViT-g/14)", "dinov2-vit-g/dinov2-vit-g-14", "dinov2-vit-g"),
    ("Claude Opus 4.5 (w/ tools)", "claude-opus-4.5-w/claude-opus-4.5-w-tools", "claude-opus-4.5-w"),
    ("GRAPE-AP (w/ KV-shift)", "grape-ap-w/grape-ap-w-kv-shift", "grape-ap-w"),
    ("PixelU-H/32", "pixelu-h/pixelu-h-32", "pixelu-h"),
    ("M2D/0.7", "m2d/m2d-0.7", "m2d"),
    ("w/ LWM RL on Qwen3.5-35B-A3B-SFT", "w/w-lwm-rl-on-qwen3.5-35b-a3b-sft", "w"),
    ("DRCT/Conv-B", "drct/drct-conv-b", "drct"),
    ("Branching/Merging CNN + Homogeneous Vector Capsules",
     "branching/branching-merging-cnn-homogeneous-vector-capsules", "branching"),
])
def test_withdraws_a_developer_cut_from_the_name(name, model_id, developer):
    record = _record(name, model_id, developer)

    patched, events, counters = fix.build().apply(record)

    assert "developer" not in patched["model_info"]
    assert [(e.pointer, e.old, e.new) for e in events] == [
        ("/model_info/developer", developer, None)
    ]
    assert counters[f"{fix.FIX_ID}:withdrawn"] == 1
    assert record["model_info"]["developer"] == developer


@pytest.mark.parametrize("name,model_id,developer", [
    # A name with no slash: a real namespace, however many hyphens it has.
    ("ICT-TIME-and-Querit-embedding-v1",
     "ICT-TIME-and-Querit/ICT-TIME-and-Querit-embedding-v1", "ICT-TIME-and-Querit"),
    # A name that is itself a Hugging Face id, kept as written.
    ("meta-llama/Llama-3-8B", "meta-llama/Llama-3-8B", "meta-llama"),
    # A repo id the adapter cut the same way: its namespace is its developer.
    ("nvidia/canary-1b-flash", "nvidia/nvidia-canary-1b-flash", "nvidia"),
    ("usefulsensors/moonshine-tiny", "usefulsensors/usefulsensors-moonshine-tiny",
     "usefulsensors"),
    ("sophea/asr-k1 (preview)", "sophea/sophea-asr-k1-preview", "sophea"),
    # A repo name may begin with a digit; a namespace the table does not
    # hold keeps its developer.
    ("CausalLM/14B", "causallm/causallm-14b", "causallm"),
    # The source named an organisation that is not the cut.
    ("I-JEPA ViT-H/14", "i-jepa-vit-h/i-jepa-vit-h-14", "Meta"),
])
def test_keeps_a_developer_the_source_states(name, model_id, developer):
    patched, events, _ = fix.build().apply(_record(name, model_id, developer))

    assert patched is None and events == []


def test_each_withdrawal_names_its_evidence():
    fix_ = fix.build()

    def evidence(name, model_id, developer):
        return fix_.apply(_record(name, model_id, developer))[1][0].evidence

    assert evidence("I-JEPA ViT-H/14", "i-jepa-vit-h/i-jepa-vit-h-14", "i-jepa-vit-h") == (
        fix.EVIDENCE_NOT_AN_OWNER
    )
    assert evidence("ViT-B/14", "vit-b/vit-b-14", "vit-b") == fix.EVIDENCE_NO_DEVELOPER


def test_stage_a_withdraws_it_only_with_the_overlay_on(tmp_path):
    records = [
        _record("I-JEPA ViT-H/14", "i-jepa-vit-h/i-jepa-vit-h-14", "i-jepa-vit-h", "pwc/a"),
        _record("BOOM_4B_v1", "ICT-TIME-and-Querit/BOOM_4B_v1", "ICT-TIME-and-Querit", "pwc/b"),
    ]

    def developers(enabled: bool) -> dict:
        root = tmp_path / ("on" if enabled else "off")
        write_eee_datastore(root, [
            (CONFIG, f"{i}.json", json.dumps(r)) for i, r in enumerate(records)
        ])
        table = eee_src.load_arrow_table(
            root, [CONFIG], hf_token=None, datafix_enabled=enabled,
            datafix_summary=datafix.DatafixSummary(),
        )
        return {row["evaluation_id"]: row["model_info"]["developer"] for row in table.to_pylist()}

    assert developers(False) == {"pwc/a": "i-jepa-vit-h", "pwc/b": "ICT-TIME-and-Querit"}
    assert developers(True) == {"pwc/a": None, "pwc/b": "ICT-TIME-and-Querit"}
