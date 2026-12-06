"""Withdraw the developer the Papers with Code adapter cut from a model's name.

The `paperswithcode` adapter builds `model_info.id` as `<namespace>/<slug>`
and, when the source gives no organisation, takes the namespace from the
text before the first `/` in the model's own name, and writes the same text
as `model_info.developer`. A name holding a `/` therefore yields a
developer that is a fragment of the name: "I-JEPA ViT-H/14" becomes
developer `i-jepa-vit-h`, and "Claude Opus 4.5 (w/ tools)" becomes
`claude-opus-4.5-w`.

The record shows the cut: `model_info.name` contains a `/`, `model_info.id`
is `slug(text before the first '/')` + `/` + `slug(whole name)`, where
`slug` lowercases and turns every run of characters other than letters,
digits and `.` into one `-`, and `model_info.developer` equals that
namespace, ignoring case. The cut text is a developer only when it names
one, as it does in a repo id ("nvidia/canary-1b-flash") or a leaderboard's
`org/model` ("sophea/asr-k1 (preview)"). It is withdrawn when it is shown
to name none:

- the text before the `/` holds a character a Hugging Face owner name
  cannot (a space, a bracket): the record alone shows it is no account;
- or its namespace is in `TABLE_NAME`, the namespaces that at
  `SOURCE_REVISION` were no Hub account or an account with no public model,
  held no Hub repo of the stated name and were no registry org ("ViT-B",
  "SiT-XL", "DRCT", "Branching").

A repo id may begin with a digit ("CausalLM/14B"), so nothing in a name
whose text before the `/` can be an owner tells a cut from a repo id; such
a name not in the table keeps its developer. A name with no `/` is never
touched, whatever its namespace looks like (`ICT-TIME-and-Querit/...`).
Clearing removes the key, which the typed `eee_raw` struct stores exactly as
a record that never stated a developer, so the model is published with no
developer.
"""
from __future__ import annotations

import copy
import re
from collections import Counter
from typing import Any

from eval_card_backend.datafix.core import (
    PatchEvent,
    load_table,
    set_pointer,
    vendored_sha256,
)

FIX_ID = "paperswithcode_name_cut_developer"
SOURCE_CONFIG = "paperswithcode"
TABLE_NAME = "paperswithcode_cut_namespaces.json"

# The evaleval/EEE_datastore revision the namespaces were read at.
SOURCE_REVISION = "0337090c95406ef3eaaf376c689887d38de2b9b0"

POINTER = "/model_info/developer"
EVIDENCE_NOT_AN_OWNER = "developer_cut_from_model_name"
EVIDENCE_NO_DEVELOPER = "cut_namespace_names_no_developer"
_SLUG_RUN = re.compile(r"[^a-z0-9.]+")
_OWNER = re.compile(r"[A-Za-z0-9._-]+")


def evidence_sha256() -> str:
    """Checksum of the vendored namespace table."""
    return vendored_sha256(TABLE_NAME)


def _slug(text: str) -> str:
    return _SLUG_RUN.sub("-", text.lower()).strip("-")


def _cut_evidence(model_info: Any, namespaces: frozenset[str]) -> str | None:
    if not isinstance(model_info, dict):
        return None
    name, model_id, developer = (
        model_info.get("name"), model_info.get("id"), model_info.get("developer")
    )
    if not all(isinstance(v, str) for v in (name, model_id, developer)):
        return None
    if "/" not in name or "/" not in model_id:
        return None
    namespace, tail = model_id.split("/", 1)
    before = name.split("/", 1)[0]
    cut = _slug(before)
    if not (
        namespace.lower() == cut
        and tail.lower() == _slug(name)
        and developer.lower() == cut
    ):
        return None
    if not _OWNER.fullmatch(before):
        return EVIDENCE_NOT_AN_OWNER
    if cut in namespaces:
        return EVIDENCE_NO_DEVELOPER
    return None


class PaperswithcodeNameCutDeveloper:
    fix_id = FIX_ID
    source_config = SOURCE_CONFIG
    source_config_revision = SOURCE_REVISION

    def __init__(self, table: dict[str, Any]) -> None:
        self._namespaces = frozenset(table["namespaces"])
        self.table_sha256 = table["_table_sha256"]

    def apply(
        self, record: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, list[PatchEvent], Counter]:
        counters: Counter = Counter()
        model_info = record.get("model_info")
        evidence = _cut_evidence(model_info, self._namespaces)
        if evidence is None:
            return None, [], counters
        counters[f"{FIX_ID}:withdrawn"] += 1
        event = PatchEvent(
            fix_id=FIX_ID,
            evaluation_id=record.get("evaluation_id"),
            result_index=-1,
            evaluation_result_id=None,
            pointer=POINTER,
            old=model_info["developer"],
            new=None,
            evidence=evidence,
        )
        patched = copy.deepcopy(record)
        set_pointer(patched, POINTER, None)
        return patched, [event], counters

    def summarise(self, counters: Counter) -> dict[str, Any]:
        return {"withdrawn": counters["withdrawn"]}


def build() -> PaperswithcodeNameCutDeveloper:
    """Build the fix that withdraws developers cut from the model's name.

    TODO(upstream): every_eval_ever's `paperswithcode` adapter takes a
    model's namespace and `model_info.developer` from the text before the
    first `/` of its name when the source names no organisation, so
    "DINOv2 (ViT-g/14)" is filed under developer `dinov2-vit-g`. It should
    leave the developer empty when the source gives none; until it does, a
    cut whose text can be an owner name and whose namespace the table does
    not hold keeps its developer.
    Remove when: the pinned datastore holds no `paperswithcode` record whose
    developer this rule withdraws, so a run reports `withdrawn: 0`.
    """
    return PaperswithcodeNameCutDeveloper(load_table(TABLE_NAME))
