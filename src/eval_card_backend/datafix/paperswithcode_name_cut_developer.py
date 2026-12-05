"""Withdraw the developer the Papers with Code adapter cut from a model's name.

The `paperswithcode` adapter builds `model_info.id` as `<namespace>/<slug>`
and, when the source gives no organisation, takes the namespace from the
text before the first `/` in the model's own name, and writes the same text
as `model_info.developer`. A name holding a `/` therefore yields a
developer that is a fragment of the name: "I-JEPA ViT-H/14" becomes
developer `i-jepa-vit-h`, and "Claude Opus 4.5 (w/ tools)" becomes
`claude-opus-4.5-w`.

The evidence is inside the record. The developer is withdrawn when all of
these hold:

- `model_info.name` contains a `/`;
- `model_info.id` is `slug(text before the first '/')` + `/` +
  `slug(whole name)`, where `slug` lowercases and turns every run of
  characters other than letters, digits and `.` into one `-`;
- `model_info.developer` equals that namespace, ignoring case;
- the name cannot be a Hugging Face `owner/repo`: the text before the `/`
  holds a character an owner name cannot (a space, a bracket), or the text
  after it starts with a digit or a space, as an image-patch size does
  ("ViT-H/14").

The last condition keeps a name that is a real repo id ("nvidia/canary-1b-flash",
"usefulsensors/moonshine-tiny"), whose namespace is its developer. At
`SOURCE_REVISION` the cut shape matches 640 `paperswithcode` model ids; the
rule withdraws 623, none of whose namespaces the registry knows as an org
and none of which is a model on the Hub. It keeps 17: 14 are Hub repos or
Hub owners, and 3 ("DRCT/Conv-B", "DRCT/UnivFD", "Branching/Merging CNN +
...") are cuts the record cannot tell from a repo id. A name with no `/` is
never touched, whatever its namespace looks like (`ICT-TIME-and-Querit/...`).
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
    canonical_json,
    set_pointer,
    sha256_text,
)

FIX_ID = "paperswithcode_name_cut_developer"
SOURCE_CONFIG = "paperswithcode"

# The evaleval/EEE_datastore revision the rule was checked against.
SOURCE_REVISION = "0337090c95406ef3eaaf376c689887d38de2b9b0"

POINTER = "/model_info/developer"
EVIDENCE = "developer_cut_from_model_name"
_SLUG_RUN = re.compile(r"[^a-z0-9.]+")
_OWNER = re.compile(r"[A-Za-z0-9._-]+")
_NOT_A_REPO_NAME = re.compile(r"[\s0-9]")


def evidence_sha256() -> str:
    """Checksum of the rule's constants, which stand in for a patch table."""
    return sha256_text(canonical_json({
        "pointer": POINTER,
        "slug_run": _SLUG_RUN.pattern,
        "owner": _OWNER.pattern,
        "not_a_repo_name": _NOT_A_REPO_NAME.pattern,
        "source_revision": SOURCE_REVISION,
    }))


def _slug(text: str) -> str:
    return _SLUG_RUN.sub("-", text.lower()).strip("-")


def _developer_is_cut_from_name(model_info: Any) -> bool:
    if not isinstance(model_info, dict):
        return False
    name, model_id, developer = (
        model_info.get("name"), model_info.get("id"), model_info.get("developer")
    )
    if not all(isinstance(v, str) for v in (name, model_id, developer)):
        return False
    if "/" not in name or "/" not in model_id:
        return False
    namespace, tail = model_id.split("/", 1)
    before, after = name.split("/", 1)
    cut = _slug(before)
    if not (
        namespace.lower() == cut
        and tail.lower() == _slug(name)
        and developer.lower() == cut
    ):
        return False
    return not _OWNER.fullmatch(before) or bool(_NOT_A_REPO_NAME.match(after))


class PaperswithcodeNameCutDeveloper:
    fix_id = FIX_ID
    source_config = SOURCE_CONFIG
    source_config_revision = SOURCE_REVISION

    @property
    def table_sha256(self) -> str:
        return evidence_sha256()

    def apply(
        self, record: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, list[PatchEvent], Counter]:
        counters: Counter = Counter()
        model_info = record.get("model_info")
        if not _developer_is_cut_from_name(model_info):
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
            evidence=EVIDENCE,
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
    leave the developer empty when the source gives none; until it does,
    a cut whose name looks like a repo id ("DRCT/Conv-B") stays.
    Remove when: the pinned datastore holds no `paperswithcode` record whose
    developer this rule withdraws, so a run reports `withdrawn: 0`.
    """
    return PaperswithcodeNameCutDeveloper()
