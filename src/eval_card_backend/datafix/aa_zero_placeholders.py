"""Remove the 0.0 placeholders the Artificial Analysis adapter wrote for missing values.

The old Artificial Analysis endpoint (`/api/v2/data/llms/models`) returned
empty performance and price fields for a model it no longer measured or
priced, and the `artificial_analysis` cron adapter wrote each of them as
0.0. The current endpoint leaves a missing value out, so a 0.0 there is a
value the source states. Three rules separate the placeholders from stated
values:

- a median output speed, time to first token or time to first answer token
  of exactly 0.0 is removed. No served model has one, and at the revision
  named by `SOURCE_REVISION` the three are always 0.0 together;
- a 0.0 price in a record whose three median performance fields are all
  0.0 is removed. The source measured nothing for that model on that day,
  and its site shows such a model's price as unknown;
- a 0.0 price is removed when a record of the same `model_info.id` states
  a positive price for the same component. This is the cross-record half,
  so it reads the vendored table `TABLE_NAME` that
  `builders.build_aa_zero_price_table` derives from the whole config.

A 0.0 price that survives all three is the source's own statement: the
model is priced 0 in every record, and the record either measured it or
came from the current endpoint. It is kept and counted `kept_zero_price`.
The key is `model_info.id`, the id the records publish: a model the source
re-slugged under a new creator id gets a new id, and the record under the
new id states its own price.

A removed result leaves the list, so the results after it move up one
index. The adapter writes performance and prices last, so in practice no
kept result moves.
"""
from __future__ import annotations

import copy
from collections import Counter
from typing import Any

from eval_card_backend.datafix.core import PatchEvent, load_table, set_pointer, vendored_sha256

FIX_ID = "aa_zero_placeholders"
SOURCE_CONFIG = "artificial-analysis-llms"
TABLE_NAME = "aa_zero_placeholders.json.gz"

# The evaleval/EEE_datastore revision the table was built from.
SOURCE_REVISION = "0337090c95406ef3eaaf376c689887d38de2b9b0"

PERFORMANCE_METRICS = (
    "artificial_analysis.median_output_tokens_per_second",
    "artificial_analysis.median_time_to_first_token_seconds",
    "artificial_analysis.median_time_to_first_answer_token",
)
PRICE_METRICS = (
    "artificial_analysis.price_1m_blended_3_to_1",
    "artificial_analysis.price_1m_input_tokens",
    "artificial_analysis.price_1m_output_tokens",
)
PLACEHOLDER = 0.0


def evidence_sha256() -> str:
    """Checksum of the vendored table."""
    return vendored_sha256(TABLE_NAME)


def metric_scores(record: dict[str, Any]) -> list[tuple[int, str | None, Any]]:
    """(index, metric_id, score) for every result of one record."""
    out = []
    results = record.get("evaluation_results")
    for idx, result in enumerate(results if isinstance(results, list) else []):
        if not isinstance(result, dict):
            continue
        metric = result.get("metric_config")
        details = result.get("score_details")
        out.append((
            idx,
            metric.get("metric_id") if isinstance(metric, dict) else None,
            details.get("score") if isinstance(details, dict) else None,
        ))
    return out


def is_placeholder(score: Any) -> bool:
    return (
        isinstance(score, (int, float)) and not isinstance(score, bool)
        and score == PLACEHOLDER
    )


def is_unmeasured(scores: list[tuple[int, str | None, Any]]) -> bool:
    """All three median performance fields present and 0.0."""
    performance = {m: s for _, m, s in scores if m in PERFORMANCE_METRICS}
    return len(performance) == len(PERFORMANCE_METRICS) and all(
        is_placeholder(s) for s in performance.values()
    )


class AaZeroPlaceholders:
    fix_id = FIX_ID
    source_config = SOURCE_CONFIG

    def __init__(self, table: dict[str, Any]) -> None:
        self._table = table
        self._listed: dict[str, frozenset[str]] = {
            evaluation_id: frozenset(metric_ids)
            for evaluation_id, metric_ids in table["patches"].items()
        }

    @property
    def source_config_revision(self) -> str:
        return self._table["source"]["revision"]

    @property
    def table_sha256(self) -> str:
        return self._table["_table_sha256"]

    def apply(
        self, record: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, list[PatchEvent], Counter]:
        counters: Counter = Counter()
        evaluation_id = record.get("evaluation_id")
        scores = metric_scores(record)
        unmeasured = is_unmeasured(scores)
        listed = self._listed.get(evaluation_id, frozenset())
        removed: list[tuple[int, Any, str]] = []
        for idx, metric_id, score in scores:
            if metric_id in PERFORMANCE_METRICS:
                if is_placeholder(score):
                    removed.append((idx, score, "performance_zero"))
                continue
            if metric_id not in PRICE_METRICS:
                continue
            if metric_id in listed and not is_placeholder(score):
                counters[f"{FIX_ID}:stale"] += 1
            if not is_placeholder(score):
                continue
            if unmeasured:
                removed.append((idx, score, "price_zero_unmeasured_record"))
            elif metric_id in listed:
                removed.append((idx, score, "price_zero_priced_elsewhere"))
            else:
                counters[f"{FIX_ID}:kept_zero_price"] += 1

        if not removed:
            return None, [], counters
        events = []
        for idx, score, evidence in removed:
            counters[f"{FIX_ID}:removed:{evidence}"] += 1
            events.append(PatchEvent(
                fix_id=FIX_ID,
                evaluation_id=evaluation_id,
                result_index=idx,
                evaluation_result_id=record["evaluation_results"][idx].get(
                    "evaluation_result_id"
                ),
                pointer=f"/evaluation_results/{idx}",
                old=score,
                new=None,
                evidence=evidence,
            ))
        patched = copy.deepcopy(record)
        for event in sorted(events, key=lambda e: -e.result_index):
            set_pointer(patched, event.pointer, event.new)
        return patched, events, counters

    def summarise(self, counters: Counter) -> dict[str, Any]:
        return {
            "removed": {
                key.split(":", 1)[1]: value
                for key, value in sorted(counters.items())
                if key.startswith("removed:")
            },
            "kept_zero_price": counters["kept_zero_price"],
            "stale": counters["stale"],
            "listed_records": len(self._listed),
        }


def build() -> AaZeroPlaceholders:
    """Build the fix that removes the adapter's 0.0 placeholders.

    TODO(upstream): every_eval_ever's `artificial_analysis` records from the
    old `/api/v2/data/llms/models` endpoint (cron runs 2026-08-13 to
    2026-11-04) hold 0.0 for performance and price fields the API left
    empty, so a model the source did not measure or price reads as served
    at 0 tokens/s for free. The adapter now drops empty values; the old
    records should be rewritten the same way.
    Remove when: the pinned datastore holds no `artificial-analysis-llms`
    record with a 0.0 median performance field and no 0.0 price that the
    rules above remove, so a run reports nothing under `removed`.
    """
    return AaZeroPlaceholders(load_table(TABLE_NAME))
