"""Remove the Artificial Analysis results of a model the source never measured.

The `artificial_analysis` cron adapter writes 0.0 for a performance field
the API returned empty. The record is the unit of evidence: a model that
was benchmarked has a positive output speed, time to first token and time
to first answer token, and a model that was not has all three at 0.0. At
the revision named by `SOURCE_REVISION` no record has some of the three at
0.0 and the rest positive. Such a record's 0.0 prices are the same
placeholder and are removed with the three performance results.

What is kept as reported:

- a 0.0 price in a record with measured performance. The source reports
  it; nothing in the record says whether it is a free tier or a price the
  API left empty;
- a 0.0 price in a record that carries no performance fields at all (the
  `/language/models/free` endpoint writes some), since nothing in the
  record says whether it was measured;
- any record where only some of the three performance fields are 0.0,
  counted `kept_partial_zero_performance`.

A removed result leaves the list, so the results after it move up one
index. The adapter writes performance and prices last, so in practice no
kept result moves.
"""
from __future__ import annotations

import copy
from collections import Counter
from typing import Any

from eval_card_backend.datafix.core import PatchEvent, canonical_json, set_pointer, sha256_text

FIX_ID = "aa_unmeasured_endpoint"
SOURCE_CONFIG = "artificial-analysis-llms"

# The evaleval/EEE_datastore revision the rule was checked against.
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

EVIDENCE = "aa_performance_all_zero"


def evidence_sha256() -> str:
    """Checksum of the rule's constants, which stand in for a patch table."""
    return sha256_text(canonical_json({
        "performance_metrics": list(PERFORMANCE_METRICS),
        "price_metrics": list(PRICE_METRICS),
        "placeholder": PLACEHOLDER,
        "source_revision": SOURCE_REVISION,
    }))


def _metric_scores(record: dict[str, Any]) -> list[tuple[int, str | None, Any]]:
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


def _is_placeholder(score: Any) -> bool:
    return (
        isinstance(score, (int, float)) and not isinstance(score, bool)
        and score == PLACEHOLDER
    )


class AaUnmeasuredEndpoint:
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
        scores = _metric_scores(record)
        performance = [s for _, m, s in scores if m in PERFORMANCE_METRICS]
        zero_prices = [
            (idx, s) for idx, m, s in scores
            if m in PRICE_METRICS and _is_placeholder(s)
        ]
        present = {m for _, m, _ in scores if m in PERFORMANCE_METRICS}
        unmeasured = (
            len(present) == len(PERFORMANCE_METRICS)
            and all(_is_placeholder(s) for s in performance)
        )
        if not unmeasured:
            if any(_is_placeholder(s) for s in performance):
                counters[f"{FIX_ID}:kept_partial_zero_performance"] += 1
            if zero_prices:
                key = "kept_zero_price_measured" if performance else "kept_zero_price_no_performance"
                counters[f"{FIX_ID}:{key}"] += len(zero_prices)
            return None, [], counters

        counters[f"{FIX_ID}:unmeasured_records"] += 1
        removed = [
            (idx, s) for idx, m, s in scores if m in PERFORMANCE_METRICS
        ] + zero_prices
        events = [
            PatchEvent(
                fix_id=FIX_ID,
                evaluation_id=record.get("evaluation_id"),
                result_index=idx,
                evaluation_result_id=record["evaluation_results"][idx].get(
                    "evaluation_result_id"
                ),
                pointer=f"/evaluation_results/{idx}",
                old=score,
                new=None,
                evidence=EVIDENCE,
            )
            for idx, score in sorted(removed)
        ]
        counters[f"{FIX_ID}:removed_results"] += len(events)
        patched = copy.deepcopy(record)
        for event in sorted(events, key=lambda e: -e.result_index):
            set_pointer(patched, event.pointer, event.new)
        return patched, events, counters

    def summarise(self, counters: Counter) -> dict[str, Any]:
        return {
            name: counters[name]
            for name in (
                "unmeasured_records", "removed_results",
                "kept_zero_price_measured", "kept_zero_price_no_performance",
                "kept_partial_zero_performance",
            )
        }


def build() -> AaUnmeasuredEndpoint:
    """Build the fix that removes an unmeasured model's placeholder zeros.

    TODO(upstream): the every_eval_ever `artificial_analysis` cron adapter
    writes 0.0 for performance and price fields the Artificial Analysis API
    leaves empty, so a model it never measured reads as one served at 0
    tokens/s for free. The adapter should omit those results.
    Remove when: the pinned datastore holds no `artificial-analysis-llms`
    record whose three median performance fields are all 0.0, so a run
    reports `unmeasured_records: 0`.
    """
    return AaUnmeasuredEndpoint()
