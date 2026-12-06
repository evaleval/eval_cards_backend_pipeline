"""Remove the 0.0 placeholders Artificial Analysis served for missing values.

The old Artificial Analysis endpoint (`/api/v2/data/llms/models`) answered
0 for a performance or price field it had no value for, and the
`artificial_analysis` cron adapter wrote that 0.0 as served. The endpoint
was retired on 2026-11-04 (it now answers HTTP 410); its last record in the
datastore is from that day. The current endpoint leaves a missing value out,
so a 0.0 there is a value the source states. Two rules separate the
placeholders from stated values:

- a median output speed, time to first token or time to first answer token
  of exactly 0.0 is removed. No served model has one, and at the revision
  named by `SOURCE_REVISION` the three are always 0.0 together;
- a 0.0 price is removed when the vendored table `TABLE_NAME` lists it.
  `builders.build_aa_zero_price_table` lists a 0.0 price of an old-endpoint
  record when the source's own site shows the price was not 0: in the site
  captures dated `SITE_STATES_MISSING_FROM` or later, the last capture
  listing the model on or before the record's date and the first one on
  or after it both show that price empty or positive. From that date the
  site shows a missing price as empty, so a 0 there is a stated free price
  and the record's 0.0 is kept. Before that date the site wrote 0 for a
  missing price too, so a record dated earlier is listed only when a
  capture of the same day lists the model with no host row: no provider
  offered it, so there was no price to state. Any other earlier record, or
  one no capture brackets, is kept as the source states it. It also lists
  a 0.0 price that `PROVIDER_PRICES` shows the provider charging for on
  that date.

The old endpoint produces no more records, so the old-endpoint part of the
table covers a closed set. A rebuild at a later datastore revision lists
the same old-endpoint results, and every new 0.0 price, from the current
endpoint, is kept unless a provider price lists it.

A removed result leaves the list. Stage A records the source index of each
kept result, so its `fact_id` is the one it has without the overlay.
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

OLD_ENDPOINT = "https://artificialanalysis.ai/api/v2/data/llms/models"
# The first site capture that shows a missing price as empty. Every
# capture before it shows 0 for a missing price, so its price fields cannot
# tell a missing price from a free one; only its host rows can.
SITE_STATES_MISSING_FROM = "2026-07-24"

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

# Models whose 0.0 price is Artificial Analysis's unfilled row for a
# provider that charges for them, keyed by the source's model uuid
# (`model_info.additional_details.raw_model_id`). A 0.0 price of such a
# model dated on or after `charged_from` is listed. The prices are the
# provider's retail meters, per 1M tokens.
_AZURE_RETAIL = "https://prices.azure.com/api/retail/prices?$filter="
PROVIDER_PRICES: dict[str, dict[str, Any]] = {
    # Phi-4 mini: Azure meters Phi-4-Mini-Input/Output Tokens; the source
    # shows this price itself from 2026-10-15.
    "9f873c2f-2c2d-4ccb-9e1b-71bf61b052be": {
        "provider": "Microsoft Azure", "input": 0.075, "output": 0.30,
        "charged_from": "2025-02-01",
        "url": _AZURE_RETAIL + "productName eq 'Azure Phi Models'",
    },
    # Phi-4 multimodal: Azure meters Phi-4-Mini MM-Input/Output Tokens; the
    # source shows this price itself from 2026-10-15.
    "2cd04201-2b6e-47ef-853e-7601f705f2a8": {
        "provider": "Microsoft Azure", "input": 0.08, "output": 0.32,
        "charged_from": "2025-02-01",
        "url": _AZURE_RETAIL + "productName eq 'Azure Phi Models'",
    },
    # Grok 3 mini reasoning: the source's only host since November is Azure,
    # whose meters Grok-3 Mini Inp/Outp glbl Tokens charge for it.
    "ff9bc5e5-a02f-4270-983e-4b3f834f3363": {
        "provider": "Microsoft Azure", "input": 0.25, "output": 1.27,
        "charged_from": "2025-06-01",
        "url": _AZURE_RETAIL + "contains(meterName, 'Grok')",
    },
}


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


class AaZeroPlaceholders:
    fix_id = FIX_ID
    source_config = SOURCE_CONFIG

    def __init__(self, table: dict[str, Any]) -> None:
        self._table = table
        self._listed: dict[str, dict[str, str]] = table["patches"]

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
        listed = self._listed.get(evaluation_id, {})
        removed: list[tuple[int, Any, str]] = []
        for idx, metric_id, score in metric_scores(record):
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
            if metric_id in listed:
                removed.append((idx, score, f"price_zero_{listed[metric_id]}"))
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
    """Build the fix that removes the 0.0 placeholders.

    TODO(upstream): every_eval_ever's `artificial_analysis` records from the
    old `/api/v2/data/llms/models` endpoint (cron runs 2026-08-13 to
    2026-11-04, and the first ingest of 2026-04-11) hold the 0 the endpoint
    served for performance and price fields it had no value for, so a model
    the source did not measure or price reads as served at 0 tokens/s for
    free. The old records should drop those values, as the current
    endpoint's records do.
    Remove when: the pinned datastore holds no `artificial-analysis-llms`
    record with a 0.0 median performance field and no 0.0 price the table
    lists, so a run reports nothing under `removed`.
    """
    return AaZeroPlaceholders(load_table(TABLE_NAME))
