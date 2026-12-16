"""Artificial Analysis Intelligence Index methodology versions.

The API puts api_intelligence_index_version on the entire model record.
Only the composite Intelligence Index is scored on that scale.
See https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5
and the v4-1-1, v4-2 and v4-3 announcements in the same series.
"""
import re
from datetime import datetime, timezone

INDEX = 'artificial-analysis-intelligence-index'
SOURCE = 'artificial-analysis-llms'
UNKNOWN = 'AA version unknown'

# Bounded UTC scrape windows for the archived API. Launch-day morning
# snapshots still used the preceding scale. Never extrapolate past the archive.
WINDOWS = (
    ('2026-04-11', '2026-06-09', '4.0'),
    ('2026-08-13', '2026-09-04', '4.1.1'),
    ('2026-09-05', '2026-09-07', '4.2'),
    ('2026-09-08', '2026-10-27', '4.3'),
    ('2026-10-28', '2026-11-04', '5'),
)


def version_label(tag: str | None, retrieved: str | None) -> str:
    if tag is not None and str(tag).strip():
        match = re.fullmatch(r'[vV]?(\d+(?:\.\d+)*)', str(tag).strip())
        return 'AA v' + match[1] if match else UNKNOWN
    try:
        day = datetime.fromtimestamp(float(retrieved), timezone.utc).date().isoformat()
    except (TypeError, ValueError, OSError, OverflowError):
        return UNKNOWN
    return next(('AA v' + v for start, end, v in WINDOWS if start <= day <= end), UNKNOWN)


def qualify_scores(con) -> None:
    """Use the scoring variant axis so every version has its own leaderboard."""
    # An aggregator's dump date cannot date the original index reading.
    con.create_function(
        "aa_index_version", version_label, ["VARCHAR", "VARCHAR"], "VARCHAR",
        null_handling="special",
    )
    try:
        con.execute(
            """
            UPDATE results_resolved
            SET metric_qualifier = concat_ws(' / ', nullif(metric_qualifier, ''),
                CASE WHEN source_config = ? THEN aa_index_version(
                    source_metadata.additional_details['api_intelligence_index_version'],
                    CAST(retrieved_timestamp AS VARCHAR))
                ELSE ? END)
            WHERE benchmark_id = ?
            """,
            [SOURCE, UNKNOWN, INDEX],
        )
    finally:
        con.remove_function("aa_index_version")


def version_sql(metric: str) -> str:
    """DuckDB orders numeric lists lexicographically, with longer prefixes last."""
    return (
        f"TRY_CAST(string_split(NULLIF(regexp_extract({metric}, "
        "'::AA v([0-9]+([.][0-9]+)*)$', 1), ''), '.') AS BIGINT[])"
    )


def version_order(metric: str) -> tuple[int, ...]:
    """Newest numeric version first, including multi-digit minor versions."""
    match = re.search(r"::AA v([0-9]+(?:[.][0-9]+)*)$", metric)
    return tuple(-int(i) for i in match[1].split(".")) + (1,) if match else (1,)
