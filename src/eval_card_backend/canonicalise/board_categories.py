"""What community Kaggle boards test, and which of them never say.

Anyone can publish a Kaggle board, often as a test upload. For each community
board that has no hand-set category, `sources.benchmark_classifier` supplies
a category read from its Kaggle page. Stage J uses it (basis `model`).

A board is hidden when nothing says what it tests: no hand-set category, the
model answered `unclear`, and the rules find nothing either. Its rows are
removed from `results_resolved`, and `snapshot_meta.json` lists it. A hand-set
entry in `registry/evalcard_tags.json` brings it back. A board without a
verdict (its page or the model could not be reached) is never hidden.

Boards of `PUBLISHER_ACCOUNTS` are left to the rules, which file the same
benchmarks from other sources.
"""
from __future__ import annotations

import logging

from eval_card_backend.canonicalise.evalcard_tags import (
    Evidence, categorise, curated_tags,
)
from eval_card_backend.canonicalise.kaggle_boards import (
    PUBLISHER_ACCOUNTS, SOURCE_CONFIG, board_key,
)
from eval_card_backend.sources.benchmark_classifier import (
    UNCLEAR, Classifier, Subject,
)

log = logging.getLogger(__name__)

TABLE = "board_categories"


def page_url(benchmark_id: str) -> str | None:
    """The Kaggle page of a board's own id (`kaggle <owner> <slug>`)."""
    parts = benchmark_id.split(" ")
    if len(parts) != 3 or parts[0] != SOURCE_CONFIG:
        return None
    return f"https://www.kaggle.com/benchmarks/{parts[1]}/{parts[2]}"


def community_boards(con) -> list[tuple[Subject, tuple[str, ...]]]:
    """Each community board without a hand-set category, and its metrics (the
    page says more than they do, so the model is not shown them)."""
    rows = con.execute(
        f"""
        WITH placed AS (
            SELECT source_metadata.additional_details['benchmark_owner'] AS owner,
                   source_metadata.additional_details['benchmark_slug']  AS slug,
                   source_metadata.additional_details['benchmark_name']  AS name,
                   _stated_part_name AS task,
                   COALESCE(m.display_name, metric_id) AS metric
            FROM results_resolved
            LEFT JOIN canonical_metrics m ON m.id = metric_id
            WHERE source_config = '{SOURCE_CONFIG}' AND _stated_role IS NOT NULL
        )
        SELECT owner, slug, MAX(TRIM(name)),
               list(DISTINCT task ORDER BY task) FILTER (task IS NOT NULL),
               list(DISTINCT metric ORDER BY metric) FILTER (metric IS NOT NULL)
        FROM placed GROUP BY 1, 2 ORDER BY 1, 2
        """
    ).fetchall()
    return [
        (Subject(board_key(owner, slug), name or slug,
                 page=page_url(board_key(owner, slug)), tasks=tuple(tasks or ())),
         tuple(metrics or ()))
        for owner, slug, name, tasks, metrics in rows
        if owner not in PUBLISHER_ACCOUNTS
        and not curated_tags((board_key(owner, slug), name))
    ]


def apply(con, classifier: Classifier) -> None:
    """Write `board_categories(benchmark_id, category, hidden)` and remove the
    hidden boards' rows. Runs after `kaggle_boards.place_results`."""
    found = community_boards(con)
    verdicts = classifier.verdicts([board for board, _ in found])

    rows = []
    for board, metrics in found:
        category = verdicts.get(board.benchmark_id)
        if category is None:
            continue
        hidden = category == UNCLEAR and categorise(Evidence(
            names=(board.benchmark_id, board.name), metrics=metrics,
            task_titles=board.tasks,
        )).basis == "none"
        rows.append((board.benchmark_id, category, hidden))

    con.execute(
        f"CREATE OR REPLACE TABLE {TABLE} "
        "(benchmark_id VARCHAR, category VARCHAR, hidden BOOLEAN)")
    if rows:
        con.executemany(f"INSERT INTO {TABLE} VALUES (?, ?, ?)", rows)
    removed = con.execute(
        f"""
        DELETE FROM results_resolved
        WHERE source_config = '{SOURCE_CONFIG}'
          AND benchmark_raw IN (SELECT benchmark_id FROM {TABLE} WHERE hidden)
        """
    ).fetchone()[0]
    log.info("board categories: %d of %d community board(s) have a verdict; "
             "hid %d that do not say what they test (%d row(s))",
             len(rows), len(found), sum(r[2] for r in rows), removed)


def hidden_boards(con) -> list[str]:
    """The boards `snapshot_meta.json` lists as hidden."""
    return [r[0] for r in con.execute(
        f"SELECT benchmark_id FROM {TABLE} WHERE hidden ORDER BY 1").fetchall()]
