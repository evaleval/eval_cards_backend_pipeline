"""Place Kaggle results on the Kaggle benchmark ("board") they belong to.

A Kaggle benchmark is an `owner/slug` resource made of tasks. Kaggle publishes
a result for every task, often a single question, next to the board's total.
Records name a result `kaggle.<owner>.<slug>[.<task>]` and state the owner and
slug again in `source_metadata.additional_details`.

Read as an ordinary dotted name, that goes wrong in three ways. An unregistered
task resolves to nothing and becomes a benchmark of its own. The owner is an
account name, yet is probed like any other segment, so every board of the
account `charxiv` lands on the CharXiv benchmark. And a question resolved
through its board's name counts as a reading of the whole benchmark.

So the board comes from what the record states, and each of its columns is one
of three things (`classify_board`): the board's TOTAL, another MEASURE of the
whole board (cost, tokens, a second metric), or a PART (one task, or a group
of them). The verdict is written to `_stated_role` / `_stated_part`, which
Stage D takes over its own reading of the name.
"""
from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from functools import cache
from typing import NamedTuple

import pyarrow as pa

log = logging.getLogger(__name__)

SOURCE_CONFIG = "kaggle"

TOTAL = "total"
MEASURE = "measure"
PART = "part"

# Anyone can publish a board under any title: the account `taiwofeyijimi` has a
# "CORE-Bench" of logic puzzles and `alessandrolinzi` a "touchstone" of coding
# exercises, neither of them the benchmark of that name. A board is read as a
# registry benchmark only when one of these accounts publishes it, each checked
# against the benchmarks it publishes. Any other board stays its own benchmark
# until the registry has an alias for its key (`kaggle <owner> <slug>`).
PUBLISHER_ACCOUNTS = frozenset({
    "artificial-analysis", "benchflow", "deepmind", "frontiercs", "google",
    "ibm-research", "kaggle", "llamaindex-org", "open-benchmarks", "openai",
    "scale-ai", "swe-bench", "terminal-bench",
})

# Titles a board gives its total when Kaggle adds no overall column, best
# first. "Accuracy" precedes "Score" for BrowseComp, whose tasks average to its
# Accuracy; its Score column holds an older run of other models.
_TOTAL_TITLES = (
    "overall", "overall score", "total", "total score", "average",
    "average score", "accuracy", "score", "final score", "combined score",
    "public score", "resolved", "pass rate", "pass 1",
)
_AVERAGE_WORDS = frozenset({"overall", "average", "avg", "mean"})
_PERCENT_UNITS = frozenset({"percentages", "rawPercentages"})

# A board's other columns are measures of the whole board when they are titled
# as a metric, when there are few of them in a unit the total is not in (cost
# per turn), or when they are a count titled as a statistic ("Avg. Tokens/Turn"
# beside a game's score, which is a count too). The rest are its tasks.
_MAX_MEASURES_PER_UNIT = 5
_COUNT_UNITS = frozenset({"counts", "floatCounts"})
_STATISTIC_WORDS = frozenset({"avg", "average", "mean", "total", "est"})

# What Kaggle calls a column's metric, as registry names. Its "mean" is how
# tasks were combined, not what was measured.
_STATED_METRICS = {"score": "score", "pass rate": "success rate", "mean": "score"}


class Column(NamedTuple):
    """One published column of a board."""

    evaluation_name: str
    title: str | None
    unit: str | None
    # The title is a registry metric by name ("F1", "Calibration Error").
    titled_as_metric: bool = False


def board_key(owner: str, slug: str) -> str:
    """The id of a board the registry does not know."""
    return f"{SOURCE_CONFIG} {owner} {slug}"


def task_of(evaluation_name: str, owner: str, slug: str) -> str:
    """The task a result names: "" when it names the board itself."""
    return evaluation_name.removeprefix(
        f"{SOURCE_CONFIG}.{owner}.{slug}").removeprefix(".")


def _words(text: str | None) -> str:
    """Lowercase words of a title, without parentheticals ("(31 tasks)")."""
    bare = re.sub(r"\([^)]*\)", "", (text or "").lower())
    return re.sub(r"[^a-z0-9]+", " ", bare).strip()


def _find_total(
    owner: str, slug: str, board_name: str | None, columns: list[Column],
) -> Column | None:
    """The column holding the board's total, by the first rule that names
    exactly one. A rule that fits two columns has not found the total."""
    def percent(c: Column) -> bool:
        return c.unit in _PERCENT_UNITS

    rules: list[Callable[[Column], bool]] = [
        lambda c: task_of(c.evaluation_name, owner, slug) == "",
    ]
    for title in _TOTAL_TITLES:
        rules.append(lambda c, t=title: _words(c.title) == t)
        rules.append(lambda c, t=title: _words(c.title) == t and percent(c))
    rules += [
        lambda c: _words(c.title) != "" and _words(c.title) == _words(board_name),
        lambda c: percent(c) and _words(c.title).split(" ")[0] in _AVERAGE_WORDS,
        lambda c: percent(c) and _words(c.title).endswith(" rate"),
        lambda c: len(columns) == 1,
    ]
    for rule in rules:
        hits = [c for c in columns if rule(c)]
        if len(hits) == 1:
            return hits[0]
    return None


def classify_board(
    owner: str, slug: str, board_name: str | None, columns: Iterable[Column],
) -> dict[str, str]:
    """`{evaluation_name: total | measure | part}` for one board.

    A board with no total (LiveCodeBench's six releases, an arena's rating and
    vote count) publishes several measures side by side. They stay separate:
    averaging them would give a number nobody reported.
    """
    columns = list(columns)
    total = _find_total(owner, slug, board_name, columns)
    if total is None:
        return {c.evaluation_name: MEASURE for c in columns}

    def unit(c: Column) -> str | None:
        return "percent" if c.unit in _PERCENT_UNITS else c.unit

    per_unit = Counter(unit(c) for c in columns)
    roles = {}
    for c in columns:
        if c is total:
            roles[c.evaluation_name] = TOTAL
        elif (
            c.titled_as_metric
            or (unit(c) != unit(total) and per_unit[unit(c)] <= _MAX_MEASURES_PER_UNIT)
            or (c.unit in _COUNT_UNITS and _words(c.title).split(" ")[0] in _STATISTIC_WORDS)
        ):
            roles[c.evaluation_name] = MEASURE
        else:
            roles[c.evaluation_name] = PART
    return roles


def _detail(name: str) -> str:
    return f"source_metadata.additional_details['{name}']"


def _metric_detail(name: str) -> str:
    return f"metric_config.additional_details['{name}']"


def place_results(con) -> int:
    """Rewrite the Kaggle rows of `results_resolved`; returns how many.

    Adds `_stated_role` ('whole' | 'part'), `_stated_part` and
    `_stated_part_name` to the table, NULL for every other source. A record
    that states no owner or slug keeps what Stage C resolved.
    """
    for column in ("_stated_role", "_stated_part", "_stated_part_name"):
        con.execute(f"ALTER TABLE results_resolved ADD COLUMN {column} VARCHAR")

    rows = con.execute(
        f"""
        SELECT {_detail('benchmark_owner')} AS owner,
               {_detail('benchmark_slug')}  AS slug,
               evaluation_name,
               MAX({_detail('benchmark_name')})              AS board_name,
               MAX({_metric_detail('kaggle_task_title')})    AS title,
               MAX({_metric_detail('kaggle_display_type')})  AS unit,
               MAX(LOWER(TRIM(metric_config.metric_name)))   AS stated_metric,
               MAX(metric_id)                                AS metric_id
        FROM results_resolved
        WHERE source_config = '{SOURCE_CONFIG}'
          AND owner IS NOT NULL AND slug IS NOT NULL
          AND (evaluation_name = '{SOURCE_CONFIG}.' || owner || '.' || slug
               OR starts_with(evaluation_name,
                              '{SOURCE_CONFIG}.' || owner || '.' || slug || '.'))
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
        """
    ).fetchall()
    if not rows:
        return 0

    boards: dict[tuple[str, str], list[tuple]] = defaultdict(list)
    for owner, slug, *rest in rows:
        boards[(owner, slug)].append(tuple(rest))

    def resolve(text: str | None, entity_type: str) -> tuple[str | None, str | None]:
        if not text:
            return None, None
        return con.execute(
            "SELECT resolve_canonical_id(?, ?, ?), resolve_strategy(?, ?, ?)",
            [text, entity_type, SOURCE_CONFIG] * 2,
        ).fetchone()

    catch_all = {
        r[0] for r in con.execute(
            "SELECT id FROM canonical_metrics WHERE "
            "COALESCE(TRY_CAST(json_extract(metadata, '$.catch_all') AS BOOLEAN), FALSE)"
        ).fetchall()
    }
    stated_metric_ids = {
        stated: resolve(name, "metric")[0] for stated, name in _STATED_METRICS.items()
    }

    @cache
    def title_metric(title: str | None) -> str | None:
        metric_id, strategy = resolve(title, "metric")
        named = strategy in ("exact", "normalized") and metric_id not in catch_all
        return metric_id if named else None

    def registry_benchmark(
        owner: str, slug: str, board_name: str | None
    ) -> tuple[str, str] | None:
        """(benchmark_id, the name that matched), on names spelled as the
        registry spells them; a fuzzy hit is not an identity."""
        names = [(board_key(owner, slug), ("exact",))]
        if owner in PUBLISHER_ACCOUNTS:
            names += [(slug, ("exact",)), (board_name, ("exact", "normalized"))]
        for name, strategies in names:
            benchmark_id, strategy = resolve(name, "benchmark")
            if benchmark_id is not None and strategy in strategies:
                return benchmark_id, name
        return None

    out: list[dict] = []
    tally: Counter[str] = Counter()
    for (owner, slug), columns in boards.items():
        board_name = max((c[1] for c in columns if c[1]), default=None)
        known = registry_benchmark(owner, slug, board_name)
        tally["registry boards" if known else "own boards"] += 1
        benchmark_id, benchmark_raw = known or (None, board_key(owner, slug))

        roles = classify_board(owner, slug, board_name, [
            Column(c[0], c[2], c[3], title_metric(c[2]) is not None) for c in columns
        ])
        total = next((c for c in columns if roles[c[0]] == TOTAL), None)

        total_metric = total and (
            title_metric(total[2]) or total[5] or stated_metric_ids.get(total[4]))
        # Tasks are read under the total's metric even when the registry lacks
        # it, or they would sit in cells of their own.
        total_metric_raw = total and (total[4] or total[2] or "score")

        def own_metric(c: tuple) -> str | None:
            return title_metric(c[2]) or (None if c[5] in catch_all else c[5])

        # Two measures under one metric would share a cell and be averaged, so
        # a metric is kept only by the single measure that resolved to it.
        claimed = Counter(own_metric(c) for c in columns if roles[c[0]] == MEASURE)
        claimed[total_metric] += 1
        titles = Counter(c[2] for c in columns if roles[c[0]] == MEASURE)

        for c in columns:
            name, _, title, *_ = c
            role = roles[name]
            tally[role] += 1
            task = task_of(name, owner, slug)
            title = title or task or board_name
            if role == TOTAL or role == PART:
                metric_id, metric_raw = total_metric, total_metric_raw
            else:
                metric_id = own_metric(c)
                metric_raw = f"{title} ({task})" if titles[c[2]] > 1 else title
                if claimed[metric_id] > 1:
                    metric_id = None
            out.append({
                "owner": owner, "slug": slug, "evaluation_name": name,
                "benchmark_id": benchmark_id, "benchmark_raw": benchmark_raw,
                "metric_id": metric_id, "metric_raw": metric_raw,
                "role": "part" if role == PART else "whole",
                "part": task if role == PART else None,
                "part_name": title if role == PART else None,
            })

    con.register("_kaggle_places", pa.Table.from_pylist(out))
    con.execute("CREATE OR REPLACE TEMP TABLE _kaggle_place AS SELECT * FROM _kaggle_places")
    con.unregister("_kaggle_places")
    n = con.execute(
        f"""
        UPDATE results_resolved
        SET benchmark_id   = p.benchmark_id,
            benchmark_raw  = p.benchmark_raw,
            benchmark_resolution_strategy = 'kaggle_board',
            metric_id      = p.metric_id,
            metric_raw     = p.metric_raw,
            metric_qualifier = NULL,
            metric_resolution_strategy =
                CASE WHEN p.metric_id IS NULL THEN 'no_match' ELSE 'kaggle_board' END,
            _stated_role   = p.role,
            _stated_part   = p.part,
            _stated_part_name = p.part_name
        FROM _kaggle_place p
        WHERE results_resolved.source_config = '{SOURCE_CONFIG}'
          AND results_resolved.evaluation_name = p.evaluation_name
          AND results_resolved.{_detail('benchmark_owner')} = p.owner
          AND results_resolved.{_detail('benchmark_slug')}  = p.slug
        """
    ).fetchone()[0]
    con.execute("DROP TABLE _kaggle_place")
    log.info("kaggle_boards: placed %d row(s) on %d board(s): %s",
             n, len(boards), dict(sorted(tally.items())))
    return n


def apply_slices(con) -> None:
    """Slice the placed rows by task. Runs after `_apply_slice_key`, which
    takes a second spelling of the benchmark for a slice."""
    con.execute(
        """
        UPDATE results_resolved
        SET slice_key = LOWER(_stated_part), slice_name = _stated_part_name
        WHERE _stated_role IS NOT NULL
        """
    )


def drop_unscored_parts_sql() -> str:
    """QUALIFY predicate for Stage J's cells: a Kaggle part counts only beside
    the board's own total for that model.

    Elsewhere a cell holding nothing but parts pools them. On Kaggle that would
    publish one answered question as a model's BrowseComp score. Such a model
    has no score on the board; its task results stay in `fact_results`.
    """
    return f"""(
        source_config IS DISTINCT FROM '{SOURCE_CONFIG}' OR NOT is_part
        OR COALESCE(BOOL_OR(observation_role = 'whole' AND score IS NOT NULL) OVER (
            PARTITION BY composite_slug, model_aggregation_key, benchmark_key,
                         metric_key, protocol_condition, judge_condition, split
        ), FALSE)
    )"""


def unregistered_boards(con) -> list[tuple[str, str]]:
    """`(benchmark_key, display name)` for the boards in `fact_results` that are
    benchmarks of their own. A title another board or a registry benchmark also
    uses gets the account name, so two "CORE-Bench" rows can be told apart."""
    return con.execute(
        f"""
        WITH boards AS (
            SELECT benchmark_key,
                   MAX(json_extract_string(source_additional_details,
                                           '$.benchmark_owner')) AS owner,
                   MAX(trim(json_extract_string(source_additional_details,
                                                '$.benchmark_name'))) AS name
            FROM fact_results
            WHERE source_config = '{SOURCE_CONFIG}' AND benchmark_id IS NULL
            GROUP BY 1
        )
        SELECT benchmark_key,
               CASE WHEN COUNT(*) OVER (PARTITION BY LOWER(name)) > 1
                         OR LOWER(name) IN (SELECT LOWER(display_name)
                                            FROM canonical_benchmarks
                                            WHERE display_name IS NOT NULL)
                    THEN name || ' (' || owner || ')' ELSE name END
        FROM boards
        WHERE owner IS NOT NULL AND name <> ''
        ORDER BY 1
        """
    ).fetchall()
