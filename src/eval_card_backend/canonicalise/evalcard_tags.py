"""Benchmark categories: the one place a benchmark's tags are decided.

Every benchmark gets one or more tags of a 20-tag vocabulary and the kind of
evidence that decided them. Tags overlap: a benchmark can be
[mathematics, applied_reasoning]. The first step that yields anything decides:

  curated      registry/evalcard_tags.json, a hand-kept name -> tags table.
               An entry of only "general" is decisive too: it states that the
               benchmark is a multi-domain aggregate.
  parent       a slice (or a hierarchy sub-score) takes its parent's tags.
  model        a language model's choice (`sources.benchmark_classifier`), for
               a community Kaggle board, and for any benchmark the steps below
               leave without a category. Where those steps found its category
               too, their tags are kept with that category first. Not used
               for an arena or an index, which the model is not offered.
  name         whole tokens of the benchmark's names, and run-together tokens
               that split completely into vocabulary words ("secureswe",
               "posttrainbench"). Names are split on every non-alphanumeric
               character, so `mmlu_clinical_knowledge` and `mmlu clinical
               knowledge` give the same tokens.
  metric       tokens of the metrics the benchmark is scored on, for metrics
               that exist in one modality only (PSNR, WER, mIoU).
  card         the benchmark card's domains and tasks.
  dataset      the dataset name its results cite.
  description  the card's overview and goal; a tag needs two hits.
  source       every source reporting it is a single-subject suite.
  name         again: the benchmark's name starts with a curated name, so it is
               a variant of that suite ("MGSM French", "SciCode Main").
  tasks        the titles of its tasks; a tag needs most of them.
  none         ["general"], the catch-all.

The token, metric and source tables live in registry/evalcard_tag_rules.json.
`model` through `tasks` are inferences; the frontend marks them as such.

The 20-tag vocabulary:
  general, composite_index, arena, knowledge, safety, agentic,
  mathematics, logical_reasoning, commonsense_reasoning, applied_reasoning,
  software_engineering, linguistic_core,
  multimodal, natural_sciences, humanities_and_social_sciences,
  law, finance, hallucination, robustness, cognition

`cognition` is for tests of cognitive faculties as such: metacognition,
executive function, attention, social cognition.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from eval_card_backend.sources.benchmark_classifier import (
    UNCLEAR, Classifier, Subject,
)

_REGISTRY = Path(__file__).resolve().parent.parent / "registry"
TAGS_PATH = _REGISTRY / "evalcard_tags.json"
RULES_PATH = _REGISTRY / "evalcard_tag_rules.json"

VALID_TAGS: frozenset[str] = frozenset({
    "general", "composite_index", "arena", "knowledge", "safety", "agentic",
    "mathematics", "logical_reasoning", "commonsense_reasoning", "applied_reasoning",
    "software_engineering", "linguistic_core",
    "multimodal", "natural_sciences", "humanities_and_social_sciences",
    "law", "finance", "hallucination", "robustness", "cognition",
})

GENERAL = "general"
AGENTIC = "agentic"
ARENA = "arena"
COMPOSITE_INDEX = "composite_index"
_MODIFIER_TAGS: tuple[str, ...] = (AGENTIC, ARENA, COMPOSITE_INDEX)

BASES: tuple[str, ...] = (
    "curated", "parent", "model", "name", "metric", "card", "dataset", "description",
    "source", "tasks", "none",
)
INFERRED_BASES: frozenset[str] = frozenset(
    {"model", "name", "metric", "card", "dataset", "description", "source", "tasks"})

# The fewest letters a curated name needs to claim the names that start with it.
_MIN_SUITE_LETTERS = 4

# At most this many tags come from one inference step.
_MAX_INFERRED = 3
# Prose evidence needs a word to recur, or one stray mention ("unlike code
# benchmarks, ...") would file a benchmark under code.
_PROSE_MIN_HITS = 2

_PAREN_SUFFIX = re.compile(r"\s*\([^)]*\)\s*$")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_DIGIT = re.compile(r"\d")


def _normalise_loose(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def _normalise_tight(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _load_curated() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    raw = json.loads(TAGS_PATH.read_text(encoding="utf-8"))
    loose: dict[str, list[str]] = {}
    tight: dict[str, list[str]] = {}
    for name, tags in raw.items():
        loose.setdefault(_normalise_loose(name), tags)
        key = _normalise_tight(name)
        if key:
            tight.setdefault(key, tags)
    return loose, tight


def _index(table: dict[str, list[str]]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for tag, tokens in table.items():
        for token in tokens:
            index.setdefault(token, []).append(tag)
    return index


_TOKEN_TABLES = json.loads(RULES_PATH.read_text(encoding="utf-8"))
# Built at import and never mutated: DuckDB may call into this module from
# several threads.
_LOOSE_INDEX, _TIGHT_INDEX = _load_curated()
_TOKEN_INDEX: dict[str, list[str]] = _index(_TOKEN_TABLES["name_tokens"])
_METRIC_INDEX: dict[str, list[str]] = _index(_TOKEN_TABLES["metric_tokens"])
_SOURCE_TAGS: dict[str, list[str]] = _TOKEN_TABLES["source_tags"]
_TASK_TITLE_IGNORED: frozenset[str] = frozenset(_TOKEN_TABLES["task_title_ignored"])
_NEUTRAL_PARTS: tuple[str, ...] = tuple(_TOKEN_TABLES["neutral_parts"])
# Compound splitting tries the longest vocabulary word first.
_COMPOUND_VOCAB: tuple[str, ...] = tuple(sorted(
    (w for w in _TOKEN_INDEX if len(w) >= 3 and not _DIGIT.search(w)),
    key=lambda w: -len(w),
))


@dataclass(frozen=True)
class Evidence:
    """What is known about one benchmark, strongest evidence first."""

    names: tuple[str | None, ...]
    source_slugs: tuple[str, ...] = ()
    metrics: tuple[str | None, ...] = ()
    domains: tuple[str | None, ...] = ()
    datasets: tuple[str | None, ...] = ()
    prose: tuple[str | None, ...] = ()
    task_titles: tuple[str | None, ...] = ()


@dataclass(frozen=True)
class Categorisation:
    tags: tuple[str, ...]
    basis: str

    @property
    def primary(self) -> str:
        return primary_category(self.tags)


def primary_category(tags) -> str:
    """The tag a benchmark is filed under: its first subject tag. Modifiers
    ("agentic", "arena", "composite_index") apply when no narrower subject
    tag is present; "general" is the catch-all last resort."""
    non_primary = (GENERAL, *_MODIFIER_TAGS)
    for tag in tags:
        if tag not in non_primary:
            return tag
    for modifier in (COMPOSITE_INDEX, ARENA, AGENTIC):
        if modifier in tags:
            return modifier
    return GENERAL


def display_order(tags) -> tuple[str, ...]:
    """Subject tags in the order found, then modifiers ("agentic", "arena",
    "composite_index"); "general" only when nothing else is known."""
    seen = list(dict.fromkeys(t for t in tags if t))
    non_primary = (GENERAL, *_MODIFIER_TAGS)
    ordered = [t for t in seen if t not in non_primary]
    for modifier in _MODIFIER_TAGS:
        if modifier in seen:
            ordered.append(modifier)
    return tuple(ordered) or (GENERAL,)


def _strip_paren_suffix(name: str) -> str:
    prev, cur = name, _PAREN_SUFFIX.sub("", name).strip()
    while cur and cur != prev:
        prev, cur = cur, _PAREN_SUFFIX.sub("", cur).strip()
    return cur


def curated_tags(names) -> list[str] | None:
    """The curated entry for the first name that has one. Each name is tried
    loose (case and spacing), then tight (letters and digits only), then the
    same with trailing "(...)" groups removed."""
    for name in names:
        if not name or not name.strip():
            continue
        tries = [name]
        stripped = _strip_paren_suffix(name)
        if stripped and stripped != name:
            tries.append(stripped)
        for candidate in tries:
            hit = _LOOSE_INDEX.get(_normalise_loose(candidate))
            if not hit:
                hit = _TIGHT_INDEX.get(_normalise_tight(candidate))
            if hit:
                return list(hit)
    return None


def tokenize(value: str) -> list[str]:
    return [t for t in _NON_ALNUM.split(value.lower()) if t]


def compound_tags(token: str) -> list[str]:
    """Tags of a run-together token that splits COMPLETELY into vocabulary
    words and neutral parts (secure + swe; posttrain + bench). "eval" may
    share its first letter with the word before it (life + eval = lifeval).
    A partial match is not enough: "reagents" contains "agents" and
    "barcode" contains "code", and neither is about either."""
    t = token.lower()
    if len(t) < 6 or len(t) > 48 or _DIGIT.search(t):
        return []
    failed: set[tuple[str, bool, int]] = set()

    def split(rest: str, saw_vocab: bool, found: list[str], depth: int):
        if rest == "":
            return found if saw_vocab else None
        if depth > 5 or (rest, saw_vocab, depth) in failed:
            return None
        for word in _COMPOUND_VOCAB:
            if rest.startswith(word):
                tail = rest[len(word):]
                nxt = found + _TOKEN_INDEX[word]
                done = split(tail, True, nxt, depth + 1)
                if done is not None:
                    return done
                if word.endswith("e") and tail.startswith("val"):
                    done = split("e" + tail, True, nxt, depth + 1)
                    if done is not None:
                        return done
        for part in _NEUTRAL_PARTS:
            if rest.startswith(part):
                done = split(rest[len(part):], saw_vocab, found, depth + 1)
                if done is not None:
                    return done
        failed.add((rest, saw_vocab, depth))
        return None

    whole = split(t, False, [], 0)
    return list(dict.fromkeys(whole)) if whole else []


def _from_texts(texts, min_hits: int = 1, compounds: bool = False) -> list[str]:
    """Tags by number of hits, most first (ties in first-seen order)."""
    hits: dict[str, int] = {}
    for text in texts:
        if not text:
            continue
        for token in tokenize(text):
            exact = _TOKEN_INDEX.get(token)
            found = exact if exact is not None else (
                compound_tags(token) if compounds else [])
            for tag in found:
                hits[tag] = hits.get(tag, 0) + 1
    ranked = sorted((t for t, n in hits.items() if n >= min_hits),
                    key=lambda t: -hits[t])
    return ranked[:_MAX_INFERRED]


def _from_metrics(metrics) -> list[str]:
    found: list[str] = []
    for metric in metrics:
        for token in tokenize(metric or ""):
            for tag in _METRIC_INDEX.get(token, ()):
                if tag not in found:
                    found.append(tag)
    return found


def _from_sources(slugs) -> list[str]:
    if not slugs or not all(slug in _SOURCE_TAGS for slug in slugs):
        return []
    found: list[str] = []
    for slug in slugs:
        for tag in _SOURCE_TAGS[slug]:
            if tag not in found:
                found.append(tag)
    return found


def _from_suite_name(names) -> list[str]:
    """Tags of the longest curated name that one of the names starts with, in
    whole words. A short one is as likely an ordinary word ("Go", "ACE"), so it
    needs `_MIN_SUITE_LETTERS` letters."""
    for name in names:
        words = tokenize(name or "")
        for end in range(len(words) - 1, 0, -1):
            start = "".join(words[:end])
            if len(start) >= _MIN_SUITE_LETTERS and start in _TIGHT_INDEX:
                return [t for t in _TIGHT_INDEX[start] if t != GENERAL]
    return []


def _from_task_titles(titles) -> list[str]:
    """Tags that more than half of the titles carry, most frequent first. Words
    that name a subject in a benchmark's name but a skill in a task's ("error
    detection", "reasoning depth") do not count."""
    titles = [t for t in titles if t]
    hits: dict[str, int] = {}
    for title in titles:
        words = [w for w in tokenize(title) if w not in _TASK_TITLE_IGNORED]
        for tag in _from_texts((" ".join(words),), compounds=True):
            hits[tag] = hits.get(tag, 0) + 1
    return sorted((t for t, n in hits.items() if 2 * n > len(titles)),
                  key=lambda t: -hits[t])


def categorise(
    evidence: Evidence, parent: Categorisation | None = None, model: str | None = None,
) -> Categorisation:
    """`model`: the category a language model chose, None when it chose none."""
    curated = curated_tags(evidence.names)
    if curated:
        return Categorisation(display_order(curated), "curated")
    if parent is not None:
        return Categorisation(parent.tags, "parent")
    ruled = _categorise_by_rules(evidence)
    if model is None or {ARENA, COMPOSITE_INDEX} & set(ruled.tags):
        return ruled
    kept = ruled.tags if model in ruled.tags else [t for t in ruled.tags if t == AGENTIC]
    return Categorisation(display_order([model, *kept]), "model")


def _categorise_by_rules(evidence: Evidence) -> Categorisation:
    steps = (
        ("name", lambda: _from_texts(evidence.names, compounds=True)),
        ("metric", lambda: _from_metrics(evidence.metrics)),
        ("card", lambda: _from_texts(evidence.domains)),
        ("dataset", lambda: _from_texts(evidence.datasets, compounds=True)),
        ("description", lambda: _from_texts(evidence.prose, _PROSE_MIN_HITS)),
        ("source", lambda: _from_sources(evidence.source_slugs)),
        ("name", lambda: _from_suite_name(evidence.names)),
        ("tasks", lambda: _from_task_titles(evidence.task_titles)),
    )
    for basis, run in steps:
        tags = run()
        if tags:
            return Categorisation(display_order(tags[:_MAX_INFERRED]), basis)
    return Categorisation((GENERAL,), "none")


def resolve_benchmark_tags(
    display_name: str,
    key: str,
    parent_tags: list[str] | None = None,
) -> list[str]:
    """Tags from a node's own names alone, inheriting `parent_tags` when the
    names have no curated entry."""
    parent = (Categorisation(tuple(parent_tags), "parent")
              if parent_tags else None)
    return list(categorise(Evidence(names=(display_name, key)), parent).tags)


# ---------------------------------------------------------------------------
# Stage J: one row per benchmark, read by every view, aggregate and sidecar.
# ---------------------------------------------------------------------------

BENCHMARK_CATEGORIES_TABLE = "benchmark_categories"


def _subject(row: tuple) -> Subject:
    from eval_card_backend.canonicalise.board_categories import page_url

    (benchmark_id, _, _, display_name, registry_name, slugs, metrics,
     _, overview, goal, task_titles) = row
    return Subject(
        benchmark_id,
        display_name or registry_name or benchmark_id,
        page=page_url(benchmark_id),
        description=" ".join(t for t in (overview, goal) if t),
        tasks=tuple(task_titles or ()),
        sources=tuple(slugs or ()),
        metrics=tuple(metrics or ()),
    )


def build_benchmark_categories(con, classifier: Classifier | None = None) -> None:
    """Materialise `benchmark_categories(benchmark_id, derived_tags,
    tags_basis, primary_category)` for every benchmark in the `benchmarks`
    dim, slices after their parents. `derived_tags` is a JSON string list,
    the form the views publish. `classifier` is asked about the benchmarks
    nothing else categorises."""
    rows = con.execute(
        """
        WITH dim AS (
            SELECT
                b.benchmark_id,
                bool_or(b.is_slice)                         AS is_slice,
                min(b.parent_benchmark_id)                  AS parent_benchmark_id,
                min(b.display_name)                         AS display_name,
                min(b.benchmark_display_name)               AS registry_display_name,
                list(DISTINCT b.composite_slug ORDER BY b.composite_slug)
                                                            AS source_slugs,
                -- the card is one per benchmark; any composite's copy
                arg_min(list_concat(COALESCE(b.domains, []), COALESCE(b.tasks, [])),
                        b.composite_slug)                   AS domains,
                arg_min(b.overview, b.composite_slug)       AS overview,
                arg_min(b.goal, b.composite_slug)           AS goal
            FROM benchmarks b
            WHERE b.benchmark_id IS NOT NULL
            GROUP BY b.benchmark_id
        ),
        metric_names AS (
            -- Every metric the benchmark is scored on, widest first.
            SELECT benchmark_id,
                   list(metric_name ORDER BY models DESC, metric_name) AS metrics
            FROM (
                SELECT fr.benchmark_key AS benchmark_id,
                       COALESCE(cmet.display_name, fr.metric_base_key) AS metric_name,
                       count(DISTINCT fr.model_key) AS models
                FROM fact_results fr
                LEFT JOIN canonical_metrics cmet ON cmet.id = fr.metric_base_key
                WHERE fr.benchmark_key IS NOT NULL AND fr.metric_base_key IS NOT NULL
                GROUP BY 1, 2
            )
            GROUP BY 1
        ),
        task_titles AS (
            SELECT benchmark_key AS benchmark_id,
                   list(DISTINCT slice_name ORDER BY slice_name) AS task_titles
            FROM fact_results
            WHERE is_part AND slice_name IS NOT NULL
            GROUP BY 1
        )
        SELECT d.benchmark_id, d.is_slice, d.parent_benchmark_id, d.display_name,
               d.registry_display_name, d.source_slugs, mn.metrics, d.domains,
               d.overview, d.goal, tt.task_titles
        FROM dim d
        LEFT JOIN metric_names mn USING (benchmark_id)
        LEFT JOIN task_titles tt USING (benchmark_id)
        ORDER BY d.benchmark_id
        """
    ).fetchall()

    pending = {r[0]: r for r in rows}
    # Stage C writes this table; a connection built for Stage J alone lacks it.
    con.execute("CREATE TABLE IF NOT EXISTS board_categories "
                "(benchmark_id VARCHAR, category VARCHAR, hidden BOOLEAN)")
    by_model = dict(con.execute(
        "SELECT benchmark_id, category FROM board_categories WHERE category <> ?",
        [UNCLEAR]).fetchall())
    decided: dict[str, Categorisation] = {}

    def decide(benchmark_id: str, chain: frozenset[str] = frozenset()) -> Categorisation:
        if benchmark_id in decided:
            return decided[benchmark_id]
        (_, is_slice, parent_id, display_name, registry_name, slugs, metrics,
         domains, overview, goal, task_titles) = pending[benchmark_id]
        parent = None
        if (is_slice and parent_id and parent_id != benchmark_id
                and parent_id in pending and parent_id not in chain):
            parent = decide(parent_id, chain | {benchmark_id})
        result = categorise(
            Evidence(
                names=(benchmark_id, registry_name, display_name),
                source_slugs=tuple(slugs or ()),
                metrics=tuple(metrics or ()),
                domains=tuple(domains or ()),
                datasets=(display_name,),
                prose=(overview, goal),
                task_titles=tuple(task_titles or ()),
            ),
            parent,
            by_model.get(benchmark_id),
        )
        decided[benchmark_id] = result
        return result

    undecided = [b for b in pending if decide(b).basis == "none"]
    if classifier is not None and undecided:
        chosen = classifier.verdicts([_subject(pending[b]) for b in undecided])
        by_model.update({b: c for b, c in chosen.items() if c != UNCLEAR})
        # Slices take their parents' tags, so all are decided again.
        decided.clear()

    out = []
    for benchmark_id in pending:
        result = decide(benchmark_id)
        out.append((benchmark_id, json.dumps(list(result.tags)),
                    result.basis, result.primary))

    con.execute(
        f"""
        CREATE OR REPLACE TABLE {BENCHMARK_CATEGORIES_TABLE} (
            benchmark_id VARCHAR, derived_tags VARCHAR,
            tags_basis VARCHAR, primary_category VARCHAR
        )
        """
    )
    if out:
        con.executemany(
            f"INSERT INTO {BENCHMARK_CATEGORIES_TABLE} VALUES (?, ?, ?, ?)", out)


def benchmark_tags_by_id(con) -> dict[str, list[str]]:
    return {
        bid: json.loads(tags)
        for bid, tags in con.execute(
            f"SELECT benchmark_id, derived_tags FROM {BENCHMARK_CATEGORIES_TABLE}"
        ).fetchall()
    }


def decorate_hierarchy_tags(
    families: list[dict],
    by_benchmark: dict[str, list[str]],
    node_benchmark_ids: dict[int, str] | None = None,
) -> None:
    """Attach derivedTags to every hierarchy node.

    A benchmark node carries its benchmark's published tags, found by the
    id `node_benchmark_ids` recorded for the node (keyed by `id(node)`), else
    by its `benchmark_id` or `key`; a sub-score
    slice whose key is a benchmark that benchmark's published tags, else its
    own curated entry, else the benchmark's tags; a composite the
    union of its benchmarks; a family the union of everything under it.
    """
    for fam in families:
        family_tags: set[str] = set()

        for layout in ("standalone_benchmarks", "benchmarks"):
            for bench in fam.get(layout) or []:
                _decorate_benchmark(bench, by_benchmark, node_benchmark_ids or {})
                family_tags.update(bench.get("derivedTags") or [])

        for comp in fam.get("composites") or []:
            comp_tags: set[str] = set()
            for bench in comp.get("benchmarks") or []:
                _decorate_benchmark(bench, by_benchmark, node_benchmark_ids or {})
                comp_tags.update(bench.get("derivedTags") or [])
            comp["derivedTags"] = sorted(comp_tags)
            family_tags.update(comp_tags)

        fam["derivedTags"] = sorted(family_tags)


def _decorate_benchmark(
    bench: dict, by_benchmark: dict[str, list[str]], node_benchmark_ids: dict[int, str],
) -> None:
    benchmark_id = (node_benchmark_ids.get(id(bench)) or bench.get("benchmark_id")
                    or bench.get("key") or "")
    bench_tags = by_benchmark.get(benchmark_id)
    if bench_tags is None:
        # Only a hierarchy built without Stage J's table (unit tests) gets here.
        bench_tags = list(categorise(Evidence(
            names=(benchmark_id, bench.get("display_name")))).tags)
    bench["derivedTags"] = bench_tags

    for sl in bench.get("slices") or []:
        # A slice that is itself a benchmark carries that benchmark's tags.
        if sl.get("key") in by_benchmark:
            sl["derivedTags"] = by_benchmark[sl["key"]]
            continue
        sl["derivedTags"] = resolve_benchmark_tags(
            sl.get("display_name") or "",
            sl.get("key") or "",
            parent_tags=bench_tags,
        )
