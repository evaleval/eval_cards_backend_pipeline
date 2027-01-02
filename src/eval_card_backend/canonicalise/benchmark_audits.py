"""Which published benchmarks each independent review covers.

Small revisions of a benchmark move its scores and fix its defects, so a
review is shown only on the version it examined. A review covers a benchmark
when its title, version included, is the benchmark's id or name. The table
`registry/benchmark_audit_matches.json` adds the ones written another way
("Terminal-Bench 4.0.0"), and the ids with no version where the snapshot has
no separate entry for the version reviewed.

A community Kaggle board named after a benchmark is usually someone's copy of
it, not what was reviewed, so its name never matches; the table can list one.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from eval_card_backend.canonicalise.kaggle_boards import PUBLISHER_ACCOUNTS
from eval_card_backend.sources.benchmark_audits import SOURCES

log = logging.getLogger(__name__)

MATCHES_PATH = (
    Path(__file__).resolve().parent.parent / "registry" / "benchmark_audit_matches.json")


def _key(text: str) -> str:
    """Case, punctuation and the "v" of a version aside: "DeepSWE v1.1" and
    "deepswe-1.1" are both "deepswe 1 1"."""
    words = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return re.sub(r"\bv ?(?=\d)", "", words).strip()


def _names(benchmark_id: str, display_name: str | None) -> set[str]:
    """What the benchmark is called, or nothing for a community Kaggle board."""
    source, _, rest = benchmark_id.partition(" ")
    if source == "kaggle":
        owner, _, rest = rest.partition(" ")
        if owner not in PUBLISHER_ACCOUNTS:
            return set()
    elif source != "epoch-ai":
        rest = benchmark_id
    return {_key(n) for n in (rest, display_name) if n}


def match_reviews(
    reviews: dict[str, list[dict]], benchmarks: list[tuple[str, str | None]],
    matches: list[dict],
) -> list[dict]:
    """Each review with the ids of the `benchmarks` (id, display name) it
    covers. A `matches` entry with a `reviewed` date holds only for the review
    of that date: its title has no version, so a later review may be of
    another one."""
    by_name: dict[str, set[str]] = {}
    for benchmark_id, display_name in benchmarks:
        for name in _names(benchmark_id, display_name):
            by_name.setdefault(name, set()).add(benchmark_id)
    known = {benchmark_id for benchmark_id, _ in benchmarks}

    out = []
    for source in SOURCES:
        for review in reviews.get(source, []):
            covered = set(by_name.get(_key(review["title"]), ()))
            for entry in matches:
                if (entry["source"], entry["title"]) == (source, review["title"]) and \
                        entry.get("reviewed", review["reviewed"]) == review["reviewed"]:
                    covered |= known & set(entry["benchmarks"])
            out.append({"source": source, **review, "benchmarks": sorted(covered)})
    return out


def write_benchmark_audits(
    con, out_dir: Path, snapshot_meta: dict, reviews: dict[str, list[dict]],
) -> Path:
    benchmarks = con.execute(
        "SELECT benchmark_id, any_value(canonical_display_name ORDER BY evaluation_id) "
        "FROM evals_view WHERE benchmark_id IS NOT NULL GROUP BY 1 ORDER BY 1").fetchall()
    matches = json.loads(MATCHES_PATH.read_text(encoding="utf-8"))["matches"]
    audits = match_reviews(reviews, benchmarks, matches)
    unmatched = [f"{a['source']}: {a['title']}" for a in audits if not a["benchmarks"]]
    log.info("benchmark audits: %d of %d reviews cover a published benchmark; not matched: %s",
             len(audits) - len(unmatched), len(audits), "; ".join(unmatched) or "none")
    path = out_dir / "benchmark_audits.json"
    path.write_text(json.dumps({
        "generated_at": snapshot_meta["snapshot_id"],
        "sources": SOURCES,
        "audits": audits,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
