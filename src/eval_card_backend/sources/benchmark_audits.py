"""Independent reviews of benchmarks, from the groups that publish them.

Two sources, which use the same rubric and verdicts:

  epoch                  https://epoch.ai/benchmarks/reviews. No data file is
                         published; the reviews are read from the properties
                         of the list component in the page. CC BY.
  open_benchmark_review  https://openbenchmarkreview.org, from the JSON file
                         its site is built from.

Both are read on every published build. A source that cannot be read, or whose
format has changed so that no review is found, keeps the reviews saved from the
last build that could read it: a failure never removes or reverts a verdict.
"""
from __future__ import annotations

import html
import json
import logging
import re
import time
import urllib.request
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path

log = logging.getLogger(__name__)

SEED_PATH = Path(__file__).resolve().parent.parent / "registry" / "benchmark_audits.json"

VERDICTS = ("verified", "flawed", "not_enough_info")

_EPOCH = "https://epoch.ai"
_OBR = "https://openbenchmarkreview.org"
_OBR_DATA = ("https://raw.githubusercontent.com/Open-Benchmark-Review/website/"
             "main/content/benchmarks.json")

SOURCES: dict[str, dict[str, str]] = {
    "epoch": {"name": "Epoch AI", "url": f"{_EPOCH}/benchmarks/reviews"},
    "open_benchmark_review": {
        "name": "Open Benchmark Review", "url": f"{_OBR}/benchmarks/index.html"},
}


def _review(**fields) -> dict:
    """One review in the published shape. Raises ValueError on a field a
    reader could not show correctly."""
    if fields["verdict"] not in VERDICTS:
        raise ValueError(f"unknown verdict {fields['verdict']!r}")
    for key in ("slug", "title"):
        if not isinstance(fields[key], str) or not fields[key].strip():
            raise ValueError(f"no {key}")
    return {"summary": None, "defects": None, "inspected": None, "unit": None, **fields}


def _each(entries: list, read: Callable[[dict], dict]) -> list[dict]:
    reviews = []
    for entry in entries:
        try:
            reviews.append(read(entry))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            log.warning("benchmark audits: skipped an unreadable review (%s): %.120s",
                        exc, entry)
    return sorted(reviews, key=lambda r: r["slug"])


# -- Epoch AI ----------------------------------------------------------------


def _astro(value):
    """Decode Astro's serialised properties: [0, value] and [1, [items]]."""
    if isinstance(value, list):
        kind, *rest = value
        if not rest:
            return None
        if kind == 1:
            return [_astro(v) for v in rest[0]]
        value = rest[0]
    if isinstance(value, dict):
        return {k: _astro(v) for k, v in value.items()}
    return value


def parse_epoch(page: str) -> list[dict]:
    for props in re.findall(r'<astro-island[^>]*\sprops="([^"]*)"', page):
        try:
            decoded = _astro(json.loads(html.unescape(props)))
        except (ValueError, TypeError):
            continue
        entries = decoded.get("reviews") if isinstance(decoded, dict) else None
        if isinstance(entries, list) and entries:
            return _each(entries, _read_epoch)
    return []


def _read_epoch(entry: dict) -> dict:
    path = entry.get("url") or ""
    return _review(
        slug=entry["slug"],
        title=entry["title"],
        verdict=entry["verdict"].replace("-", "_"),
        reviewed=date.fromisoformat(entry["date"][:10]).isoformat(),
        # A benchmark without enough information often has no page of its own.
        url=_EPOCH + path if path.startswith("/benchmarks/") else SOURCES["epoch"]["url"],
    )


# -- Open Benchmark Review ---------------------------------------------------


def parse_open_benchmark_review(text: str) -> list[dict]:
    entries = json.loads(text)
    return _each(entries, _read_obr) if isinstance(entries, list) else []


def _read_obr(entry: dict) -> dict:
    slug = entry["slug"]
    if not re.fullmatch(r"[\w.-]+", slug):
        raise ValueError("slug is not a page name")
    month, day, year = re.fullmatch(
        r"([A-Za-z]{3})[a-z]*\.? (\d{1,2}), (\d{4})", entry["reviewed"]).groups()
    counts = {k: v if type(v := entry.get(k)) is int and v >= 0 else None
              for k in ("defects", "inspected")}
    return _review(
        slug=slug,
        title=entry["name"],
        verdict=re.sub(r"[\s-]+", "_", entry["verdict"].strip().lower()),
        reviewed=datetime.strptime(f"{month} {day} {year}", "%b %d %Y").date().isoformat(),
        url=f"{_OBR}/benchmarks/{slug}.html",
        summary=entry.get("summary") or None,
        unit=entry.get("unit") or None,
        **counts,
    )


_READERS: dict[str, tuple[str, Callable[[str], list[dict]]]] = {
    "epoch": (SOURCES["epoch"]["url"], parse_epoch),
    "open_benchmark_review": (_OBR_DATA, parse_open_benchmark_review),
}


# -- reading and saving ------------------------------------------------------


def fetch_text(url: str) -> str:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read().decode("utf-8")
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def _saved(path: Path) -> dict[str, list[dict]]:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def load_reviews(
    cache_path: Path | None = None, *, refresh: bool = False,
    fetch: Callable[[str], str] = fetch_text,
) -> dict[str, list[dict]]:
    """Source key -> its reviews. `refresh` reads the sources; without it, and
    for a source that cannot be read, the saved reviews are returned."""
    reviews = _saved(SEED_PATH)
    if cache_path is not None:
        reviews.update(_saved(cache_path))
    if not refresh:
        return reviews
    for source, (url, parse) in _READERS.items():
        try:
            found = parse(fetch(url))
            if not found:
                raise ValueError("no review found; has the format changed?")
        except (OSError, ValueError) as exc:
            log.warning("benchmark audits: %s not read (%s); keeping the %d saved reviews",
                        source, exc, len(reviews.get(source, [])))
            continue
        log.info("benchmark audits: %d reviews from %s%s", len(found), source,
                 "" if found == reviews.get(source) else " (changed)")
        reviews[source] = found
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(reviews, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    return reviews
