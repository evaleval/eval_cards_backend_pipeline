"""Ask a hosted language model which category a benchmark belongs to.

It is asked about community Kaggle boards, whose names rarely say what they
test but whose pages have a description (`canonicalise.board_categories`), and
about any other benchmark the rules leave without a category
(`canonicalise.evalcard_tags`). It reads the text in `describe` and answers
with one category, or `unclear` when the text does not say what is tested. It
runs on Hugging Face Inference Providers, billed to `BILL_TO`.

Every answer is kept: the seed file in `registry/` holds the benchmarks
answered so far, and the cache file the ones answered since, so a benchmark is
asked about once. The exception is one answered `unclear`: its text is put
together again each time, and it is asked about again only when that has
changed. A build with nothing new makes no model call.

A failure never decides anything. An unreachable page, a refused request or an
answer outside the vocabulary leaves the benchmark without a verdict, and the
next build tries again.
"""
from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

log = logging.getLogger(__name__)

_REGISTRY = Path(__file__).resolve().parent.parent / "registry"
SEED_PATH = _REGISTRY / "benchmark_categories.json"
PROMPT = (_REGISTRY / "benchmark_category_prompt.md").read_text(encoding="utf-8")

UNCLEAR = "unclear"
CATEGORIES: tuple[str, ...] = tuple(re.findall(r"^- (\w+): ", PROMPT, re.M))

MODEL = "Qwen/Qwen4-35B-A3B:dekallm"
BILL_TO = "evaleval"
_ROUTER = "https://router.huggingface.co/v1/chat/completions"

# A bound on what one build can spend; the rest wait for the next build.
MAX_QUESTIONS = 300
_WORKERS = 6
_ATTEMPTS = 3
_MAX_DESCRIPTION = 600
_MAX_TASKS = 12
_MAX_TASK_TITLE = 80
_MAX_LISTED = 5

_SCHEMA = {
    "type": "object",
    "properties": {
        "tests": {"type": "string"},
        "category": {"type": "string", "enum": [*CATEGORIES, UNCLEAR]},
        "second": {"type": "string", "enum": [*CATEGORIES, "none"]},
    },
    "required": ["tests", "category", "second"],
    "additionalProperties": False,
}


class Subject(NamedTuple):
    """One benchmark to categorise."""

    benchmark_id: str
    name: str
    # Its Kaggle page, read for the description.
    page: str | None = None
    description: str = ""
    tasks: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    metrics: tuple[str, ...] = ()


class Refused(Exception):
    """The service turned the request away (token, credit, model): every other
    request would be turned away too."""


def describe(subject: Subject) -> str:
    """The text the model reads."""
    lines = [f"Name: {subject.name}"]
    if subject.description:
        lines.append(f"Description: {subject.description[:_MAX_DESCRIPTION]}")
    if subject.tasks:
        lines.append("Tasks: " + "; ".join(
            t[:_MAX_TASK_TITLE] for t in subject.tasks[:_MAX_TASKS]))
    if subject.sources:
        lines.append("Reported by: " + ", ".join(subject.sources[:_MAX_LISTED]))
    if subject.metrics:
        lines.append("Metrics: " + ", ".join(subject.metrics[:_MAX_LISTED]))
    return "\n".join(lines)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def fetch_description(url: str) -> str | None:
    """The description on a Kaggle page; None when it can't be read."""
    for attempt in range(_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                page = response.read().decode("utf-8", "replace")
            found = re.search(r'<meta name="description" content="([^"]*)"', page)
            return html.unescape(found.group(1)) if found else None
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
        except (OSError, ValueError):
            pass
        time.sleep(2 * (attempt + 1))
    return None


def ask_model(text: str, hf_token: str | None) -> str | None:
    """The model's category for `text`; None when it gave no usable answer."""
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": PROMPT},
                     {"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 1500,
        "reasoning_effort": "low",
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "category", "strict": True, "schema": _SCHEMA}},
    }).encode()
    for attempt in range(_ATTEMPTS):
        request = urllib.request.Request(_ROUTER, body, {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {hf_token}",
            "X-HF-Bill-To": BILL_TO,
        })
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                answer = json.load(response)
            return parse_answer(answer["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 401, 402, 403, 404, 422):
                raise Refused(f"HTTP {exc.code}") from exc
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            pass
        time.sleep(2 * (attempt + 1))
    return None


def parse_answer(content: str | None) -> str | None:
    """The category in the model's reply, which may wrap the JSON in prose."""
    found = re.search(r"\{.*\}", content or "", re.S)
    if not found:
        return None
    try:
        category = json.loads(found.group(0)).get("category")
    except ValueError:
        return None
    return category if category in (*CATEGORIES, UNCLEAR) else None


def _read(path: Path | None) -> dict[str, dict]:
    """Saved verdicts; an unreadable file counts as none saved."""
    if path is None or not path.exists():
        return {}
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))["verdicts"]
        return {k: v for k, v in saved.items()
                if v["category"] in (*CATEGORIES, UNCLEAR) and v["text"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        log.warning("benchmark classifier: could not read %s; ignoring it", path)
        return {}


@dataclass
class Classifier:
    """With `ask` off only saved verdicts are used, and nothing reaches the
    network."""

    cache_path: Path | None = None
    ask: bool = False
    hf_token: str | None = None
    fetch: Callable[[str], str | None] = fetch_description
    model: Callable[[str, str | None], str | None] = ask_model

    def verdicts(self, subjects: list[Subject]) -> dict[str, str]:
        """`{benchmark_id: category}` for the subjects with a verdict."""
        answered_since = _read(self.cache_path)
        saved = {**_read(SEED_PATH), **answered_since}
        if self.ask:
            undecided = sorted(
                (s for s in subjects
                 if saved.get(s.benchmark_id, {}).get("category", UNCLEAR) == UNCLEAR),
                # New ones first, so a pile of unclear ones can't crowd them out.
                key=lambda s: (s.benchmark_id in saved, s.benchmark_id))
            new = self._answers(undecided, saved)
            if new:
                saved.update(new)
                self._write({**answered_since, **new})
        return {s.benchmark_id: saved[s.benchmark_id]["category"]
                for s in subjects if s.benchmark_id in saved}

    def _text(self, subject: Subject) -> str | None:
        if subject.page is not None:
            description = self.fetch(subject.page)
            if description is None:
                return None
            subject = subject._replace(description=description)
        return describe(subject)

    def _answers(self, subjects: list[Subject], saved: dict[str, dict]) -> dict[str, dict]:
        if not subjects:
            return {}
        refused: list[str] = []

        def answer(item: tuple[str, str]) -> str | None:
            if refused:
                return None
            try:
                return self.model(item[1], self.hf_token)
            except Refused as exc:
                refused.append(str(exc))
                return None

        with ThreadPoolExecutor(_WORKERS) as pool:
            todo = [
                (s.benchmark_id, text)
                for s, text in zip(subjects, pool.map(self._text, subjects))
                if text is not None
                and saved.get(s.benchmark_id, {}).get("text") != _digest(text)
            ]
            if len(todo) > MAX_QUESTIONS:
                log.warning("benchmark classifier: %d to ask about; asking %d now",
                            len(todo), MAX_QUESTIONS)
                todo = todo[:MAX_QUESTIONS]
            answers = list(pool.map(answer, todo))
        if refused:
            log.warning("benchmark classifier: the service refused the request "
                        "(%s); the unanswered keep what the rules say", refused[0])
        new = {
            benchmark_id: {"category": category, "text": _digest(text)}
            for (benchmark_id, text), category in zip(todo, answers)
            if category is not None
        }
        log.info("benchmark classifier: %d undecided, %d asked about, %d answered",
                 len(subjects), len(todo), len(new))
        return new

    def _write(self, answered: dict[str, dict]) -> None:
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps({"verdicts": dict(sorted(answered.items()))},
                           indent=0, ensure_ascii=False) + "\n",
                encoding="utf-8")
        except OSError:
            log.warning("benchmark classifier: could not write %s",
                        self.cache_path, exc_info=True)
