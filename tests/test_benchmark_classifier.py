"""Asking a language model for a benchmark's category: when it is asked, and
that a failure never turns into a category."""
from __future__ import annotations

import json

import pytest

from eval_card_backend.sources import benchmark_classifier
from eval_card_backend.sources.benchmark_classifier import (
    Classifier, Refused, Subject, parse_answer,
)


@pytest.fixture(autouse=True)
def _no_seed(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark_classifier, "SEED_PATH", tmp_path / "seed.json")


def _classifier(tmp_path, answers, pages=None, **kwargs):
    """A classifier whose model gives `answers` in turn, and the texts asked."""
    asked: list[str] = []

    def model(text, token):
        asked.append(text)
        answer = answers[len(asked) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return Classifier(cache_path=tmp_path / "cache.json", ask=True, model=model,
                      fetch=(pages or {}).get, **kwargs), asked


def test_a_benchmark_is_asked_about_once_across_builds(tmp_path):
    subject = Subject("b", "B")
    first, asked = _classifier(tmp_path, ["law"])
    assert first.verdicts([subject]) == {"b": "law"}
    assert len(asked) == 1
    later, asked = _classifier(tmp_path, [])
    assert later.verdicts([subject._replace(tasks=("new",))]) == {"b": "law"}
    assert asked == []


def test_an_unclear_board_is_asked_again_only_when_its_page_changes(tmp_path):
    board = Subject("kaggle o s", "S", page="url")
    first, _ = _classifier(tmp_path, ["unclear"], {"url": "test"})
    assert first.verdicts([board]) == {"kaggle o s": "unclear"}
    same, asked = _classifier(tmp_path, [], {"url": "test"})
    assert same.verdicts([board]) == {"kaggle o s": "unclear"}
    assert asked == []
    edited, _ = _classifier(tmp_path, ["law"], {"url": "Reading contracts"})
    assert edited.verdicts([board]) == {"kaggle o s": "law"}


def test_an_unreadable_page_or_a_failed_answer_is_not_a_verdict(tmp_path):
    gone, asked = _classifier(tmp_path, [], {})
    assert gone.verdicts([Subject("kaggle o s", "S", page="url")]) == {}
    assert asked == []
    failing, _ = _classifier(tmp_path, [None])
    assert failing.verdicts([Subject("b", "B")]) == {}
    retry, _ = _classifier(tmp_path, ["law"])
    assert retry.verdicts([Subject("b", "B")]) == {"b": "law"}


def test_a_refused_token_stops_the_asking_and_keeps_saved_verdicts(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark_classifier, "_WORKERS", 1)
    _classifier(tmp_path, ["law"])[0].verdicts([Subject("a", "A")])
    refused, asked = _classifier(tmp_path, [Refused("HTTP 403")])
    subjects = [Subject(i, i) for i in ("a", "b", "c", "d")]
    assert refused.verdicts(subjects) == {"a": "law"}
    assert len(asked) == 1


def test_one_build_asks_a_bounded_number_new_ones_first(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark_classifier, "MAX_QUESTIONS", 1)
    _classifier(tmp_path, ["unclear"])[0].verdicts([Subject("a", "A")])
    capped, asked = _classifier(tmp_path, ["law"])
    assert capped.verdicts([Subject("a", "A changed"), Subject("z", "Z")]) == {
        "a": "unclear", "z": "law"}
    assert asked == ["Name: Z"]


def test_without_asking_saved_verdicts_still_apply(tmp_path):
    _classifier(tmp_path, ["law"])[0].verdicts([Subject("a", "A")])
    offline = Classifier(cache_path=tmp_path / "cache.json", fetch=None, model=None)
    assert offline.verdicts([Subject("a", "A"), Subject("b", "B")]) == {"a": "law"}


@pytest.mark.parametrize("damage", [
    "{", "[]", '{"verdicts": {"a": {"category": "nonsense", "text": "x"}}}'])
def test_a_damaged_cache_counts_as_empty(tmp_path, damage):
    (tmp_path / "cache.json").write_text(damage)
    classifier, _ = _classifier(tmp_path, ["law"])
    assert classifier.verdicts([Subject("a", "A")]) == {"a": "law"}
    assert list(json.loads((tmp_path / "cache.json").read_text())["verdicts"]) == ["a"]


@pytest.mark.parametrize("content, category", [
    ('Here: {"tests": "x", "category": "law", "second": "none"}', "law"),
    ('{"category": "general"}', None),  # not offered
    ('{"category": "law"', None),
    (None, None),
])
def test_only_an_offered_category_is_an_answer(content, category):
    assert parse_answer(content) == category
