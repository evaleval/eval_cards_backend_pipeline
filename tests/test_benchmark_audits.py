"""Independent benchmark reviews: reading the two sources, keeping the saved
reviews when one cannot be read, and matching a review to the version it covers."""
from __future__ import annotations

import html
import json

import pytest

from eval_card_backend.canonicalise.benchmark_audits import MATCHES_PATH, match_reviews
from eval_card_backend.sources import benchmark_audits as source
from tests.test_kaggle_boards import _build, _record


def _epoch_page(*entries):
    """Entries the way Epoch's page carries them, after another component."""
    listed = [[0, {k: [0, v] for k, v in e.items()}] for e in entries]
    def island(props):
        return f'<astro-island uid="1" props="{html.escape(json.dumps(props))}" ssr></astro-island>'
    return island({"items": [1, [[0, "nav"]]]}) + island({"reviews": [1, listed]})


EPOCH = {"slug": "b-2", "url": "/benchmarks/b-2/review", "title": "B’s “2” & more",
         "verdict": "flawed", "date": "2026-10-18T00:00:00.000Z"}
OBR = {"slug": "b", "name": "B", "verdict": "Verified", "reviewed": "Sept. 4, 2026",
       "defects": 0, "inspected": 24, "unit": "tasks", "summary": "Fine."}


def test_epoch_reviews_are_read_from_the_page():
    [flawed, listed_only] = source.parse_epoch(_epoch_page(
        EPOCH, {**EPOCH, "slug": "c", "url": "", "verdict": "not-enough-info"}))
    assert (flawed["title"], flawed["verdict"], flawed["reviewed"], flawed["url"]) == (
        "B’s “2” & more", "flawed", "2026-10-18", "https://epoch.ai/benchmarks/b-2/review")
    assert listed_only["verdict"] == "not_enough_info"
    assert listed_only["url"] == "https://epoch.ai/benchmarks/reviews"


def test_a_link_off_the_reviewers_site_is_not_published():
    [review] = source.parse_epoch(_epoch_page({**EPOCH, "url": "javascript:alert(1)"}))
    assert review["url"] == "https://epoch.ai/benchmarks/reviews"
    assert source.parse_open_benchmark_review(json.dumps([{**OBR, "slug": "../x"}])) == []


@pytest.mark.parametrize("written, iso", [
    ("Nov. 4, 2026", "2026-11-04"), ("May 31, 2026", "2026-05-31"),
    ("Sept. 4, 2026", "2026-09-04"), ("December 14, 2026", "2026-12-14")])
def test_open_benchmark_review_dates(written, iso):
    [review] = source.parse_open_benchmark_review(json.dumps([{**OBR, "reviewed": written}]))
    assert review["reviewed"] == iso


@pytest.mark.parametrize("bad", [
    {"verdict": "Pending"}, {"reviewed": "2026"}, {"reviewed": "Feb. 30, 2026"},
    {"name": ""}, {"verdict": None}])
def test_an_unreadable_review_is_skipped_and_the_others_kept(bad):
    got = source.parse_open_benchmark_review(json.dumps([{**OBR, "slug": "x", **bad}, OBR]))
    assert [r["slug"] for r in got] == ["b"]


def _fetch(pages):
    def fetch(url):
        page = pages["epoch" if "epoch.ai" in url else "obr"]
        if isinstance(page, Exception):
            raise page
        return page
    return fetch


@pytest.mark.parametrize("broken", [OSError("down"), "<html>redesigned</html>"])
def test_a_source_that_cannot_be_read_keeps_its_last_reviews(tmp_path, monkeypatch, broken):
    monkeypatch.setattr(source, "SEED_PATH", tmp_path / "none.json")
    cache = tmp_path / "cache.json"
    source.load_reviews(cache, refresh=True, fetch=_fetch(
        {"epoch": _epoch_page(EPOCH), "obr": json.dumps([OBR])}))
    changed = json.dumps([{**OBR, "verdict": "Flawed"}])
    for refresh in (True, False):
        got = source.load_reviews(
            cache, refresh=refresh, fetch=_fetch({"epoch": broken, "obr": changed}))
        assert [r["slug"] for r in got["epoch"]] == ["b-2"]
        assert got["open_benchmark_review"][0]["verdict"] == "flawed"


def test_a_withdrawn_review_goes(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "SEED_PATH", tmp_path / "none.json")
    pages = {"epoch": _epoch_page(EPOCH, {**EPOCH, "slug": "c"}), "obr": json.dumps([OBR])}
    source.load_reviews(tmp_path / "c.json", refresh=True, fetch=_fetch(pages))
    pages["epoch"] = _epoch_page(EPOCH)
    got = source.load_reviews(tmp_path / "c.json", refresh=True, fetch=_fetch(pages))
    assert [r["slug"] for r in got["epoch"]] == ["b-2"]


def _covered(title, benchmarks, matches=(), reviewed="2026-01-01"):
    [audit] = match_reviews(
        {"epoch": [{"title": title, "reviewed": reviewed}]},
        [b if isinstance(b, tuple) else (b, b) for b in benchmarks], list(matches))
    return audit["benchmarks"]


def test_a_review_covers_only_the_version_it_names():
    ids = ["deepswe", "deepswe-1.0", "deepswe-1.1", "deepswe-1.1.2", "epoch-ai deepswe-v1-1"]
    assert _covered("DeepSWE v1.1", ids) == ["deepswe-1.1", "epoch-ai deepswe-v1-1"]
    assert _covered("DeepSWE", ids) == ["deepswe"]


def test_a_community_copy_of_a_benchmark_is_not_what_was_reviewed():
    assert _covered("GPQA Diamond", [
        ("kaggle someone gpqa-diamond", "GPQA Diamond"),
        ("kaggle kaggle gpqa-d", "GPQA Diamond")]) == ["kaggle kaggle gpqa-d"]


def test_a_table_entry_adds_published_ids_and_ends_with_the_review_it_was_made_for():
    entry = {"source": "epoch", "title": "X", "reviewed": "2026-01-01",
             "benchmarks": ["x-v1", "gone"]}
    assert _covered("X", ["x", "x-v1"], [entry]) == ["x", "x-v1"]
    assert _covered("X", ["x", "x-v1"], [entry], reviewed="2026-02-01") == ["x"]
    assert _covered("X", ["x-v1"], [{**entry, "source": "open_benchmark_review"}]) == []


def test_every_table_entry_names_a_saved_review():
    """A mistyped title would silently match nothing."""
    saved = {(s, r["title"]) for s, rs in source.load_reviews().items() for r in rs}
    for entry in json.loads(MATCHES_PATH.read_text())["matches"]:
        assert (entry["source"], entry["title"]) in saved


def test_the_build_publishes_the_saved_reviews(tmp_path, monkeypatch):
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"epoch": source.parse_epoch(
        _epoch_page({**EPOCH, "title": "Chess Zzq"}))}))
    monkeypatch.setattr(source, "SEED_PATH", seed)
    _build(tmp_path, monkeypatch,
           _record("kaggle", "chess-zzq", "Chess Zzq", [("", "(Overall)", 0.5)]))
    [path] = (tmp_path / "warehouse").rglob("benchmark_audits.json")
    published = json.loads(path.read_text())
    assert published["sources"]["epoch"]["name"] == "Epoch AI"
    assert [(a["slug"], a["benchmarks"]) for a in published["audits"]] == [
        ("b-2", ["kaggle kaggle chess-zzq"])]
