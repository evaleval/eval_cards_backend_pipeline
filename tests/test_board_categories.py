"""Community Kaggle boards in a full build: the model's category is used, and
only a board that nothing describes is hidden."""
from __future__ import annotations

import json

from eval_card_backend.canonicalise.kaggle_boards import PUBLISHER_ACCOUNTS
from eval_card_backend.sources import benchmark_classifier
from tests.test_kaggle_boards import _build, _record


def _verdicts(tmp_path, monkeypatch, **categories):
    seed = tmp_path / "verdicts.json"
    seed.write_text(json.dumps({"verdicts": {
        f"kaggle {key.replace('__', ' ')}": {"category": category, "text": "x"}
        for key, category in categories.items()}}))
    monkeypatch.setattr(benchmark_classifier, "SEED_PATH", seed)


def _board(owner, slug, title, task="T"):
    return _record(owner, slug, title, [("", "(Overall)", 0.5), ("t", task, 1.0)])


def test_only_a_board_nothing_describes_is_hidden(tmp_path, monkeypatch):
    publisher = sorted(PUBLISHER_ACCOUNTS)[0]
    _verdicts(tmp_path, monkeypatch, a__blank="unclear", b__ruled="unclear",
              c__hand="unclear", **{f"{publisher}__blank": "unclear"})
    query = _build(
        tmp_path, monkeypatch,
        _board("a", "blank", "Zzq"),
        _board("b", "ruled", "Chess Zzq"),       # the name rules know chess
        _board("c", "hand", "MGSM"),             # hand-set category
        _board("d", "unasked", "Zzq"),           # no verdict yet
        _board(publisher, "blank", "Zzq"))
    shown = {r[0] for r in query("SELECT benchmark_id FROM {evals_view}")}
    assert shown == {"kaggle b ruled", "kaggle c hand", "kaggle d unasked",
                     f"kaggle {publisher} blank"}
    assert query("SELECT count(*) FROM {fact_results} "
                 "WHERE benchmark_key = 'kaggle a blank'") == [(0,)]
    meta = next((tmp_path / "warehouse").rglob("snapshot_meta.json"))
    assert json.loads(meta.read_text())["hidden_boards"] == ["kaggle a blank"]


def test_the_models_category_comes_first_except_over_hand_set_and_arenas(
    tmp_path, monkeypatch
):
    _verdicts(tmp_path, monkeypatch, a__one="law", b__two="safety", c__three="law",
              d__four="law")
    query = _build(
        tmp_path, monkeypatch,
        _board("a", "one", "Zzq"),
        _board("b", "two", "Agentic Chess"),
        _board("c", "three", "MGSM"),
        _board("d", "four", "Zzq Arena"))
    got = {r[0]: (json.loads(r[1]), r[2]) for r in query(
        "SELECT benchmark_id, derived_tags, tags_basis FROM {evals_view}")}
    assert got["kaggle a one"] == (["law"], "model")
    assert got["kaggle b two"] == (["safety", "agentic"], "model")
    assert got["kaggle c three"][1] == "curated"
    assert got["kaggle d four"] == (["arena"], "name")
