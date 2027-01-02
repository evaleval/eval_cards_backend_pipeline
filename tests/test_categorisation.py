"""Benchmark categorisation: the rules of `evalcard_tags.categorise` and the
one-table contract every view, aggregate and the hierarchy read."""
from __future__ import annotations

import json

import duckdb
import pytest

from eval_card_backend.canonicalise import evalcard_tags
from eval_card_backend.canonicalise.evalcard_tags import (
    Categorisation, Evidence, categorise, primary_category,
)
from eval_card_backend.sources import benchmark_classifier


def _names(*names: str) -> Categorisation:
    return categorise(Evidence(names=names))


def test_tables_use_only_the_vocabulary() -> None:
    """A stray spelling ("security") is silently dropped by the headline
    aggregation and rendered as an unknown pill by the frontend."""
    curated = json.loads(evalcard_tags.TAGS_PATH.read_text())
    bad = {n: t for n, t in curated.items() if not t or set(t) - evalcard_tags.VALID_TAGS}
    assert bad == {}
    rules = json.loads(evalcard_tags.RULES_PATH.read_text())
    for table in ("name_tokens", "metric_tokens"):
        assert set(rules[table]) <= evalcard_tags.VALID_TAGS, table
    assert {t for tags in rules["source_tags"].values() for t in tags} <= evalcard_tags.VALID_TAGS


def test_slugs_match_on_whole_tokens() -> None:
    """`_` separates words like any other punctuation: a slug and its
    spaced name get the same tags."""
    slug = _names("mmlu_clinical_knowledge_am")
    assert slug.tags == ("knowledge", "natural_sciences")
    assert slug.basis == "name"
    assert _names("mmlu clinical knowledge am").tags == slug.tags
    assert _names("healthbench-professional").tags == ("natural_sciences",)


def test_compound_names_must_split_completely() -> None:
    assert _names("posttrainbench").tags == ("software_engineering",)
    assert _names("AgentDojo").tags == ("agentic",)
    # "reagents" contains "agents" and "barcode" contains "code"; neither counts
    assert "agentic" not in _names("Reagents Chemistry QA").tags
    assert _names("barcodes").tags == ("general",)


def test_curated_entry_wins_and_composite_index_is_decisive(monkeypatch) -> None:
    mmlu = _names("mmlu", "MMLU")
    assert mmlu == Categorisation(("knowledge",), "curated")
    # Multi-domain composite indexes are curated under composite_index rather
    # than falling into general or a single subject.
    assert _names("vals-index", "Vals Index") == Categorisation(("composite_index",), "curated")
    assert _names("artificial-analysis-intelligence-index") == Categorisation(
        ("composite_index",), "curated"
    )
    assert _names("artificial-analysis-coding-index") == Categorisation(
        ("software_engineering", "composite_index"), "curated"
    )
    monkeypatch.setitem(evalcard_tags._LOOSE_INDEX, "xq suite", ["general"])
    assert _names("XQ Suite") == Categorisation(("general",), "curated")


def test_arenas_keep_domain_primary_and_carry_arena_tag() -> None:
    # Uncurated domain arena picks up both domain and arena via name tokens.
    vision = _names("lmarena_vision")
    assert vision.tags == ("multimodal", "arena")
    assert vision.primary == "multimodal"
    # Curated domain arena keeps domain primary + arena modifier.
    webdev = _names("lmarena_webdev", "LMArena WebDev")
    assert webdev.tags == ("software_engineering", "arena")
    assert webdev.primary == "software_engineering"
    # General text arena without a narrower domain gets primary "arena".
    text = _names("lmarena-text")
    assert text.tags == ("arena",)
    assert text.primary == "arena"


def test_curated_lookup_ignores_case_spacing_punctuation_and_trailing_groups() -> None:
    expected = _names("GPQA Diamond").tags
    assert expected != ("general",)
    assert _names("gpqa-diamond").tags == expected
    assert _names("GPQA Diamond (accuracy)").tags == expected


def test_display_order_puts_agentic_last_and_drops_general() -> None:
    assert evalcard_tags.display_order(["agentic", "general", "finance"]) == ("finance", "agentic")
    assert evalcard_tags.display_order(["general"]) == ("general",)
    assert evalcard_tags.display_order([]) == ("general",)


def test_primary_category() -> None:
    assert primary_category(("finance", "agentic")) == "finance"
    assert primary_category(("finance", "knowledge", "agentic")) == "finance"
    assert primary_category(("software_engineering", "composite_index")) == "software_engineering"
    assert primary_category(("multimodal", "arena")) == "multimodal"
    assert primary_category(("composite_index",)) == "composite_index"
    assert primary_category(("arena",)) == "arena"
    assert primary_category(("agentic",)) == "agentic"
    assert primary_category(("general",)) == "general"


def test_evidence_order_names_then_metric_then_card_then_dataset_then_prose_then_source() -> None:
    metric = categorise(Evidence(names=("xq-17",), metrics=("PSNR",), domains=("mathematics",)))
    assert metric == Categorisation(("multimodal",), "metric")
    card = categorise(Evidence(names=("xq-17",), metrics=("Accuracy",), domains=("mathematics",)))
    assert card == Categorisation(("mathematics",), "card")
    dataset = categorise(Evidence(names=("xq-17",), datasets=("chemistry set",)))
    assert dataset == Categorisation(("natural_sciences",), "dataset")
    source = categorise(Evidence(names=("xq-17",), source_slugs=("weatherbench2",)))
    assert source == Categorisation(("natural_sciences",), "source")


def test_metric_evidence_reads_every_metric() -> None:
    result = categorise(Evidence(names=("xq-17",), metrics=("Accuracy", "mIoU")))
    assert result == Categorisation(("multimodal",), "metric")


def test_prose_needs_a_word_twice() -> None:
    once = categorise(Evidence(names=("xq-17",), prose=("Unlike code benchmarks, it asks riddles.",)))
    assert once.basis == "none"
    twice = categorise(Evidence(names=("xq-17",), prose=("Code tasks.", "Write code.")))
    assert twice == Categorisation(("software_engineering",), "description")


def test_source_needs_every_source_single_subject() -> None:
    mixed = categorise(Evidence(names=("xq-17",), source_slugs=("weatherbench2", "helm-lite")))
    assert mixed.basis == "none"


def test_a_variant_takes_the_tags_of_the_suite_its_name_starts_with(monkeypatch) -> None:
    assert _names("MGSM French") == Categorisation(("mathematics",), "name")
    # the longest curated start decides, in whole words
    assert _names("GPQA Few Shot Diamond Set").tags == _names("GPQA").tags
    assert _names("MGSMx French").basis == "none"
    # "Go" and "ACE" are curated but too short to claim other names
    assert _names("Go Fish").basis == _names("Ace Pilots").basis == "none"
    # a suite curated as general says nothing about its variants
    monkeypatch.setitem(evalcard_tags._TIGHT_INDEX, "xqsuite", ["general"])
    assert _names("XQ Suite Hourly").basis == "none"
    # a subject word in the name says more than the suite it starts with
    assert _names("MGSM cybersecurity").tags == ("safety",)


def test_task_titles_need_a_majority() -> None:
    def tags(*titles):
        return categorise(Evidence(names=("xq-17",), task_titles=titles))
    assert tags("chess opening", "chess mate", "riddle") == Categorisation(
        ("logical_reasoning",), "tasks")
    assert tags("chess opening", "riddle").basis == "none"
    # one title naming a subject twice is still one title
    assert tags("python code", "riddle", "poem").basis == "none"
    # finding errors is not computer vision
    assert tags("error_detection", "premise error detection").basis == "none"
    assert categorise(Evidence(names=("xq-17",), source_slugs=("weatherbench2",),
                               task_titles=("chess",))).basis == "source"


def test_parent_tags_come_before_own_inference() -> None:
    parent = Categorisation(("finance", "agentic"), "curated")
    child = categorise(Evidence(names=("finance agent v1 adjustments",)), parent)
    assert child == Categorisation(("finance", "agentic"), "parent")
    # an own curated entry still wins
    assert categorise(Evidence(names=("MMLU",)), parent).basis == "curated"


def _con_with_dims() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE benchmarks AS SELECT * FROM (VALUES
            ('src-a', 'xq-17', 'XQ 17', 'xq-17', FALSE, NULL, NULL::VARCHAR[], NULL::VARCHAR[], NULL, NULL),
            ('src-b', 'xq-17', 'XQ 17', 'xq-17', FALSE, NULL, NULL::VARCHAR[], NULL::VARCHAR[], NULL, NULL),
            ('src-a', 'xq-17 part', 'XQ 17 part', 'xq-17 part', TRUE, 'xq-17', NULL::VARCHAR[], NULL::VARCHAR[], NULL, NULL),
            ('src-a', 'zz-9', 'ZZ 9', 'zz-9', FALSE, NULL, ['mathematics'], NULL::VARCHAR[], NULL, NULL)
        ) t(composite_slug, benchmark_id, display_name, benchmark_display_name, is_slice,
            parent_benchmark_id, domains, tasks, overview, goal)
        """
    )
    con.execute(
        """
        CREATE TABLE canonical_metrics AS SELECT * FROM (VALUES
            ('acc', 'Accuracy'), ('miou', 'mIoU')) t(id, display_name)
        """
    )
    con.execute(
        """
        CREATE TABLE fact_results AS SELECT * FROM (VALUES
            ('xq-17', 'acc', 'm1'), ('xq-17', 'acc', 'm2'), ('xq-17', 'miou', 'm1'),
            ('zz-9', 'acc', 'm1')
        ) t(benchmark_key, metric_base_key, model_key)
        """
    )
    con.execute("ALTER TABLE fact_results ADD COLUMN is_part BOOLEAN DEFAULT FALSE")
    con.execute("ALTER TABLE fact_results ADD COLUMN slice_name VARCHAR")
    con.execute(
        """
        INSERT INTO benchmarks VALUES
            ('src-a', 'pq-3', 'PQ 3', 'pq-3', FALSE, NULL, NULL, NULL, NULL, NULL);
        INSERT INTO fact_results VALUES
            ('pq-3', 'acc', 'm1', FALSE, 'riddles'),
            ('pq-3', 'acc', 'm1', TRUE, 'chess mate'),
            ('pq-3', 'acc', 'm2', TRUE, 'chess mate')
        """
    )
    return con


def test_table_has_one_row_per_benchmark_and_slices_inherit() -> None:
    con = _con_with_dims()
    evalcard_tags.build_benchmark_categories(con)
    rows = {
        r[0]: r[1:]
        for r in con.execute("SELECT * FROM benchmark_categories").fetchall()
    }
    # mIoU is a secondary metric; it is still evidence
    assert rows["xq-17"] == ('["multimodal"]', "metric", "multimodal")
    assert rows["xq-17 part"] == ('["multimodal"]', "parent", "multimodal")
    assert rows["zz-9"] == ('["mathematics"]', "card", "mathematics")
    assert rows["pq-3"] == ('["logical_reasoning"]', "tasks", "logical_reasoning")
    assert set(rows) == {"xq-17", "xq-17 part", "zz-9", "pq-3"}


def test_the_model_is_asked_only_about_what_the_rules_leave_and_slices_follow(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(benchmark_classifier, "SEED_PATH", tmp_path / "none.json")
    asked: list[str] = []

    def model(text: str, token: str | None) -> str:
        asked.append(text)
        return "law"

    con = _con_with_dims()
    con.execute("DELETE FROM fact_results WHERE metric_base_key = 'miou'")
    evalcard_tags.build_benchmark_categories(
        con, benchmark_classifier.Classifier(ask=True, model=model))
    rows = {r[0]: r[1:] for r in con.execute(
        "SELECT benchmark_id, primary_category, tags_basis FROM benchmark_categories"
    ).fetchall()}
    assert rows["xq-17"] == ("law", "model")
    assert rows["xq-17 part"] == ("law", "parent")
    assert rows["zz-9"] == ("mathematics", "card")
    assert len(asked) == 1 and asked[0].startswith("Name: XQ 17\nReported by: src-a, src-b")


def test_hierarchy_benchmark_nodes_read_the_table() -> None:
    families = [{
        "key": "fam",
        "benchmarks": [{
            "key": "node-key", "benchmark_id": "xq-17", "display_name": "MMLU",
            "slices": [{"key": "sub", "display_name": "sub"}],
        }],
    }]
    evalcard_tags.decorate_hierarchy_tags(families, {"xq-17": ["finance", "agentic"]})
    bench = families[0]["benchmarks"][0]
    assert bench["derivedTags"] == ["finance", "agentic"]
    assert bench["slices"][0]["derivedTags"] == ["finance", "agentic"]
    assert families[0]["derivedTags"] == ["agentic", "finance"]


def test_a_hierarchy_slice_that_is_a_benchmark_reads_the_table() -> None:
    """A slice whose key is a benchmark carries that benchmark's row, whatever
    its own name or its parent's tags would give; a slice without a row
    still takes its parent's tags."""
    families = [{
        "key": "fam",
        "benchmarks": [{
            "key": "mmlu", "benchmark_id": "mmlu", "display_name": "MMLU",
            "slices": [
                {"key": "mmlu-abstract-algebra", "display_name": "Abstract Algebra"},
                {"key": "xq-17 part", "display_name": "xq-17 part"},
            ],
        }],
    }]
    evalcard_tags.decorate_hierarchy_tags(families, {
        "mmlu": ["knowledge"],
        "mmlu-abstract-algebra": ["knowledge", "mathematics"],
    })
    slices = families[0]["benchmarks"][0]["slices"]
    assert slices[0]["derivedTags"] == ["knowledge", "mathematics"]
    assert slices[1]["derivedTags"] == ["knowledge"]


def test_a_rekeyed_hierarchy_node_reads_its_benchmarks_row() -> None:
    """The hierarchy hot fixes re-key merged copies (`mmlu__scale-ai`); the
    id recorded before them still finds the benchmark's row."""
    node = {"key": "mmlu__scale-ai", "benchmark_id": None, "display_name": "MMLU · Scale AI"}
    families = [{"key": "fam", "benchmarks": [node]}]
    evalcard_tags.decorate_hierarchy_tags(families, {"mmlu": ["finance"]}, {id(node): "mmlu"})
    assert node["derivedTags"] == ["finance"]


@pytest.mark.parametrize("name, expected", [
    # A theory-of-mind test about conversations among agents is not agentic.
    ("Hi-ToM", ("commonsense_reasoning",)),
    # A text-only chat arena, not multimodal.
    ("lmarena-text", ("arena",)),
    # Document parsing scored on tables, charts and visual grounding.
    ("ParseBench", ("multimodal",)),
])
def test_corrected_entries(name: str, expected: tuple[str, ...]) -> None:
    assert _names(name).tags == expected
