import duckdb
import pytest

from eval_card_backend.canonicalise.resolution_hotfixes import (
    _canonical_org as canonical_org,
    _publisher_org_from_url as publisher_org_from_url,
    aggregator_relationship,
)


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.anthropic.com/claude-haiku-5-5", "anthropic"),
        ("https://openai.com/index/gpt-5-system-card/", "openai"),
        ("https://deepmind.google/technologies/gemini/", "google"),
        ("https://ai.meta.com/blog/meta-llama-3/", "meta"),
        ("https://huggingface.co/deepseek-ai/DeepSeek-R1", "deepseek"),
        ("https://huggingface.co/datasets/vals-ai/evals", "vals-ai"),
        ("https://qwenlm.github.io/blog/qwen3/", "alibaba"),
        ("https://artificialanalysis.ai/evaluations/gdpval-aa", "artificial-analysis"),
        ("https://www.tbench.ai/news/terminal-bench-4-0", "terminal-bench"),
        # Curated arXiv IDs from BenchPress table still resolve
        ("https://arxiv.org/abs/2508.10925", "openai"),
        # Aggregator self-URLs and unmapped arXiv URLs do not identify a publisher
        ("https://paperswithcode.co/paper/122987", None),
        ("https://paperswithcode.com/dataset/gdpval-aa-v2-1", None),
        ("https://llm-stats.com/models/claude-fable-5-2", None),
        ("https://api.llm-stats.com/leaderboard/benchmarks/gdpval-aa-2.1", None),
        ("https://arxiv.org/abs/2510.04374", None),
        ("https://huggingface.co/papers/2510.04374", None),
        ("", None),
        (None, None),
    ],
)
def test_publisher_org_from_url(url, expected):
    assert publisher_org_from_url(url) == expected


@pytest.mark.parametrize(
    "developer,u1,u2,u3,expected",
    [
        # PwC Claude Haiku 5.5 scraping Anthropic blog post -> first_party (was wrongly third_party)
        (
            "anthropic",
            "https://www.anthropic.com/claude-haiku-5-5",
            None,
            "https://paperswithcode.co/paper/122987",
            "first_party",
        ),
        # PwC external leaderboard -> third_party
        (
            "anthropic",
            "https://www.tbench.ai/news/terminal-bench-4-0",
            "https://www.anthropic.com/claude-haiku-5-5",
            "https://paperswithcode.co/paper/122988",
            "third_party",
        ),
        # PwC with only PwC self-URL or unmapped arXiv -> other
        (
            "anthropic",
            "https://arxiv.org/abs/2510.04374",
            None,
            "https://paperswithcode.co/paper/122989",
            "other",
        ),
        # LLM Stats with developer blog URL -> first_party
        (
            "mistralai",
            "https://mistral.ai/news/mistral-large-4/",
            None,
            "https://llm-stats.com/models/mistral-large-4",
            "first_party",
        ),
        # LLM Stats with third-party leaderboard URL -> third_party
        (
            "openai",
            "https://artificialanalysis.ai/evaluations/gdpval-aa",
            None,
            "https://llm-stats.com/models/gpt-5",
            "third_party",
        ),
        # LLM Stats with no original publisher URL -> other (not blanket first_party)
        (
            "minimax",
            None,
            None,
            "https://llm-stats.com/models/minimax-m2",
            "other",
        ),
        # Cross-namespace aliases match (`Qwen` <-> `qwen.ai`, `meta-llama` <-> `ai.meta.com`, `zai-org` <-> `z.ai`)
        ("Qwen", "https://qwen.ai/blog/qwen3.8", None, None, "first_party"),
        ("meta-llama", "https://ai.meta.com/blog/llama-4/", None, None, "first_party"),
        ("zai-org", "https://z.ai/blog/glm-5", None, None, "first_party"),
        # Unknown developer even with publisher URL -> other
        (None, "https://openai.com/index/gpt-5/", None, None, "other"),
    ],
)
def test_aggregator_relationship(developer, u1, u2, u3, expected):
    assert aggregator_relationship(developer, u1, u2, u3) == expected


def test_aggregator_relationship_udf_roundtrip():
    con = duckdb.connect()
    con.create_function(
        "aggregator_relationship_udf",
        aggregator_relationship,
        ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR"],
        "VARCHAR",
        null_handling="special",
    )
    row = con.execute(
        """
        SELECT
            aggregator_relationship_udf('anthropic', 'https://www.anthropic.com/claude-haiku-5-5', NULL, 'https://paperswithcode.co/paper/1'),
            aggregator_relationship_udf('anthropic', 'https://vals.ai/benchmarks/pb', NULL, NULL),
            aggregator_relationship_udf('minimax', NULL, NULL, 'https://llm-stats.com/models/minimax-m2')
        """
    ).fetchone()
    assert row == ("first_party", "third_party", "other")
    assert canonical_org("Meta") == "meta"
    assert canonical_org("Zhipu AI") == "zhipu"
