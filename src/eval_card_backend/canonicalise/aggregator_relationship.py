"""Hotfix: derive per-row evaluator_relationship from cited source URLs for
mega-aggregators (Papers with Code, LLM Stats).

Both `paperswithcode` and `llm-stats` aggregate scores scraped from a mix of
model-developer release posts/system cards and independent third-party
leaderboards. Previously:
  - `paperswithcode` emitted blanket `third_party` even when `paper_source_url`
    was the model developer's own blog post (e.g. `anthropic.com`).
  - `llm-stats` was overridden via `raw_verified='false' -> 'first_party'`,
    labelling even uncited or third-party rows as `first_party`.

This module reuses `benchpress_relationship`'s publisher tables alongside
canonical org-slug normalization so every `llm-stats` and `paperswithcode` row
is classified as `first_party` or `third_party` when an original publisher URL
resolves, and falls back to `other` when no original publisher URL exists.

Remove once upstream EEE records carry cited-URL relationships natively.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from eval_card_backend.canonicalise.benchpress_relationship import (
    DEVELOPER_ORG,
    PUBLISHER_ORG,
    publisher_key,
)

# Hosts that aggregate, mirror, or index papers without identifying who
# originally ran or published the evaluation.
AGGREGATOR_AND_INDEX_HOSTS: frozenset[str] = frozenset(
    {
        "paperswithcode.com",
        "paperswithcode.co",
        "llm-stats.com",
        "api.llm-stats.com",
        "arxiv.org",
        "export.arxiv.org",
        "openreview.net",
        "aclanthology.org",
        "proceedings.mlr.press",
        "proceedings.neurips.cc",
        "semanticscholar.org",
        "scholar.google.com",
        "doi.org",
        "dx.doi.org",
        "web.archive.org",
    }
)

_ORG_PATH_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "gist.github.com",
        "raw.githubusercontent.com",
        "x.com",
        "twitter.com",
    }
)

_HF_NON_ORG_PREFIXES: frozenset[str] = frozenset(
    {"blog", "papers", "posts", "collections", "docs"}
)

ORG_ALIASES: dict[str, str] = {
    "01-ai": "01-ai",
    "01ai": "01-ai",
    "ai21": "ai21",
    "ai21-labs": "ai21",
    "ai21labs": "ai21",
    "alibaba": "alibaba",
    "alibaba-cloud": "alibaba",
    "alibabacloud": "alibaba",
    "qwen": "alibaba",
    "qwenlm": "alibaba",
    "allen-ai": "allen-ai",
    "allenai": "allen-ai",
    "amazon": "amazon",
    "amazon-agi": "amazon",
    "aws": "amazon",
    "anthropic": "anthropic",
    "apple": "apple",
    "baidu": "baidu",
    "ernie": "baidu",
    "bytedance": "bytedance",
    "bytedance-seed": "bytedance",
    "bytednsdoc": "bytedance",
    "cohere": "cohere",
    "cohereforai": "cohere",
    "coherelabs": "cohere",
    "deepseek": "deepseek",
    "deepseek-ai": "deepseek",
    "google": "google",
    "google-deepmind": "google",
    "deepmind": "google",
    "hugging-face": "hugging-face",
    "huggingface": "hugging-face",
    "ibm": "ibm",
    "ibm-granite": "ibm",
    "inception": "inception-labs",
    "inception-labs": "inception-labs",
    "inceptionlabs": "inception-labs",
    "inclusionai": "inclusionai",
    "alipay": "inclusionai",
    "alipayobjects": "inclusionai",
    "lg-ai-research": "lg-ai-research",
    "lgai-exaone": "lg-ai-research",
    "lgresearch": "lg-ai-research",
    "liquid": "liquid-ai",
    "liquid-ai": "liquid-ai",
    "liquidai": "liquid-ai",
    "meituan": "meituan",
    "meituan-longcat": "meituan",
    "longcat": "meituan",
    "meta": "meta",
    "meta-llama": "meta",
    "meta-models": "meta",
    "facebook": "meta",
    "llama": "meta",
    "microsoft": "microsoft",
    "microsoft-ai": "microsoft",
    "minimax": "minimax",
    "minimaxai": "minimax",
    "minimaxi": "minimax",
    "mistral": "mistral",
    "mistral-ai": "mistral",
    "mistralai": "mistral",
    "moonshot": "moonshot-ai",
    "moonshot-ai": "moonshot-ai",
    "moonshotai": "moonshot-ai",
    "nvidia": "nvidia",
    "openai": "openai",
    "openbmb": "openbmb",
    "perplexity": "perplexity",
    "reka": "reka",
    "reka-ai": "reka",
    "shanghai-ai-lab": "shanghai-ai-lab",
    "shanghai-ai-laboratory": "shanghai-ai-lab",
    "internlm": "shanghai-ai-lab",
    "stepfun": "stepfun",
    "stepfun-ai": "stepfun",
    "swiss-ai": "swiss-ai",
    "swissai": "swiss-ai",
    "tencent": "tencent",
    "hunyuan": "tencent",
    "thinking-machines": "thinking-machines",
    "thinkingmachines": "thinking-machines",
    "tii": "tii",
    "tiiuae": "tii",
    "writer": "writer",
    "x-ai": "xai",
    "xai": "xai",
    "xiaomi": "xiaomi",
    "xiaomimimo": "xiaomi",
    "z-ai": "zhipu",
    "zai": "zhipu",
    "zai-org": "zhipu",
    "zhipu": "zhipu",
    "zhipu-ai": "zhipu",
    "zhipuai": "zhipu",
    "bigmodel": "zhipu",
    "thudm": "zhipu",
}

DOMAIN_ORG_OVERRIDES: dict[str, str] = {
    "openai.com": "openai",
    "anthropic.com": "anthropic",
    "assets.anthropic.com": "anthropic",
    "google.com": "google",
    "blog.google": "google",
    "deepmind.google": "google",
    "ai.google.dev": "google",
    "storage.googleapis.com": "google",
    "ai.meta.com": "meta",
    "research.meta.ai": "meta",
    "llama.com": "meta",
    "meta.com": "meta",
    "mistral.ai": "mistral",
    "x.ai": "xai",
    "media.x.ai": "xai",
    "z.ai": "zhipu",
    "cdn.bigmodel.cn": "zhipu",
    "qwen.ai": "alibaba",
    "qwenlm.github.io": "alibaba",
    "alibabacloud.com": "alibaba",
    "deepseek.com": "deepseek",
    "moonshot.ai": "moonshot-ai",
    "moonshot.cn": "moonshot-ai",
    "cohere.com": "cohere",
    "amazon.com": "amazon",
    "aws.amazon.com": "amazon",
    "research.nvidia.com": "nvidia",
    "nvidia.com": "nvidia",
    "microsoft.com": "microsoft",
    "microsoft.ai": "microsoft",
    "seed.bytedance.com": "bytedance",
    "lf3-static.bytednsdoc.com": "bytedance",
    "minimax.io": "minimax",
    "minimaxi.com": "minimax",
    "static.stepfun.com": "stepfun",
    "stepfun.com": "stepfun",
    "liquid.ai": "liquid-ai",
    "allenai.org": "allen-ai",
    "ernie.baidu.com": "baidu",
    "mimo.xiaomi.com": "xiaomi",
    "longcat.chat": "meituan",
    "intranetproxy.alipay.com": "inclusionai",
    "mdn.alipayobjects.com": "inclusionai",
    "inceptionlabs.ai": "inception-labs",
    "ai21.com": "ai21",
    "reka.ai": "reka",
    "ibm.com": "ibm",
    "apple.com": "apple",
    "perplexity.ai": "perplexity",
    "writer.com": "writer",
    # Known independent third-party leaderboards / benchmarks
    "artificialanalysis.ai": "artificial-analysis",
    "vals.ai": "vals-ai",
    "tbench.ai": "terminal-bench",
    "epoch.ai": "epoch-ai",
    "swebench.com": "swebench",
    "scale.com": "scale-ai",
    "seal.scale.com": "scale-ai",
    "lmarena.ai": "lmarena",
    "arena.ai": "lmarena",
    "livebench.ai": "livebench",
    "helm.stanford.edu": "stanford-crfm",
    "crfm.stanford.edu": "stanford-crfm",
    "matharena.ai": "matharena",
    "cognition.com": "cognition",
    "vellum.ai": "vellum",
    "opencompass.org.cn": "opencompass",
    "arcprize.org": "arc-prize",
    "simple-bench.com": "simple-bench",
    "harborframework.com": "harbor",
}


def canonical_org(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    trimmed = raw.strip()
    if trimmed in DEVELOPER_ORG:
        return DEVELOPER_ORG[trimmed]
    slug = re.sub(r"[^a-z0-9]+", "-", trimmed.lower()).strip("-")
    if not slug or slug in {"unknown", "none", "null", "na", "n-a"}:
        return None
    return ORG_ALIASES.get(slug, slug)


def publisher_org_from_url(url: str | None) -> str | None:
    if not url or not isinstance(url, str):
        return None
    text = url.strip()
    if not text.startswith(("http://", "https://")):
        return None

    # Check BenchPress curated table first (handles known arXiv papers & CDNs).
    curated = PUBLISHER_ORG.get(publisher_key(text))
    if curated is not None:
        return canonical_org(curated)

    parsed = urlparse(text)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if not host or host in AGGREGATOR_AND_INDEX_HOSTS:
        return None
    if any(host.endswith(f".{agg}") for agg in AGGREGATOR_AND_INDEX_HOSTS):
        return None

    path_parts = [p for p in parsed.path.split("/") if p]
    if host in _ORG_PATH_HOSTS:
        return canonical_org(path_parts[0]) if path_parts else None

    if host == "huggingface.co":
        if not path_parts or path_parts[0].lower() in _HF_NON_ORG_PREFIXES:
            return None
        if path_parts[0].lower() in {"datasets", "spaces"}:
            return canonical_org(path_parts[1]) if len(path_parts) > 1 else None
        return canonical_org(path_parts[0])

    if host in DOMAIN_ORG_OVERRIDES:
        return DOMAIN_ORG_OVERRIDES[host]

    if host.endswith(".github.io"):
        owner = host.removesuffix(".github.io")
        return canonical_org(owner) if owner else None

    parts = host.split(".")
    if len(parts) >= 2:
        if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "ac", "edu", "gov", "ne"}:
            return canonical_org(parts[-3])
        return canonical_org(parts[-2])
    return canonical_org(host)


def aggregator_relationship(
    developer: str | None,
    primary_url: str | None,
    secondary_url: str | None = None,
    tertiary_url: str | None = None,
) -> str:
    """Return `'first_party'`, `'third_party'`, or `'other'` for an aggregator row.

    Inspects candidate cited URLs in priority order, ignoring aggregator/index
    hosts (`paperswithcode.com`, `llm-stats.com`, unmapped `arxiv.org`, etc.).
    Falls back to `'other'` when no original publisher URL resolves or when the
    model developer is unknown.
    """
    dev_org = canonical_org(developer)
    for url in (primary_url, secondary_url, tertiary_url):
        pub_org = publisher_org_from_url(url)
        if pub_org is None:
            continue
        if dev_org is None:
            return "other"
        return "first_party" if pub_org == dev_org else "third_party"
    return "other"
