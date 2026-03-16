"""
Source Scout Agent — Data Sourcing Tier (Layer 2).

Responsible for collecting raw source data for a given industry vertical.
Combines multiple collection strategies:
1. Fetch from curated source registry (whitelisted URLs)
2. Query structured APIs (SEC EDGAR, PubMed, arXiv, NewsAPI)
3. Discover additional sources via web search

The Source Scout is the first agent in the pipeline. Its output feeds
into the Fact-Check and Credibility Scoring agents.

Learning Note: This agent demonstrates the "tool-use" pattern where an
LLM agent decides which data collection tools to invoke based on the
vertical context.
"""

from pathlib import Path

import yaml
import structlog

from src.config.settings import settings
from src.models.state import PipelineState
from src.tools.web_fetcher import fetch_multiple
from src.tools.api_clients import search_sec_edgar, search_pubmed, search_arxiv, search_news
from src.llm.provider import complete_json

logger = structlog.get_logger()


def _load_source_registry(vertical: str) -> dict:
    """Load the YAML source registry for a vertical."""
    registry_path = settings.source_registries_dir / f"{vertical}.yaml"
    if not registry_path.exists():
        logger.error("source_registry_not_found", vertical=vertical, path=str(registry_path))
        return {}

    with open(registry_path) as f:
        return yaml.safe_load(f)


async def _collect_from_registry(registry: dict) -> list[dict]:
    """Fetch content from all URLs in the source registry."""
    urls = []
    url_metadata = {}

    for category, sources in registry.get("sources", {}).items():
        if category == "search_queries":
            continue  # Handled separately
        for source in sources:
            if source.get("type") == "web":
                url = source["url"]
                urls.append(url)
                url_metadata[url] = {
                    "category": category,
                    "credibility_score": source.get("credibility_base", 0.75),
                    "source_name": source.get("name", ""),
                }

    if not urls:
        return []

    logger.info("registry_fetch_start", url_count=len(urls))
    results = await fetch_multiple(urls, max_concurrent=3)

    # Enrich results with registry metadata
    for result in results:
        meta = url_metadata.get(result.get("url", ""), {})
        result.update(meta)

    return [r for r in results if r.get("success")]


async def _collect_from_apis(vertical: str, registry: dict) -> list[dict]:
    """Collect data from structured APIs based on vertical."""
    all_results = []
    focus_areas = registry.get("focus_areas", [])
    query_base = f"artificial intelligence {vertical}"

    if vertical == "finance":
        # SEC EDGAR
        edgar_results = await search_sec_edgar(
            query="artificial intelligence machine learning",
            days_back=90,
            max_results=10,
        )
        all_results.extend(edgar_results)

        # arXiv (finance + AI)
        arxiv_results = await search_arxiv(
            query="artificial intelligence finance banking",
            max_results=5,
        )
        all_results.extend(arxiv_results)

    elif vertical == "pharma":
        # PubMed
        pubmed_results = await search_pubmed(
            query="artificial intelligence drug discovery pharmaceutical",
            days_back=90,
            max_results=10,
        )
        all_results.extend(pubmed_results)

        # arXiv (bio + AI)
        arxiv_results = await search_arxiv(
            query="artificial intelligence pharmaceutical drug discovery",
            max_results=5,
        )
        all_results.extend(arxiv_results)

    elif vertical == "defense":
        # arXiv (defense + AI)
        arxiv_results = await search_arxiv(
            query="artificial intelligence military defense autonomous",
            max_results=5,
        )
        all_results.extend(arxiv_results)

    # NewsAPI (all verticals)
    search_queries = registry.get("sources", {}).get("search_queries", [])
    if search_queries:
        news_query = search_queries[0]  # Use first query
        news_results = await search_news(
            query=news_query,
            days_back=30,
            max_results=10,
        )
        all_results.extend(news_results)

    logger.info("api_collection_complete", vertical=vertical, count=len(all_results))
    return all_results


async def _summarize_and_score_sources(
    vertical: str,
    sources: list[dict],
) -> list[dict]:
    """Use LLM to generate summaries and initial relevance scores for raw sources."""
    if not sources:
        return []

    # Batch sources into groups for efficient LLM processing
    batch_size = 5
    scored_sources = []

    for i in range(0, len(sources), batch_size):
        batch = sources[i:i + batch_size]

        source_texts = []
        for j, src in enumerate(batch):
            content = src.get("content", src.get("content_snippet", ""))[:2000]
            source_texts.append(
                f"Source {j+1}:\n"
                f"  Title: {src.get('title', 'Unknown')}\n"
                f"  URL: {src.get('url', '')}\n"
                f"  Content: {content[:1000]}\n"
            )

        prompt = f"""Analyze the following sources about AI adoption in the {vertical} industry.
For each source, provide:
1. A 2-3 sentence summary focusing on AI-related facts
2. A relevance score (0.0-1.0) for AI industry intelligence
3. Key quantitative data points mentioned (if any)
4. Whether it contains a case study (company name + AI use case)

Sources:
{chr(10).join(source_texts)}

Respond as JSON with format:
{{"sources": [
  {{"index": 1, "summary": "...", "relevance": 0.85, "metrics": ["..."], "has_case_study": false}},
  ...
]}}"""

        try:
            result = await complete_json(
                prompt=prompt,
                system_prompt="You are an AI industry research analyst. Be precise and factual.",
            )

            for item in result.get("sources", []):
                idx = item.get("index", 1) - 1
                if 0 <= idx < len(batch):
                    batch[idx]["summary"] = item.get("summary", "")
                    batch[idx]["relevance_score"] = item.get("relevance", 0.5)
                    batch[idx]["metrics_found"] = item.get("metrics", [])
                    batch[idx]["has_case_study"] = item.get("has_case_study", False)

        except Exception as e:
            logger.warning("source_scoring_error", error=str(e)[:200])

        scored_sources.extend(batch)

    return scored_sources


# ---------------------------------------------------------------------------
# Main Source Scout Node (LangGraph entry point)
# ---------------------------------------------------------------------------

async def source_scout_node(state: PipelineState) -> dict:
    """
    LangGraph node: Collect and score sources for a vertical.
    
    This is the entry point called by the LangGraph orchestrator.
    Returns a partial state update with raw_sources populated.
    """
    vertical = state["vertical"]
    logger.info("source_scout_start", vertical=vertical)

    # Load source registry
    registry = _load_source_registry(vertical)
    if not registry:
        return {
            "raw_sources": [],
            "status": "source_scout_failed",
            "errors": [{"agent": "source_scout", "error": f"No registry for {vertical}"}],
        }

    # Collect from all channels
    registry_sources = await _collect_from_registry(registry)
    api_sources = await _collect_from_apis(vertical, registry)

    # Merge all sources
    all_sources = registry_sources + api_sources

    # Score and summarize
    scored_sources = await _summarize_and_score_sources(vertical, all_sources)

    # Filter by relevance
    relevant_sources = [
        s for s in scored_sources
        if s.get("relevance_score", 0) >= 0.3 or s.get("credibility_score", 0) >= 0.8
    ]

    logger.info(
        "source_scout_complete",
        vertical=vertical,
        total_collected=len(all_sources),
        after_scoring=len(relevant_sources),
    )

    return {
        "raw_sources": relevant_sources,
        "status": "sources_collected",
        "execution_log": [{
            "agent": "source_scout",
            "vertical": vertical,
            "total_collected": len(all_sources),
            "relevant": len(relevant_sources),
            "registry_sources": len(registry_sources),
            "api_sources": len(api_sources),
        }],
    }
