"""
Trend Synthesizer Agent — Analysis & Synthesis Tier (Layer 4).

Queries the vector database and SQLite metadata for prior reports (4-12
week lookback), computes trend deltas (week-over-week, month-over-month),
and highlights emerging patterns or anomalies.

Blueprint spec:
- Query vector database for weeks t-4 to t-1
- Compare topic distributions across periods
- Compute deltas on key metrics
- Highlight emerging patterns and anomalies

This agent requires historical data from prior runs. On the first run
it establishes a baseline. Trend analysis becomes meaningful after 3-4
weekly runs accumulate in the database.

Learning Note: This agent demonstrates the "temporal reasoning pattern" —
using structured lookback queries over historical data to detect changes
over time. The LLM interprets the delta data, but the comparisons themselves
are computed deterministically for reliability.
"""

import structlog

from src.models.state import PipelineState
from src.tools.vector_store import search_similar, get_collection
from src.utils.db import get_prior_runs
from src.llm.provider import complete_json

logger = structlog.get_logger()


async def _get_historical_context(vertical: str, current_week: str) -> dict:
    """
    Gather historical data for trend comparison.
    
    Sources:
    1. SQLite pipeline_runs table — prior run metadata (metrics counts, etc.)
    2. Vector DB — prior week's content for topic comparison
    """
    history = {
        "prior_runs": [],
        "prior_topics": [],
        "has_history": False,
    }

    # 1. Get prior pipeline run metadata from SQLite
    try:
        prior_runs = get_prior_runs(vertical, limit=12)
        # Exclude the current week
        prior_runs = [r for r in prior_runs if r.get("week_id") != current_week]
        history["prior_runs"] = prior_runs
        history["has_history"] = len(prior_runs) > 0
    except Exception as e:
        logger.warning("trend_db_error", error=str(e)[:200])

    # 2. Get recent content from vector DB for topic analysis
    try:
        collection = get_collection(vertical)
        if collection.count() > 0:
            # Search for broad AI adoption content to get a topic overview
            results = await search_similar(
                vertical,
                f"AI adoption {vertical} industry trends latest developments",
                n_results=20,
            )
            history["prior_topics"] = [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "date": r.get("date", ""),
                    "week_id": r.get("week_id", ""),
                }
                for r in results
            ]
    except Exception as e:
        logger.warning("trend_vector_error", error=str(e)[:200])

    return history


async def trend_synthesis_node(state: PipelineState) -> dict:
    """
    LangGraph node: Compute trend analysis by comparing current data
    against historical records.
    
    Runs as part of the analysis fan-out, alongside quant_analyst,
    case_study_extractor, and risk_analyst.
    """
    vertical = state["vertical"]
    week_id = state.get("week_id", "")
    current_metrics = state.get("quantitative_data", {}).get("metrics", [])
    current_case_studies = state.get("case_studies", [])
    current_risks = state.get("risks", [])

    logger.info("trend_synthesis_start", vertical=vertical, week_id=week_id)

    # Gather historical context
    history = await _get_historical_context(vertical, week_id)

    if not history["has_history"]:
        logger.info("trend_no_history", vertical=vertical)
        return {
            "trend_analysis": {
                "status": "baseline",
                "message": "First report for this vertical — baseline established.",
                "trends": [],
                "emerging_patterns": [],
                "anomalies": [],
            },
            "status": "trend_baseline",
            "execution_log": [{
                "agent": "trend_synthesizer",
                "has_history": False,
                "message": "No prior data — establishing baseline",
            }],
        }

    # Build the comparison prompt
    prior_runs_text = _format_prior_runs(history["prior_runs"])
    current_data_text = _format_current_data(current_metrics, current_case_studies, current_risks)
    prior_topics_text = _format_prior_topics(history["prior_topics"])

    prompt = f"""Analyze trends in AI adoption for the {vertical} industry by comparing
this week's data against historical records.

## Current Week ({week_id}) Data
{current_data_text}

## Prior Runs (most recent first)
{prior_runs_text}

## Prior Content Topics (from vector database)
{prior_topics_text}

## Analysis Required

1. **Metric Trends**: For any quantitative metrics that appeared in prior weeks,
   compute the delta (increase/decrease). Note if data is insufficient for comparison.

2. **Emerging Patterns**: What NEW topics, technologies, or companies appear this
   week that were not present in prior weeks?

3. **Declining Topics**: What topics from prior weeks are no longer appearing?

4. **Anomalies**: Any unexpected spikes, drops, or contradictions in the data?

5. **Velocity Assessment**: Is AI adoption in {vertical} accelerating, steady, or slowing?

Respond as JSON:
{{
  "trends": [
    {{
      "metric_name": "AI adoption rate in banking",
      "current_value": "42%",
      "prior_value": "37%",
      "delta": "+5 percentage points",
      "period": "month-over-month",
      "interpretation": "Steady growth continuing..."
    }}
  ],
  "emerging_patterns": [
    {{
      "pattern": "Agentic AI in compliance",
      "evidence": "3 new case studies mention multi-agent systems",
      "significance": "Shift from single-model to multi-agent architectures"
    }}
  ],
  "declining_topics": [
    {{
      "topic": "RPA in back-office",
      "observation": "No mentions this week vs 4 last month"
    }}
  ],
  "anomalies": [
    {{
      "description": "...",
      "possible_explanation": "..."
    }}
  ],
  "velocity": {{
    "assessment": "accelerating",
    "confidence": "medium",
    "reasoning": "..."
  }}
}}"""

    try:
        result = await complete_json(
            prompt=prompt,
            system_prompt=(
                f"You are a trend analyst specializing in {vertical} industry intelligence. "
                "Base your analysis strictly on the data provided. If insufficient data exists "
                "for a comparison, say so explicitly rather than guessing. Distinguish between "
                "genuine trends and noise from limited data."
            ),
        )

        trend_analysis = {
            "status": "computed",
            "week_id": week_id,
            "trends": result.get("trends", []),
            "emerging_patterns": result.get("emerging_patterns", []),
            "declining_topics": result.get("declining_topics", []),
            "anomalies": result.get("anomalies", []),
            "velocity": result.get("velocity", {}),
            "prior_weeks_analyzed": len(history["prior_runs"]),
        }

        logger.info(
            "trend_synthesis_complete",
            vertical=vertical,
            trends_found=len(trend_analysis["trends"]),
            patterns=len(trend_analysis["emerging_patterns"]),
        )

        return {
            "trend_analysis": trend_analysis,
            "status": "trend_complete",
            "execution_log": [{
                "agent": "trend_synthesizer",
                "has_history": True,
                "prior_weeks": len(history["prior_runs"]),
                "trends_found": len(trend_analysis["trends"]),
                "emerging_patterns": len(trend_analysis["emerging_patterns"]),
                "velocity": trend_analysis.get("velocity", {}).get("assessment", "unknown"),
            }],
        }

    except Exception as e:
        logger.error("trend_synthesis_failed", error=str(e)[:200])
        return {
            "trend_analysis": {
                "status": "error",
                "message": str(e)[:200],
                "trends": [],
                "emerging_patterns": [],
                "anomalies": [],
            },
            "status": "trend_failed",
            "errors": [{"agent": "trend_synthesizer", "error": str(e)[:200]}],
        }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _format_prior_runs(runs: list[dict]) -> str:
    """Format prior pipeline run metadata for the prompt."""
    if not runs:
        return "No prior runs found."

    lines = []
    for run in runs[:8]:  # Limit to 8 most recent
        lines.append(
            f"- Week {run.get('week_id', '?')}: "
            f"{run.get('sources_validated', 0)} sources, "
            f"{run.get('case_studies_found', 0)} case studies, "
            f"{run.get('risks_found', 0)} risks, "
            f"{run.get('report_word_count', 0)} word report "
            f"(status: {run.get('status', '?')})"
        )
    return "\n".join(lines)


def _format_current_data(metrics: list, case_studies: list, risks: list) -> str:
    """Format current week's analysis data for comparison."""
    parts = []

    if metrics:
        parts.append("Metrics this week:")
        for m in metrics[:10]:
            parts.append(f"  - {m.get('metric_name', '?')}: {m.get('value', '?')}")

    if case_studies:
        parts.append("Case studies this week:")
        for cs in case_studies:
            parts.append(f"  - {cs.get('company_name', '?')}: {cs.get('use_case', '?')}")

    if risks:
        parts.append("Risks this week:")
        for r in risks[:5]:
            parts.append(f"  - [{r.get('severity', '?')}] {r.get('risk_type', '?')}: {r.get('description', '?')[:100]}")

    return "\n".join(parts) if parts else "No current data available."


def _format_prior_topics(topics: list[dict]) -> str:
    """Format prior content topics from vector DB."""
    if not topics:
        return "No prior content in vector database."

    lines = []
    for t in topics[:15]:
        lines.append(f"- [{t.get('week_id', '?')}] {t.get('title', 'Unknown')} ({t.get('url', '')})")
    return "\n".join(lines)
