"""
Quantitative Analyst Agent — Analysis & Synthesis Tier (Layer 4).

Extracts and tabulates numeric data from validated sources:
adoption rates, efficiency gains, cost savings, investment figures.
Outputs structured JSON that feeds directly into the report template.

Learning Note: This agent uses structured output parsing — the LLM is
constrained to produce JSON matching our Pydantic schema. This is a
critical production pattern for reliable multi-agent pipelines.
"""

import structlog

from src.models.state import PipelineState
from src.llm.provider import complete_json

logger = structlog.get_logger()


async def quant_analysis_node(state: PipelineState) -> dict:
    """
    LangGraph node: Extract quantitative metrics from validated sources.
    
    Reads validated_sources, uses LLM to extract structured metrics,
    and populates the quantitative_data field.
    """
    validated_sources = state.get("validated_sources", [])
    vertical = state["vertical"]

    logger.info("quant_analysis_start", vertical=vertical, source_count=len(validated_sources))

    if not validated_sources:
        return {
            "quantitative_data": {"metrics": [], "summary_stats": {}},
            "status": "quant_analysis_empty",
        }

    # Compile source content for analysis
    source_texts = []
    for src in validated_sources[:20]:  # Limit for context window
        content = src.get("content", src.get("summary", src.get("content_snippet", "")))
        source_texts.append(
            f"Title: {src.get('title', 'Unknown')}\n"
            f"URL: {src.get('url', '')}\n"
            f"Content: {content[:1500]}\n"
        )

    prompt = f"""Analyze the following validated sources about AI adoption in the {vertical} industry.
Extract ALL quantitative data points into a structured format.

Sources:
{chr(10).join(source_texts)}

For each metric, extract:
1. metric_name: Clear descriptive name (e.g., "AI adoption rate in Fortune 500 banks")
2. value: The exact number/percentage/amount
3. context: What specifically is being measured
4. category: One of [adoption_rate, roi, cost_savings, efficiency_gain, market_size, investment, headcount, performance, other]
5. source_url: Which source this came from
6. confidence: high/medium/low based on source credibility and specificity

Also provide summary statistics:
- total_metrics_found: count
- top_categories: most common metric categories
- notable_trends: any patterns in the numbers

Respond as JSON:
{{
  "metrics": [
    {{"metric_name": "...", "value": "...", "context": "...", "category": "...", "source_url": "...", "confidence": "high"}},
    ...
  ],
  "summary_stats": {{
    "total_metrics_found": 15,
    "top_categories": ["adoption_rate", "cost_savings"],
    "notable_trends": ["Adoption rates increased 5-10% across subsectors"]
  }}
}}"""

    try:
        result = await complete_json(
            prompt=prompt,
            system_prompt=(
                f"You are a quantitative analyst specializing in {vertical} industry metrics. "
                "Extract only explicitly stated numbers — never estimate or extrapolate. "
                "If a metric is approximate (e.g., 'about 40%'), note that in the context."
            ),
        )

        metrics = result.get("metrics", [])
        summary_stats = result.get("summary_stats", {})

        logger.info(
            "quant_analysis_complete",
            vertical=vertical,
            metrics_found=len(metrics),
        )

        return {
            "quantitative_data": {
                "metrics": metrics,
                "summary_stats": summary_stats,
            },
            "status": "quant_analysis_complete",
            "execution_log": [{
                "agent": "quant_analyst",
                "metrics_extracted": len(metrics),
                "top_categories": summary_stats.get("top_categories", []),
            }],
        }

    except Exception as e:
        logger.error("quant_analysis_failed", error=str(e)[:200])
        return {
            "quantitative_data": {"metrics": [], "summary_stats": {}},
            "status": "quant_analysis_failed",
            "errors": [{"agent": "quant_analyst", "error": str(e)[:200]}],
        }
