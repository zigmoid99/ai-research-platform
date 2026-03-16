"""
Case Study Extractor Agent — Analysis & Synthesis Tier (Layer 4).

Identifies named company AI deployments from validated sources and
extracts structured facts: company name, use case, technology stack,
outcomes (quantitative and qualitative), implementation timeline.

Blueprint requirement: Minimum 3 case studies per report.
"""

import structlog

from src.models.state import PipelineState
from src.llm.provider import complete_json

logger = structlog.get_logger()


async def case_study_node(state: PipelineState) -> dict:
    """
    LangGraph node: Extract structured case studies from validated sources.
    """
    validated_sources = state.get("validated_sources", [])
    vertical = state["vertical"]

    logger.info("case_study_start", vertical=vertical)

    if not validated_sources:
        return {"case_studies": [], "status": "case_study_empty"}

    # Focus on sources flagged as containing case studies
    case_study_sources = [
        s for s in validated_sources
        if s.get("has_case_study") or s.get("relevance_score", 0) >= 0.7
    ]
    # Fall back to all sources if not enough flagged
    if len(case_study_sources) < 5:
        case_study_sources = validated_sources

    source_texts = []
    for src in case_study_sources[:15]:
        content = src.get("content", src.get("summary", src.get("content_snippet", "")))
        source_texts.append(
            f"Title: {src.get('title', 'Unknown')}\n"
            f"URL: {src.get('url', '')}\n"
            f"Content: {content[:2000]}\n"
        )

    prompt = f"""Analyze these sources about AI in the {vertical} industry and extract
detailed case studies of specific company AI deployments.

Sources:
{chr(10).join(source_texts)}

For each case study, extract:
1. company_name: The specific company (not generic "a bank" — must be named)
2. industry_subsector: Specific area within {vertical}
3. use_case: What AI/ML technology they deployed and for what purpose
4. technology_stack: Specific technologies mentioned (models, frameworks, tools)
5. outcomes_quantitative: Measurable results (percentages, dollar amounts, time saved)
6. outcomes_qualitative: Non-numeric benefits (improved accuracy, better experience)
7. implementation_timeline: When deployed, how long it took
8. source_urls: Which source(s) this came from
9. summary: 3-4 sentence narrative of the deployment

Requirements:
- Only include NAMED companies (not anonymous examples)
- Each case study must have at least one source URL
- Prioritize case studies with quantitative outcomes
- Aim for 3-5 case studies total

Respond as JSON:
{{
  "case_studies": [
    {{
      "company_name": "JPMorgan Chase",
      "industry_subsector": "Investment Banking",
      "use_case": "LLM-powered contract review",
      "technology_stack": ["GPT-4", "Custom NLP pipeline"],
      "outcomes_quantitative": ["95% accuracy", "360,000 hours saved annually"],
      "outcomes_qualitative": ["Reduced legal review bottleneck"],
      "implementation_timeline": "Q4 2025 — Q1 2026",
      "source_urls": ["https://..."],
      "summary": "JPMorgan Chase deployed..."
    }}
  ]
}}"""

    try:
        result = await complete_json(
            prompt=prompt,
            system_prompt=(
                f"You are a technology industry analyst specializing in {vertical}. "
                "Extract only factual case studies that are explicitly described in the sources. "
                "Do not fabricate or embellish details. If details are missing, note 'Not specified'."
            ),
        )

        case_studies = result.get("case_studies", [])

        logger.info("case_study_complete", vertical=vertical, count=len(case_studies))

        return {
            "case_studies": case_studies,
            "status": "case_study_complete",
            "execution_log": [{
                "agent": "case_study_extractor",
                "case_studies_found": len(case_studies),
                "companies": [cs.get("company_name") for cs in case_studies],
            }],
        }

    except Exception as e:
        logger.error("case_study_failed", error=str(e)[:200])
        return {
            "case_studies": [],
            "status": "case_study_failed",
            "errors": [{"agent": "case_study_extractor", "error": str(e)[:200]}],
        }
