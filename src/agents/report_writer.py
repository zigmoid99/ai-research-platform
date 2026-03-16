"""
Report Writer Agent — Report Assembly Tier (Layer 5).

Receives structured JSON outputs from all analysis agents and assembles
the final markdown report following the standardized 10-section template.

Blueprint requirements:
- Reports are 8-12 pages
- Every quantitative claim must carry >= 1 citation
- Every case study must cite source URL
- APA 7th edition numbered citations in References section
- Neutral tone, no vendor promotion
- Balance successes (60%) with challenges/failures (40%)
"""

import structlog

from src.models.state import PipelineState
from src.llm.provider import complete

logger = structlog.get_logger()


REPORT_SYSTEM_PROMPT = """You are an expert industry intelligence report writer producing 
weekly AI adoption reports. Your writing must be:

1. NEUTRAL: Do not promote any vendor. Balance successes with failures.
2. QUANTITATIVE: Lead with numbers. Every claim needs a citation.
3. EVIDENCE-BASED: Only include information from the provided sources.
4. ACTIONABLE: Recommendations must be specific and implementable.
5. PROFESSIONAL: Write for C-suite executives and strategy teams.

Citation format: Use numbered references [1], [2], [3] inline. 
Every quantitative claim and every case study MUST have a citation.
Include full References section at the end in APA 7th edition format.

Never fabricate statistics or case studies. If data is insufficient, 
state "Data insufficient for this metric" rather than inventing numbers."""


async def report_writer_node(state: PipelineState) -> dict:
    """
    LangGraph node: Assemble the final markdown report.
    
    Combines outputs from all prior agents into a standardized report.
    """
    vertical = state["vertical"]
    week_id = state.get("week_id", "Unknown")
    validated_sources = state.get("validated_sources", [])
    quant_data = state.get("quantitative_data", {})
    case_studies = state.get("case_studies", [])
    risks = state.get("risks", [])
    trend_analysis = state.get("trend_analysis", {})

    logger.info("report_writer_start", vertical=vertical, week_id=week_id)

    # Build the data payload for the LLM
    metrics_text = _format_metrics(quant_data)
    case_studies_text = _format_case_studies(case_studies)
    risks_text = _format_risks(risks)
    sources_list = _format_sources_list(validated_sources)

    prompt = f"""Write a complete AI Industry Intelligence Report for the **{vertical.title()}** 
vertical, Week {week_id}.

Use ONLY the following data — do not add information not present here.

## INPUT DATA

### Quantitative Metrics
{metrics_text}

### Case Studies
{case_studies_text}

### Risk & Ethics Flags
{risks_text}

### Source List
{sources_list}

## REPORT TEMPLATE

Generate the report with these exact sections:

# AI Industry Intelligence — {vertical.title()} — Week {week_id}

## Executive Summary
Write 3-5 bullet points, each led with a quantitative finding.
Maximum 150 words total.

## Industry Snapshot
Current AI adoption metrics with inline citations [N].
Include a summary table of key metrics if there are 5+ metrics.

## Case Studies
For each case study (minimum 3), write a detailed 150-200 word narrative.
Include: company name, use case, technology, outcomes, timeline, citation.

## Technology Patterns
Most frequently mentioned AI models, frameworks, and tools.
Include frequency counts where available.

## Quantitative Analysis
Present a markdown table of all extracted metrics organized by category.
Columns: Metric | Value | Context | Source

## Recommendations
3-5 actionable next steps for {vertical} industry practitioners.
Each recommendation must be specific (not "consider adopting AI").

## Cautions & Risks
Summarize each identified risk with regulatory framework references.
Organize by severity (high → medium → low).

## Trend Analysis
Week-over-week and month-over-month changes on key metrics.
If no prior data exists, note "First report — baseline established."

## Data Sources & Methodology
List the data collection methods, API endpoints queried, date ranges.
Describe the multi-agent pipeline architecture briefly.

## References
Numbered APA 7th edition citations for every source referenced in the report.
Format: [N] Author/Organization. (Date). Title. Publication. URL

IMPORTANT:
- Ensure every [N] in the report body has a corresponding entry in References
- No orphaned citations
- Minimum 3 case studies
- Minimum 5 quantitative metrics in Industry Snapshot
"""

    try:
        report_markdown = await complete(
            prompt=prompt,
            system_prompt=REPORT_SYSTEM_PROMPT,
            temperature=0.2,
            max_tokens=8192,
        )

        # Validate report quality
        validation = _validate_report(report_markdown, case_studies, quant_data)

        logger.info(
            "report_writer_complete",
            vertical=vertical,
            word_count=len(report_markdown.split()),
            **validation,
        )

        return {
            "final_report": report_markdown,
            "status": "report_complete",
            "execution_log": [{
                "agent": "report_writer",
                "word_count": len(report_markdown.split()),
                **validation,
            }],
        }

    except Exception as e:
        logger.error("report_writer_failed", error=str(e)[:200])
        return {
            "final_report": "",
            "status": "report_writer_failed",
            "errors": [{"agent": "report_writer", "error": str(e)[:200]}],
        }


# ---------------------------------------------------------------------------
# Helper functions to format input data for the prompt
# ---------------------------------------------------------------------------

def _format_metrics(quant_data: dict) -> str:
    """Format quantitative metrics for the report prompt."""
    metrics = quant_data.get("metrics", [])
    if not metrics:
        return "No quantitative metrics extracted."

    lines = []
    for i, m in enumerate(metrics, 1):
        lines.append(
            f"{i}. **{m.get('metric_name', 'Unknown')}**: {m.get('value', 'N/A')} "
            f"(Context: {m.get('context', 'N/A')}) "
            f"[Source: {m.get('source_url', 'N/A')}]"
        )
    return "\n".join(lines)


def _format_case_studies(case_studies: list[dict]) -> str:
    """Format case studies for the report prompt."""
    if not case_studies:
        return "No case studies extracted."

    sections = []
    for i, cs in enumerate(case_studies, 1):
        sections.append(
            f"### Case Study {i}: {cs.get('company_name', 'Unknown')}\n"
            f"- Subsector: {cs.get('industry_subsector', 'N/A')}\n"
            f"- Use Case: {cs.get('use_case', 'N/A')}\n"
            f"- Tech Stack: {', '.join(cs.get('technology_stack', []))}\n"
            f"- Quantitative Outcomes: {', '.join(cs.get('outcomes_quantitative', []))}\n"
            f"- Qualitative Outcomes: {', '.join(cs.get('outcomes_qualitative', []))}\n"
            f"- Timeline: {cs.get('implementation_timeline', 'N/A')}\n"
            f"- Sources: {', '.join(cs.get('source_urls', []))}\n"
            f"- Summary: {cs.get('summary', 'N/A')}\n"
        )
    return "\n".join(sections)


def _format_risks(risks: list[dict]) -> str:
    """Format risk flags for the report prompt."""
    if not risks:
        return "No specific risks identified."

    lines = []
    for i, r in enumerate(risks, 1):
        lines.append(
            f"{i}. [{r.get('severity', 'medium').upper()}] {r.get('risk_type', 'general')}: "
            f"{r.get('description', 'N/A')} "
            f"(Framework: {r.get('regulatory_framework', 'N/A')}) "
            f"[Sources: {', '.join(r.get('source_urls', []))}]"
        )
    return "\n".join(lines)


def _format_sources_list(sources: list[dict]) -> str:
    """Format validated sources for reference list."""
    lines = []
    for i, s in enumerate(sources[:30], 1):
        lines.append(
            f"[{i}] {s.get('title', 'Unknown')}. {s.get('domain', '')}. "
            f"{s.get('date', s.get('publish_date', 'N/A'))}. {s.get('url', '')}"
        )
    return "\n".join(lines)


def _validate_report(report: str, case_studies: list, quant_data: dict) -> dict:
    """Basic validation checks on the generated report."""
    word_count = len(report.split())
    has_references = "## References" in report or "## references" in report.lower()
    citation_count = report.count("[") - report.count("[]")  # Rough estimate

    # Check required sections
    required_sections = [
        "Executive Summary",
        "Industry Snapshot",
        "Case Studies",
        "Recommendations",
        "Cautions",
        "References",
    ]
    missing_sections = [s for s in required_sections if s.lower() not in report.lower()]

    return {
        "word_count": word_count,
        "has_references": has_references,
        "estimated_citations": citation_count,
        "missing_sections": missing_sections,
        "meets_min_length": word_count >= 1500,
    }
