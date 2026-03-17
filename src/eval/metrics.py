"""
Evaluation metrics for scoring pipeline outputs.

Each metric checks one dimension of report quality and returns
a normalized 0-1 score. Metrics are composable — the EvalRunner
in runner.py combines them into an overall scorecard.

Design: Metrics use only the PipelineState dict. No LLM calls
required (those go in the LLM-as-judge module, a future addition).
"""

import re
from dataclasses import dataclass


@dataclass
class MetricResult:
    """Result from a single evaluation metric."""
    name: str
    score: float           # 0.0 to 1.0
    details: str           # Human-readable explanation
    passed: bool           # Did it meet the threshold?
    threshold: float = 0.5 # Minimum score to pass


# ---------------------------------------------------------------------------
# Source Coverage Score
# ---------------------------------------------------------------------------

# Expected minimum sources per vertical for a quality report
VERTICAL_SOURCE_MINIMUMS = {
    "finance": 8,
    "defense": 6,
    "pharma": 7,
}
DEFAULT_SOURCE_MINIMUM = 5


def source_coverage_score(state: dict) -> MetricResult:
    """
    Check validated source count against expected minimum per vertical.

    A report with fewer sources than the minimum is likely to have
    gaps in coverage. Score scales linearly from 0 (no sources) to
    1 (meets or exceeds minimum).
    """
    vertical = state.get("vertical", "unknown")
    validated = state.get("validated_sources", [])
    count = len(validated)
    minimum = VERTICAL_SOURCE_MINIMUMS.get(vertical, DEFAULT_SOURCE_MINIMUM)

    score = min(count / minimum, 1.0) if minimum > 0 else 1.0

    return MetricResult(
        name="Source Coverage",
        score=round(score, 2),
        details=f"{count}/{minimum} validated sources for {vertical} vertical",
        passed=score >= 0.7,
        threshold=0.7,
    )


# ---------------------------------------------------------------------------
# Factual Density Score
# ---------------------------------------------------------------------------

def factual_density_score(state: dict) -> MetricResult:
    """
    Ratio of cited claims to total substantive sentences in the report.

    Counts sentences that contain quantitative claims (numbers, percentages)
    and checks what fraction have accompanying citations. A good research
    report should cite sources for most quantitative claims.
    """
    report = state.get("final_report", "")
    if not report:
        return MetricResult(
            name="Factual Density",
            score=0.0,
            details="No report generated",
            passed=False,
        )

    # Find sentences with quantitative claims
    sentences = re.split(r'[.!?]+', report)
    quant_pattern = re.compile(r'\d+[\d,.]*\s*%|\$[\d,.]+|\d+[\d,.]*\s*(billion|million|thousand|percent)', re.IGNORECASE)
    citation_pattern = re.compile(r'\[.*?\]\(https?://.*?\)|\[\d+\]|\(https?://[^\s)]+\)')

    quant_sentences = [s for s in sentences if quant_pattern.search(s)]
    cited_quant = [s for s in quant_sentences if citation_pattern.search(s)]

    if not quant_sentences:
        # No quantitative claims — check overall citation presence
        total_citations = len(citation_pattern.findall(report))
        score = min(total_citations / 5, 1.0)
        return MetricResult(
            name="Factual Density",
            score=round(score, 2),
            details=f"{total_citations} citations found, no quantitative claims to verify",
            passed=score >= 0.5,
            threshold=0.5,
        )

    score = len(cited_quant) / len(quant_sentences)

    return MetricResult(
        name="Factual Density",
        score=round(score, 2),
        details=f"{len(cited_quant)}/{len(quant_sentences)} quantitative claims have citations",
        passed=score >= 0.5,
        threshold=0.5,
    )


# ---------------------------------------------------------------------------
# Structural Completeness Score
# ---------------------------------------------------------------------------

REQUIRED_SECTIONS = [
    ("Executive Summary", [r"executive\s+summary", r"##\s*executive"]),
    ("Quantitative Overview", [r"quantitative", r"metrics\s+overview", r"key\s+metrics", r"##\s*quantitative"]),
    ("Case Studies", [r"case\s+stud", r"company\s+deployment"]),
    ("Risk", [r"risk", r"regulatory\s+watch"]),
    ("Methodology", [r"methodology", r"data\s+sources"]),
]


def structural_completeness_score(state: dict) -> MetricResult:
    """
    Check that the report contains all required sections.

    A well-structured report should have: executive summary,
    quantitative overview, case studies, risk assessment, and
    methodology note. Missing sections indicate the report writer
    agent skipped content.
    """
    report = state.get("final_report", "")
    if not report:
        return MetricResult(
            name="Structural Completeness",
            score=0.0,
            details="No report generated",
            passed=False,
        )

    report_lower = report.lower()
    found_sections = []
    missing_sections = []

    for section_name, patterns in REQUIRED_SECTIONS:
        found = any(
            re.search(p, report_lower) for p in patterns
        )
        if found:
            found_sections.append(section_name)
        else:
            missing_sections.append(section_name)

    score = len(found_sections) / len(REQUIRED_SECTIONS)

    details = f"Found {len(found_sections)}/{len(REQUIRED_SECTIONS)} sections"
    if missing_sections:
        details += f". Missing: {', '.join(missing_sections)}"

    return MetricResult(
        name="Structural Completeness",
        score=round(score, 2),
        details=details,
        passed=score >= 0.8,
        threshold=0.8,
    )


# ---------------------------------------------------------------------------
# Readability Score
# ---------------------------------------------------------------------------

def readability_score(state: dict) -> MetricResult:
    """
    Basic readability metrics for the report.

    Checks average sentence length and word complexity. Reports
    should be clear and professional — not academic-dense or
    oversimplified. Target: 15-25 words per sentence average.
    """
    report = state.get("final_report", "")
    if not report:
        return MetricResult(
            name="Readability",
            score=0.0,
            details="No report generated",
            passed=False,
        )

    # Strip markdown formatting for analysis
    clean_text = re.sub(r'```[\s\S]*?```', '', report)  # Remove code blocks
    clean_text = re.sub(r'\[.*?\]\(.*?\)', '', clean_text)  # Remove links
    clean_text = re.sub(r'[#*_|`>-]', '', clean_text)  # Remove markdown chars
    clean_text = re.sub(r'\s+', ' ', clean_text).strip()

    sentences = [s.strip() for s in re.split(r'[.!?]+', clean_text) if len(s.strip()) > 10]

    if not sentences:
        return MetricResult(
            name="Readability",
            score=0.5,
            details="Could not parse sentences from report",
            passed=True,
        )

    # Average sentence length
    avg_words = sum(len(s.split()) for s in sentences) / len(sentences)

    # Score: peak at 20 words/sentence, drops off outside 12-30 range
    if 12 <= avg_words <= 30:
        length_score = 1.0 - abs(avg_words - 20) / 20
    elif avg_words < 12:
        length_score = avg_words / 12
    else:
        length_score = max(0.0, 1.0 - (avg_words - 30) / 30)

    # Word complexity: ratio of long words (>12 chars) to total
    all_words = clean_text.split()
    long_words = [w for w in all_words if len(w) > 12]
    complexity_ratio = len(long_words) / max(len(all_words), 1)
    complexity_score = max(0.0, 1.0 - complexity_ratio * 5)  # Penalize >20% long words

    score = (length_score * 0.6 + complexity_score * 0.4)

    return MetricResult(
        name="Readability",
        score=round(score, 2),
        details=(
            f"Avg sentence length: {avg_words:.1f} words "
            f"(target: 15-25). "
            f"Long word ratio: {complexity_ratio:.1%}"
        ),
        passed=score >= 0.5,
        threshold=0.5,
    )


# ---------------------------------------------------------------------------
# Analysis Depth Score
# ---------------------------------------------------------------------------

def analysis_depth_score(state: dict) -> MetricResult:
    """
    Check that the analysis tier produced meaningful outputs.

    Verifies that quantitative data, case studies, risks, and
    trend analysis all have substantive content — not empty or
    minimal placeholder data.
    """
    scores = []

    # Quantitative data
    quant = state.get("quantitative_data", {})
    metrics = quant.get("metrics", [])
    scores.append(min(len(metrics) / 5, 1.0))  # Target: 5+ metrics

    # Case studies
    cases = state.get("case_studies", [])
    scores.append(min(len(cases) / 3, 1.0))  # Target: 3+ case studies

    # Risks
    risks = state.get("risks", [])
    scores.append(min(len(risks) / 3, 1.0))  # Target: 3+ risks

    # Trend analysis
    trends = state.get("trend_analysis", {})
    trend_items = trends.get("trends", [])
    scores.append(min(len(trend_items) / 3, 1.0))  # Target: 3+ trends

    score = sum(scores) / len(scores) if scores else 0.0

    return MetricResult(
        name="Analysis Depth",
        score=round(score, 2),
        details=(
            f"Metrics: {len(metrics)}, Case studies: {len(cases)}, "
            f"Risks: {len(risks)}, Trends: {len(trend_items)}"
        ),
        passed=score >= 0.5,
        threshold=0.5,
    )


# All available metrics
ALL_METRICS = [
    source_coverage_score,
    factual_density_score,
    structural_completeness_score,
    readability_score,
    analysis_depth_score,
]
