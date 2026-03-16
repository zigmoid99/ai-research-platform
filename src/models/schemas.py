"""
Pydantic models for structured data throughout the pipeline.

These models define the shape of data that agents produce and consume.
They enable structured output parsing from LLMs and provide validation.
"""

from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field, HttpUrl


# ---------------------------------------------------------------------------
# Source & Credibility Models
# ---------------------------------------------------------------------------

class SourceCategory(str, Enum):
    """Categories for source classification."""
    GOVERNMENT = "government"
    ACADEMIC = "academic"
    INDUSTRY_ASSOCIATION = "industry_association"
    NEWS_JOURNALISM = "news_journalism"
    VENDOR_COMMERCIAL = "vendor_commercial"
    RESEARCH_REPORT = "research_report"


class Source(BaseModel):
    """A collected source with metadata."""
    url: str
    title: str
    content: str = ""                       # Extracted text content
    summary: str = ""                       # LLM-generated summary (max 500 words)
    publish_date: str = ""                  # ISO date or best estimate
    domain: str = ""                        # e.g., "sec.gov"
    category: SourceCategory = SourceCategory.NEWS_JOURNALISM
    credibility_score: float = 0.0          # 0.0 - 1.0
    vertical: str = ""
    content_hash: str = ""                  # SHA-256 hash for dedup
    collected_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    collection_method: str = ""             # "web_fetch", "api", "rss"


class ValidatedSource(Source):
    """A source that has passed fact-check and credibility validation."""
    validation_notes: str = ""
    corroboration_count: int = 0           # Number of corroborating sources
    fact_check_passed: bool = True


# ---------------------------------------------------------------------------
# Analysis Models
# ---------------------------------------------------------------------------

class QuantitativeMetric(BaseModel):
    """A single quantitative data point extracted from sources."""
    metric_name: str                        # e.g., "AI adoption rate in banking"
    value: str                              # e.g., "37%"
    context: str = ""                       # e.g., "Fortune 500 financial institutions"
    source_urls: list[str] = []
    confidence: str = "medium"              # "high", "medium", "low"
    change_from_prior: str = ""             # e.g., "+5% WoW"


class CaseStudy(BaseModel):
    """A structured case study of an AI deployment."""
    company_name: str
    industry_subsector: str = ""
    use_case: str
    technology_stack: list[str] = []
    outcomes_quantitative: list[str] = []   # e.g., ["95% accuracy", "360K hours saved"]
    outcomes_qualitative: list[str] = []    # e.g., ["Improved customer satisfaction"]
    implementation_timeline: str = ""       # e.g., "Q3 2025 - Q1 2026"
    source_urls: list[str] = []
    summary: str = ""


class RiskFlag(BaseModel):
    """A regulatory, ethical, or operational risk identified in the vertical."""
    risk_type: str                          # "regulatory", "bias", "workforce", "privacy", "governance"
    description: str
    regulatory_framework: str = ""          # e.g., "GDPR", "HIPAA", "SR 11-7"
    severity: str = "medium"                # "high", "medium", "low"
    affected_subsectors: list[str] = []
    source_urls: list[str] = []
    mitigation_suggestion: str = ""


class TrendDelta(BaseModel):
    """A trend comparison between the current and prior period."""
    metric_name: str
    current_value: str
    prior_value: str = ""
    delta: str = ""                         # e.g., "+12%", "-3 percentage points"
    period: str = ""                        # "week-over-week" or "month-over-month"
    interpretation: str = ""                # Brief narrative of what this means


# ---------------------------------------------------------------------------
# Report Models
# ---------------------------------------------------------------------------

class ReportMetadata(BaseModel):
    """Metadata for a generated report."""
    vertical: str
    week_id: str
    generated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    source_count: int = 0
    case_study_count: int = 0
    metric_count: int = 0
    risk_count: int = 0
    pdf_path: str = ""
    generation_time_seconds: float = 0.0


class Citation(BaseModel):
    """A numbered citation for the report References section."""
    number: int
    author: str = ""
    title: str
    publication: str = ""
    date: str = ""
    url: str
