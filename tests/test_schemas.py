"""Tests for Pydantic data models."""

from src.models.schemas import Source, CaseStudy, RiskFlag, QuantitativeMetric, SourceCategory


class TestSourceModel:
    def test_create_source(self):
        source = Source(
            url="https://sec.gov/filing/123",
            title="SEC Filing on AI",
            domain="sec.gov",
            credibility_score=0.95,
            category=SourceCategory.GOVERNMENT,
        )
        assert source.url == "https://sec.gov/filing/123"
        assert source.credibility_score == 0.95
        assert source.category == SourceCategory.GOVERNMENT

    def test_source_defaults(self):
        source = Source(url="https://test.com", title="Test")
        assert source.content == ""
        assert source.credibility_score == 0.0
        assert source.collected_at != ""


class TestCaseStudyModel:
    def test_create_case_study(self):
        cs = CaseStudy(
            company_name="JPMorgan Chase",
            use_case="LLM contract review",
            outcomes_quantitative=["95% accuracy", "360K hours saved"],
            source_urls=["https://jpmorgan.com/ai"],
        )
        assert cs.company_name == "JPMorgan Chase"
        assert len(cs.outcomes_quantitative) == 2


class TestRiskFlag:
    def test_create_risk(self):
        risk = RiskFlag(
            risk_type="regulatory",
            description="LLMs used for credit decisions without model validation",
            regulatory_framework="SR 11-7",
            severity="high",
        )
        assert risk.severity == "high"
        assert risk.regulatory_framework == "SR 11-7"
