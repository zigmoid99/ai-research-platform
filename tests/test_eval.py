"""Tests for the evaluation framework."""

import pytest
from src.eval.metrics import (
    source_coverage_score,
    factual_density_score,
    structural_completeness_score,
    readability_score,
    analysis_depth_score,
)
from src.eval.runner import EvalRunner, EvalReport


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def complete_state():
    """A pipeline state with good-quality data across all dimensions."""
    return {
        "vertical": "finance",
        "week_id": "2026-W12",
        "validated_sources": [
            {"url": f"https://source{i}.com", "title": f"Source {i}"}
            for i in range(10)
        ],
        "quantitative_data": {
            "metrics": [
                {"name": f"Metric {i}", "value": f"{i * 10}%"}
                for i in range(6)
            ]
        },
        "case_studies": [
            {"company": "JPMorgan", "use_case": "Contract review"},
            {"company": "Goldman Sachs", "use_case": "Risk modeling"},
            {"company": "Citadel", "use_case": "Trading signals"},
        ],
        "risks": [
            {"type": "regulatory", "description": "SR 11-7 compliance"},
            {"type": "bias", "description": "Lending model bias"},
            {"type": "privacy", "description": "Customer data exposure"},
        ],
        "trend_analysis": {
            "trends": [
                {"metric": "Adoption rate", "delta": "+5%"},
                {"metric": "Investment", "delta": "+12%"},
                {"metric": "Headcount", "delta": "-3%"},
            ]
        },
        "final_report": (
            "# Executive Summary\n\n"
            "AI adoption in financial services reached 37% in Q3 2026 "
            "[McKinsey](https://mckinsey.com/report).\n\n"
            "## Quantitative Overview\n\n"
            "| Metric | Value |\n|---|---|\n| Adoption | 37% |\n\n"
            "Revenue grew to $5.2 billion [SEC Filing](https://sec.gov/f).\n\n"
            "## Company Case Studies\n\n"
            "JPMorgan deployed contract review AI with 95% accuracy "
            "[Bloomberg](https://bloomberg.com/article).\n\n"
            "## Risk & Regulatory Watch\n\n"
            "SR 11-7 compliance remains the primary regulatory concern.\n\n"
            "## Trend Analysis\n\n"
            "Week-over-week adoption increased by 5 percentage points.\n\n"
            "## Methodology\n\n"
            "This report analyzed 10 validated sources from government, "
            "academic, and journalism domains."
        ),
    }


@pytest.fixture
def empty_state():
    """A pipeline state with no data."""
    return {
        "vertical": "finance",
        "week_id": "2026-W12",
        "validated_sources": [],
        "quantitative_data": {},
        "case_studies": [],
        "risks": [],
        "trend_analysis": {},
        "final_report": "",
    }


@pytest.fixture
def minimal_state():
    """A pipeline state with minimal data."""
    return {
        "vertical": "defense",
        "week_id": "2026-W12",
        "validated_sources": [
            {"url": "https://darpa.mil/news", "title": "DARPA AI Initiative"},
            {"url": "https://dod.gov/report", "title": "DoD AI Strategy"},
        ],
        "quantitative_data": {"metrics": [{"name": "Budget", "value": "$2B"}]},
        "case_studies": [{"company": "Palantir", "use_case": "ISR analytics"}],
        "risks": [{"type": "security", "description": "Classification concerns"}],
        "trend_analysis": {"trends": [{"metric": "Spending", "delta": "+8%"}]},
        "final_report": "# Brief Report\n\nSome content here.",
    }


# ---------------------------------------------------------------------------
# Source Coverage Tests
# ---------------------------------------------------------------------------

class TestSourceCoverage:
    def test_full_coverage(self, complete_state):
        result = source_coverage_score(complete_state)
        assert result.score >= 0.9
        assert result.passed

    def test_no_sources(self, empty_state):
        result = source_coverage_score(empty_state)
        assert result.score == 0.0
        assert not result.passed

    def test_partial_coverage(self, minimal_state):
        result = source_coverage_score(minimal_state)
        assert 0.0 < result.score < 1.0


# ---------------------------------------------------------------------------
# Factual Density Tests
# ---------------------------------------------------------------------------

class TestFactualDensity:
    def test_well_cited_report(self, complete_state):
        result = factual_density_score(complete_state)
        assert result.score > 0.0
        assert "citation" in result.details.lower() or "quantitative" in result.details.lower()

    def test_empty_report(self, empty_state):
        result = factual_density_score(empty_state)
        assert result.score == 0.0
        assert not result.passed


# ---------------------------------------------------------------------------
# Structural Completeness Tests
# ---------------------------------------------------------------------------

class TestStructuralCompleteness:
    def test_complete_report(self, complete_state):
        result = structural_completeness_score(complete_state)
        assert result.score >= 0.8
        assert result.passed

    def test_empty_report(self, empty_state):
        result = structural_completeness_score(empty_state)
        assert result.score == 0.0

    def test_partial_report(self):
        state = {
            "final_report": (
                "# Executive Summary\n\nSome findings.\n\n"
                "## Risk Watch\n\nSome risks."
            )
        }
        result = structural_completeness_score(state)
        assert 0.0 < result.score < 1.0
        assert "Missing" in result.details


# ---------------------------------------------------------------------------
# Readability Tests
# ---------------------------------------------------------------------------

class TestReadability:
    def test_normal_prose(self, complete_state):
        result = readability_score(complete_state)
        assert result.score > 0.3
        assert "sentence length" in result.details.lower()

    def test_empty_report(self, empty_state):
        result = readability_score(empty_state)
        assert result.score == 0.0


# ---------------------------------------------------------------------------
# Analysis Depth Tests
# ---------------------------------------------------------------------------

class TestAnalysisDepth:
    def test_full_analysis(self, complete_state):
        result = analysis_depth_score(complete_state)
        assert result.score >= 0.8
        assert result.passed

    def test_empty_analysis(self, empty_state):
        result = analysis_depth_score(empty_state)
        assert result.score == 0.0

    def test_partial_analysis(self, minimal_state):
        result = analysis_depth_score(minimal_state)
        assert 0.0 < result.score < 1.0


# ---------------------------------------------------------------------------
# EvalRunner Tests
# ---------------------------------------------------------------------------

class TestEvalRunner:
    def test_run_complete_state(self, complete_state):
        runner = EvalRunner()
        report = runner.run(complete_state)
        assert isinstance(report, EvalReport)
        assert report.overall_score > 0.0
        assert len(report.metrics) == 5
        assert report.vertical == "finance"
        assert report.week_id == "2026-W12"

    def test_run_empty_state(self, empty_state):
        runner = EvalRunner()
        report = runner.run(empty_state)
        assert report.overall_score == 0.0
        assert not report.passed

    def test_custom_threshold(self, complete_state):
        runner = EvalRunner(pass_threshold=0.99)
        report = runner.run(complete_state)
        # With a very high threshold, even a good state might not pass
        assert report.pass_threshold == 0.99

    def test_summary_output(self, complete_state):
        runner = EvalRunner()
        report = runner.run(complete_state)
        summary = report.summary()
        assert "EVALUATION REPORT" in summary
        assert "finance" in summary
        assert "PASS" in summary or "FAIL" in summary

    def test_custom_metrics(self, complete_state):
        runner = EvalRunner(metrics=[source_coverage_score])
        report = runner.run(complete_state)
        assert len(report.metrics) == 1
        assert report.metrics[0]["name"] == "Source Coverage"
