"""
Integration tests for the pipeline.

These tests verify the LangGraph orchestrator wiring and state flow.
They use mocked LLM responses to test without API calls.
"""

import pytest
from unittest.mock import AsyncMock, patch

from src.models.state import create_initial_state, PipelineState
from src.agents.orchestrator import build_pipeline_graph, should_retry_sourcing


class TestStateCreation:
    """Test pipeline state initialization."""

    def test_create_initial_state(self):
        state = create_initial_state("finance", "2026-W12")
        assert state["vertical"] == "finance"
        assert state["week_id"] == "2026-W12"
        assert state["raw_sources"] == []
        assert state["status"] == "initialized"

    def test_create_state_auto_week(self):
        state = create_initial_state("defense")
        assert state["vertical"] == "defense"
        assert "W" in state["week_id"]  # Auto-generated week ID


class TestConditionalRouting:
    """Test the conditional routing logic."""

    def test_retry_when_few_sources(self):
        state = PipelineState(
            raw_sources=[{"url": "http://test.com"}],
            execution_log=[],
        )
        assert should_retry_sourcing(state) == "retry_sourcing"

    def test_proceed_when_enough_sources(self):
        state = PipelineState(
            raw_sources=[{"url": f"http://test{i}.com"} for i in range(10)],
            execution_log=[],
        )
        assert should_retry_sourcing(state) == "proceed_to_validation"

    def test_stop_retrying_after_max(self):
        state = PipelineState(
            raw_sources=[{"url": "http://test.com"}],
            execution_log=[
                {"agent": "source_scout"},
                {"agent": "source_scout"},
            ],
        )
        assert should_retry_sourcing(state) == "proceed_to_validation"


class TestGraphStructure:
    """Test that the LangGraph is wired correctly."""

    def test_graph_builds_without_error(self):
        graph = build_pipeline_graph()
        assert graph is not None

    def test_graph_has_expected_nodes(self):
        graph = build_pipeline_graph()
        # LangGraph stores nodes in the builder
        node_names = set(graph.nodes.keys())
        expected = {"source_scout", "fact_checker", "deduplicator", "analysis", "report_writer", "finalize"}
        assert expected.issubset(node_names), f"Missing nodes: {expected - node_names}"
