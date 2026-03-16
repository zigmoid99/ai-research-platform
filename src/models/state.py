"""
LangGraph Pipeline State Schema.

This is the central data contract that flows through every node in the
agent graph. Each agent reads from and writes to specific fields in this
state, enabling clean separation of concerns.

Design Principle: The state is a TypedDict (not a Pydantic model) because
LangGraph's reducer system works with TypedDicts. We use Pydantic models
for the nested data structures (sources, case studies, etc.) and convert
to dicts when storing in state.
"""

from datetime import datetime
from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


# ---------------------------------------------------------------------------
# Reducer functions for state fields that accumulate values
# ---------------------------------------------------------------------------

def merge_lists(existing: list, new: list) -> list:
    """Append new items to existing list (used for accumulating sources, etc.)."""
    if existing is None:
        return new or []
    if new is None:
        return existing
    return existing + new


def replace_value(existing: Any, new: Any) -> Any:
    """Replace the existing value entirely (used for status, final_report, etc.)."""
    return new if new is not None else existing


# ---------------------------------------------------------------------------
# Pipeline State — the core data contract
# ---------------------------------------------------------------------------

class PipelineState(TypedDict, total=False):
    """
    Typed state flowing through the LangGraph agent pipeline.
    
    Each field is annotated with a reducer that defines how concurrent
    updates are merged. This enables parallel agent execution.
    
    Flow:
    1. Orchestrator sets vertical + week_id
    2. Source Scout populates raw_sources
    3. Fact Checker produces validated_sources
    4. Quant Analyst extracts quantitative_data
    5. Case Study Extractor fills case_studies
    6. Risk Analyst adds risks
    7. Trend Synthesizer computes trend_analysis
    8. Report Writer generates final_report
    """

    # --- Identity ---
    vertical: Annotated[str, replace_value]            # "finance", "defense", "pharma"
    week_id: Annotated[str, replace_value]             # "2026-W12"

    # --- Data Sourcing Tier (Layer 2) ---
    raw_sources: Annotated[list[dict], merge_lists]    # Raw collected sources with metadata

    # --- Validation & Enrichment Tier (Layer 3) ---
    validated_sources: Annotated[list[dict], merge_lists]  # Post fact-check sources
    rejected_sources: Annotated[list[dict], merge_lists]   # Sources that failed validation

    # --- Analysis & Synthesis Tier (Layer 4) ---
    quantitative_data: Annotated[dict, replace_value]      # Extracted metrics in structured format
    case_studies: Annotated[list[dict], merge_lists]        # Structured company deployments
    risks: Annotated[list[dict], merge_lists]               # Regulatory/ethics concerns
    trend_analysis: Annotated[dict, replace_value]          # Week-over-week deltas

    # --- Report Assembly Tier (Layer 5) ---
    report_sections: Annotated[dict, replace_value]    # Individual report sections
    final_report: Annotated[str, replace_value]        # Complete markdown report
    report_pdf_path: Annotated[str, replace_value]     # Path to rendered PDF

    # --- Execution Metadata ---
    status: Annotated[str, replace_value]              # Current pipeline stage
    errors: Annotated[list[dict], merge_lists]         # Accumulated error records
    execution_log: Annotated[list[dict], merge_lists]  # Agent execution audit trail
    started_at: Annotated[str, replace_value]          # ISO timestamp
    completed_at: Annotated[str, replace_value]        # ISO timestamp


# ---------------------------------------------------------------------------
# Helper to create initial state for a pipeline run
# ---------------------------------------------------------------------------

def create_initial_state(vertical: str, week_id: str | None = None) -> PipelineState:
    """Create a fresh pipeline state for a new weekly run."""
    if week_id is None:
        now = datetime.utcnow()
        week_id = f"{now.year}-W{now.isocalendar()[1]:02d}"

    return PipelineState(
        vertical=vertical,
        week_id=week_id,
        raw_sources=[],
        validated_sources=[],
        rejected_sources=[],
        quantitative_data={},
        case_studies=[],
        risks=[],
        trend_analysis={},
        report_sections={},
        final_report="",
        report_pdf_path="",
        status="initialized",
        errors=[],
        execution_log=[],
        started_at=datetime.utcnow().isoformat(),
        completed_at="",
    )
