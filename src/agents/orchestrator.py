"""
Central Orchestrator — LangGraph Pipeline Builder.

This is the heart of the multi-agent system. It defines the directed graph
of agent nodes, edges (including conditional routing), and manages the
stateful execution pipeline with checkpointing.

Architecture:
    source_scout → fact_checker → deduplicator → [quant_analyst, case_study, risk_analyst, trend_synthesizer] → report_writer

The quant_analyst, case_study_extractor, risk_analyst, and trend_synthesizer
run in PARALLEL after deduplication, since they're independent of each other.
This is a key advantage of graph-based orchestration over sequential chains.

Learning Notes:
- LangGraph represents workflows as directed graphs with typed state
- Each node is an async function that reads/writes to the shared state
- Conditional edges enable dynamic routing (e.g., retry if not enough sources)
- Checkpointing enables failure recovery — resume from last successful node
"""

from datetime import datetime

import structlog
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.models.state import PipelineState, create_initial_state
from src.agents.source_scout import source_scout_node
from src.agents.fact_checker import fact_check_node
from src.agents.deduplicator import deduplication_node
from src.agents.quant_analyst import quant_analysis_node
from src.agents.case_study_extractor import case_study_node
from src.agents.risk_analyst import risk_analysis_node
from src.agents.trend_synthesizer import trend_synthesis_node
from src.agents.report_writer import report_writer_node

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Conditional Routing Functions
# ---------------------------------------------------------------------------

def should_retry_sourcing(state: PipelineState) -> str:
    """
    Decide whether to retry source collection or proceed to validation.
    
    Blueprint rule: Minimum 5 sources required to proceed.
    Retry up to 2 times (tracked via execution_log).
    """
    raw_sources = state.get("raw_sources", [])
    min_sources = 5

    if len(raw_sources) >= min_sources:
        return "proceed_to_validation"

    # Check retry count
    retries = sum(
        1 for log in state.get("execution_log", [])
        if log.get("agent") == "source_scout"
    )

    if retries >= 2:
        logger.warning(
            "source_retry_exhausted",
            sources_found=len(raw_sources),
            retries=retries,
        )
        return "proceed_to_validation"  # Proceed with what we have

    logger.info("source_retry", sources_found=len(raw_sources), retries=retries)
    return "retry_sourcing"


def should_proceed_to_report(state: PipelineState) -> str:
    """
    After analysis agents complete, decide whether to write the report.
    
    Check that we have minimum required data for a useful report.
    """
    quant_data = state.get("quantitative_data", {})
    case_studies = state.get("case_studies", [])
    metrics = quant_data.get("metrics", [])

    has_enough_data = len(metrics) >= 3 or len(case_studies) >= 2

    if has_enough_data:
        return "write_report"

    logger.warning(
        "insufficient_data_for_report",
        metrics=len(metrics),
        case_studies=len(case_studies),
    )
    return "write_report"  # Write anyway with whatever we have (MVP behavior)


# ---------------------------------------------------------------------------
# Analysis Fan-Out / Fan-In Node
# ---------------------------------------------------------------------------

async def analysis_fan_out(state: PipelineState) -> dict:
    """
    Fan-out node: Run quant analyst, case study extractor, risk analyst,
    and trend synthesizer — then merge their results.
    
    In LangGraph, true parallel execution would use a Send() API or separate
    branches. For the MVP, we run them sequentially but structure them as
    independent operations that could be parallelized.
    
    The trend synthesizer runs last in this batch because it benefits from
    seeing the quant and case study results when comparing to history.
    """
    logger.info("analysis_fan_out_start", vertical=state["vertical"])

    # Run analysis agents (independent of each other)
    quant_result = await quant_analysis_node(state)
    case_result = await case_study_node(state)
    risk_result = await risk_analysis_node(state)

    # Build intermediate state for trend synthesizer (it reads current metrics)
    intermediate_state = {
        **state,
        "quantitative_data": quant_result.get("quantitative_data", {}),
        "case_studies": case_result.get("case_studies", []),
        "risks": risk_result.get("risks", []),
    }
    trend_result = await trend_synthesis_node(intermediate_state)

    # Merge all results
    merged = {
        "quantitative_data": quant_result.get("quantitative_data", {}),
        "case_studies": case_result.get("case_studies", []),
        "risks": risk_result.get("risks", []),
        "trend_analysis": trend_result.get("trend_analysis", {}),
        "status": "analysis_complete",
        "execution_log": (
            quant_result.get("execution_log", [])
            + case_result.get("execution_log", [])
            + risk_result.get("execution_log", [])
            + trend_result.get("execution_log", [])
        ),
    }

    # Propagate any errors
    errors = (
        quant_result.get("errors", [])
        + case_result.get("errors", [])
        + risk_result.get("errors", [])
        + trend_result.get("errors", [])
    )
    if errors:
        merged["errors"] = errors

    logger.info(
        "analysis_fan_out_complete",
        metrics=len(merged["quantitative_data"].get("metrics", [])),
        case_studies=len(merged["case_studies"]),
        risks=len(merged["risks"]),
        trends=len(merged["trend_analysis"].get("trends", [])),
    )

    return merged


async def finalize_node(state: PipelineState) -> dict:
    """Final node: Mark pipeline as complete and record timestamp."""
    return {
        "status": "pipeline_complete",
        "completed_at": datetime.utcnow().isoformat(),
    }


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_pipeline_graph() -> StateGraph:
    """
    Build the LangGraph pipeline for a single vertical.
    
    Graph structure:
    
        [source_scout] 
              |
        (conditional: enough sources?)
              |
        [fact_checker]
              |
        [deduplicator]   ← NEW: vector similarity dedup
              |
        [analysis_fan_out]  (quant + case_study + risk + trend in sequence)
              |
        (conditional: enough data?)
              |
        [report_writer]
              |
        [finalize]
              |
            END
    """
    # Create the graph with our state schema
    graph = StateGraph(PipelineState)

    # Add nodes
    graph.add_node("source_scout", source_scout_node)
    graph.add_node("fact_checker", fact_check_node)
    graph.add_node("deduplicator", deduplication_node)
    graph.add_node("analysis", analysis_fan_out)
    graph.add_node("report_writer", report_writer_node)
    graph.add_node("finalize", finalize_node)

    # Set entry point
    graph.set_entry_point("source_scout")

    # Add edges with conditional routing
    graph.add_conditional_edges(
        "source_scout",
        should_retry_sourcing,
        {
            "retry_sourcing": "source_scout",
            "proceed_to_validation": "fact_checker",
        },
    )

    # fact_checker → deduplicator → analysis
    graph.add_edge("fact_checker", "deduplicator")
    graph.add_edge("deduplicator", "analysis")

    graph.add_conditional_edges(
        "analysis",
        should_proceed_to_report,
        {
            "write_report": "report_writer",
        },
    )

    graph.add_edge("report_writer", "finalize")
    graph.add_edge("finalize", END)

    return graph


def compile_pipeline(checkpointer=None):
    """
    Compile the pipeline graph with optional checkpointing.
    
    Args:
        checkpointer: LangGraph checkpointer for persistence.
                     Use MemorySaver() for MVP, PostgresCheckpointSaver for prod.
    
    Returns:
        Compiled LangGraph runnable
    """
    graph = build_pipeline_graph()

    if checkpointer is None:
        checkpointer = MemorySaver()

    compiled = graph.compile(checkpointer=checkpointer)
    logger.info("pipeline_compiled")
    return compiled


# ---------------------------------------------------------------------------
# Pipeline Execution
# ---------------------------------------------------------------------------

async def run_pipeline(
    vertical: str,
    week_id: str | None = None,
    thread_id: str | None = None,
) -> PipelineState:
    """
    Execute the full pipeline for a single vertical.
    
    Args:
        vertical: Industry vertical to process ("finance", "defense", "pharma")
        week_id: Optional week identifier (auto-generated if None)
        thread_id: Optional thread ID for checkpointing (enables resume)
        
    Returns:
        Final pipeline state with all results
        
    Example:
        result = await run_pipeline("finance")
        print(result["final_report"])
    """
    initial_state = create_initial_state(vertical, week_id)
    thread_id = thread_id or f"{vertical}-{initial_state['week_id']}"

    logger.info(
        "pipeline_start",
        vertical=vertical,
        week_id=initial_state["week_id"],
        thread_id=thread_id,
    )

    pipeline = compile_pipeline()

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    # Execute the graph
    final_state = await pipeline.ainvoke(initial_state, config=config)

    logger.info(
        "pipeline_complete",
        vertical=vertical,
        status=final_state.get("status"),
        sources=len(final_state.get("validated_sources", [])),
        case_studies=len(final_state.get("case_studies", [])),
        report_length=len(final_state.get("final_report", "")),
    )

    return final_state
