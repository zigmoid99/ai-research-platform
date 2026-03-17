# Chapter 2: LangGraph Orchestration Deep-Dive

The orchestrator is the most architecturally significant file in the platform. It defines the execution topology: which agents run in what order, when to retry, when to abort, and how state flows from one node to the next. Every other file in this project exists in service of the graph defined in `src/agents/orchestrator.py`.

This chapter explains how LangGraph works, why we chose it over simpler alternatives, and how every major design decision in our orchestrator maps to a concrete requirement.

---

## What Is LangGraph, and Why Graph-Based Orchestration?

Before LangGraph, most multi-step LLM workflows used one of two patterns:

**Sequential chains** (LangChain, simple function calls): Step A finishes, then Step B starts, then Step C. Straightforward, but inflexible. You can't express "retry Step A if the result is insufficient" or "run steps B, C, and D in parallel before merging." Every conditional branch requires a wrapper outside the chain itself.

**Autonomous delegation** (CrewAI, AutoGen): A manager agent decides which sub-agents to invoke. More flexible in theory, but the control flow becomes opaque. Debugging why the manager made a particular routing decision requires inspecting free-form LLM outputs rather than deterministic code.

LangGraph takes a different approach. It models a multi-agent workflow as a **directed graph** where:

- **Nodes** are Python functions (synchronous or async) that take state and return partial state updates
- **Edges** define the fixed execution order between nodes
- **Conditional edges** inspect the current state and choose between multiple next nodes at runtime

This gives you the expressiveness of dynamic routing without sacrificing debuggability. The routing logic lives in plain Python functions — `should_retry_sourcing()`, `should_proceed_to_report()` — that you can unit test independently.

The other critical capability is **stateful persistence**. LangGraph's checkpointer saves the full state after each node completes. If the risk analyst crashes after an hour of collection and analysis, you can resume from that exact checkpoint rather than starting over. For a production pipeline running on a cron schedule, this transforms crashes from catastrophic failures into recoverable incidents.

---

## The StateGraph Model: Nodes, Edges, and Conditional Edges

LangGraph's core primitive is `StateGraph`. You initialize it with a **typed state schema** — a `TypedDict` that defines every field that agents will read and write:

```python
from langgraph.graph import StateGraph, END
from src.models.state import PipelineState

graph = StateGraph(PipelineState)
```

The type annotation is not just documentation. LangGraph validates that node return values are valid partial state updates, and it uses the **reducer functions** attached to each field to merge concurrent writes.

### Adding Nodes

A node is any async function with the signature `(state: PipelineState) -> dict`. The return value is a partial state update — a dict containing only the fields this node modifies. You never return the full state; you return only the diff:

```python
graph.add_node("source_scout", source_scout_node)
graph.add_node("fact_checker", fact_check_node)
graph.add_node("deduplicator", deduplication_node)
graph.add_node("analysis", analysis_fan_out)
graph.add_node("report_writer", report_writer_node)
graph.add_node("finalize", finalize_node)
```

Each node name is a string identifier used when wiring edges. The function is an async Python callable that receives the full current state.

### Adding Edges

Static edges declare unconditional execution order:

```python
graph.add_edge("fact_checker", "deduplicator")
graph.add_edge("deduplicator", "analysis")
graph.add_edge("report_writer", "finalize")
graph.add_edge("finalize", END)
```

`END` is a sentinel constant imported from `langgraph.graph`. When execution reaches a node connected to `END`, the pipeline terminates and the final state is returned to the caller.

### Conditional Edges

Conditional edges are where LangGraph earns its complexity cost. The `add_conditional_edges()` call takes three arguments: the source node, a routing function, and a mapping from routing function outputs to target nodes:

```python
graph.add_conditional_edges(
    "source_scout",
    should_retry_sourcing,
    {
        "retry_sourcing": "source_scout",
        "proceed_to_validation": "fact_checker",
    },
)
```

After `source_scout` completes, LangGraph calls `should_retry_sourcing(state)`. The function returns a string, and LangGraph looks up that string in the mapping to determine the next node. A return value of `"retry_sourcing"` loops back to `source_scout` itself; `"proceed_to_validation"` advances to `fact_checker`.

---

## The Pipeline Graph Structure

Here is the complete execution topology of the platform:

```
                   ┌─────────────────┐
                   │  source_scout   │◄──────┐
                   └────────┬────────┘       │
                            │                │
                   should_retry_sourcing()   │
                            │                │
              ┌─────────────┴──────────┐     │
              │ proceed_to_validation  │  retry_sourcing
              ▼                        └─────┘
      ┌───────────────┐
      │  fact_checker │
      └───────┬───────┘
              │  (fixed edge)
              ▼
      ┌───────────────┐
      │  deduplicator │
      └───────┬───────┘
              │  (fixed edge)
              ▼
      ┌───────────────────────────────────────┐
      │           analysis_fan_out            │
      │  ┌────────────┐  ┌──────────────────┐ │
      │  │quant_analyst│  │case_study_extract│ │
      │  └────────────┘  └──────────────────┘ │
      │  ┌─────────────┐  ┌────────────────┐  │
      │  │ risk_analyst│  │trend_synthesizer│  │
      │  └─────────────┘  └────────────────┘  │
      └───────────────┬───────────────────────┘
                      │
             should_proceed_to_report()
                      │
              ┌───────▼────────┐
              │  report_writer │
              └───────┬────────┘
                      │  (fixed edge)
              ┌───────▼────────┐
              │    finalize    │
              └───────┬────────┘
                      │  (fixed edge)
                     END
```

The graph has two conditional routing points, both of which implement the same pattern: fail gracefully rather than hard-abort when minimum thresholds aren't met.

---

## Conditional Routing: `should_retry_sourcing()`

The source scout must collect a minimum of 5 sources before the pipeline advances. If it finds fewer, the routing function loops back to try again — up to two times:

```python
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
```

Several design decisions here are worth examining.

**Retry tracking via `execution_log`.** Rather than adding a separate `retry_count` field to state, we count how many times `source_scout` appears in the execution log. This keeps the state schema clean while still providing an accurate count. Each node appends to `execution_log` on completion, so the log becomes a natural audit trail for retry logic.

**The `merge_lists` reducer.** Notice that `raw_sources` is annotated with `merge_lists` in the state schema:

```python
raw_sources: Annotated[list[dict], merge_lists]
```

This means each retry *appends* to the list rather than replacing it. If the first run finds 3 sources and the retry finds 4 more, `raw_sources` will contain all 7. This is generally what you want — more data — but it also means the deduplicator becomes important for removing any overlap between retry batches.

**Fail-safe on retry exhaustion.** After 2 retries, we proceed regardless. A hard abort here would mean the entire pipeline fails to produce output when sources are temporarily unavailable (e.g., a target API is down). It's better to produce a lower-quality report than no report at all. The downstream report writer handles sparse data gracefully.

---

## Conditional Routing: `should_proceed_to_report()`

After the analysis fan-out, a second conditional edge checks whether we have enough substantive data to write a meaningful report:

```python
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
```

You'll notice both branches return `"write_report"` — this routing function currently behaves identically regardless of data sufficiency. This is intentional for the MVP. The infrastructure for quality gating is in place (the threshold check, the warning log), but the pipeline always proceeds to report writing rather than aborting.

This is a reasonable early-stage trade-off. Before you know your actual data distributions, it's better to generate reports (even thin ones) and monitor quality than to silently abort runs. The `logger.warning()` call ensures that insufficient-data runs are visible in your observability stack so you can tune the threshold later.

---

## The `analysis_fan_out` Node

The four analysis agents — `quant_analyst`, `case_study_extractor`, `risk_analyst`, and `trend_synthesizer` — are logically independent of each other. They all read the same `validated_sources` field and produce different outputs. This is a canonical fan-out pattern.

In LangGraph's production Send API, true parallel execution sends copies of state to multiple nodes simultaneously and merges results. For the MVP, we run them sequentially inside a single `analysis_fan_out` node:

```python
async def analysis_fan_out(state: PipelineState) -> dict:
    """
    Fan-out node: Run quant analyst, case study extractor, risk analyst,
    and trend synthesizer — then merge their results.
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
    ...
    return merged
```

The trend synthesizer runs last deliberately. It's the only analysis agent that *benefits from seeing the other agents' outputs*: it uses the current week's metrics and case studies when computing deltas against historical data. The `intermediate_state` dict passes these upstream results into the trend agent without mutating the main graph state.

---

## Checkpointing with `MemorySaver`

Checkpointing is LangGraph's mechanism for fault-tolerant pipelines. After each node completes successfully, LangGraph serializes the current state to the checkpointer's storage backend. If the process crashes mid-pipeline, you can resume from the last checkpoint rather than restarting.

```python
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
```

`MemorySaver` stores state in a Python dictionary in process memory. This is suitable for development and single-process deployments: if the process dies, checkpoints are lost, but within a single run, each node is checkpointed correctly.

For production, swap `MemorySaver` for `PostgresCheckpointSaver` or `SqliteSaver` — both are provided by LangGraph and work with the same compilation interface. The graph code doesn't change.

---

## `compile_pipeline()` and `run_pipeline()`

The two entry points developers interact with directly are `compile_pipeline()` and `run_pipeline()`.

`compile_pipeline()` (shown above) returns a compiled LangGraph runnable. Compilation validates the graph structure — LangGraph checks that all edge targets are defined nodes, that the entry point is set, and that the state schema is valid. Compilation errors surface at startup rather than mid-execution.

`run_pipeline()` creates the initial state, invokes the compiled graph, and returns the final state:

```python
async def run_pipeline(
    vertical: str,
    week_id: str | None = None,
    thread_id: str | None = None,
) -> PipelineState:
    """
    Execute the full pipeline for a single vertical.
    """
    initial_state = create_initial_state(vertical, week_id)
    thread_id = thread_id or f"{vertical}-{initial_state['week_id']}"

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
```

The `thread_id` is the checkpoint key. If you call `run_pipeline("finance", thread_id="finance-2026-W12")` and the pipeline crashes after `fact_checker`, calling the same function again with the same `thread_id` will skip `source_scout` and `fact_checker` (already checkpointed) and resume from `deduplicator`.

The `config` dict follows LangGraph's convention for passing runtime configuration. The `"configurable"` key is the standard namespace for parameters that don't belong in the graph state but affect execution behavior.

---

## The Full Graph Builder

Putting it all together, `build_pipeline_graph()` constructs the complete directed graph:

```python
def build_pipeline_graph() -> StateGraph:
    """Build the LangGraph pipeline for a single vertical."""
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
```

This is the complete pipeline definition. Every significant behavior of the system — retry logic, fan-out, report gating — is expressed in ~30 lines of graph construction code. The rest of the codebase (the agent functions themselves) can be read and understood independently, because the graph tells you exactly when and how they're called.

---

## Key Takeaways

- **Graph-based orchestration externalizes control flow.** The execution topology lives in `build_pipeline_graph()`, not scattered across agent implementations. Changing the pipeline order, adding a new agent, or inserting a retry loop is a graph edit, not a refactor.

- **Conditional edges enable policy-as-code.** The retry policy (`>= 2 retries, >= 5 sources`) is expressed as a regular Python function you can unit test with mock states. There's no hidden LLM making routing decisions.

- **Reducers are the key to safe state mutations.** `merge_lists` vs `replace_value` on each field determines whether concurrent or sequential writes accumulate or overwrite. Getting this right is essential when agents run in fan-out configurations.

- **Checkpointing is cheap to add and expensive to retrofit.** Compiling with `MemorySaver()` adds essentially no overhead and provides immediate fault-tolerance benefits. Always include it from day one.

- **The `analysis_fan_out` node encapsulates a future parallelism boundary.** When you migrate to LangGraph's `Send()` API for true parallel execution, this single node is the only thing that changes. The rest of the graph is unaffected.
