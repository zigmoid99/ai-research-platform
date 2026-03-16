# Chapter 1: Architecture & Design Decisions

## The Problem: Automated Industry Intelligence at Scale

Imagine you need a weekly report on how AI is being adopted across the financial services industry. A human analyst would:

1. Read 20-30 articles, papers, and regulatory filings
2. Cross-reference statistics across multiple sources
3. Identify notable company deployments (case studies)
4. Flag regulatory and ethical concerns
5. Write a structured report with citations

This takes 15-20 hours per week, per industry vertical. For 9 verticals, that's 135-180 analyst hours weekly — roughly $200,000-$400,000/year in labor costs.

Our platform automates this using a team of specialized AI agents, each handling one part of the workflow. The total cost? Under $500/week in API calls.

## The Four-Tier Agent Architecture

The platform implements a hierarchical architecture with clear separation of concerns:

```
Tier 1: Orchestration      → Manages execution flow, retry logic, state
Tier 2: Data Sourcing      → Collects raw data from web + APIs
Tier 3: Validation         → Fact-checks, scores credibility, deduplicates
Tier 4: Analysis           → Extracts metrics, case studies, risks
Tier 5: Report Assembly    → Writes and renders the final deliverable
```

### Why This Decomposition?

The tiers map to fundamentally different cognitive tasks:

**Sourcing** requires breadth — cast a wide net across many sources. The agent needs to handle HTTP errors, rate limits, and diverse data formats. It doesn't need deep reasoning.

**Validation** requires judgment — is this source credible? Do these numbers agree? This is where you need the LLM's analytical capability, but the scope is narrow (evaluate one claim at a time).

**Analysis** requires synthesis — what patterns emerge across 20 validated sources? This needs the LLM's full reasoning power with maximum context.

**Report Writing** requires structured creativity — transform JSON data into a readable narrative that follows a strict template. Different skill set than analysis.

By separating these, we can:
- Use cheaper/faster models for sourcing and validation
- Use powerful models for analysis and writing
- Test each tier independently
- Retry a failed tier without re-running everything

## Technology Selection: The MVP Stack

### LangGraph: Why Graph-Based Orchestration?

The blueprint specifies both LangGraph and CrewAI. We chose LangGraph exclusively for the MVP because:

**1. Explicit control flow.** LangGraph's graph model makes the execution path visible and debuggable. You define nodes (agents) and edges (transitions) — there's no magic delegation.

```python
graph.add_node("source_scout", source_scout_node)
graph.add_node("fact_checker", fact_check_node)
graph.add_edge("source_scout", "fact_checker")  # Explicit!
```

**2. Conditional routing.** When the source scout finds fewer than 5 sources, we retry automatically:

```python
graph.add_conditional_edges(
    "source_scout",
    should_retry_sourcing,   # Returns "retry" or "proceed"
    {
        "retry_sourcing": "source_scout",
        "proceed_to_validation": "fact_checker",
    },
)
```

This is hard to express cleanly in CrewAI's delegation model.

**3. Checkpointing.** LangGraph natively supports saving state after each node. If the risk analyst crashes, you resume from after the case study extractor — not from scratch.

**4. Learning depth.** Building with LangGraph teaches you the fundamentals of agent orchestration. CrewAI is a higher-level abstraction that hides these details. For your goal of demonstrating AI architecture skills, LangGraph is the right choice.

### LiteLLM: Provider Abstraction

The blueprint specifies self-hosted Llama 3.3 70B. For the MVP, we use cloud APIs (OpenAI, Anthropic) because:
- No GPU infrastructure to manage
- Superior reasoning quality (GPT-4o > Llama 70B for complex synthesis)
- Faster iteration cycles

But we don't hard-code the provider. LiteLLM gives us a unified interface:

```python
# Works with OpenAI
response = await litellm.acompletion(model="gpt-4o", messages=[...])

# Swap to local Llama via vLLM — same code!
response = await litellm.acompletion(model="openai/http://localhost:8000/v1/llama-70b", messages=[...])
```

This means migrating to self-hosted models is a configuration change, not a code rewrite.

### Model Tiering: Cost Optimization

Not every agent needs GPT-4o. We use model tiering:

| Task | Model | Why |
|------|-------|-----|
| Report writing, case study extraction, risk analysis | GPT-4o | Needs complex reasoning and long-form generation |
| Fact-checking, credibility scoring, claim extraction | GPT-4o-mini | Structured evaluation tasks — fast and cheap |
| Embeddings | text-embedding-3-small | Good quality at low cost for dedup |

This reduces API costs by approximately 60% compared to using GPT-4o for everything.

### ChromaDB: Zero-Config Vector Store

The blueprint specifies Qdrant. For the MVP, ChromaDB is better because:
- No server to run (embedded mode)
- Python-native API
- Sufficient for our scale (thousands of documents, not millions)
- Easy migration path to Qdrant later (same embedding + similarity paradigm)

## The State Schema: Data Contract Between Agents

The most important design decision is the **state schema** — the TypedDict that flows through every node:

```python
class PipelineState(TypedDict, total=False):
    vertical: str                  # "finance", "defense", "pharma"
    week_id: str                   # "2026-W12"
    raw_sources: list[dict]        # From source scout
    validated_sources: list[dict]  # From fact checker
    quantitative_data: dict        # From quant analyst
    case_studies: list[dict]       # From case study extractor
    risks: list[dict]              # From risk analyst
    final_report: str              # From report writer
    status: str                    # Current pipeline stage
    errors: list[dict]             # Accumulated errors
```

This is the **data contract** between agents. Each agent reads specific fields and writes to specific fields. The orchestrator doesn't need to know how each agent works internally — it only needs to know which fields they produce.

### Reducer Functions

LangGraph uses "reducers" to handle state updates:

```python
# Lists MERGE (source_scout adds to raw_sources, not replaces)
raw_sources: Annotated[list[dict], merge_lists]

# Scalars REPLACE (status overwrites previous value)
status: Annotated[str, replace_value]
```

This enables parallel execution — if two agents write to the same list field concurrently, their results are merged rather than overwritten.

## What's Next

In Chapter 2, we'll dive deep into the LangGraph orchestrator — how the graph is constructed, how conditional routing works, and how checkpointing enables fault tolerance. We'll trace a complete pipeline execution from start to finish.

## Key Takeaways

1. **Decompose by cognitive task** — sourcing, validation, analysis, and writing are fundamentally different operations that benefit from specialization
2. **Use explicit orchestration** — LangGraph's graph model gives you visibility and control that implicit delegation (CrewAI) does not
3. **Abstract the LLM layer** — LiteLLM lets you swap providers without code changes
4. **Tier your models** — use powerful models only where needed; cheap models everywhere else
5. **Design the state schema first** — it's the contract between agents; get it right early
