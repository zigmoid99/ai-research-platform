# Chapter 5: Analysis & Synthesis Tier

The central design decision in the analysis tier is the same decision that defines the whole multi-agent approach: **decompose by output type, not by source**. A single "analysis" prompt handed all validated sources would be simpler to build, but it would produce worse results. A generalist model analyzing 30 sources for everything simultaneously will extract fewer metrics than a model focused solely on quantitative data, produce shallower case studies than one instructed to find only named-company deployments, and generate vaguer risk assessments than one working from a hardcoded vertical-specific regulatory framework.

Four specialized agents each own one extraction task:

| Agent | Output | Key constraint |
|---|---|---|
| `quant_analyst` | Quantitative metrics | Extract only explicit numbers — never estimate |
| `case_study_extractor` | Company deployments | Named companies only, source URL required |
| `risk_analyst` | Regulatory & ethics flags | Must cite a specific framework from the vertical's list |
| `trend_synthesizer` | Week-over-week deltas | Depends on the other three outputs; runs last |

The fan-out architecture also creates a dependency exception that's worth understanding before reading the code: three agents are stateless relative to each other (quant, case study, risk), but the trend synthesizer has a real dependency on their outputs — it needs current metrics and case studies to compute deltas. This is the reason for the `intermediate_state` pattern you'll see in `analysis_fan_out`.

The other cross-cutting pattern in this chapter — structured output parsing — is the most directly transferable to any multi-agent system you build. Every analysis agent returns JSON that maps directly onto Pydantic models, using zero temperature, OpenAI's JSON mode, and a markdown fallback to make that reliability production-grade.

This chapter covers the implementation of each agent, the `intermediate_state` dependency pattern, and the structured output approach in enough depth to adapt it for your own extraction tasks.

---

## The `analysis_fan_out` Pattern: Running Four Agents and Merging Results

The four analysis agents — `quant_analyst`, `case_study_extractor`, `risk_analyst`, and `trend_synthesizer` — are functionally independent. They all read `validated_sources` and write to different state fields. In LangGraph's production architecture, you'd use the `Send()` API to dispatch all four simultaneously. For the MVP, they run sequentially inside a single `analysis_fan_out` node:

```python
async def analysis_fan_out(state: PipelineState) -> dict:
    logger.info("analysis_fan_out_start", vertical=state["vertical"])

    # Run independent analysis agents
    quant_result = await quant_analysis_node(state)
    case_result = await case_study_node(state)
    risk_result = await risk_analysis_node(state)

    # Build intermediate state for trend synthesizer (reads current metrics)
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
    return merged
```

The trend synthesizer runs last deliberately. It's the only agent that reads *other agents' outputs*, not just `validated_sources`. The `intermediate_state` dict packages the three upstream agents' results and passes them to the trend synthesizer without mutating the graph state mid-node — a clean pattern for intra-node dependency.

---

## Quantitative Analyst Agent: Structured Metric Extraction

`src/agents/quant_analyst.py` extracts every measurable data point from validated sources and organizes them by category for the report template.

```python
async def quant_analysis_node(state: PipelineState) -> dict:
    validated_sources = state.get("validated_sources", [])
    vertical = state["vertical"]

    source_texts = []
    for src in validated_sources[:20]:  # Limit for context window
        content = src.get("content", src.get("summary", src.get("content_snippet", "")))
        source_texts.append(
            f"Title: {src.get('title', 'Unknown')}\n"
            f"URL: {src.get('url', '')}\n"
            f"Content: {content[:1500]}\n"
        )

    prompt = f"""Analyze validated sources about AI adoption in the {vertical} industry.
Extract ALL quantitative data points.

For each metric, extract:
1. metric_name: Descriptive name (e.g., "AI adoption rate in Fortune 500 banks")
2. value: The exact number/percentage/amount
3. context: What is specifically being measured
4. category: [adoption_rate, roi, cost_savings, efficiency_gain,
   market_size, investment, headcount, performance, other]
5. source_url: Which source this came from
6. confidence: high/medium/low

Also provide summary statistics:
- total_metrics_found, top_categories, notable_trends

Respond as JSON:
{{
  "metrics": [
    {{"metric_name": "...", "value": "...", "context": "...",
     "category": "...", "source_url": "...", "confidence": "high"}},
  ],
  "summary_stats": {{
    "total_metrics_found": 15,
    "top_categories": ["adoption_rate", "cost_savings"],
    "notable_trends": ["Adoption rates increased 5-10% across subsectors"]
  }}
}}"""

    result = await complete_json(
        prompt=prompt,
        system_prompt=(
            f"You are a quantitative analyst specializing in {vertical} industry metrics. "
            "Extract only explicitly stated numbers — never estimate or extrapolate. "
            "If a metric is approximate (e.g., 'about 40%'), note that in the context."
        ),
    )

    metrics = result.get("metrics", [])
    return {
        "quantitative_data": {"metrics": metrics, "summary_stats": result.get("summary_stats", {})},
        "status": "quant_analysis_complete",
        "execution_log": [{"agent": "quant_analyst", "metrics_extracted": len(metrics)}],
    }
```

The `category` field drives report structure. The report writer template sections — adoption rates, ROI analysis, market sizing — are fed by grouping `metrics` on this field. By enforcing a fixed taxonomy at extraction time, report assembly becomes a simple grouping operation, not another analytical pass.

The `category` taxonomy maps to the `QuantitativeMetric` Pydantic model in `src/models/schemas.py`:

```python
class QuantitativeMetric(BaseModel):
    metric_name: str
    value: str                              # e.g., "37%"
    context: str = ""
    source_urls: list[str] = []
    confidence: str = "medium"
    change_from_prior: str = ""             # Populated by Trend Synthesizer
```

The `change_from_prior` field is blank at this stage — it's populated by the Trend Synthesizer after it computes historical deltas. This separation of concerns keeps each agent focused: the quant analyst extracts current values; the trend synthesizer adds temporal context.

---

## Case Study Extractor Agent: Company Deployment Parsing

`src/agents/case_study_extractor.py` extracts multi-dimensional narratives connecting a company, use case, technology stack, and measurable outcomes.

```python
async def case_study_node(state: PipelineState) -> dict:
    # Prioritize sources flagged as containing case studies
    case_study_sources = [
        s for s in validated_sources
        if s.get("has_case_study") or s.get("relevance_score", 0) >= 0.7
    ]
    if len(case_study_sources) < 5:
        case_study_sources = validated_sources  # Fall back to all sources

    prompt = f"""Analyze these sources about AI in the {vertical} industry and extract
detailed case studies of specific company AI deployments.

For each case study, extract:
1. company_name: Must be a named company (not "a major bank")
2. industry_subsector, use_case, technology_stack
3. outcomes_quantitative: Measurable results (percentages, dollar amounts, time saved)
4. outcomes_qualitative: Non-numeric benefits
5. implementation_timeline, source_urls
6. summary: 3-4 sentence narrative

Requirements:
- Only NAMED companies — no anonymous examples
- Each case study must have at least one source URL
- Note "Not specified" for missing details — do not fabricate

Respond as JSON:
{{
  "case_studies": [
    {{
      "company_name": "JPMorgan Chase",
      "industry_subsector": "Investment Banking",
      "use_case": "LLM-powered contract review",
      "technology_stack": ["GPT-4", "Custom NLP pipeline"],
      "outcomes_quantitative": ["95% accuracy", "360,000 hours saved annually"],
      "outcomes_qualitative": ["Reduced legal review bottleneck"],
      "implementation_timeline": "Q4 2025 — Q1 2026",
      "source_urls": ["https://..."],
      "summary": "JPMorgan Chase deployed..."
    }}
  ]
}}"""

    result = await complete_json(
        prompt=prompt,
        system_prompt=(
            f"You are a technology industry analyst specializing in {vertical}. "
            "Extract only factual case studies explicitly described in the sources. "
            "Do not fabricate or embellish details. If details are missing, note 'Not specified'."
        ),
    )
    case_studies = result.get("case_studies", [])
    return {
        "case_studies": case_studies,
        "execution_log": [{"agent": "case_study_extractor", "case_studies_found": len(case_studies)}],
    }
```

Two instructions drive output quality. The `"must be named company"` constraint prevents the LLM from extracting anonymized references ("a leading bank") that carry no intelligence value. The `"Note 'Not specified' for missing details"` instruction prevents fabrication — without it, LLMs will hallucinate specific technology stacks or timelines when the source doesn't mention them.

---

## Risk & Ethics Agent: Regulatory Framework Matching

`src/agents/risk_analyst.py` is designed around a key insight: generic risk warnings are useless. The agent drives specificity through a hardcoded vertical-specific regulatory framework dictionary:

```python
VERTICAL_FRAMEWORKS = {
    "finance": [
        "SR 11-7 (Model Risk Management)",
        "GDPR (EU General Data Protection Regulation)",
        "CCPA (California Consumer Privacy Act)",
        "SEC AI Guidance",
        "FINRA Rules on Algorithmic Trading",
        "Fair Lending Laws (ECOA, FHA)",
        "Bank Secrecy Act / AML",
        "EU AI Act",
    ],
    "defense": [
        "DoD AI Ethics Principles",
        "Directive 3000.09 (Autonomous Weapons Policy)",
        "ITAR (International Traffic in Arms Regulations)",
        "NATO AI Strategy",
        "Geneva Conventions (applicability to autonomous systems)",
    ],
    "pharma": [
        "FDA AI/ML SaMD Guidance",
        "21 CFR Part 11 (Electronic Records)",
        "HIPAA (Health Insurance Portability and Accountability Act)",
        "EU AI Act (medical devices classification)",
        "ICH E6(R2) GCP Guidelines",
    ],
}
```

This dictionary is hardcoded domain knowledge, not scraped or LLM-generated. The list of relevant regulatory frameworks for a vertical changes slowly — major new regulations take years to pass. Human curation is more reliable than automated discovery for this data.

The risk analysis prompt injects the current week's case studies alongside the source content, so risks are grounded in specific deployments:

```python
case_study_text = "\n\nCase Studies Found:\n" + "\n".join(
    f"- {cs.get('company_name', '?')}: {cs.get('use_case', '?')}"
    for cs in case_studies
)

prompt = f"""...
Relevant regulatory frameworks for {vertical}:
{chr(10).join(f"- {fw}" for fw in frameworks)}

Identify risks in these categories:
1. regulatory: Non-compliance with specific regulations
2. bias: Algorithmic bias, fairness, and discrimination concerns
3. workforce: Job displacement, skill gap, workforce transition
4. privacy: Data protection, PII handling, consent issues
5. governance: Accountability gaps, oversight deficiencies, explainability

For each risk:
- Reference a SPECIFIC regulatory framework from the list above
- Rate severity as high/medium/low
- Identify affected subsectors
- Suggest a concrete mitigation strategy
- Aim for 5-8 distinct risks covering multiple categories."""
```

A risk about "LLM credit scoring without model validation" that cites a specific bank's deployment and references SR 11-7 is actionable. A generic risk about "AI bias in lending" is not.

---

## Trend Synthesizer Agent: Historical Lookback and Delta Computation

The Trend Synthesizer is architecturally distinct from the other three agents: it has memory. It queries both SQLite (pipeline run metadata) and ChromaDB (prior content) to compute week-over-week comparisons.

```python
async def _get_historical_context(vertical: str, current_week: str) -> dict:
    history = {"prior_runs": [], "prior_topics": [], "has_history": False}

    # 1. SQLite: prior run metadata (metrics counts, case study counts, etc.)
    prior_runs = get_prior_runs(vertical, limit=12)
    prior_runs = [r for r in prior_runs if r.get("week_id") != current_week]
    history["prior_runs"] = prior_runs
    history["has_history"] = len(prior_runs) > 0

    # 2. ChromaDB: prior content for topic comparison
    if collection.count() > 0:
        results = await search_similar(
            vertical,
            f"AI adoption {vertical} industry trends latest developments",
            n_results=20,
        )
        history["prior_topics"] = [
            {"title": r.get("title", ""), "url": r.get("url", ""), "week_id": r.get("week_id", "")}
            for r in results
        ]

    return history
```

SQLite provides longitudinal aggregate statistics: source counts, case study counts, and run statuses over 12 weeks. ChromaDB provides topic-level history: which article titles and URLs appeared in prior weeks. Together they enable both metric-level deltas ("adoption rate was 37% last month, 42% this month") and topic-level emergence detection ("agentic AI in compliance is new this week").

When no history exists (the first run for a vertical), the agent returns a baseline status:

```python
if not history["has_history"]:
    return {
        "trend_analysis": {
            "status": "baseline",
            "message": "First report for this vertical — baseline established.",
            "trends": [], "emerging_patterns": [], "anomalies": [],
        },
        "status": "trend_baseline",
    }
```

This is correct behavior, not a workaround. Trend analysis becomes meaningful after 3-4 weeks of accumulated data.

The comparison prompt is injected with three structured text blocks built by deterministic formatting helpers:

```python
def _format_prior_runs(runs: list[dict]) -> str:
    lines = []
    for run in runs[:8]:
        lines.append(
            f"- Week {run.get('week_id', '?')}: "
            f"{run.get('sources_validated', 0)} sources, "
            f"{run.get('case_studies_found', 0)} case studies, "
            f"(status: {run.get('status', '?')})"
        )
    return "\n".join(lines)

def _format_current_data(metrics: list, case_studies: list, risks: list) -> str:
    parts = []
    if metrics:
        parts.append("Metrics this week:")
        for m in metrics[:10]:
            parts.append(f"  - {m.get('metric_name', '?')}: {m.get('value', '?')}")
    if case_studies:
        parts.append("Case studies this week:")
        for cs in case_studies:
            parts.append(f"  - {cs.get('company_name', '?')}: {cs.get('use_case', '?')}")
    return "\n".join(parts) if parts else "No current data available."
```

These helpers transform raw database rows into human-readable text before the LLM sees them. Pre-formatting reduces prompt complexity and focuses the model's analytical task: compare these two structured datasets, not parse raw JSON.

The trend output structure maps to the `TrendDelta` Pydantic model:

```python
class TrendDelta(BaseModel):
    metric_name: str
    current_value: str
    prior_value: str = ""
    delta: str = ""                         # e.g., "+5 percentage points"
    period: str = ""                        # "week-over-week" or "month-over-month"
    interpretation: str = ""
```

The system prompt enforces epistemic honesty: "If insufficient data exists for a comparison, say so explicitly rather than guessing." The `confidence` field in the velocity assessment is the output channel for this uncertainty — `"low"` confidence with explicit reasoning is more honest than a spuriously confident claim based on 2 weeks of data.

---

## Structured Output Parsing: Prompting LLMs to Return JSON Matching Pydantic Schemas

> **Why this section matters most:** Every pattern in the four agents above depends on one foundation — getting reliable JSON out of an LLM call. This is the section to internalize if you're adapting these patterns for your own system.

The most important cross-cutting pattern in the analysis tier is structured output parsing. Every analysis agent uses `complete_json()`:

```python
async def complete_json(prompt: str, system_prompt: str = "", ...) -> dict | list:
    """Generate a structured JSON response from the LLM."""
    json_instruction = "\n\nRespond with valid JSON only. No markdown, no explanation."
    full_prompt = prompt + json_instruction

    result = await complete(
        prompt=full_prompt,
        system_prompt=system_prompt,
        model=model or settings.llm.fast_model,
        temperature=0.0,
        response_format={"type": "json_object"},  # OpenAI JSON mode
    )

    try:
        return json.loads(result)
    except json.JSONDecodeError:
        # Fallback: extract from markdown code blocks
        if "```json" in result:
            json_str = result.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
        raise
```

Three mechanisms cooperate for reliability. **`temperature=0.0`** makes the model maximally deterministic — for structured extraction, consistent and reproducible outputs are more valuable than creative variation. **OpenAI's `response_format={"type": "json_object"}`** constrains the model to produce valid JSON at the API level, eliminating the most common class of parse failures. The **markdown code block fallback** handles the case where the model wraps its response in backticks despite being in JSON mode — a pattern that occurs when following few-shot examples that include backticks.

### Prompt-to-Schema Alignment

The JSON structures requested in prompts mirror the Pydantic model field names exactly. Compare the case study prompt template:

```json
{
  "company_name": "JPMorgan Chase",
  "use_case": "LLM-powered contract review",
  "technology_stack": ["GPT-4"],
  "outcomes_quantitative": ["95% accuracy"],
  "source_urls": ["https://..."]
}
```

Against the `CaseStudy` Pydantic model:

```python
class CaseStudy(BaseModel):
    company_name: str
    use_case: str
    technology_stack: list[str] = []
    outcomes_quantitative: list[str] = []
    source_urls: list[str] = []
```

Field names are identical. This alignment is deliberate — it enables direct instantiation without field mapping and makes Pydantic validation trivially cheap. When a prompt change causes a field name to shift, the validation error surfaces immediately rather than producing silently malformed state:

```python
# Validate and normalize before storing
from src.models.schemas import CaseStudy
validated = [CaseStudy(**cs).model_dump() for cs in result["case_studies"]]
```

---

## Key Takeaways

- **Fan-out with a dependency exception.** Three agents are stateless (quant, case study, risk). The trend synthesizer has a real dependency on the other three's outputs. The `intermediate_state` pattern handles this dependency cleanly within the fan-out batch.

- **Structured output parsing requires multi-layer enforcement.** Zero temperature, OpenAI JSON mode, and markdown fallback together produce reliable JSON. Any single mechanism has a non-trivial failure rate in production.

- **Prompt-to-schema alignment is a discipline, not an accident.** When your prompt's example JSON matches your Pydantic model field names exactly, you eliminate an entire class of runtime errors.

- **`VERTICAL_FRAMEWORKS` encodes domain expertise deterministically.** Regulatory framework knowledge belongs in code (reviewable, versionable, auditable), not in a prompt where it might be forgotten or hallucinated.

- **First-run baseline handling is mandatory.** Any system comparing current data to historical data must explicitly handle the no-history case. Returning `"status": "baseline"` is correct behavior, not a workaround.
