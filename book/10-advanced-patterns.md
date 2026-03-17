# Chapter 10: Advanced Multi-Agent Patterns

Nine chapters ago, you had an architecture diagram and a set of ideas about what a multi-agent research platform could look like. Now you have a working system — eight agents, three verticals, tested and deployed, running on a weekly cron job.

This chapter is about the next layer. Not more agents or more verticals, but the structural patterns that separate a production-grade AI system from a sophisticated demo. Guardrails that prevent agents from misbehaving in edge cases. Human-in-the-loop checkpoints for when the platform needs to ask before it acts. Evaluation frameworks for measuring whether the system is actually getting better. Communication architectures — debate, reflection, hierarchy — that unlock capabilities no single agent has alone.

These patterns appear after the foundation is solid. If you skipped straight to this chapter, go back and build the platform first. The patterns here are extensions. They assume a working `StateGraph`, a validated agent tier, and a pipeline that can already produce a coherent report. What follows builds on all of it.

---

## LLM Guardrails: Constraining Agent Output

The fact that your agents use Pydantic models for output validation already puts you ahead of most production AI deployments. But schema validation is the minimum floor, not the full story. A valid JSON object can still contain hallucinated statistics, injected prompt text from a malicious source, or a risk analysis that cites papers that don't exist.

Guardrails are the layer between your LLM calls and the rest of your pipeline. Think of them as middleware: every call that goes into an agent and every response that comes back passes through a set of checks. The checks are cheap; the costs of skipping them are not.

### Input Guardrails

Input guardrails run before the LLM is called. They exist to prevent three classes of problems:

1. **Prompt injection** — source content that includes instructions designed to hijack the agent's behavior
2. **Token limit violations** — context windows that exceed model limits, causing truncation or errors
3. **PII leakage** — personally identifiable information that should not reach a cloud API

```python
# src/guardrails/input_guards.py

import re
from dataclasses import dataclass
from typing import Optional

INJECTION_PATTERNS = [
    r"ignore previous instructions",
    r"disregard all prior",
    r"forget everything above",
    r"system:\s*you are now",
    r"<\|im_start\|>",
    r"\[INST\].*?ignore",
]

PII_PATTERNS = {
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d[ -]*?){13,16}\b",
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "phone": r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
}


@dataclass
class InputGuardResult:
    passed: bool
    blocked_reason: Optional[str] = None
    sanitized_content: Optional[str] = None
    token_estimate: int = 0


def check_prompt_injection(text: str) -> InputGuardResult:
    """Detect prompt injection attempts in source content."""
    lower = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower):
            return InputGuardResult(
                passed=False,
                blocked_reason=f"Potential prompt injection detected: pattern '{pattern}'",
            )
    return InputGuardResult(passed=True, sanitized_content=text)


def redact_pii(text: str) -> InputGuardResult:
    """Redact PII from content before it reaches the LLM."""
    redacted = text
    redactions = {}
    for pii_type, pattern in PII_PATTERNS.items():
        matches = re.findall(pattern, redacted)
        if matches:
            redactions[pii_type] = len(matches)
            redacted = re.sub(pattern, f"[REDACTED_{pii_type.upper()}]", redacted)
    
    return InputGuardResult(
        passed=True,
        sanitized_content=redacted,
        blocked_reason=f"Redacted: {redactions}" if redactions else None,
    )


def check_token_limit(text: str, max_tokens: int = 100_000) -> InputGuardResult:
    """Rough token estimate — 1 token ≈ 4 characters."""
    estimated_tokens = len(text) // 4
    if estimated_tokens > max_tokens:
        truncated = text[: max_tokens * 4]
        return InputGuardResult(
            passed=True,
            sanitized_content=truncated,
            token_estimate=estimated_tokens,
            blocked_reason=f"Content truncated: {estimated_tokens} estimated tokens > {max_tokens} limit",
        )
    return InputGuardResult(passed=True, sanitized_content=text, token_estimate=estimated_tokens)
```

### Output Guardrails

Output guardrails run after the LLM responds. They check three things: schema compliance, citation integrity, and hallucination markers.

```python
# src/guardrails/output_guards.py

import json
from typing import Any, Type
from pydantic import BaseModel, ValidationError
import structlog

logger = structlog.get_logger()

HALLUCINATION_MARKERS = [
    "as of my knowledge cutoff",
    "i don't have real-time",
    "i cannot access the internet",
    "i'm unable to verify",
    "as a language model",
    "according to my training",
    "i should note that i",
]

FABRICATION_SIGNALS = [
    r"\b(100|99\.9)%\s+(?:accuracy|success|adoption)\b",
    r"\$[\d,]+\s+(?:billion|trillion)\b.*\b(?:by 202[5-9])\b",
    r"\ball (?:\w+ ){0,3}companies\b",
    r"\bevery (?:major )?\w+ (?:company|organization|institution)\b",
]


@dataclass
class OutputGuardResult:
    passed: bool
    validated_data: Optional[Any] = None
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_schema_compliance(
    raw_output: str,
    expected_model: Type[BaseModel],
) -> OutputGuardResult:
    """Parse LLM output and validate against Pydantic model."""
    try:
        data = json.loads(raw_output)
        validated = expected_model.model_validate(data)
        return OutputGuardResult(passed=True, validated_data=validated)
    except json.JSONDecodeError as e:
        return OutputGuardResult(
            passed=False,
            failures=[f"Invalid JSON: {e}"],
        )
    except ValidationError as e:
        return OutputGuardResult(
            passed=False,
            failures=[f"Schema validation failed: {e.error_count()} errors", str(e)],
        )


def check_citation_requirements(
    data: dict,
    required_citation_fields: list[str],
    min_citations: int = 1,
) -> OutputGuardResult:
    """Verify that output includes required citations."""
    warnings = []
    failures = []

    for field in required_citation_fields:
        value = data.get(field, [])
        if not value:
            failures.append(f"Required citation field '{field}' is empty")
        elif isinstance(value, list) and len(value) < min_citations:
            warnings.append(
                f"Field '{field}' has {len(value)} citation(s); expected at least {min_citations}"
            )

    return OutputGuardResult(
        passed=len(failures) == 0,
        failures=failures,
        warnings=warnings,
    )


def check_hallucination_markers(text: str) -> OutputGuardResult:
    """Flag known LLM self-disclosure phrases that indicate uncertainty or limits."""
    found = []
    lower = text.lower()
    for marker in HALLUCINATION_MARKERS:
        if marker in lower:
            found.append(marker)

    if found:
        return OutputGuardResult(
            passed=False,
            failures=[f"LLM self-disclosure detected: {found}"],
        )
    return OutputGuardResult(passed=True)
```

### The GuardrailChain Wrapper

The real power of the guardrail system is that it wraps any agent uniformly. You don't have to modify every agent's internals — you wrap the call site.

```python
# src/guardrails/chain.py

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Type
from pydantic import BaseModel
import structlog

from .input_guards import check_prompt_injection, redact_pii, check_token_limit
from .output_guards import (
    validate_schema_compliance,
    check_citation_requirements,
    check_hallucination_markers,
)

logger = structlog.get_logger()


@dataclass
class GuardrailConfig:
    check_injection: bool = True
    redact_pii: bool = True
    max_input_tokens: int = 100_000
    output_schema: Optional[Type[BaseModel]] = None
    required_citation_fields: list[str] = field(default_factory=list)
    min_citations: int = 1
    check_hallucinations: bool = True
    max_retries: int = 2


class GuardrailChain:
    """
    Wraps any agent function with pre/post validation.

    Usage:
        chain = GuardrailChain(config=GuardrailConfig(
            output_schema=QuantAnalysisOutput,
            required_citation_fields=["source_urls"],
        ))
        result = await chain.run(agent_fn, prompt, context)
    """

    def __init__(self, config: GuardrailConfig):
        self.config = config

    async def run(
        self,
        agent_fn: Callable,
        prompt: str,
        context: dict,
        agent_name: str = "unknown",
    ) -> Any:
        log = logger.bind(agent=agent_name)

        # --- Input guardrails ---
        if self.config.check_injection:
            result = check_prompt_injection(prompt)
            if not result.passed:
                log.warning("input_guard_blocked", reason=result.blocked_reason)
                raise ValueError(f"Input blocked by guardrail: {result.blocked_reason}")

        if self.config.redact_pii:
            pii_result = redact_pii(prompt)
            if pii_result.blocked_reason:
                log.info("pii_redacted", summary=pii_result.blocked_reason)
            prompt = pii_result.sanitized_content

        token_result = check_token_limit(prompt, self.config.max_input_tokens)
        if token_result.blocked_reason:
            log.warning("token_limit_truncation", summary=token_result.blocked_reason)
        prompt = token_result.sanitized_content

        # --- Call the agent ---
        attempt = 0
        last_error = None
        while attempt < self.config.max_retries:
            raw_output = await agent_fn(prompt, context)

            # --- Output guardrails ---
            if self.config.check_hallucinations:
                hm_result = check_hallucination_markers(str(raw_output))
                if not hm_result.passed:
                    log.warning("hallucination_marker_detected", failures=hm_result.failures)
                    last_error = hm_result.failures
                    attempt += 1
                    continue

            if self.config.output_schema:
                schema_result = validate_schema_compliance(raw_output, self.config.output_schema)
                if not schema_result.passed:
                    log.warning("schema_validation_failed", failures=schema_result.failures)
                    last_error = schema_result.failures
                    attempt += 1
                    continue
                validated = schema_result.validated_data

                if self.config.required_citation_fields:
                    citation_result = check_citation_requirements(
                        validated.model_dump(),
                        self.config.required_citation_fields,
                        self.config.min_citations,
                    )
                    if not citation_result.passed:
                        log.warning("citation_check_failed", failures=citation_result.failures)
                        last_error = citation_result.failures
                        attempt += 1
                        continue
                    for w in citation_result.warnings:
                        log.info("citation_warning", warning=w)

                log.info("guardrail_passed", attempts=attempt + 1)
                return validated

            log.info("guardrail_passed", attempts=attempt + 1)
            return raw_output

        raise RuntimeError(
            f"Agent '{agent_name}' failed guardrail checks after {self.config.max_retries} attempts. "
            f"Last error: {last_error}"
        )
```

Integrate the chain into any existing agent by replacing the direct LLM call:

```python
# src/agents/quant_analyst.py — modified call site

from src.guardrails.chain import GuardrailChain, GuardrailConfig
from src.models.schemas import QuantAnalysisOutput

_guardrail = GuardrailChain(config=GuardrailConfig(
    output_schema=QuantAnalysisOutput,
    required_citation_fields=["source_urls"],
    min_citations=2,
    check_hallucinations=True,
    max_retries=2,
))

async def run_quant_analyst(state: PipelineState) -> PipelineState:
    prompt = build_quant_prompt(state)
    result = await _guardrail.run(
        agent_fn=llm_client.complete,
        prompt=prompt,
        context={"vertical": state["vertical"]},
        agent_name="quant_analyst",
    )
    return {**state, "quant_analysis": result}
```

> **Blueprint vs. MVP:** The blueprint specifies a guardrails service — a separate microservice that all agents route through, with its own logging database, configurable rule sets per vertical, and a management UI for adjusting thresholds without code deploys. The MVP implements guardrails as a Python module embedded in the same process. The interfaces are the same (`GuardrailChain.run()`); only the deployment model differs. Extracting to a microservice is a straightforward refactor when you need multi-team guardrail governance.

---

## Human-in-the-Loop (HITL) Patterns

Some decisions shouldn't be made by the pipeline alone. A risk analyst flagging a potential regulatory violation. A report that cites a source the model hasn't seen before. A quantitative claim that looks like an outlier but can't be auto-verified. These are moments where the right architecture acknowledges the limits of full automation and asks a human.

LangGraph provides the mechanism: `interrupt_before` and `interrupt_after`. When a graph hits an interrupt, it serializes the entire pipeline state to the checkpoint backend and pauses. A human can inspect the state, modify it, and resume from exactly where it stopped.

### Pattern 1: Approval Gate

The most common HITL pattern is a simple approval gate before a high-stakes output action — in this case, PDF rendering and report publication.

```python
# src/orchestrator.py — modified graph with approval gate

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

def build_pipeline_graph_with_hitl(approval_required: bool = False) -> StateGraph:
    graph = StateGraph(PipelineState)

    graph.add_node("source_scout", run_source_scout)
    graph.add_node("fact_checker", run_fact_checker)
    graph.add_node("deduplicator", run_deduplicator)
    graph.add_node("analysis", run_analysis_tier)
    graph.add_node("report_writer", run_report_writer)
    graph.add_node("human_review", human_review_node)   # new
    graph.add_node("render_pdf", run_pdf_renderer)
    graph.add_node("finalize", finalize_pipeline)

    graph.set_entry_point("source_scout")
    graph.add_edge("source_scout", "fact_checker")
    graph.add_edge("fact_checker", "deduplicator")
    graph.add_edge("deduplicator", "analysis")
    graph.add_edge("analysis", "report_writer")

    if approval_required:
        graph.add_edge("report_writer", "human_review")
        graph.add_conditional_edges(
            "human_review",
            route_after_review,
            {
                "approved": "render_pdf",
                "rejected": "report_writer",   # Re-run with correction context
            },
        )
    else:
        graph.add_edge("report_writer", "render_pdf")

    graph.add_edge("render_pdf", "finalize")
    graph.add_edge("finalize", END)

    return graph


def human_review_node(state: PipelineState) -> PipelineState:
    """
    This node is where the graph pauses for human review.
    The interrupt happens *before* this node executes.
    When resumed, human_approval is set in the state.
    """
    return state  # State already updated by human via resume()


def route_after_review(state: PipelineState) -> str:
    review = state.get("human_review", {})
    return "approved" if review.get("approved", False) else "rejected"
```

Configure the interrupt in the graph compilation:

```python
checkpointer = SqliteSaver.from_conn_string("./data/checkpoints.db")

compiled = build_pipeline_graph_with_hitl(approval_required=True).compile(
    checkpointer=checkpointer,
    interrupt_before=["human_review"],
)
```

When the pipeline reaches `human_review`, LangGraph saves state and blocks. A separate review process — a CLI command, a Slack bot, or a web UI — fetches the saved state, presents the report draft to the reviewer, and resumes:

```python
# src/review/cli_reviewer.py

import asyncio
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console
from rich.markdown import Markdown

console = Console()


async def review_pending_runs():
    checkpointer = SqliteSaver.from_conn_string("./data/checkpoints.db")
    
    pending = checkpointer.list(config={"configurable": {}}, filter={"status": "interrupted"})
    
    for checkpoint in pending:
        thread_id = checkpoint.config["configurable"]["thread_id"]
        state = checkpointer.get(checkpoint.config)
        
        console.print(f"\n[bold yellow]Pending review: {thread_id}[/bold yellow]")
        console.print(Markdown(state["values"]["draft_report"][:3000] + "\n\n..."))
        
        choice = console.input("\n[bold]Approve? (y/n/edit)[/bold]: ").strip().lower()
        
        if choice == "y":
            resume_state = {"human_review": {"approved": True, "reviewer": "analyst"}}
        elif choice == "edit":
            correction = console.input("Correction note: ")
            resume_state = {
                "human_review": {"approved": False, "correction": correction},
            }
        else:
            resume_state = {"human_review": {"approved": False, "correction": "Rejected without comment"}}
        
        await compiled.ainvoke(
            resume_state,
            config={"configurable": {"thread_id": thread_id}},
        )
        console.print(f"[green]Run {thread_id} resumed.[/green]")
```

### Pattern 2: Correction Loop

When a human rejects a report and provides a correction, the pipeline re-runs the `report_writer` node with the correction injected into context. The agent receives both its original inputs and the human's specific note.

```python
# src/agents/report_writer.py — correction-aware prompt

def build_report_prompt(state: PipelineState) -> str:
    correction = state.get("human_review", {}).get("correction")
    correction_block = ""
    if correction:
        correction_block = f"""
## Human Reviewer Correction

A human reviewer flagged the previous draft with the following note:
{correction}

Address this correction explicitly before proceeding with the full report.
"""
    
    return f"""You are a senior research analyst writing a structured intelligence report.
{correction_block}
[rest of prompt...]
"""
```

The graph state persists the correction across runs, so the second attempt has full context on what was wrong with the first.

### Pattern 3: Escalation on Low Confidence

Some HITL is agent-initiated, not scheduler-initiated. When the `risk_analyst` or `fact_checker` returns a confidence score below threshold, the pipeline routes to a human escalation node rather than continuing automatically.

```python
# src/orchestrator.py — confidence-based escalation

def route_after_analysis(state: PipelineState) -> str:
    """Route to human escalation if any analysis agent flagged low confidence."""
    analysis = state.get("analysis_output", {})
    
    low_confidence_agents = [
        agent
        for agent, output in analysis.items()
        if output.get("confidence_score", 1.0) < 0.6
    ]
    
    if low_confidence_agents:
        state["escalation_reason"] = (
            f"Low confidence from: {', '.join(low_confidence_agents)}"
        )
        return "escalate_to_human"
    
    return "report_writer"


async def escalation_node(state: PipelineState) -> PipelineState:
    """
    Notify analyst and attach escalation context.
    Interrupt fires before this node; analyst reviews and resumes.
    """
    return {
        **state,
        "escalation_active": True,
        "escalation_notified_at": datetime.utcnow().isoformat(),
    }
```

> **Blueprint vs. MVP:** The blueprint specifies a full HITL service with a web-based review UI, Slack/email notifications, SLA timers (auto-escalate if not reviewed within 4 hours), and a review audit log. The MVP uses the CLI reviewer above. The LangGraph checkpoint mechanism is identical in both cases — the interface layer is the only delta. A FastAPI endpoint serving the checkpoint state to a React front end is a weekend project once the pipeline interrupts are working.

---

## Evaluation Frameworks for Multi-Agent Systems

"The reports look good" is not an evaluation strategy. When you make changes to prompts, swap models, adjust the source registry, or add new agents, you need to know whether output quality improved or regressed. That requires an evaluation framework: a repeatable process for scoring pipeline outputs against defined dimensions.

### Evaluation Dimensions

For this platform, four dimensions matter:

| Dimension | What it measures | Evaluation method |
|---|---|---|
| **Factual accuracy** | Claims traceable to cited sources | LLM-as-judge + spot checks |
| **Coverage completeness** | Key topics present for the vertical | Rubric prompt against topic checklist |
| **Report quality** | Structure, clarity, executive readability | LLM-as-judge with rubric |
| **Latency** | End-to-end pipeline runtime | Instrumented timing in `execution_log` |

### LLM-as-Judge Pattern

An LLM evaluating another LLM's output sounds circular, but in practice it works well for dimensions like structure and clarity, where the criteria are qualitative but consistent. The key is a precise rubric — not "is this good?" but "does this report include a quantitative metrics section with at least 3 data points, each citing a specific source?"

```python
# src/eval/judge.py

from litellm import acompletion
import json
from dataclasses import dataclass


FACTUAL_ACCURACY_RUBRIC = """
You are evaluating a research report for factual accuracy.

For each factual claim in the report (statistics, dates, company names, monetary figures):
1. Check if the claim is supported by a cited source URL in the report
2. Check if the claim is specific and falsifiable (not vague)
3. Flag any claim that uses absolute language ("all companies", "every organization") without a comprehensive source

Score from 0 to 10:
- 10: Every claim cites a specific source; no unsupported assertions
- 7-9: Most claims cited; 1-2 minor unsupported assertions
- 4-6: Several uncited claims; some hedging language missing
- 0-3: Significant unsupported claims; hallucination markers present

Return JSON: {"score": <int>, "issues": [<str>], "highlights": [<str>]}
"""

COVERAGE_RUBRIC_TEMPLATE = """
You are evaluating whether this {vertical} research report covers the required topic areas.

Required coverage for {vertical} reports:
{required_topics}

For each required topic, determine: fully covered / partially covered / missing.

Score from 0 to 10 based on percentage of required topics covered:
- 10: All topics fully covered
- 7-9: All topics present, some only partially
- 4-6: 70-80% of topics present
- 0-3: Less than 70% coverage

Return JSON: {{"score": <int>, "coverage_map": {{"topic": "status"}}, "missing_topics": [<str>]}}
"""

REQUIRED_TOPICS = {
    "finance": [
        "market adoption statistics",
        "vendor landscape",
        "regulatory environment",
        "risk factors",
        "company case studies (min 3)",
        "quantitative metrics",
    ],
    "defense": [
        "program status",
        "budget data",
        "contractor landscape",
        "geopolitical context",
        "technical readiness level",
    ],
    "pharma": [
        "pipeline data",
        "regulatory approvals",
        "clinical trial results",
        "market size estimates",
        "key players",
    ],
}


@dataclass
class EvalScore:
    dimension: str
    score: float
    issues: list[str]
    highlights: list[str]
    raw_response: str


async def score_factual_accuracy(report_text: str, model: str = "gpt-4o") -> EvalScore:
    response = await acompletion(
        model=model,
        messages=[
            {"role": "system", "content": FACTUAL_ACCURACY_RUBRIC},
            {"role": "user", "content": f"Report to evaluate:\n\n{report_text}"},
        ],
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    data = json.loads(raw)
    return EvalScore(
        dimension="factual_accuracy",
        score=data["score"],
        issues=data.get("issues", []),
        highlights=data.get("highlights", []),
        raw_response=raw,
    )


async def score_coverage(
    report_text: str,
    vertical: str,
    model: str = "gpt-4o",
) -> EvalScore:
    rubric = COVERAGE_RUBRIC_TEMPLATE.format(
        vertical=vertical,
        required_topics="\n".join(f"- {t}" for t in REQUIRED_TOPICS.get(vertical, [])),
    )
    response = await acompletion(
        model=model,
        messages=[
            {"role": "system", "content": rubric},
            {"role": "user", "content": f"Report to evaluate:\n\n{report_text}"},
        ],
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    data = json.loads(raw)
    return EvalScore(
        dimension="coverage",
        score=data["score"],
        issues=data.get("missing_topics", []),
        highlights=[],
        raw_response=raw,
    )
```

### The Eval Runner

The eval runner ties dimensions together, scores a complete pipeline run, and writes results to a leaderboard database.

```python
# src/eval/runner.py

import asyncio
import sqlite3
from datetime import datetime
from pathlib import Path
from dataclasses import asdict

import structlog
from .judge import score_factual_accuracy, score_coverage, EvalScore

logger = structlog.get_logger()

EVAL_DB = Path("./data/eval_leaderboard.db")

INIT_SQL = """
CREATE TABLE IF NOT EXISTS eval_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    vertical TEXT NOT NULL,
    eval_model TEXT NOT NULL,
    prompt_version TEXT,
    agent_model TEXT,
    factual_accuracy REAL,
    coverage REAL,
    composite_score REAL,
    latency_seconds REAL,
    issues TEXT,
    evaluated_at TEXT NOT NULL
);
"""


def init_eval_db():
    conn = sqlite3.connect(EVAL_DB)
    conn.execute(INIT_SQL)
    conn.commit()
    conn.close()


async def evaluate_run(
    run_id: str,
    report_text: str,
    vertical: str,
    latency_seconds: float,
    prompt_version: str = "v1",
    agent_model: str = "gpt-4o-mini",
    eval_model: str = "gpt-4o",
) -> dict:
    """Score a completed pipeline run across all evaluation dimensions."""
    log = logger.bind(run_id=run_id, vertical=vertical)
    log.info("eval_started")

    scores: list[EvalScore] = await asyncio.gather(
        score_factual_accuracy(report_text, model=eval_model),
        score_coverage(report_text, vertical=vertical, model=eval_model),
    )

    score_map = {s.dimension: s for s in scores}
    composite = sum(s.score for s in scores) / len(scores)

    all_issues = []
    for s in scores:
        all_issues.extend(s.issues)

    record = {
        "run_id": run_id,
        "vertical": vertical,
        "eval_model": eval_model,
        "prompt_version": prompt_version,
        "agent_model": agent_model,
        "factual_accuracy": score_map["factual_accuracy"].score,
        "coverage": score_map["coverage"].score,
        "composite_score": round(composite, 2),
        "latency_seconds": latency_seconds,
        "issues": "; ".join(all_issues),
        "evaluated_at": datetime.utcnow().isoformat(),
    }

    _write_to_leaderboard(record)
    log.info("eval_complete", composite_score=record["composite_score"])
    return record


def _write_to_leaderboard(record: dict):
    conn = sqlite3.connect(EVAL_DB)
    conn.execute(
        """INSERT INTO eval_runs
           (run_id, vertical, eval_model, prompt_version, agent_model,
            factual_accuracy, coverage, composite_score, latency_seconds,
            issues, evaluated_at)
           VALUES (:run_id, :vertical, :eval_model, :prompt_version, :agent_model,
                   :factual_accuracy, :coverage, :composite_score, :latency_seconds,
                   :issues, :evaluated_at)""",
        record,
    )
    conn.commit()
    conn.close()


def show_leaderboard(vertical: str = None, limit: int = 20):
    """Print top runs by composite score."""
    conn = sqlite3.connect(EVAL_DB)
    where = f"WHERE vertical = '{vertical}'" if vertical else ""
    rows = conn.execute(
        f"""SELECT run_id, vertical, prompt_version, agent_model,
                   composite_score, factual_accuracy, coverage, latency_seconds
            FROM eval_runs
            {where}
            ORDER BY composite_score DESC
            LIMIT {limit}"""
    ).fetchall()
    conn.close()

    print(f"\n{'Run ID':<20} {'Vertical':<10} {'Prompt':<8} {'Model':<15} "
          f"{'Composite':<10} {'Accuracy':<10} {'Coverage':<10} {'Latency':>8}")
    print("-" * 95)
    for row in rows:
        print(f"{row[0]:<20} {row[1]:<10} {row[2]:<8} {row[3]:<15} "
              f"{row[4]:<10.1f} {row[5]:<10.1f} {row[6]:<10.1f} {row[7]:>7.0f}s")
```

### RAGAS-Style Metrics for RAG Components

The `source_scout` and `fact_checker` agents rely on retrieved content. RAGAS (Retrieval Augmented Generation Assessment) defines metrics specifically for RAG pipelines that complement the report-level evaluation above.

The three RAGAS metrics most applicable here:

**Context Precision** — Of the sources retrieved by `source_scout`, what fraction were actually used in the final report? High context precision means the retrieval is focused; low precision means you're retrieving noise.

**Context Recall** — Did the retrieved sources contain the information needed to answer the research question? Low recall means the platform is missing relevant sources.

**Faithfulness** — Are the claims in the report grounded in the retrieved sources? Low faithfulness is the semantic signature of hallucination: generating content that wasn't in the inputs.

```python
# src/eval/rag_metrics.py

async def compute_faithfulness(
    report_claims: list[str],
    source_contents: list[str],
    model: str = "gpt-4o",
) -> float:
    """
    For each claim in the report, determine if it is supported by
    at least one retrieved source. Returns the fraction supported.
    """
    if not report_claims or not source_contents:
        return 0.0

    sources_block = "\n\n---\n\n".join(source_contents[:10])  # Cap at 10 sources

    prompt = f"""Given these source documents:

{sources_block}

For each of the following claims from a generated report, determine if the claim
is explicitly supported by the sources above (yes/no):

Claims:
{chr(10).join(f"{i+1}. {c}" for i, c in enumerate(report_claims))}

Return JSON: {{"supported": [true/false, ...], "fraction_supported": <float>}}
"""
    response = await acompletion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    data = json.loads(response.choices[0].message.content)
    return data.get("fraction_supported", 0.0)
```

> **Blueprint vs. MVP:** The blueprint specifies integration with the RAGAS library directly, with automated claim extraction via NLP and a reference dataset of ground-truth answers per vertical. The MVP implements the same conceptual metrics with LLM-based evaluation rather than NLP-based claim extraction, which is lower infrastructure cost but higher per-evaluation API cost. When you have 50+ weekly runs and a stable source set, the full RAGAS integration — with its automated claim chunking and faster evaluation — becomes worth the additional setup.

---

## Agent Memory and Learning

Every pipeline run you've built so far is stateless by design. The `PipelineState` object lives for the duration of one run and is discarded. This is intentional: it keeps runs reproducible and prevents stale context from contaminating fresh analysis.

But statelessness has a cost. The platform has no memory of what it found last week. When `trend_synthesizer` looks at AI adoption rates in financial services this week, it starts from scratch rather than building on the delta analysis it completed seven days ago.

### Short-Term: In-Run Context Memory

Within a single run, `PipelineState` already is the memory. Every agent writes structured results into shared state, and every downstream agent can read them. The `report_writer` agent, for example, can reference `risk_flags`, `case_studies`, and `quant_metrics` simultaneously because they're all in the same state object.

What most practitioners miss: the state accumulates enough information that early agents can correct late agents. The `report_writer` can identify contradictions between `fact_checker` output and `quant_analyst` output because both are in scope.

### Long-Term: Cross-Run Memory via the Vector Store

Cross-run memory requires externalizing the important parts of each run's output to a persistent store that future runs can query. The ChromaDB vector store used for deduplication is the natural home for this.

```python
# src/memory/long_term.py

import chromadb
from chromadb.utils import embedding_functions
from datetime import datetime

_client = chromadb.PersistentClient(path="./data/chroma")
_ef = embedding_functions.DefaultEmbeddingFunction()


def store_run_memory(
    run_id: str,
    vertical: str,
    section_name: str,
    content: str,
    metadata: dict = None,
):
    """Store a report section in long-term vector memory."""
    collection = _client.get_or_create_collection(
        name=f"memory_{vertical}",
        embedding_function=_ef,
    )
    collection.upsert(
        ids=[f"{run_id}_{section_name}"],
        documents=[content],
        metadatas=[{
            "run_id": run_id,
            "vertical": vertical,
            "section": section_name,
            "stored_at": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }],
    )


def retrieve_prior_context(
    vertical: str,
    query: str,
    section_filter: str = None,
    n_results: int = 5,
    max_age_weeks: int = 8,
) -> list[dict]:
    """Retrieve relevant content from prior runs."""
    collection = _client.get_or_create_collection(
        name=f"memory_{vertical}",
        embedding_function=_ef,
    )
    
    where_filter = {}
    if section_filter:
        where_filter["section"] = {"$eq": section_filter}
    
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter if where_filter else None,
    )
    
    return [
        {
            "content": doc,
            "metadata": meta,
            "distance": dist,
        }
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]
```

Store memory at the end of each successful run:

```python
# src/orchestrator.py — finalize_pipeline updated

async def finalize_pipeline(state: PipelineState) -> PipelineState:
    # ... existing finalization code ...

    # Store key sections in long-term memory
    if state.get("draft_report"):
        from src.memory.long_term import store_run_memory
        store_run_memory(
            run_id=state["run_id"],
            vertical=state["vertical"],
            section_name="full_report",
            content=state["draft_report"],
            metadata={"week_id": state["week_id"]},
        )
    
    return {**state, "status": "complete"}
```

### The `trend_synthesizer` Cross-Run Pattern

The `trend_synthesizer` agent already uses a form of this via `get_prior_runs()`. What the full long-term memory pattern adds is semantic retrieval rather than chronological retrieval — instead of "give me the last 4 runs," it's "give me prior analysis most relevant to this week's focus query."

```python
# src/agents/trend_synthesizer.py — with semantic memory retrieval

from src.memory.long_term import retrieve_prior_context

async def run_trend_synthesizer(state: PipelineState) -> PipelineState:
    vertical = state["vertical"]
    current_findings = summarize_current_findings(state)

    # Semantic retrieval: find prior runs that addressed similar topics
    prior_context = retrieve_prior_context(
        vertical=vertical,
        query=current_findings,
        section_filter="full_report",
        n_results=3,
        max_age_weeks=8,
    )

    prior_block = ""
    if prior_context:
        prior_block = "\n\n## Relevant Prior Analysis\n"
        for ctx in prior_context:
            meta = ctx["metadata"]
            prior_block += f"\n### {meta.get('week_id', 'Prior week')}\n{ctx['content'][:1500]}\n"

    prompt = f"""You are synthesizing trends in {vertical}...

## Current Week Findings
{current_findings}
{prior_block}

Identify:
1. Trends that are accelerating vs. decelerating compared to prior weeks
2. New developments that weren't present in prior analysis
3. Any prior predictions that can now be validated or refuted
"""
    # ... rest of agent ...
```

The result is a `trend_synthesizer` that builds genuine institutional memory: week over week, its analysis becomes richer because it can contextualize current findings against a growing corpus of prior work.

---

## Multi-Agent Communication Patterns

The pipeline you've built is essentially linear with a single parallel fan-out at the analysis tier. That covers most production use cases. But there are research problems where linear flow isn't the right structure — where the quality of the output depends on adversarial pressure, iterative refinement, or hierarchical delegation.

### Hierarchical: Supervisor-Specialist

In the hierarchical pattern, a supervisor agent receives the research brief and decomposes it into sub-tasks, each delegated to a specialist sub-agent. The supervisor synthesizes results and decides whether the output meets the standard.

This is distinct from the current architecture, where the orchestrator (LangGraph) handles task sequencing deterministically. In the hierarchical pattern, the *supervisor agent itself* makes routing decisions using LLM reasoning.

```python
# src/patterns/hierarchical.py

async def supervisor_agent(state: PipelineState) -> PipelineState:
    """
    A supervisor that dynamically decomposes the research brief
    and assigns tasks to specialist agents.
    """
    brief = state.get("research_brief", "")
    
    decomposition_prompt = f"""
You are a research director. Given this brief, decompose it into 2-4 focused
sub-tasks and assign each to the appropriate specialist.

Available specialists: quant_analyst, risk_analyst, case_study_extractor, trend_synthesizer

Brief: {brief}

Return JSON: {{
    "tasks": [
        {{"specialist": "<name>", "focus": "<specific question>", "priority": "high|medium|low"}},
        ...
    ]
}}
"""
    response = await llm_client.complete(decomposition_prompt)
    task_plan = json.loads(response)
    
    # Execute tasks in priority order, passing outputs forward
    results = {}
    for task in sorted(task_plan["tasks"], key=lambda t: {"high": 0, "medium": 1, "low": 2}[t["priority"]]):
        specialist = task["specialist"]
        specialist_state = {**state, "focus_query": task["focus"]}
        result = await SPECIALIST_REGISTRY[specialist](specialist_state)
        results[specialist] = result
    
    return {**state, "supervisor_results": results}
```

### Debate: Bull/Bear Analysis

The debate pattern is particularly powerful for risk analysis. Two agents with opposing mandates argue their case; a judge synthesizes the best-supported conclusion.

```python
# src/patterns/debate.py

from litellm import acompletion
import asyncio

BULL_SYSTEM = """You are a bull-case analyst. Your job is to build the strongest
possible affirmative case for the trend described. Cite specific evidence. Be specific
about timelines, magnitudes, and mechanisms. Do not hedge or present counterarguments —
the opposing analyst will handle that. End with a confidence score (1-10)."""

BEAR_SYSTEM = """You are a bear-case analyst. Your job is to build the strongest
possible case against the trend described — why it will fail, stall, or be overstated.
Cite specific evidence for the risks. Be specific. Do not present the bull case —
the opposing analyst will handle that. End with a confidence score (1-10)."""

JUDGE_SYSTEM = """You are a synthesis judge. You will receive a bull case and bear case
on the same topic. Your job is to:
1. Identify the strongest evidence from each side
2. Identify where the two analyses agree
3. Produce a calibrated synthesis: not a compromise, but the position best supported
   by the combined evidence
4. Assign an overall outlook: Positive / Cautious / Negative, with confidence 1-10"""


async def run_debate(topic: str, evidence: str) -> dict:
    """
    Run the bull/bear debate pattern on a topic with supporting evidence.
    Returns the synthesized judgment.
    """
    user_prompt = f"""
Topic: {topic}

Supporting evidence from retrieved sources:
{evidence}
"""
    # Run bull and bear analyses in parallel
    bull_response, bear_response = await asyncio.gather(
        acompletion(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": BULL_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
        ),
        acompletion(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": BEAR_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
        ),
    )

    bull_case = bull_response.choices[0].message.content
    bear_case = bear_response.choices[0].message.content

    # Judge synthesizes
    judge_response = await acompletion(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": f"Bull case:\n{bull_case}\n\nBear case:\n{bear_case}",
            },
        ],
        response_format={"type": "json_object"},
    )

    return {
        "bull_case": bull_case,
        "bear_case": bear_case,
        "synthesis": json.loads(judge_response.choices[0].message.content),
    }
```

Integrate this into the `risk_analyst` agent for any risk flag with severity `"high"`:

```python
# src/agents/risk_analyst.py — debate integration

async def run_risk_analyst(state: PipelineState) -> PipelineState:
    # ... existing risk analysis ...
    
    high_severity_risks = [r for r in risk_flags if r.severity == "high"]
    debate_results = {}
    
    for risk in high_severity_risks:
        evidence = "\n".join(
            s.content[:500] for s in state["validated_sources"][:5]
        )
        debate = await run_debate(
            topic=f"Risk: {risk.description}",
            evidence=evidence,
        )
        debate_results[risk.risk_type] = debate
    
    return {**state, "risk_flags": risk_flags, "risk_debates": debate_results}
```

### Reflection: Self-Critiquing Agents

The reflection pattern adds an internal critic. After an agent produces output, a second LLM pass critiques that output against a quality rubric, and the agent revises until it passes.

```python
# src/patterns/reflection.py

async def reflective_agent(
    generate_fn: Callable,
    critique_rubric: str,
    initial_input: str,
    max_iterations: int = 3,
    pass_threshold: float = 7.5,
) -> tuple[str, int]:
    """
    Run generate → critique → revise loop until quality threshold is met.
    Returns (final_output, iterations_taken).
    """
    output = await generate_fn(initial_input)
    
    for iteration in range(max_iterations):
        critique_prompt = f"""
{critique_rubric}

Output to evaluate:
{output}

Return JSON: {{"score": <float 0-10>, "issues": [<str>], "suggestions": [<str>]}}
"""
        critique_response = await acompletion(
            model="gpt-4o",
            messages=[{"role": "user", "content": critique_prompt}],
            response_format={"type": "json_object"},
        )
        critique = json.loads(critique_response.choices[0].message.content)
        
        if critique["score"] >= pass_threshold:
            return output, iteration + 1
        
        # Revise with critique context
        revision_prompt = f"""
{initial_input}

Previous attempt:
{output}

Quality critique (score: {critique['score']}/10):
Issues: {'; '.join(critique['issues'])}
Suggestions: {'; '.join(critique['suggestions'])}

Produce a revised version that addresses these specific issues.
"""
        output = await generate_fn(revision_prompt)
    
    return output, max_iterations
```

> **Blueprint vs. MVP:** The blueprint specifies all three communication patterns (hierarchical, debate, reflection) as first-class pipeline options, selectable per-vertical via the source registry YAML. A `defense.yaml` entry like `analysis_pattern: debate` would automatically route risk analysis through the debate pattern. The MVP implements each pattern as a standalone module. Wiring them into the LangGraph routing logic as configuration-driven options is a natural next step once you've validated the pattern quality with manual testing.

---

## Tool Use and Function Calling

The eight agents built throughout this book call LLMs and operate on state — but they don't reach out to live systems mid-run. The `source_scout` collects content upfront; every downstream agent works from that snapshot. This is intentional: it makes runs reproducible and keeps cost predictable.

But there are real use cases for agents that can call tools during reasoning: the `quant_analyst` needing a precise compound growth rate calculation, the `fact_checker` needing to verify a current stock price, the `report_writer` needing to format a chart.

LangGraph's `ToolNode` makes this straightforward.

### Defining Tools for Agent Use

```python
# src/tools/agent_tools.py

from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
import math


@tool
def compound_growth_rate(
    initial_value: float,
    final_value: float,
    periods: int,
) -> dict:
    """
    Calculate Compound Annual Growth Rate (CAGR).
    
    Args:
        initial_value: Starting value
        final_value: Ending value
        periods: Number of periods (years)
    
    Returns:
        dict with cagr_percent and interpretation
    """
    if initial_value <= 0 or periods <= 0:
        return {"error": "initial_value and periods must be positive"}
    
    cagr = (final_value / initial_value) ** (1 / periods) - 1
    return {
        "cagr_percent": round(cagr * 100, 2),
        "interpretation": f"{round(cagr * 100, 1)}% annual growth over {periods} years",
    }


@tool
def calculate_market_penetration(
    addressable_market: float,
    current_adoption: float,
) -> dict:
    """
    Calculate current market penetration percentage and headroom.
    
    Args:
        addressable_market: Total addressable market (same units as current_adoption)
        current_adoption: Current market size or adoption count
    
    Returns:
        dict with penetration_percent and headroom_percent
    """
    if addressable_market <= 0:
        return {"error": "addressable_market must be positive"}
    
    penetration = (current_adoption / addressable_market) * 100
    return {
        "penetration_percent": round(penetration, 2),
        "headroom_percent": round(100 - penetration, 2),
    }


@tool  
def web_search(query: str) -> str:
    """
    Search the web for current information to verify a claim.
    
    Args:
        query: Search query string
    
    Returns:
        Top search result snippets
    """
    search = DuckDuckGoSearchRun()
    return search.run(query)


QUANT_TOOLS = [compound_growth_rate, calculate_market_penetration]
FACT_CHECKER_TOOLS = [web_search]
```

### Integrating ToolNode into the Graph

```python
# src/orchestrator.py — tool-enabled agents

from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI

quant_model = ChatOpenAI(model="gpt-4o-mini").bind_tools(QUANT_TOOLS)
fact_check_model = ChatOpenAI(model="gpt-4o-mini").bind_tools(FACT_CHECKER_TOOLS)

quant_tool_node = ToolNode(QUANT_TOOLS)
fact_check_tool_node = ToolNode(FACT_CHECKER_TOOLS)


def should_use_quant_tools(state: PipelineState) -> str:
    """Check if the quant analyst's last message requested a tool call."""
    messages = state.get("quant_messages", [])
    if messages and hasattr(messages[-1], "tool_calls") and messages[-1].tool_calls:
        return "quant_tools"
    return "continue"


# In graph construction:
graph.add_node("quant_analyst", run_quant_analyst_with_tools)
graph.add_node("quant_tools", quant_tool_node)
graph.add_conditional_edges(
    "quant_analyst",
    should_use_quant_tools,
    {"quant_tools": "quant_tools", "continue": "risk_analyst"},
)
graph.add_edge("quant_tools", "quant_analyst")  # Loop back after tool use
```

The loop — agent → tool node → agent — is the ReAct pattern (Reason, Act). The agent reasons about what tool it needs, calls it, incorporates the result, and continues reasoning until no further tool calls are needed.

### ReAct vs. Structured Tool Use

ReAct is flexible but harder to bound. An agent in a ReAct loop can call tools in unpredictable sequences and use variable numbers of tool calls. For production pipelines where latency and cost are measured, consider the alternative: structured tool use, where the agent is prompted to identify exactly which tool calls are needed, make them all in one batch, and then synthesize results in a single final call.

```python
# Structured tool use pattern — predictable cost and latency

async def quant_analyst_structured(state: PipelineState) -> PipelineState:
    # Phase 1: Identify needed calculations
    planning_prompt = f"""
Given these quantitative findings, identify which calculations are needed.
Available tools: compound_growth_rate, calculate_market_penetration

Findings: {state['validated_sources_summary']}

Return JSON: {{
    "calculations_needed": [
        {{"tool": "<name>", "args": {{...}}, "reason": "<why>"}},
        ...
    ]
}}
"""
    plan = json.loads(await llm_client.complete(planning_prompt))
    
    # Phase 2: Execute all tool calls
    tool_results = {}
    for calc in plan["calculations_needed"]:
        tool_fn = {"compound_growth_rate": compound_growth_rate,
                   "calculate_market_penetration": calculate_market_penetration}[calc["tool"]]
        tool_results[calc["reason"]] = tool_fn.invoke(calc["args"])
    
    # Phase 3: Synthesize with results in context
    synthesis_prompt = f"""
Produce the quantitative analysis section using these pre-computed results:
{json.dumps(tool_results, indent=2)}

Original findings: {state['validated_sources_summary']}
"""
    analysis = await llm_client.complete(synthesis_prompt)
    return {**state, "quant_analysis_text": analysis}
```

Structured tool use trades flexibility for predictability: you always pay for exactly three LLM calls (plan, execute, synthesize), regardless of how many calculations the agent decides it needs.

---

## Prompt Engineering at Scale

Eight agents, three verticals, multiple prompt versions, an A/B testing framework, and a desire to change any prompt without deploying code: this is the prompt management problem. Ad-hoc strings scattered across agent files don't scale. A prompt registry does.

### The Prompt Registry Pattern

```python
# src/prompts/registry.py

from pathlib import Path
from typing import Optional
import yaml
from string import Template
import structlog

logger = structlog.get_logger()

PROMPTS_DIR = Path(__file__).parent / "versions"


class PromptRegistry:
    """
    Loads prompts from versioned YAML files.
    
    Prompt files live in src/prompts/versions/<agent>/<version>.yaml
    Each file contains: system_prompt, user_prompt_template, version, notes
    """
    
    def __init__(self, prompts_dir: Path = PROMPTS_DIR):
        self._dir = prompts_dir
        self._cache: dict[str, dict] = {}
    
    def get(
        self,
        agent: str,
        version: str = "latest",
        **template_vars,
    ) -> dict[str, str]:
        """
        Load a prompt for an agent, optionally at a specific version.
        Returns {"system": str, "user": str}.
        """
        cache_key = f"{agent}:{version}"
        if cache_key not in self._cache:
            self._cache[cache_key] = self._load(agent, version)
        
        prompt_data = self._cache[cache_key]
        
        return {
            "system": prompt_data["system_prompt"],
            "user": Template(prompt_data["user_prompt_template"]).safe_substitute(
                **template_vars
            ),
        }
    
    def _load(self, agent: str, version: str) -> dict:
        if version == "latest":
            version = self._find_latest_version(agent)
        
        path = self._dir / agent / f"{version}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Prompt not found: {path}")
        
        data = yaml.safe_load(path.read_text())
        logger.info("prompt_loaded", agent=agent, version=data.get("version"))
        return data
    
    def _find_latest_version(self, agent: str) -> str:
        agent_dir = self._dir / agent
        if not agent_dir.exists():
            raise FileNotFoundError(f"No prompts directory for agent: {agent}")
        
        versions = sorted(
            [p.stem for p in agent_dir.glob("v*.yaml")],
            reverse=True,
        )
        if not versions:
            raise FileNotFoundError(f"No versioned prompts for agent: {agent}")
        return versions[0]
    
    def list_versions(self, agent: str) -> list[str]:
        agent_dir = self._dir / agent
        return sorted([p.stem for p in agent_dir.glob("v*.yaml")])


# Singleton used across all agents
registry = PromptRegistry()
```

A prompt YAML file follows this structure:

```yaml
# src/prompts/versions/risk_analyst/v2.yaml

version: "v2"
notes: "Added explicit regulatory framework mapping; improved severity calibration"
created: "2026-02-15"

system_prompt: |
  You are a senior risk analyst specializing in enterprise AI deployment risk.
  Your analysis focuses on three categories: regulatory, operational, and reputational.
  For each risk, you identify the specific regulatory framework that applies (SR 11-7,
  EU AI Act, FDA guidance, NIST AI RMF) and assign severity based on likelihood × impact.
  Output is always valid JSON matching the RiskAnalysisOutput schema.

user_prompt_template: |
  ## Research Context
  Vertical: ${vertical}
  Week: ${week_id}
  
  ## Validated Sources (${source_count} sources)
  ${sources_summary}
  
  ## Identified Facts (${fact_count} facts)
  ${facts_summary}
  
  Analyze risk factors. Return JSON with: risk_flags[], overall_risk_level,
  confidence_score, key_regulatory_frameworks[].
```

Use the registry in any agent:

```python
# src/agents/risk_analyst.py

from src.prompts.registry import registry

async def run_risk_analyst(state: PipelineState) -> PipelineState:
    prompts = registry.get(
        agent="risk_analyst",
        version=state.get("prompt_version", "latest"),
        vertical=state["vertical"],
        week_id=state["week_id"],
        source_count=len(state["validated_sources"]),
        sources_summary=build_sources_summary(state),
        fact_count=len(state.get("validated_facts", [])),
        facts_summary=build_facts_summary(state),
    )
    
    response = await llm_client.complete(
        system=prompts["system"],
        user=prompts["user"],
    )
    # ...
```

### A/B Testing Prompts

With versioned prompts and the eval framework, A/B testing is straightforward: run the same pipeline twice with different prompt versions, compare eval scores.

```python
# src/eval/ab_test.py

async def run_prompt_ab_test(
    vertical: str,
    agent: str,
    version_a: str,
    version_b: str,
    n_runs: int = 3,
) -> dict:
    """
    Run the pipeline n_runs times with each prompt version,
    compare eval scores.
    """
    results = {"version_a": [], "version_b": []}
    
    for i in range(n_runs):
        for version, label in [(version_a, "version_a"), (version_b, "version_b")]:
            run_id = f"ab_{agent}_{version}_{i}"
            state = create_initial_state(vertical, run_id=run_id)
            state["prompt_version"] = version  # Override for this agent
            
            start = time.monotonic()
            final_state = await compiled_graph.ainvoke(
                state,
                config={"configurable": {"thread_id": run_id}},
            )
            latency = time.monotonic() - start
            
            score = await evaluate_run(
                run_id=run_id,
                report_text=final_state["draft_report"],
                vertical=vertical,
                latency_seconds=latency,
                prompt_version=version,
            )
            results[label].append(score["composite_score"])
    
    return {
        "agent": agent,
        "version_a": version_a,
        "version_a_avg": sum(results["version_a"]) / n_runs,
        "version_b": version_b,
        "version_b_avg": sum(results["version_b"]) / n_runs,
        "winner": version_a if sum(results["version_a"]) > sum(results["version_b"]) else version_b,
        "delta": abs(sum(results["version_a"]) - sum(results["version_b"])) / n_runs,
    }
```

> **Blueprint vs. MVP:** The blueprint specifies a prompt management UI — a web interface for non-engineers to author, preview, and deploy prompt changes without touching Python. This would wire into the YAML files in the same `versions/` directory. The MVP's YAML-in-Git approach already supports version control, review, and rollback (via `git revert`). The UI layer is additive and doesn't require any backend changes.

---

## Emerging Architectures

The multi-agent space is moving fast. Understanding where the field is heading — and why the architecture decisions made in this book remain sound — requires a brief survey of the alternatives.

### CrewAI and AutoGen

**CrewAI** is a high-level framework for defining agent "crews" with roles, goals, and backstories. It abstracts orchestration behind a declarative API. The appeal is speed: you can define a crew in 30 lines and have agents collaborating out of the box. The limitation is the abstraction — when something goes wrong mid-pipeline or you need custom routing logic, the framework's defaults become constraints. CrewAI is excellent for prototyping and simple sequential workflows. It's less suitable for production pipelines that require precise state management, conditional branching, and checkpoint-based retry.

**AutoGen** (from Microsoft Research) takes a conversation-centric approach: agents communicate through a shared message thread, and orchestration emerges from message routing rules. AutoGen's strength is in dialogue-heavy use cases where agents genuinely need to negotiate. For a research pipeline where the flow is deterministic and the output is a structured document, the conversational overhead adds complexity without benefit.

**What the LangGraph approach gives you that they don't:**
- Type-safe state with explicit schema at every step
- Visual graph topology that's inspectable and debuggable
- First-class checkpoint support (interrupts, resume, retry)
- Conditional routing that's plain Python, not framework DSL
- No magic: you can read exactly what happens at every edge

The graph-based model is more verbose than CrewAI but more explicit. In production, explicitness wins.

### The Agent Mesh Pattern

The agent mesh is the emerging successor to the agent pipeline. In a mesh, agents are not statically wired; they register their capabilities and discover each other at runtime. A coordinator agent issues a task, queries the mesh for agents that can fulfill sub-tasks, and assembles a dynamic pipeline for each run.

The conceptual architecture:

```
┌─────────────────────────────────────────────────────────┐
│                     Agent Mesh                          │
│                                                         │
│  ┌─────────────┐     capability     ┌───────────────┐  │
│  │ Coordinator │  ─────────────────▶│ Agent Registry │  │
│  └──────┬──────┘    discovery       └───────────────┘  │
│         │                                   ▲           │
│         │ delegates tasks                   │ registers  │
│         ▼                                   │           │
│  ┌─────────────────────────────────────┐    │           │
│  │  quant_analyst  │  risk_analyst     │────┘           │
│  │  fact_checker   │  trend_synthesizer│                │
│  └─────────────────────────────────────┘                │
└─────────────────────────────────────────────────────────┘
```

The mesh pattern is more flexible but harder to reason about — a system where agents discover each other dynamically is a distributed system, with all the observability and failure mode complexity that implies. The pattern is most valuable when the set of available agents is genuinely variable: different verticals or tenants might have different agent sets, and dynamic discovery handles that cleanly. For a fixed eight-agent pipeline, the static LangGraph topology is preferable.

### Model Context Protocol (MCP)

Anthropic's Model Context Protocol (MCP) is an emerging standard for how LLMs interface with external tools. Rather than each agent implementing its own tool-calling schema, MCP defines a universal protocol: a server exposes tools and resources, and any MCP-compliant LLM client can discover and call them.

The significance for multi-agent systems: if every agent in your pipeline speaks MCP, you can swap tool implementations without touching agent code. The `fact_checker`'s web search tool could be backed by DuckDuckGo today and Google Search API tomorrow, and the agent code wouldn't change.

MCP support is arriving in LiteLLM and is already present in Claude. Watch this space: in 18 months, MCP for tool interfaces will likely be as standard as OpenAI's function calling schema is today.

### Why Graph-Based Orchestration Remains the Production Standard

The alternatives — CrewAI, AutoGen, agent mesh — are real and improving. But for production pipelines deployed in regulated or high-stakes verticals (finance, defense, pharma), the requirements don't change: explicit state, deterministic routing, checkpoint recovery, testability. Graph-based orchestration with LangGraph satisfies all of them. The other frameworks optimize for speed of development; LangGraph optimizes for production reliability.

The right question is not "which framework is best?" but "what stage of development am I at?" CrewAI is the right answer for Week 1 prototype. LangGraph is the right answer for the system that runs in production 52 weeks a year.

---

## What's Next

The full source code for everything in this book — every agent, every YAML, every pattern in this chapter — lives at [github.com/zigmoid99/ai-research-platform](https://github.com/zigmoid99/ai-research-platform).

Fork it. The code is designed to be extended, not preserved. The source registry YAML makes adding new verticals a 30-minute task. LiteLLM makes swapping in a self-hosted model a one-line config change. The guardrail module wraps any agent without modifying its internals. These design decisions were made deliberately to lower the cost of your changes.

### Three Weekend Projects

If you want to extend the platform in concrete directions, these three projects each take a weekend and result in something materially useful:

**1. Add a Streamlit Dashboard**

The platform currently surfaces output as PDFs and CLI logs. A Streamlit dashboard that reads from the SQLite metadata database and displays reports, eval scores, and run history gives non-technical stakeholders direct access to the platform's output. You'll need to connect to `pipeline_runs.db`, parse the `output_path` column to find report PDFs, and build three views: run history, report reader, and eval leaderboard. The eval runner from this chapter provides the data; Streamlit provides the rendering. Total new code: under 300 lines.

**2. Implement the Debate Pattern for Risk Analysis**

The bull/bear debate pattern in this chapter is fully defined but not wired into the default pipeline. Implementing it for the `risk_analyst` requires three additions: the two opponent agents in `src/patterns/debate.py` (shown above), an update to `run_risk_analyst()` that calls `run_debate()` for high-severity risks, and a change to the report template that renders the debate summary alongside the risk table. The output quality improvement on adversarial risk topics is immediate and visible.

**3. Build an Eval Harness and Publish Results**

The eval runner in this chapter produces scores, but scoring is only useful if you track them over time and share them. Build the harness: run the pipeline on the same seed queries once per week for four weeks, varying the agent model (`gpt-4o-mini` vs. `gpt-4o` vs. a self-hosted Mistral instance). Log results to the leaderboard database. Write up the results as a blog post or a GitHub Gist. The exercise forces you to think concretely about what "better" means for your use case — which is more valuable than any individual quality improvement.

### A Final Thought

There is a meaningful distinction between using AI and building AI systems. Using AI is prompting a model, reviewing its output, iterating. It is valuable and it's becoming a universal skill. Building AI systems is defining the architecture, managing the state, writing the guardrails, measuring the quality, and operating the infrastructure — knowing when the system fails and why.

This book is about the latter. The patterns in it — typed state, validated outputs, LLM-as-judge evaluation, human-in-the-loop gates, prompt versioning — are not specific to this platform. They transfer to any production AI system you build, in any domain, on any stack.

The agents are yours now.

---

*End of Chapter 10 — and of this book.*
