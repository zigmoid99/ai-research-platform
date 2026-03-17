# Chapter 7: Testing Multi-Agent Systems

Testing a multi-agent LLM pipeline requires a different mental model than testing a conventional web service. In a conventional service, you stub a database and assert that the output equals a known string. In an LLM pipeline, the output is stochastic — same input, different phrasing, every time. The test suite that tries to assert `final_report == expected_report` will be brittle, flaky, and eventually abandoned.

This chapter describes the testing strategy for this platform: a five-level pyramid adapted for LLM apps, where the lower levels are deterministic and fast, and the upper levels accept non-determinism but still make meaningful assertions. Each level builds confidence that the system works without requiring expensive API calls on every commit.

---

## The Testing Pyramid for Agent Systems

The classic testing pyramid — many unit tests, fewer integration tests, fewest end-to-end tests — applies here, but with a critical modification. In LLM systems, non-determinism is not evenly distributed. Some parts of the system are completely deterministic (state initialization, routing logic, schema validation); others are inherently stochastic (LLM-generated text). The testing strategy respects this boundary.

```
Level 5: LLM-as-Judge Quality Tests     ← Few, slow, expensive — nightly CI
Level 4: Integration Tests (full graph) ← Few, moderate cost — nightly CI
Level 3: Agent Unit Tests (mocked LLMs) ← Many, fast — every commit
Level 2: Graph Wiring Tests             ← Many, instant — every commit
Level 1: Schema and State Tests         ← Many, instant — every commit
```

The key insight: **test non-determinism at the boundary, not throughout.** Everything from Level 1 through Level 3 can and should be deterministic. Non-determinism only enters at Level 4 (integration with live services) and Level 5 (quality evaluation). By isolating the LLM calls behind mocks in Levels 1–3, you get fast feedback on 90% of your failure modes without spending a dollar on API costs.

The question "what are we testing?" has a different answer at each level:

| Level | What you're testing | Non-deterministic? |
|-------|--------------------|--------------------|
| 1 | Data model correctness | No |
| 2 | Graph topology and routing logic | No |
| 3 | Agent parsing and error handling | No (mocked LLM) |
| 4 | End-to-end state flow | Partially |
| 5 | Output quality | Yes |

---

## Level 1: Schema and State Tests

These are the cheapest tests in the suite and often the most revealing. Pydantic models enforce contracts between agents — if a model rejects an input, the agent crash happens early and explicitly rather than halfway through a twenty-minute pipeline run.

`tests/test_schemas.py` covers the core data models:

```python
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
```

The `test_source_defaults` test is doing something more important than it looks: it confirms that the model's default values are sane. `collected_at != ""` verifies that a timestamp is being auto-generated. If someone removes the `default_factory` from that field, this test catches it immediately, before a downstream agent attempts to parse a timestamp that doesn't exist.

The `CaseStudy` and `RiskFlag` tests follow the same pattern:

```python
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
```

The state initialization tests live in `tests/test_pipeline.py` and cover `create_initial_state()`:

```python
class TestStateCreation:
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
```

`test_create_state_auto_week` verifies the auto-generation path. Notice the assertion: `"W" in state["week_id"]` rather than an exact string match. This is a deliberate choice — asserting that the week ID matches an ISO week format (e.g., `"2026-W12"`) is correct; asserting that it equals a specific week would make the test date-dependent and fail after one week passes.

### What to test at Level 1

- All required fields are accepted without errors
- Default values are what you expect
- Invalid inputs (bad credibility score ranges, missing required fields) are rejected with clear Pydantic validation errors
- Enum fields reject values not in the enum

```python
def test_invalid_credibility_score():
    with pytest.raises(ValidationError):
        Source(
            url="https://test.com",
            title="Test",
            credibility_score=1.5,  # Must be between 0 and 1
        )
```

These tests run in milliseconds and have no external dependencies. Run them on every keystroke if you like.

---

## Level 2: Graph Wiring Tests

The LangGraph graph definition is code, and code deserves tests. Before running a single agent, you want to know that the graph topology is correct — all expected nodes are present, edges are wired in the right order, and conditional routing functions return the expected values.

### Testing graph structure

```python
class TestGraphStructure:
    def test_graph_builds_without_error(self):
        graph = build_pipeline_graph()
        assert graph is not None

    def test_graph_has_expected_nodes(self):
        graph = build_pipeline_graph()
        node_names = set(graph.nodes.keys())
        expected = {"source_scout", "fact_checker", "deduplicator", "analysis", "report_writer", "finalize"}
        assert expected.issubset(node_names), f"Missing nodes: {expected - node_names}"
```

`test_graph_builds_without_error` catches import errors, circular dependency issues, and any exception thrown during graph construction. `test_graph_has_expected_nodes` is more specific: if someone renames a node during a refactor without updating the edge wiring, this test fails with a helpful message naming exactly which nodes are missing.

The `issubset` check rather than equality is intentional. If LangGraph adds internal nodes (like `__start__` or `__end__`), the test won't break. You're asserting that your nodes are present, not that no other nodes exist.

### Testing conditional routing

This is where Level 2 earns its keep. The routing functions `should_retry_sourcing()` and `should_proceed_to_report()` are pure Python functions — they take state and return a string. That makes them perfectly testable without any LangGraph machinery:

```python
class TestConditionalRouting:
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
```

Look at what these three tests together verify: the function retries when sources are scarce, proceeds when sources are adequate, and — critically — bails out when the retry limit is hit even if sources are still scarce. That third case is the failure mode. Without the retry exhaustion test, you'd only discover infinite retry loops in production.

The `test_stop_retrying_after_max` test constructs a `PipelineState` with two `source_scout` entries in `execution_log`. The routing function counts these to determine retry depth. This is the exact same logic that runs in production, operating on the same data structure, being directly verified. No mocking required.

> **Blueprint vs. MVP:** The blueprint specifies a configurable retry limit per vertical, stored in the vertical's YAML config file (e.g., `finance.yaml`). The MVP hardcodes the threshold at 2 retries and 5 minimum sources in `orchestrator.py`. When you move to the configurable version, the routing function tests should be parameterized to cover each vertical's different thresholds — `pytest.mark.parametrize` works perfectly here.

---

## Level 3: Agent Unit Tests with Mocked LLMs

This level tests each agent's internal logic — prompt construction, response parsing, error handling, and state output — without making any real LLM calls. The pattern is `AsyncMock + patch`.

### The mocking pattern

Every agent in this platform calls `complete_json()` from `src.llm.provider`. The test patches this function at the call site and injects a canned response:

```python
import pytest
from unittest.mock import AsyncMock, patch

@pytest.mark.asyncio
async def test_fact_checker_accepts_corroborated_claims():
    """Fact checker should validate sources with high-confidence accepted claims."""
    
    # Arrange: build realistic pipeline state
    state = PipelineState(
        vertical="finance",
        week_id="2026-W12",
        raw_sources=[
            {
                "url": "https://sec.gov/filing/ai-report",
                "title": "SEC AI Disclosure",
                "content": "37% of Fortune 500 banks deployed LLMs in Q1 2026.",
                "credibility_score": 0.95,
            },
            {
                "url": "https://gartner.com/ai-banking-2026",
                "title": "Gartner AI Banking Report",
                "content": "Approximately 38% of large US banks now use generative AI.",
                "credibility_score": 0.90,
            },
        ],
        execution_log=[],
    )
    
    # Canned LLM responses — one for claim extraction, one for cross-reference
    mock_extraction_response = {
        "claims": [
            {
                "claim": "37% of Fortune 500 banks deployed LLMs",
                "source_index": 1,
                "metric_type": "adoption_rate",
                "value": "37%",
            }
        ]
    }
    mock_verification_response = {
        "verified_claims": [
            {
                "claim_index": 1,
                "corroboration_count": 2,
                "numbers_agree": True,
                "confidence": "high",
                "decision": "ACCEPT",
                "notes": "Corroborated by Gartner report within 10% variance.",
            }
        ]
    }
    
    # Act: patch complete_json to return canned responses in sequence
    with patch(
        "src.agents.fact_checker.complete_json",
        new_callable=AsyncMock,
    ) as mock_llm:
        mock_llm.side_effect = [mock_extraction_response, mock_verification_response]
        result = await fact_check_node(state)
    
    # Assert: check structure and logic, not exact text
    assert result["status"] == "fact_check_complete"
    assert len(result["validated_sources"]) == 2
    assert len(result["rejected_sources"]) == 0
    assert result["execution_log"][0]["claims_accepted"] == 1
```

Several things are worth noting about this pattern.

**`side_effect` for sequential calls.** The fact checker calls `complete_json` twice: once to extract claims and once to cross-reference them. `side_effect` takes a list and returns each item in sequence. If the agent makes a third unexpected LLM call, the mock raises `StopIteration`, which surfaces the bug immediately.

**Assertions on structure, not content.** The test asserts `result["status"] == "fact_check_complete"` and `len(result["validated_sources"]) == 2`. It does not assert the content of the validated sources or the text of any claim. Structural assertions are stable. Content assertions break when you update a prompt.

**Patch at the call site.** The patch target is `"src.agents.fact_checker.complete_json"` — the function as imported into the `fact_checker` module — not `"src.llm.provider.complete_json"`. This is the correct Python mocking pattern. Patching the source module's name has no effect on modules that have already imported it.

### Testing error handling

Half the value of agent unit tests is verifying graceful degradation. What happens when the LLM returns malformed JSON? What happens when the API call raises an exception?

```python
@pytest.mark.asyncio
async def test_fact_checker_handles_empty_sources():
    """Fact checker should short-circuit gracefully with no sources."""
    state = PipelineState(
        vertical="finance",
        week_id="2026-W12",
        raw_sources=[],
        execution_log=[],
    )
    
    # No mock needed — empty sources short-circuits before any LLM call
    result = await fact_check_node(state)
    
    assert result["status"] == "fact_check_empty"
    assert result["validated_sources"] == []
    assert len(result["errors"]) == 1

@pytest.mark.asyncio
async def test_fact_checker_handles_llm_exception():
    """LLM failures during claim extraction should be logged, not crash the pipeline."""
    state = PipelineState(
        vertical="finance",
        week_id="2026-W12",
        raw_sources=[
            {"url": "https://test.com", "content": "AI adoption grew 45%.", "credibility_score": 0.5}
        ],
        execution_log=[],
    )
    
    with patch(
        "src.agents.fact_checker.complete_json",
        new_callable=AsyncMock,
        side_effect=Exception("OpenAI API timeout"),
    ):
        result = await fact_check_node(state)
    
    # Should not raise — the agent catches exceptions internally
    # Source should pass through (fail-open behavior for validation errors)
    assert "status" in result
```

The second test verifies fail-open behavior: when the LLM call itself fails, the agent should not crash the entire pipeline. Looking at `fact_checker.py`, the `_extract_claims` function wraps the `complete_json` call in a try/except and logs the error. If that guard were accidentally removed, this test would catch it.

### What to test at Level 3

For each agent:
- Happy path: well-formed LLM response produces expected state output
- Empty input: short-circuit behavior before any LLM call
- Malformed LLM response: agent handles JSON parse errors without crashing
- LLM exception: API failure logged gracefully
- State output structure: all expected keys are present in the returned dict

---

## Level 4: Integration Tests

Integration tests run the full graph with mocked external services. No real LLM API calls, no real web requests, but the full LangGraph execution machinery is engaged: the graph is compiled, state flows through nodes, reducers merge partial updates, and conditional routing fires.

### pytest fixtures for pipeline state

Shared test fixtures eliminate duplication across integration tests:

```python
# tests/conftest.py
import pytest
from src.models.state import create_initial_state, PipelineState

@pytest.fixture
def finance_state():
    """Initial state for a finance vertical pipeline run."""
    return create_initial_state("finance", "2026-W12")

@pytest.fixture
def state_with_sources():
    """Pipeline state that has completed source collection."""
    state = create_initial_state("finance", "2026-W12")
    state["raw_sources"] = [
        {
            "url": f"https://source{i}.com/article",
            "title": f"AI Finance Article {i}",
            "content": f"Banks deployed AI tools in Q1 2026. {i*10}% efficiency gain reported.",
            "domain": f"source{i}.com",
            "credibility_score": 0.8,
            "category": "news",
        }
        for i in range(8)
    ]
    state["status"] = "sourcing_complete"
    return state

@pytest.fixture
def state_with_validated_sources(state_with_sources):
    """Pipeline state that has completed fact-checking."""
    state = dict(state_with_sources)
    state["validated_sources"] = state["raw_sources"][:6]
    state["rejected_sources"] = state["raw_sources"][6:]
    state["status"] = "fact_check_complete"
    return state
```

Fixtures compose — `state_with_validated_sources` builds on `state_with_sources`. Each test can start from the appropriate pipeline stage without rebuilding the entire state from scratch.

### Testing the full graph with mocked services

```python
import pytest
from unittest.mock import AsyncMock, patch

@pytest.mark.asyncio
@pytest.mark.integration
async def test_pipeline_state_flow_through_graph():
    """
    Run the complete graph with mocked LLM and web fetcher.
    Verify that state transitions are correct at each stage.
    """
    # Mock all external service calls
    mock_llm_response = {
        "claims": [],
        "verified_claims": [],
        "metrics": [
            {"name": "LLM Adoption Rate", "value": "42%", "source": "Bloomberg"},
        ],
        "case_studies": [],
        "risks": [],
        "trend_summary": "Steady growth in enterprise LLM adoption.",
        "report": "# AI Weekly Report\n\n## Executive Summary\n\nAI adoption continues...",
    }
    
    # Patch at the provider level for full-graph tests
    with patch("src.llm.provider.complete", new_callable=AsyncMock, return_value='{"metrics": []}') as mock_complete, \
         patch("src.llm.provider.embed", new_callable=AsyncMock, return_value=[[0.1] * 1536]) as mock_embed, \
         patch("src.tools.web_fetcher.fetch_url", new_callable=AsyncMock) as mock_fetch:
        
        mock_fetch.return_value = {
            "url": "https://bloomberg.com/ai-finance",
            "title": "AI in Finance 2026",
            "content": "AI adoption reached 42% among Fortune 500 financial firms.",
            "status": "success",
        }
        
        from src.agents.orchestrator import compile_pipeline
        from src.models.state import create_initial_state
        
        pipeline = compile_pipeline()
        initial_state = create_initial_state("finance", "2026-W12")
        
        result = await pipeline.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": "test-run-1"}},
        )
    
    # Check that the pipeline ran to completion
    assert result["status"] == "pipeline_complete"
    assert "completed_at" in result
    assert result["completed_at"] != ""
    
    # Check that state fields were populated by the right nodes
    assert result["vertical"] == "finance"
    assert result["week_id"] == "2026-W12"
    assert isinstance(result.get("execution_log", []), list)
```

This test is making structural assertions about the final state — status, timestamps, field presence — not about the content of any report. Content will vary based on mocked LLM responses; structure should not.

### Testing state flow between specific nodes

Sometimes you want to test a sub-graph: what happens between `fact_checker` and `deduplicator`? The cleanest approach is to call the node functions directly rather than running the full graph:

```python
@pytest.mark.asyncio
@pytest.mark.integration
async def test_fact_checker_to_deduplicator_state_handoff(state_with_sources):
    """Verify that deduplicator receives exactly what fact_checker produces."""
    
    with patch("src.agents.fact_checker.complete_json", new_callable=AsyncMock) as mock_llm, \
         patch("src.tools.vector_store.check_duplicate", new_callable=AsyncMock) as mock_dedup, \
         patch("src.tools.vector_store.store_documents", new_callable=AsyncMock, return_value=6):
        
        mock_llm.side_effect = [
            {"claims": []},  # _extract_claims returns no claims
            {"verified_claims": []},  # _cross_reference_claims returns empty
        ]
        mock_dedup.return_value = {"is_duplicate": False, "similarity": 0.1, "matching_url": ""}
        
        from src.agents.fact_checker import fact_check_node
        from src.agents.deduplicator import deduplication_node
        
        # Run fact_checker
        fact_check_result = await fact_check_node(state_with_sources)
        
        # Merge result into state for deduplicator
        intermediate_state = {**state_with_sources, **fact_check_result}
        
        # Run deduplicator
        dedup_result = await deduplication_node(intermediate_state)
    
    # Verify state handoff
    assert "validated_sources" in dedup_result
    assert dedup_result["status"] == "dedup_complete"
    
    # Verify deduplicator execution log
    log = dedup_result["execution_log"][0]
    assert log["agent"] == "deduplicator"
    assert "unique_sources" in log
    assert "duplicates_removed" in log
```

This test verifies the contract between two nodes — the output shape of `fact_check_node` is exactly what `deduplication_node` expects as input. This is the kind of subtle interface regression that gets missed in production if you only ever test nodes in isolation.

---

## Level 5: LLM Output Quality Tests

Levels 1–4 verify that the system runs. Level 5 verifies that it runs *well*. The tool for this is the **LLM-as-judge** pattern: run a second LLM call to evaluate whether the report output meets specific quality criteria.

### The LLM-as-judge pattern

```python
# tests/test_quality.py
import pytest
from src.llm.provider import complete_json

QUALITY_JUDGE_PROMPT = """You are a quality auditor evaluating an AI industry intelligence report.
Evaluate the provided report against the following criteria and return a JSON object.

CRITERIA:
1. has_executive_summary: Does the report begin with an executive summary section?
2. cites_sources: Does every quantitative claim have an inline citation (e.g., [1], [2])?
3. has_risk_section: Does the report include a dedicated risks or regulatory section?
4. has_references: Does the report end with a References section listing actual URLs?
5. word_count_adequate: Is the report at least 800 words?
6. no_fabricated_stats: Does the report avoid stating statistics without sources?

For each criterion, return true or false.
Also return an overall_pass (true if 5 or more criteria are met) and a brief notes field.

Report to evaluate:
---
{report}
---

Respond as JSON: {{"has_executive_summary": bool, "cites_sources": bool, "has_risk_section": bool,
"has_references": bool, "word_count_adequate": bool, "no_fabricated_stats": bool,
"overall_pass": bool, "notes": "..."}}"""

@pytest.mark.asyncio
@pytest.mark.llm_quality
async def test_report_meets_quality_criteria(sample_generated_report):
    """Use LLM-as-judge to evaluate whether a generated report meets quality criteria."""
    
    result = await complete_json(
        prompt=QUALITY_JUDGE_PROMPT.format(report=sample_generated_report),
        system_prompt="You are a rigorous quality auditor. Be critical. Return only JSON.",
    )
    
    # Log all criteria for debugging
    print(f"\nQuality evaluation: {result}")
    
    # Assert on specific structural criteria (these should always pass)
    assert result.get("has_executive_summary"), "Report missing executive summary"
    assert result.get("has_references"), "Report missing references section"
    assert result.get("word_count_adequate"), "Report is too short"
    
    # Log but don't gate on LLM-evaluated criteria (these can have false positives)
    if not result.get("cites_sources"):
        pytest.warns(UserWarning, match="Inline citations may be incomplete")
    
    if not result.get("overall_pass"):
        pytest.fail(f"Report failed quality check: {result.get('notes', 'No details')}")
```

Notice the distinction between assertions and warnings. Structural criteria — "does the report have a references section" — are things a regex could check and should be hard failures. Content quality criteria — "does every quantitative claim have a citation" — require LLM judgment and are prone to false positives. Log them, track them over time, but don't let a judge hallucination block your deployment.

> **Blueprint vs. MVP:** The blueprint mentions a "shadow mode" for A/B testing agent changes — run two versions of a pipeline in parallel, compare outputs, and only promote the new version if the LLM judge prefers it at a statistically significant rate. The MVP achieves a simpler version of this through golden snapshot comparisons (see the next section). When you have enough pipeline volume to make A/B testing meaningful, the LLM-as-judge infrastructure you build for Level 5 tests is the same infrastructure shadow mode uses.

### Why this is useful but not a gate

The LLM-as-judge pattern adds genuine value in CI: it catches prompt regressions that structural tests can't see. If a prompt change causes the report writer to stop including citations, the judge catches it before deployment.

But there's a known failure mode: the judge LLM can hallucinate quality scores, return inconsistent results for the same input, or evaluate criteria differently across model versions. For this reason, Level 5 tests belong in nightly CI rather than on every commit, and their results should inform deployment decisions rather than block them automatically.

---

## Snapshot Testing for Reports

Snapshot testing is the bridge between LLM quality tests and traditional assertions. The idea: save a "golden" report from a run you're happy with, and on future runs, diff the new output against the golden file. Unexpected structural changes — new sections appearing, sections disappearing, citation format changing — are caught.

### Setting up snapshot tests

```python
# tests/test_snapshots.py
import pytest
from pathlib import Path

SNAPSHOTS_DIR = Path("tests/snapshots")

def save_snapshot(name: str, content: str):
    """Save a report as a snapshot file."""
    SNAPSHOTS_DIR.mkdir(exist_ok=True)
    (SNAPSHOTS_DIR / f"{name}.md").write_text(content)

def load_snapshot(name: str) -> str | None:
    """Load an existing snapshot, or None if it doesn't exist."""
    path = SNAPSHOTS_DIR / f"{name}.md"
    return path.read_text() if path.exists() else None

def extract_section_headers(report: str) -> list[str]:
    """Extract all H2 and H3 section headers from a markdown report."""
    return [
        line.strip()
        for line in report.splitlines()
        if line.startswith("## ") or line.startswith("### ")
    ]

@pytest.mark.asyncio
@pytest.mark.snapshot
async def test_report_structure_matches_snapshot(generate_sample_report):
    """
    Verify that the report structure (section headers) matches the golden snapshot.
    Content changes are acceptable; structural changes are flagged for review.
    """
    report = await generate_sample_report()
    snapshot_name = "finance_weekly_report_structure"
    
    current_headers = extract_section_headers(report)
    
    existing_snapshot = load_snapshot(snapshot_name)
    if existing_snapshot is None:
        # First run: save the snapshot and pass
        save_snapshot(snapshot_name, "\n".join(current_headers))
        pytest.skip(f"Created new snapshot: {snapshot_name}")
    
    golden_headers = existing_snapshot.splitlines()
    
    # Assert structural equivalence
    assert current_headers == golden_headers, (
        f"Report structure changed.\n"
        f"Expected sections: {golden_headers}\n"
        f"Got sections: {current_headers}\n"
        "If this change is intentional, delete the snapshot file and re-run."
    )
```

The key design choice: snapshot the **structure** (section headers), not the full content. A snapshot of full report text would fail every run because the LLM rephrases differently each time. A snapshot of headers fails only when the structural template changes — which is exactly the regression you want to catch.

When you intentionally change the report structure (add a new section, rename a section), the workflow is:
1. Delete the relevant snapshot file
2. Run the test — it will regenerate the snapshot and skip
3. Commit the new snapshot file alongside your prompt change

The snapshot diff in your pull request documents exactly what structural change you made. This is far more useful than a generic "prompt updated" commit message.

---

## Testing the Deduplicator

The deduplicator is the most complex agent to test because it interacts with ChromaDB and generates embeddings — two external dependencies with their own statefulness. There are two approaches: mock both, or use a real in-memory ChromaDB instance.

### Approach 1: Full mocking

This is the right choice for unit tests (Level 3):

```python
@pytest.mark.asyncio
async def test_deduplicator_removes_duplicates():
    """Deduplicator should tag sources that exceed the similarity threshold."""
    
    state = PipelineState(
        vertical="finance",
        week_id="2026-W12",
        validated_sources=[
            {
                "url": "https://bloomberg.com/ai-q1",
                "content": "AI adoption reached 42% in Q1 2026.",
                "credibility_score": 0.9,
            },
            {
                "url": "https://reuters.com/ai-report",
                "content": "Completely new content about regulatory changes.",
                "credibility_score": 0.85,
            },
        ],
        execution_log=[],
    )
    
    with patch("src.agents.deduplicator.check_duplicate", new_callable=AsyncMock) as mock_check, \
         patch("src.agents.deduplicator.store_documents", new_callable=AsyncMock, return_value=1):
        
        # First source is a duplicate, second is unique
        mock_check.side_effect = [
            {"is_duplicate": True, "similarity": 0.96, "matching_url": "https://bloomberg.com/ai-q4"},
            {"is_duplicate": False, "similarity": 0.21, "matching_url": ""},
        ]
        
        from src.agents.deduplicator import deduplication_node
        result = await deduplication_node(state)
    
    assert result["status"] == "dedup_complete"
    assert len(result["validated_sources"]) == 1
    assert result["validated_sources"][0]["url"] == "https://reuters.com/ai-report"
    
    log = result["execution_log"][0]
    assert log["unique_sources"] == 1
    assert log["duplicates_removed"] == 1
```

This test is fast, deterministic, and verifies the deduplicator's core logic: it calls `check_duplicate` for each source, routes duplicates correctly, and produces an accurate execution log.

### Approach 2: Real ChromaDB in-memory instance

For integration tests that need to verify the actual similarity check logic — not just the routing — use ChromaDB's in-memory client:

```python
import chromadb
import pytest

@pytest.fixture
def in_memory_chroma():
    """Provide a fresh in-memory ChromaDB client for each test."""
    return chromadb.Client()  # EphemeralClient in newer versions

@pytest.mark.asyncio
@pytest.mark.integration
async def test_deduplicator_with_real_vector_store(in_memory_chroma):
    """
    Test deduplication with a real embedding comparison.
    Uses a real ChromaDB instance seeded with known content.
    """
    # Seed the vector store with a known document
    collection = in_memory_chroma.create_collection(
        name="sources_finance",
        metadata={"hnsw:space": "cosine"},
    )
    
    # Pre-seed with a document that our test source should match
    known_embedding = [0.1] * 1536  # Placeholder — use real embeddings in practice
    collection.add(
        ids=["prior-doc-1"],
        embeddings=[known_embedding],
        documents=["AI adoption reached 42% in Q1 2026 among Fortune 500 banks."],
        metadatas=[{"url": "https://bloomberg.com/ai-q4-2025", "title": "Bloomberg Q4 Report"}],
    )
    
    with patch("src.tools.vector_store.get_client", return_value=in_memory_chroma), \
         patch("src.llm.provider.embed", new_callable=AsyncMock, return_value=[known_embedding]):
        
        from src.tools.vector_store import check_duplicate
        
        # Same embedding = cosine similarity of 1.0 → should be flagged as duplicate
        result = await check_duplicate(
            vertical="finance",
            content="AI adoption reached 42% in Q1 2026 among Fortune 500 banks.",
            threshold=0.92,
        )
    
    assert result["is_duplicate"] is True
    assert result["similarity"] >= 0.92
    assert result["matching_url"] == "https://bloomberg.com/ai-q4-2025"
```

The second approach is slower but tests the full call chain through `vector_store.py`. Use it when you've changed the embedding or similarity logic and need to verify the math, not just the routing.

### Testing the fail-open behavior

The deduplicator has an explicit design decision: on `check_duplicate` errors, the source passes through (`fail-open`). This is the right production behavior — a broken vector store connection shouldn't block the report from publishing. But it needs a test:

```python
@pytest.mark.asyncio
async def test_deduplicator_fails_open_on_vector_store_error():
    """When vector store is unavailable, sources should pass through, not be dropped."""
    
    state = PipelineState(
        vertical="finance",
        week_id="2026-W12",
        validated_sources=[
            {"url": "https://test.com", "content": "Test content.", "credibility_score": 0.8}
        ],
        execution_log=[],
    )
    
    with patch("src.agents.deduplicator.check_duplicate", new_callable=AsyncMock,
               side_effect=Exception("ChromaDB connection refused")), \
         patch("src.agents.deduplicator.store_documents", new_callable=AsyncMock, return_value=0):
        
        from src.agents.deduplicator import deduplication_node
        result = await deduplication_node(state)
    
    # Source should pass through despite the error
    assert len(result["validated_sources"]) == 1
    assert result["validated_sources"][0]["dedup_status"] == "error"
    assert result["status"] == "dedup_complete"
```

---

## CI Pipeline Strategy

Running every test on every commit is expensive. The right strategy: fast deterministic tests on every commit, expensive quality tests on a schedule.

### pytest markers for test categorization

Add these markers to `pyproject.toml`:

```toml
[tool.pytest.ini_options]
markers = [
    "integration: tests that run the full graph (deselect with '-m not integration')",
    "llm_quality: tests that make real LLM API calls for quality evaluation",
    "snapshot: snapshot comparison tests (require generated reports)",
]
```

Apply markers at the test level:

```python
@pytest.mark.integration
async def test_pipeline_state_flow_through_graph():
    ...

@pytest.mark.llm_quality
async def test_report_meets_quality_criteria():
    ...

@pytest.mark.snapshot
async def test_report_structure_matches_snapshot():
    ...
```

### On-commit CI (every push, every PR)

Run only Levels 1–3. These tests are fast (under 30 seconds), have no external dependencies, and catch the majority of regressions.

```yaml
# .github/workflows/ci.yml
- name: Run unit tests
  run: pytest tests/ -m "not integration and not llm_quality and not snapshot" -v --tb=short
```

Expected runtime: 10–30 seconds. Zero API costs. These tests should never be skipped or disabled.

### Nightly CI

Run Levels 4–5 against the main branch on a schedule:

```yaml
# .github/workflows/nightly.yml
schedule:
  - cron: '0 4 * * *'  # 4 AM UTC daily

jobs:
  full-test-suite:
    steps:
      - name: Run integration tests
        run: pytest tests/ -m integration -v --tb=long
        
      - name: Run quality tests  
        run: pytest tests/ -m llm_quality -v --tb=long
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

Nightly tests run against real (but cheap, fast-model) LLM calls. Budget roughly $0.10–0.50 per nightly run depending on the number of quality tests.

### Pre-merge snapshot tests

Snapshot tests occupy a middle tier: they don't require real LLM calls (they compare against pre-generated fixtures), but they do require generating a test report, which takes a few seconds. Run them on PRs that touch agent or prompt code, but not on every commit:

```yaml
# Trigger only on changes to agents or prompts
paths:
  - 'src/agents/**'
  - 'src/llm/**'
```

> **Blueprint vs. MVP:** The full blueprint includes a dedicated evaluation harness: a dataset of 50 seed queries with human-rated "good" responses, a batch evaluation runner, and a regression threshold (quality score must not drop more than 5% vs. the prior evaluation run). The MVP's snapshot testing covers the same ground with less infrastructure — structural snapshot diffs catch prompt regressions without requiring a rated evaluation dataset. When the platform reaches production scale and you have real users, invest in the rated dataset. Until then, snapshot tests give you 80% of the protection at 20% of the setup cost.

### Test file organization

```
tests/
├── conftest.py              # Shared fixtures (pipeline states, mocks)
├── test_schemas.py          # Level 1: Pydantic model tests
├── test_pipeline.py         # Level 2: Graph wiring and routing tests
├── test_fact_checker.py     # Level 3: Agent unit tests (mocked LLM)
├── test_deduplicator.py     # Level 3: Deduplicator unit + vector store mocking
├── test_integration.py      # Level 4: Full graph integration tests
├── test_quality.py          # Level 5: LLM-as-judge quality tests
├── test_snapshots.py        # Snapshot regression tests
└── snapshots/               # Golden snapshot files (committed to git)
    ├── finance_weekly_report_structure.md
    ├── defense_weekly_report_structure.md
    └── pharma_weekly_report_structure.md
```

The `snapshots/` directory is committed to source control. This is intentional — snapshot files document the expected output structure and serve as a historical record of what the pipeline produced. When a prompt change intentionally alters structure, the snapshot diff in the pull request makes the change explicit and reviewable.

---

## Summary

The testing pyramid for agent systems:

- **Level 1 (Schema tests):** Fast, zero dependencies. Verify your Pydantic models, state initialization, and default values. Run these constantly.

- **Level 2 (Graph wiring):** Test `build_pipeline_graph()` for node presence and test routing functions as pure Python. The routing functions are where control flow lives — they deserve careful test coverage.

- **Level 3 (Agent unit tests):** Mock `complete_json` with `AsyncMock + patch`. Assert on state output structure, not content. Cover both happy path and error handling. These are your most valuable tests per unit of cost.

- **Level 4 (Integration):** Run the full compiled graph with mocked externals. Test state flow between nodes. Verify that `PipelineState` reducers are merging correctly.

- **Level 5 (Quality):** LLM-as-judge for structural quality criteria. Snapshot testing for structural regression. Run nightly, not on every commit.

The recurring principle: test non-determinism at its boundary. Everything upstream of the LLM call is deterministic. Everything at the LLM call itself is not. Design your tests to reflect that boundary, and you'll have a fast, reliable, and meaningful test suite.

Tested code is deployable code. Chapter 8 walks through containerization, configuration management, and getting the platform running in production.
