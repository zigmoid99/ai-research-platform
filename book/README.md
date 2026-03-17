# Building Multi-Agent AI Systems

A hands-on guide to designing, architecting, and building production-grade multi-agent AI applications — with working code at every step.

## About This Book

This book documents the end-to-end construction of a **Multi-Agentic AI Research Platform** — a system that autonomously collects, validates, analyzes, and reports on AI adoption across multiple industries. Every chapter pairs architectural concepts with working Python code that you can run, modify, and extend.

The platform is built with **LangGraph** for agent orchestration, **LiteLLM** for model abstraction, and a layered architecture that separates data collection, validation, analysis, and report generation into independent, composable agents.

## Table of Contents

| # | Chapter | Topics |
|---|---------|--------|
| 0 | [Preface](00-preface.md) | Who this book is for, what we're building, how to use the code |
| 1 | [Architecture & Design](01-architecture-and-design.md) | System design, layer architecture, technology choices, MVP vs. Blueprint strategy |
| 2 | [LangGraph Orchestration](02-langgraph-orchestration.md) | Directed graph pipelines, typed state, conditional routing, checkpointing, fan-out |
| 3 | [Data Sourcing Agents](03-data-sourcing-agents.md) | Source Scout, web fetching, API clients (SEC EDGAR, PubMed, arXiv), source registries |
| 4 | [Validation & Enrichment](04-validation-enrichment.md) | Fact Checker agent, credibility scoring, cross-reference validation, Deduplication Agent |
| 5 | [Analysis & Synthesis](05-analysis-synthesis.md) | Quant Analyst, Case Study Extractor, Risk Analyst, Trend Synthesizer, fan-out merging |
| 6 | [Report Generation](06-report-generation.md) | Report Writer agent, Markdown→PDF pipeline, WeasyPrint, HTML/CSS templates, CLI |
| 7 | [Testing Multi-Agent Systems](07-testing-and-quality.md) | Testing pyramid for agents, mocked LLMs, snapshot testing, LLM-as-judge, CI strategy |
| 8 | [Deployment & Operations](08-deployment-and-ops.md) | Docker, configuration management, scheduling, structured logging, metadata DB |
| 9 | [Scaling to Production](09-scaling-to-production.md) | What breaks first at scale, model gateway, Qdrant, PostgreSQL, distributed orchestration, security |
| 9b | [Debugging a Broken Pipeline](09b-debugging-a-broken-pipeline.md) | CLI summary table, execution log, database queries, root cause analysis, common failure modes |
| 10 | [Advanced Patterns](10-advanced-patterns.md) | Guardrails, human-in-the-loop, evaluation frameworks, agent memory, prompt engineering |

## Reading Order

**New to multi-agent systems?** Read sequentially from Preface through Chapter 5. That gives you the core architecture and all agent implementations.

**Experienced builder looking for patterns?** Jump directly to:
- Chapter 2 for LangGraph orchestration patterns
- Chapter 7 for testing strategies
- Chapter 9b for debugging techniques (bookmark this one)
- Chapter 10 for advanced patterns (guardrails, HITL, evals)

**Evaluating the platform for your team?** Start with Chapter 1 (architecture overview), then Chapter 9 (scaling) and Chapter 10 (advanced patterns).

**Something broke?** Go directly to [Chapter 9b: Debugging a Broken Pipeline](09b-debugging-a-broken-pipeline.md).

## Prerequisites

- Python 3.11+
- Solid Python proficiency: async/await, type annotations, dataclasses
- Experience deploying at least one production service
- Basic understanding of LLMs (prompting, tokens, API calls)
- An OpenAI or Anthropic API key

No prior experience with LangChain, LangGraph, or agent frameworks is required. If you're newer to async Python, consider reviewing those concepts before Chapter 3.

## Running the Code

Every code example in this book corresponds to actual files in the repository:

```bash
git clone https://github.com/zigmoid99/ai-research-platform.git
cd ai-research-platform
pip install -e ".[dev]"
cp .env.example .env
# Edit .env with your API keys
python -m src.cli run --vertical finance
```

## License

MIT — use this code and content for learning, teaching, and building.
