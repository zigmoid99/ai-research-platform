# Multi-Agentic AI Research Platform — MVP Strategy

## Overview

This document defines the MVP implementation strategy for the Multi-Agentic AI Research Platform. The platform autonomously generates weekly AI industry intelligence reports across three initial verticals: **Finance**, **Defense**, and **Pharmaceutical**.

---

## MVP Scope vs Full Blueprint

| Aspect | Full Blueprint | MVP |
|--------|---------------|-----|
| Verticals | 9 industries | 3 (Finance, Defense, Pharma) |
| LLM Backend | Self-hosted Llama 3.3 70B on A100 GPUs | OpenAI/Claude APIs (swappable) |
| Vector Database | Qdrant (self-hosted) | ChromaDB (local, zero-config) |
| Embedding Model | all-MiniLM-L6-v2 (self-hosted) | OpenAI text-embedding-3-small (API) |
| Web Collection | Scrapy + Playwright | httpx + BeautifulSoup + Playwright (lighter) |
| Workflow Orchestration | Apache Airflow | CLI-triggered + optional cron |
| Agent Framework | LangGraph + CrewAI | LangGraph only (simpler, more control) |
| Report Output | MMD → LaTeX → PDF via Pandoc | Markdown → PDF via WeasyPrint |
| Monitoring | Prometheus + Grafana | Structured logging + LangSmith tracing |
| Database | PostgreSQL 16 | SQLite (MVP) → PostgreSQL (prod) |
| Deployment | Docker Compose (multi-service) | Docker Compose (simplified) |

---

## Architecture Decisions

### Why LangGraph Only (No CrewAI)

The blueprint specifies both LangGraph and CrewAI. For the MVP, we use **LangGraph exclusively** because:

1. **Single orchestration layer** — reduces complexity and debugging surface
2. **Native checkpointing** — LangGraph has built-in persistent state, recovery from failures
3. **Conditional routing** — LangGraph's graph-based routing is more explicit and testable than CrewAI's delegation
4. **You learn more** — building agents as LangGraph nodes teaches the fundamentals; CrewAI abstracts too much away
5. **Production path** — LangGraph is the production choice; CrewAI would be removed later anyway

### Why OpenAI/Claude APIs for MVP

1. **Zero infrastructure** — no GPU provisioning, no vLLM setup
2. **Superior reasoning** — GPT-4o / Claude 3.5 Sonnet outperform Llama 70B on complex synthesis tasks
3. **Faster iteration** — change prompts, test immediately
4. **Swappable** — we use LiteLLM as an abstraction layer so swapping to local Llama is a config change

### LLM Model Tiering (MVP)

| Task | Model | Rationale |
|------|-------|-----------|
| Complex reasoning (report writing, case study extraction, risk analysis) | GPT-4o / Claude Sonnet | Best quality for synthesis |
| Classification, scoring, validation | GPT-4o-mini | Fast, cheap, good enough for structured decisions |
| Embeddings | text-embedding-3-small | 1536-dim, excellent quality/cost ratio |

---

## Project Structure

```
ai-research-platform/
├── README.md
├── MVP_STRATEGY.md
├── pyproject.toml                 # Python project config (uv/pip)
├── .env.example                   # Environment variable template
├── docker-compose.yml             # Simplified service stack
├── Dockerfile
│
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   ├── settings.py            # Central configuration
│   │   └── source_registries/     # Per-vertical source configs
│   │       ├── finance.yaml
│   │       ├── defense.yaml
│   │       └── pharma.yaml
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── state.py               # LangGraph state schema (TypedDict)
│   │   └── schemas.py             # Pydantic models for sources, reports, etc.
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── orchestrator.py        # LangGraph graph builder & execution
│   │   ├── source_scout.py        # Data sourcing agent (web + API)
│   │   ├── fact_checker.py        # Cross-reference validation
│   │   ├── credibility_scorer.py  # Source credibility scoring
│   │   ├── deduplicator.py        # Vector similarity dedup
│   │   ├── quant_analyst.py       # Quantitative data extraction
│   │   ├── case_study_extractor.py # Structured case study extraction
│   │   ├── risk_analyst.py        # Risk & ethics flagging
│   │   ├── trend_synthesizer.py   # Week-over-week trend analysis
│   │   └── report_writer.py       # Final report assembly
│   │
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── web_fetcher.py         # httpx + BeautifulSoup web content extraction
│   │   ├── api_clients.py         # SEC EDGAR, PubMed, arXiv, NewsAPI clients
│   │   ├── pdf_extractor.py       # PDF text extraction (MarkItDown)
│   │   └── vector_store.py        # ChromaDB operations
│   │
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── provider.py            # LiteLLM abstraction (swap OpenAI ↔ local)
│   │   └── prompts/               # Structured prompt templates
│   │       ├── fact_check.py
│   │       ├── case_study.py
│   │       ├── risk_analysis.py
│   │       ├── report_writer.py
│   │       └── quant_analysis.py
│   │
│   ├── report/
│   │   ├── __init__.py
│   │   ├── template.py            # Report template structure
│   │   ├── renderer.py            # Markdown → PDF conversion
│   │   └── templates/
│   │       └── report.html        # WeasyPrint HTML/CSS template
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging.py             # Structured logging setup
│       └── db.py                  # SQLite operations (metadata, audit)
│
├── tests/
│   ├── __init__.py
│   ├── test_source_scout.py
│   ├── test_fact_checker.py
│   ├── test_report_writer.py
│   └── test_pipeline.py
│
├── book/                          # "Building Multi-Agent AI Systems" chapters
│   ├── 00-preface.md
│   ├── 01-architecture-and-design.md
│   ├── 02-langgraph-orchestration.md
│   ├── 03-data-sourcing-agents.md
│   ├── 04-validation-enrichment.md
│   ├── 05-analysis-synthesis.md
│   ├── 06-report-generation.md
│   ├── 07-testing-and-quality.md
│   ├── 08-deployment-and-ops.md
│   └── 09-scaling-to-production.md
│
├── output/                        # Generated reports go here
│   └── .gitkeep
│
└── data/                          # ChromaDB storage, SQLite, cache
    └── .gitkeep
```

---

## Implementation Phases

### Phase 1: Foundation (This Session)
1. Project scaffold with all directories and configuration
2. LangGraph state schema and orchestrator skeleton
3. LLM provider abstraction (LiteLLM)
4. Source registry YAML configs for 3 verticals
5. Book Chapter 1: Architecture & Design Decisions

### Phase 2: Data Sourcing Pipeline
1. Web content fetcher (httpx + BeautifulSoup)
2. API clients (SEC EDGAR, PubMed E-utilities, arXiv, NewsAPI)
3. Source Scout agent with vertical-specific logic
4. ChromaDB vector store setup
5. Book Chapter 3: Data Sourcing Agents

### Phase 3: Validation & Enrichment
1. Fact-Check Agent (cross-reference validation)
2. Source Credibility Scorer
3. Deduplication Agent (vector similarity)
4. Book Chapter 4: Validation & Enrichment

### Phase 4: Analysis & Synthesis
1. Quantitative Analyst Agent
2. Case Study Extractor Agent
3. Risk & Ethics Agent
4. Trend Synthesizer Agent
5. Book Chapter 5: Analysis & Synthesis

### Phase 5: Report Generation
1. Report Writer Agent with structured prompts
2. Markdown template with citation management
3. WeasyPrint PDF renderer
4. Book Chapter 6: Report Generation

### Phase 6: End-to-End Integration
1. Full pipeline execution (single vertical)
2. Multi-vertical parallel execution
3. Error handling and recovery
4. CLI interface
5. Docker Compose deployment

---

## Key Learning Outcomes

By building this MVP, you will gain hands-on expertise in:

1. **LangGraph Stateful Graphs** — designing, building, and debugging graph-based agent workflows
2. **Multi-Agent Coordination** — how agents pass structured data between tiers
3. **Prompt Engineering at Scale** — role-based prompts, output schema enforcement, hallucination mitigation
4. **Tool-Use Patterns** — integrating web fetching, APIs, vector databases as agent tools
5. **LLM Abstraction** — building provider-agnostic LLM layers (LiteLLM)
6. **Vector Database Operations** — embeddings, similarity search, deduplication
7. **Production Patterns** — checkpointing, retry logic, conditional routing, error escalation
8. **Report Generation Pipelines** — structured content → PDF with citations
9. **Testing Multi-Agent Systems** — unit testing agents, integration testing pipelines
10. **Docker Deployment** — containerizing a multi-service AI application
