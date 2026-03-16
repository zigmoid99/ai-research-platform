# Multi-Agentic AI Research Platform

A production-grade, open-source multi-agent AI system that generates weekly industry intelligence reports on AI adoption across multiple verticals.

## What It Does

The platform autonomously:
1. **Sources** high-quality data from curated registries, APIs (SEC EDGAR, PubMed, arXiv, NewsAPI), and web content
2. **Validates** information through cross-referencing and fact-checking
3. **Analyzes** quantitative metrics, case studies, and risk factors
4. **Generates** neutral, evidence-based PDF reports with citations

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    LangGraph Orchestrator                        │
│  ┌──────────┐    ┌──────────┐    ┌──────────────────────────┐   │
│  │  Source   │───▶│  Fact    │───▶│   Analysis Fan-Out       │   │
│  │  Scout    │    │  Checker │    │  ┌─────────────────────┐ │   │
│  └──────────┘    └──────────┘    │  │ Quant Analyst       │ │   │
│       │                          │  │ Case Study Extractor │ │   │
│       │ (retry if < 5 sources)   │  │ Risk Analyst         │ │   │
│       └──────────────────────┐   │  └─────────────────────┘ │   │
│                              │   └──────────┬───────────────┘   │
│                              │              │                   │
│                              │    ┌─────────▼────────┐          │
│                              │    │  Report Writer    │          │
│                              │    └─────────┬────────┘          │
│                              │              │                   │
│                              │    ┌─────────▼────────┐          │
│                              │    │  PDF Renderer     │          │
│                              │    └──────────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

## Current Verticals

| Vertical | Sources | Status |
|----------|---------|--------|
| Finance | SEC EDGAR, FINRA, Federal Reserve, McKinsey, arXiv, Bloomberg | ✅ Active |
| Defense | DARPA, DoD, GAO, RAND Corp, C4ISRNET, Defense One | ✅ Active |
| Pharmaceutical | PubMed, FDA, ClinicalTrials.gov, Nature, STAT News | ✅ Active |

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Agent Orchestration | **LangGraph** | Graph-based workflows with checkpointing |
| LLM (Primary) | **GPT-4o / Claude** | Complex reasoning, report writing |
| LLM (Fast) | **GPT-4o-mini** | Classification, scoring, validation |
| Embeddings | **text-embedding-3-small** | Vector similarity, deduplication |
| Vector Database | **ChromaDB** | Source deduplication, trend analysis |
| Web Collection | **httpx + BeautifulSoup** | Content extraction |
| PDF Generation | **WeasyPrint** | Markdown → styled PDF |
| CLI | **Typer + Rich** | Command-line interface |

> **Swap-ready**: The LLM layer uses LiteLLM abstraction. Switch to self-hosted Llama 3.3 70B via vLLM by changing one config value.

## Quick Start

### Prerequisites
- Python 3.11+
- OpenAI API key (or Anthropic)

### Installation

```bash
# Clone
git clone https://github.com/zigmoid99/ai-research-platform.git
cd ai-research-platform

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"

# Configure
cp .env.example .env
# Edit .env with your API keys
```

### Run a Report

```bash
# Single vertical
python -m src.cli run --vertical finance

# All verticals
python -m src.cli run-all

# List configured verticals
python -m src.cli list-verticals
```

### Docker

```bash
docker compose build
docker compose run app python -m src.cli run --vertical finance
```

## Project Structure

```
ai-research-platform/
├── src/
│   ├── agents/          # LangGraph agent nodes
│   │   ├── orchestrator.py       # Central graph builder
│   │   ├── source_scout.py       # Data collection
│   │   ├── fact_checker.py       # Validation
│   │   ├── quant_analyst.py      # Metric extraction
│   │   ├── case_study_extractor.py  # Case study parsing
│   │   ├── risk_analyst.py       # Risk flagging
│   │   └── report_writer.py      # Report assembly
│   ├── config/          # Settings and source registries
│   ├── llm/             # LLM abstraction layer (LiteLLM)
│   ├── models/          # State schema and Pydantic models
│   ├── report/          # PDF rendering templates
│   ├── tools/           # Web fetcher, API clients, vector store
│   └── utils/           # Logging, database
├── book/                # "Building Multi-Agent AI Systems" chapters
├── tests/               # Test suite
├── output/              # Generated reports
└── data/                # Local databases and vector store
```

## The Book

The `/book` directory contains a step-by-step guide documenting how this platform was designed, architected, and built. It serves as both learning material and a portfolio piece demonstrating AI engineering leadership.

**Chapters:**
1. Architecture & Design Decisions
2. LangGraph Orchestration Deep-Dive
3. Building Data Sourcing Agents
4. Validation & Enrichment Patterns
5. Analysis & Synthesis Tier
6. Report Generation Pipeline
7. Testing Multi-Agent Systems
8. Deployment & Operations
9. Scaling to Production

## Roadmap

- [x] Core pipeline with 3 verticals (Finance, Defense, Pharma)
- [ ] Deduplication Agent (vector similarity)
- [ ] Trend Synthesizer Agent (week-over-week deltas)
- [ ] Streamlit dashboard for interactive reports
- [ ] All 9 verticals (Education, Retail, Entertainment, Hotel, Legal, Medical)
- [ ] Apache Airflow weekly scheduling
- [ ] Prometheus + Grafana monitoring
- [ ] Self-hosted Llama 3.3 70B via vLLM
- [ ] PostgreSQL + Qdrant production stack

## License

MIT
