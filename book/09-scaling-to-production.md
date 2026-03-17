# Chapter 9: Scaling to Production

You have a working system. The pipeline runs, agents fire in sequence, reports land in `output/`. Docker Compose starts the whole thing with one command. Tests pass. Chapter 8 got it deployed and observable.

The question is: what breaks next?

Not "what's theoretically wrong with the MVP" — what actually fails, in what order, as you move from a single vertical running manually to three verticals running automatically, to ten analysts using the platform, to fifty. The answer determines your upgrade sequence. This chapter structures the production path around that sequence.

> **Blueprint vs. MVP:** The full blueprint is a 38-page production spec. The MVP demonstrates every architectural pattern at a scale that proves feasibility. The gap is operational maturity, not design.

---

## What Breaks First: The Scaling Sequence

Here's what production experience tells you: things break in a predictable order as load increases. Knowing this sequence is more useful than knowing every possible failure mode.

### At 3 verticals running simultaneously

The first thing that breaks is **SQLite**. It uses a file-level write lock. When two workers try to log pipeline run results at the same moment, one blocks — or if the timing is exactly wrong, the database file corrupts. This is the highest-priority fix before you run more than one pipeline at a time.

The second thing that breaks is **secrets exposure**. You're about to share this with someone else, or deploy it to a server you don't own exclusively. API keys in `.env` files get checked into repos by accident or copied to the wrong machine. Do this before you share access with anyone.

**What to do at this stage:**
1. Migrate SQLite → PostgreSQL (see the [Database section](#database-sqlite--postgresql) below)
2. Move secrets to AWS Secrets Manager or Vault (see [Security section](#security-secrets-management))

### At 10 analysts using the platform

At this stage, the first thing that breaks is **cost visibility**. Someone runs a bad prompt loop, or the fact-checker gets into a retry spiral, and you wake up to a $400 API invoice. You have no way to know which pipeline run caused it, or which agent called which model how many times.

The second thing that breaks is **concurrent ChromaDB access**. ChromaDB in embedded mode can't be accessed from multiple containers simultaneously. Reports from different verticals running in parallel will produce lock errors or silently inconsistent results.

**What to do at this stage:**
3. Deploy LiteLLM proxy (per-vertical API keys, spend caps, request logging)
4. Migrate ChromaDB → Qdrant (networked, concurrent, persistent)

### At 50 analysts, multiple verticals, compliance requirements

At this scale, the single-process LangGraph pipeline becomes the bottleneck. A 45-minute run that crashes after 40 minutes wastes all 40 minutes. The pipeline needs durable execution: checkpoint every node, restart from the last checkpoint, not from scratch.

You also need workflow orchestration at this scale: a scheduler that retries failed runs, sends alerts, and provides a management interface for run history.

**What to do at this stage:**
5. Migrate to LangGraph Cloud or Temporal for durable workflow execution
6. Add Airflow or Prefect for scheduling, monitoring, and alerting

### The upgrade sequence, in order:

```
Priority  Component                Trigger to upgrade
────────  ─────────────────────    ──────────────────────────────────────
1         Secrets management       Before sharing access with anyone
2         PostgreSQL               Before running 2+ verticals in parallel
3         LiteLLM proxy            Before inviting a second user
4         Qdrant                   Before 5+ concurrent pipeline runs
5         Workflow orchestration   Before 50+ weekly runs / compliance needs
```

The current MVP stack and its production replacements:

```
MVP Stack                     Production Stack
─────────────────────────     ──────────────────────────────
OpenAI API (direct)     →     LiteLLM Proxy (model gateway)
ChromaDB (in-process)   →     Qdrant (networked, persistent)
SQLite (local file)     →     PostgreSQL (networked, replicated)
LangGraph (single proc) →     LangGraph Cloud / Temporal
Manual CLI / cron       →     Workflow scheduler (Airflow/Prefect)
Docker Compose          →     Kubernetes / ECS / Fly.io
.env file               →     AWS Secrets Manager / Vault
structlog stdout        →     Prometheus + Grafana + LangSmith
```

You don't need to upgrade everything at once. The rest of this chapter covers each upgrade in the order it matters.

---

## LLM Layer: From API Calls to a Model Gateway

The MVP calls OpenAI and Anthropic directly through `src/llm/provider.py`. That works for one developer. It fails at scale for three reasons: no cost visibility, no rate limit management across concurrent workers, and no data isolation for regulated verticals.

The solution is a **model gateway** — a proxy that sits between your agents and the LLM providers. LiteLLM ships one.

### LiteLLM Proxy

LiteLLM's proxy server is a drop-in OpenAI-compatible endpoint that adds:
- Unified spend tracking across all models and providers
- Per-key and per-team budget enforcement
- Request logging to any database
- Automatic fallback when a model is unavailable
- Rate limiting per team or vertical

```yaml
# litellm_config.yaml — drop this in your project root

model_list:
  - model_name: gpt-4o
    litellm_params:
      model: openai/gpt-4o
      api_key: os.environ/OPENAI_API_KEY
      
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/OPENAI_API_KEY

  - model_name: claude-sonnet
    litellm_params:
      model: anthropic/claude-3-7-sonnet-20250219
      api_key: os.environ/ANTHROPIC_API_KEY

  # Self-hosted vLLM endpoint for defense vertical (air-gapped option)
  - model_name: llama-70b
    litellm_params:
      model: openai/meta-llama/Llama-3.3-70B-Instruct
      api_base: http://vllm-server:8000/v1
      api_key: "none"

router_settings:
  routing_strategy: least-busy
  num_retries: 3
  timeout: 120

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  database_url: os.environ/DATABASE_URL  # PostgreSQL for spend tracking

litellm_settings:
  success_callback: ["langsmith"]
  failure_callback: ["slack"]
```

Add the proxy to your Docker Compose stack:

```yaml
services:
  litellm:
    image: ghcr.io/berriai/litellm:main-latest
    ports:
      - "4000:4000"
    volumes:
      - ./litellm_config.yaml:/app/config.yaml
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
      - LITELLM_MASTER_KEY=${LITELLM_MASTER_KEY}
      - DATABASE_URL=${DATABASE_URL}
    command: ["--config", "/app/config.yaml", "--port", "4000"]
```

Now update `src/llm/provider.py` to point at the proxy instead of the provider directly:

```python
# src/llm/provider.py — production change: use litellm proxy

import os
import litellm

# Point LiteLLM at the proxy endpoint
litellm.api_base = os.getenv("LITELLM_PROXY_URL", "http://litellm:4000")
litellm.api_key = os.getenv("LITELLM_API_KEY")  # Per-vertical virtual key

# Model routing pattern: analysis tasks → gpt-4o, parsing tasks → gpt-4o-mini
MODEL_ROUTING = {
    "analysis": "gpt-4o",        # Deep reasoning, long context
    "classification": "gpt-4o-mini",  # Fast, cheap, accurate for structured tasks
    "extraction": "gpt-4o-mini",
    "embedding": "text-embedding-3-small",
    "defense": "llama-70b",      # Self-hosted, no data leaves your infrastructure
}
```

### Model Routing Pattern

The existing code already implements the routing pattern: `complete()` uses `primary_model` (gpt-4o) and `complete_json()` uses `fast_model` (gpt-4o-mini). The proxy makes this explicit and trackable.

```
Agent                 Task Type          Model Routed To
──────────────────    ───────────────    ─────────────────────
source_scout          URL classification gpt-4o-mini
fact_checker          Claim verification gpt-4o
quant_analyst         Metric extraction  gpt-4o-mini
case_study_extractor  Analysis writing   gpt-4o
risk_analyst          Risk classification gpt-4o
trend_synthesizer     Long-form synthesis gpt-4o
report_writer         Full report draft  gpt-4o
```

For the defense vertical, the `llama-70b` self-hosted route ensures that classified source content never leaves your network.

> **Blueprint vs. MVP:** The MVP calls providers directly with a single API key. The blueprint routes through a gateway with per-vertical virtual keys, spend caps, and a self-hosted model option for air-gapped deployments. Same agent code, different configuration.

---

## Vector Store: ChromaDB → Qdrant

ChromaDB in embedded mode is excellent for development. It requires zero infrastructure and starts instantly. In production, it has three problems: the database is a local file that doesn't survive container restarts without a volume mount, it can't be accessed from multiple workers simultaneously, and it has no production API for monitoring or management.

Qdrant solves all three. It's a purpose-built vector database with a clean REST/gRPC API, horizontal scaling via sharding, advanced filtering that lets you query by metadata (vertical, week_id, credibility score) alongside vector similarity, and a managed cloud tier if you don't want to self-host.

The production `docker-compose.yml` already has Qdrant commented in:

```yaml
# Uncomment to add Qdrant:
qdrant:
  image: qdrant/qdrant:v1.11.0
  ports:
    - "6333:6333"
    - "6334:6334"   # gRPC port
  volumes:
    - ./data/qdrant_storage:/qdrant/storage
  environment:
    - QDRANT__SERVICE__API_KEY=${QDRANT_API_KEY}
```

Update `src/tools/vector_store.py` to support both backends via a feature flag:

```python
# src/tools/vector_store.py — production upgrade

import os
from typing import Protocol

class VectorStore(Protocol):
    async def upsert(self, texts: list[str], metadatas: list[dict], ids: list[str]) -> None: ...
    async def query(self, text: str, n_results: int, filter: dict) -> list[dict]: ...


def get_vector_store() -> VectorStore:
    """
    Factory that returns the configured vector store backend.
    Set VECTOR_STORE_BACKEND=qdrant in production.
    """
    backend = os.getenv("VECTOR_STORE_BACKEND", "chroma")
    
    if backend == "qdrant":
        from src.tools.vector_store_qdrant import QdrantVectorStore
        return QdrantVectorStore(
            url=os.getenv("QDRANT_URL", "http://qdrant:6333"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
    else:
        from src.tools.vector_store_chroma import ChromaVectorStore
        return ChromaVectorStore()
```

### Embedding Model Choices at Scale

At MVP scale, `text-embedding-3-small` (1536 dimensions, $0.02/million tokens) is the right default. At production scale with weekly pipelines across multiple verticals, consider:

- **Batch embedding**: Group texts into batches of 100 before calling the embedding endpoint. The API supports it and it reduces round-trips by 100x.
- **Embedding cache**: Most source URLs repeat week-over-week. Cache embeddings keyed on `sha256(text[:500])`. The deduplicator already computes `content_hash` — use it.
- **Dimension reduction for defense vertical**: If you're running on-premises embeddings with a model like `nomic-embed-text` (768 dimensions), Qdrant can store and query them natively. The collection just needs to be created with the right `vector_size`.

---

## Database: SQLite → PostgreSQL

The MVP's SQLite database (`data/platform.db`) is clean: parameterized queries, a clear two-table schema, indexes on the columns that matter. The migration to PostgreSQL is straightforward because nothing in the codebase is SQLite-specific.

SQLite breaks under production conditions in three ways:

1. **Concurrent writes**: SQLite uses a file-level lock. If two workers try to log a pipeline run simultaneously, one blocks — or in the worst case, the database file corrupts.
2. **Networked access**: SQLite is a local file. Multiple containers can't access it simultaneously.
3. **Backup and restore**: Backing up a live SQLite database requires careful handling of the WAL file. PostgreSQL has `pg_dump`, streaming replication, and point-in-time recovery out of the box.

The migration is a three-step process:

**Step 1**: Swap the connection logic in `src/utils/db.py`:

```python
# src/utils/db.py — production switch

import os

DATABASE_BACKEND = os.getenv("DATABASE_BACKEND", "sqlite")

if DATABASE_BACKEND == "postgres":
    import psycopg2
    import psycopg2.extras

    def get_connection():
        return psycopg2.connect(os.environ["DATABASE_URL"])

else:
    import sqlite3
    DB_PATH = Path("./data/platform.db")
    
    def get_connection():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        return conn
```

**Step 2**: Update the schema DDL — PostgreSQL uses `SERIAL` not `AUTOINCREMENT`, and `TEXT` is the same in both:

```sql
-- schema.sql (PostgreSQL-compatible, also works in SQLite with minor syntax changes)

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id SERIAL PRIMARY KEY,
    vertical TEXT NOT NULL,
    week_id TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    completed_at TIMESTAMPTZ,
    sources_collected INTEGER DEFAULT 0,
    sources_validated INTEGER DEFAULT 0,
    case_studies_found INTEGER DEFAULT 0,
    risks_found INTEGER DEFAULT 0,
    report_word_count INTEGER DEFAULT 0,
    report_path TEXT,
    errors JSONB,
    execution_log JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_runs_vertical_week 
    ON pipeline_runs(vertical, week_id);
```

**Step 3**: Migrate existing data with a one-time script:

```bash
# Export from SQLite
sqlite3 data/platform.db .dump > sqlite_export.sql

# Import to PostgreSQL (requires manual SQL dialect adjustments — 
# use pgloader for a cleaner automated migration)
pgloader sqlite://data/platform.db postgresql://admin:password@localhost/ai_research
```

> **Blueprint vs. MVP:** The MVP schema was designed to be PostgreSQL-compatible from day one — that's why it uses parameterized queries and avoids SQLite-specific features like `ROWID`. The upgrade is a driver swap, not a redesign.

---

## Orchestration: Single-Process → Distributed

The current orchestrator runs the entire pipeline in a single Python process. For pipelines completing in under 5 minutes, that's fine. Production pipelines — collecting 30 sources, validating each, running four parallel analysis agents, generating a report — can take 30-45 minutes. A single-process execution has three problems at that timescale: it can't be interrupted and resumed, there's no visibility into which step is running, and a crash means restarting from scratch.

### LangGraph Cloud

If you're already invested in LangGraph, LangGraph Cloud is the path of least resistance. It adds durable execution, checkpointing, and a management API to your existing graph definition. The graph code doesn't change — you deploy the same `StateGraph` object, and LangGraph Cloud handles persistence, retries, and the execution history API.

```python
# langgraph.json — deployment manifest for LangGraph Cloud

{
  "dependencies": ["."],
  "graphs": {
    "research_pipeline": "./src/agents/orchestrator.py:build_pipeline"
  },
  "env": ".env"
}
```

### Temporal for Long-Running Pipelines

For pipelines that exceed 10 minutes or require complex retry logic, Temporal is the production standard. It provides durable execution (every function call is checkpointed to a database), at-least-once delivery for activities, and a rich UI for monitoring workflow state.

The mapping from LangGraph nodes to Temporal activities is direct:

```
LangGraph Node            Temporal Activity
─────────────────────     ──────────────────────────────
source_scout_node     →   collect_sources_activity
fact_check_node       →   validate_sources_activity
deduplication_node    →   deduplicate_sources_activity
analysis_fan_out      →   run_analysis_workflow (child workflow)
  quant_analysis_node →     quant_analysis_activity
  case_study_node     →     case_study_activity
  risk_analysis_node  →     risk_analysis_activity
  trend_synthesis_node →    trend_synthesis_activity
report_writer_node    →   write_report_activity
```

```python
# src/workflows/temporal_pipeline.py

from temporalio import workflow, activity
from datetime import timedelta

@workflow.defn
class ResearchPipelineWorkflow:
    @workflow.run
    async def run(self, vertical: str, week_id: str) -> str:
        # Each activity is durable — Temporal replays from checkpoint on restart
        sources = await workflow.execute_activity(
            collect_sources_activity,
            args=[vertical, week_id],
            start_to_close_timeout=timedelta(minutes=10),
            retry_policy=RetryPolicy(maximum_attempts=3),
        )
        
        validated = await workflow.execute_activity(
            validate_sources_activity,
            args=[sources],
            start_to_close_timeout=timedelta(minutes=15),
        )
        
        # Fan-out analysis agents in parallel
        analysis_handles = await asyncio.gather(
            workflow.execute_activity(quant_analysis_activity, args=[validated]),
            workflow.execute_activity(case_study_activity, args=[validated]),
            workflow.execute_activity(risk_analysis_activity, args=[validated]),
        )
        
        report_path = await workflow.execute_activity(
            write_report_activity,
            args=[vertical, week_id, *analysis_handles],
            start_to_close_timeout=timedelta(minutes=10),
        )
        
        return report_path
```

The key advantage: if the `write_report_activity` fails after all the analysis is done, Temporal replays from the last checkpoint — the analysis agents don't re-run. At scale with expensive LLM calls, this retry granularity saves real money.

---

## Adding New Verticals

The source registry pattern was built for this. Adding a vertical is a data operation, not a code operation.

Walk through adding a "Healthcare" vertical:

**Step 1**: Create `src/config/source_registries/healthcare.yaml`:

```yaml
vertical: healthcare
description: "AI adoption intelligence for the healthcare industry"

focus_areas:
  - Clinical decision support
  - Medical imaging AI
  - Drug discovery and development
  - Hospital operations and capacity planning
  - Patient data privacy and HIPAA compliance
  - FDA regulatory pathway for AI/ML devices

sources:
  government_regulatory:
    - domain: fda.gov
      name: "FDA AI/ML Action Plan"
      url: "https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-and-machine-learning-aiml-enabled-medical-devices"
      type: web
      credibility_base: 0.97

    - domain: cms.gov
      name: "CMS Innovation Center"
      url: "https://innovation.cms.gov/"
      type: web
      credibility_base: 0.95

  academic_research:
    - domain: nejm.org
      name: "New England Journal of Medicine"
      url: "https://www.nejm.org/ai"
      type: web
      credibility_base: 0.96

    - domain: pubmed.ncbi.nlm.nih.gov
      name: "PubMed AI in Medicine"
      url: "https://pubmed.ncbi.nlm.nih.gov/?term=artificial+intelligence+clinical"
      type: api
      api_endpoint: "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
      credibility_base: 0.92

  search_queries:
    - "AI clinical decision support 2026 deployment"
    - "medical imaging artificial intelligence FDA approval"
    - "hospital AI implementation results outcomes"
    - "HIPAA compliant AI healthcare use case"
```

**Step 2**: Register it in `src/config/settings.py`:

```python
SUPPORTED_VERTICALS = ["finance", "defense", "pharma", "healthcare"]
```

**Step 3**: Run it:

```bash
python -m src.cli run --vertical healthcare
```

That's the entire process. The `source_scout` reads the YAML, discovers sources, and the rest of the pipeline processes healthcare content exactly as it processes finance content. The analysis agents are vertical-agnostic — they work on whatever `validated_sources` contains.

> **Blueprint vs. MVP:** The blueprint lists 8 target verticals: Finance, Defense, Pharma, Healthcare, Energy, Legal/RegTech, Real Estate, and Manufacturing. Each is a YAML file. The agent code never changes.

The same pattern applies to "Energy":

```yaml
vertical: energy
focus_areas:
  - Grid modernization and smart infrastructure
  - Renewable energy optimization (solar, wind forecasting)
  - Oil and gas predictive maintenance
  - Carbon accounting and ESG reporting AI
  - FERC and NERC regulatory compliance

sources:
  government_regulatory:
    - domain: energy.gov
      name: "DOE Office of Electricity"
      url: "https://www.energy.gov/oe/artificial-intelligence"
      credibility_base: 0.95
    - domain: ferc.gov
      name: "FERC"
      url: "https://www.ferc.gov/industries-data/electric/electric-power-markets"
      credibility_base: 0.94
```

---

## Horizontal Scaling Patterns

Running one vertical sequentially is a loop. Running three verticals in parallel is a distributed system.

### Architecture: Worker Pool

```
                    ┌─────────────────┐
                    │   Scheduler     │
                    │  (Airflow/Cron) │
                    └────────┬────────┘
                             │ triggers weekly run
              ┌──────────────┼──────────────┐
              ↓              ↓              ↓
     ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
     │  Finance    │ │  Defense    │ │  Pharma     │
     │  Worker     │ │  Worker     │ │  Worker     │
     └──────┬──────┘ └──────┬──────┘ └──────┬──────┘
            │               │               │
            └───────────────┴───────────────┘
                            │
                  ┌─────────┴─────────┐
                  │   Shared Layer    │
                  │  LiteLLM Proxy    │
                  │  Qdrant           │
                  │  PostgreSQL       │
                  └───────────────────┘
```

Each worker is a container running the same image with a different `VERTICAL` environment variable. The shared infrastructure (LiteLLM proxy, Qdrant, PostgreSQL) is accessed concurrently — which is exactly why the MVP's SQLite doesn't work here.

### LangGraph Send() for Intra-Pipeline Parallelism

Chapter 5 introduced `analysis_fan_out` as sequential for MVP simplicity. In production, replace it with LangGraph's `Send()` API to dispatch analysis agents truly in parallel:

```python
from langgraph.types import Send

def dispatch_analysis_agents(state: PipelineState):
    """Route validated sources to all analysis agents simultaneously."""
    validated = state["validated_sources"]
    return [
        Send("quant_analyst", {"validated_sources": validated, "vertical": state["vertical"]}),
        Send("case_study_extractor", {"validated_sources": validated, "vertical": state["vertical"]}),
        Send("risk_analyst", {"validated_sources": validated, "vertical": state["vertical"]}),
        Send("trend_synthesizer", {"validated_sources": validated, "vertical": state["vertical"]}),
    ]

# In the graph definition:
builder.add_conditional_edges(
    "deduplicator",
    dispatch_analysis_agents,
    ["quant_analyst", "case_study_extractor", "risk_analyst", "trend_synthesizer"]
)

# All four analysis nodes write to the same state; LangGraph merges results
builder.add_edge("quant_analyst", "report_writer")
builder.add_edge("case_study_extractor", "report_writer")
builder.add_edge("risk_analyst", "report_writer")
builder.add_edge("trend_synthesizer", "report_writer")
```

For a pipeline where each analysis agent takes 3-4 minutes, this cuts the analysis phase from 12-16 minutes to 4 minutes. At production scale with expensive LLM calls, that's both faster and cheaper (no sequential context accumulation in intermediate calls).

---

## Security and Compliance

### API Key Management

`.env` files are fine for local development. In production, secrets belong in a secrets manager.

```bash
# AWS Secrets Manager — store and retrieve secrets
aws secretsmanager create-secret \
  --name "ai-research-platform/openai-api-key" \
  --secret-string "${OPENAI_API_KEY}"

# Retrieve at runtime (not at build time)
aws secretsmanager get-secret-value \
  --secret-id "ai-research-platform/openai-api-key" \
  --query SecretString --output text
```

Update `src/config/settings.py` to support AWS Secrets Manager as a source:

```python
import boto3
import json
import os

def load_secrets_from_aws():
    """Load secrets from AWS Secrets Manager at startup."""
    if os.getenv("AWS_SECRETS_PREFIX"):
        client = boto3.client("secretsmanager")
        prefix = os.getenv("AWS_SECRETS_PREFIX", "ai-research-platform")
        
        for secret_name in ["openai-api-key", "anthropic-api-key", "db-password"]:
            try:
                response = client.get_secret_value(
                    SecretId=f"{prefix}/{secret_name}"
                )
                value = response["SecretString"]
                env_key = secret_name.upper().replace("-", "_")
                os.environ[env_key] = value
            except Exception as e:
                logger.warning("secret_load_failed", secret=secret_name, error=str(e))
```

For Kubernetes deployments, use `ExternalSecrets Operator` to sync secrets from AWS/GCP/Azure into Kubernetes Secrets without hardcoding values in manifests.

### Data Classification for the Defense Vertical

The defense vertical may ingest source content that carries classification implications. Minimum controls:

1. **Data residency**: Defense pipeline workers run on dedicated infrastructure that doesn't share compute with finance/pharma workers.
2. **Model routing**: All defense LLM calls route to the self-hosted `llama-70b` endpoint. No content goes to OpenAI or Anthropic APIs.
3. **Output labeling**: Every defense report is tagged with a classification header in the HTML template.
4. **Access control**: Defense reports are written to a separate output path with filesystem ACLs that restrict access to authorized users.

```python
# In report_writer_node — classification tagging
if state["vertical"] == "defense":
    report_metadata = {
        "classification": "CONTROLLED UNCLASSIFIED INFORMATION",
        "handling": "DISTRIBUTION LIMITED TO AUTHORIZED PERSONNEL",
        "generated_by": "AI Research Platform — Defense Vertical",
    }
```

### Audit Trails

The `execution_log` field in `pipeline_runs` already captures every agent's timing and output summary. For SOC 2 compliance, extend this with:

- **Immutable log storage**: Write execution logs to append-only S3 (Object Lock) in addition to PostgreSQL.
- **User attribution**: Add a `triggered_by` column to `pipeline_runs` (user ID or service account name).
- **Data lineage**: Log the exact source URLs and their content hashes used in each report. This lets you reconstruct what information a report was based on, 18 months later.

```sql
ALTER TABLE pipeline_runs ADD COLUMN triggered_by TEXT;
ALTER TABLE pipeline_runs ADD COLUMN source_content_hashes JSONB;
ALTER TABLE pipeline_runs ADD COLUMN model_versions JSONB;
```

---

## Cost Management

LLM costs are the dominant variable cost in this platform. At MVP scale, a single finance pipeline run costs roughly:

```
Component               Tokens           Cost (est.)
─────────────────────   ──────────────   ─────────────
source_scout (mini)     20K input        $0.006
fact_checker (4o)       80K input        $0.200
quant_analyst (mini)    30K input        $0.009
case_study (4o)         60K input        $0.150
risk_analyst (4o)       40K input        $0.100
trend_synthesizer (4o)  50K input        $0.125
report_writer (4o)      30K + 8K out     $0.115
─────────────────────   ──────────────   ─────────────
Total per vertical run                   ~$0.71
3 verticals × 52 weeks                  ~$111/year
```

At those numbers, cost is not a concern. It becomes a concern if:

- You add 10 verticals (10×)
- You run pipelines daily instead of weekly (7×)
- A bug causes a retry loop (unbounded)

### Cost Controls

**Token tracking per run**: The LiteLLM proxy already logs token counts. Add a `token_cost_usd` column to `pipeline_runs` and populate it from the proxy's callback:

```python
# In litellm success callback
def log_success(kwargs, response_obj, start_time, end_time):
    cost = litellm.completion_cost(completion_response=response_obj)
    db.execute(
        "UPDATE pipeline_runs SET token_cost_usd = token_cost_usd + ? WHERE id = ?",
        (cost, current_run_id)
    )
```

**Per-vertical budgets**: Set hard limits in the LiteLLM proxy config:

```yaml
# litellm_config.yaml
team_settings:
  - team_id: "finance-vertical"
    max_budget: 5.00        # $5 per month
    budget_duration: "1mo"
    
  - team_id: "defense-vertical"
    max_budget: 10.00       # Higher budget for self-hosted model costs
    budget_duration: "1mo"
```

**Embedding cache**: The `content_hash` already exists on every source. Before calling the embedding API, check a Redis or PostgreSQL cache:

```python
async def embed_with_cache(texts: list[str]) -> list[list[float]]:
    results = []
    uncached = []
    
    for text in texts:
        cache_key = hashlib.sha256(text[:512].encode()).hexdigest()
        cached = await redis.get(f"embed:{cache_key}")
        if cached:
            results.append(json.loads(cached))
        else:
            uncached.append((len(results), text, cache_key))
            results.append(None)  # placeholder
    
    if uncached:
        indices, raw_texts, keys = zip(*uncached)
        embeddings = await embed(list(raw_texts))
        for i, embedding, key in zip(indices, embeddings, keys):
            await redis.setex(f"embed:{key}", 86400 * 30, json.dumps(embedding))
            results[i] = embedding
    
    return results
```

A 30-day TTL on embeddings captures the typical week-over-week source overlap. In practice, 40-60% of sources repeat across consecutive weeks — the cache cuts embedding costs by half with no accuracy impact.

---

## Monitoring and Alerting at Scale

Chapter 8 established structlog for agent-level logging. Production monitoring goes one level up: aggregate metrics across runs, surfaced in a dashboard.

### Prometheus Metrics

Add a metrics exporter alongside the application:

```python
# src/utils/metrics.py

from prometheus_client import Counter, Histogram, Gauge, start_http_server

# Pipeline metrics
pipeline_runs_total = Counter(
    "pipeline_runs_total",
    "Total pipeline runs",
    ["vertical", "status"]
)

sources_per_run = Histogram(
    "pipeline_sources_per_run",
    "Sources collected per run",
    ["vertical"],
    buckets=[5, 10, 15, 20, 25, 30]
)

llm_latency_seconds = Histogram(
    "llm_request_duration_seconds",
    "LLM request latency",
    ["model", "agent"],
    buckets=[1, 5, 10, 30, 60, 120]
)

cost_per_run_usd = Histogram(
    "pipeline_cost_usd",
    "LLM cost per pipeline run",
    ["vertical"],
    buckets=[0.25, 0.50, 1.00, 2.00, 5.00]
)

report_word_count = Histogram(
    "report_word_count",
    "Word count of generated reports",
    ["vertical"],
    buckets=[500, 1000, 2000, 3000, 5000]
)
```

Start the Prometheus exporter at application startup:

```python
# src/cli.py — add to app initialization
from prometheus_client import start_http_server
start_http_server(9090)  # Prometheus scrapes on :9090/metrics
```

### Key Metrics Dashboard (Grafana)

```
┌────────────────────────────────────────────────────────────────────┐
│  AI Research Platform — Weekly Operations                           │
├──────────────────┬─────────────────────────┬───────────────────────┤
│  Runs This Week  │  Sources / Run (avg)     │  Error Rate           │
│  Finance: 1 ✓   │  Finance: 23             │  0.0% (0/9 runs)     │
│  Defense: 1 ✓   │  Defense: 18             │                       │
│  Pharma:  1 ✓   │  Pharma:  21             │                       │
├──────────────────┴─────────────────────────┴───────────────────────┤
│  LLM Latency (last 30 days)                                        │
│  p50: 8.2s  |  p95: 34.1s  |  p99: 61.7s  |  max: 118.3s         │
├────────────────────────────────────────────────────────────────────┤
│  Cost Per Report                                                    │
│  Finance avg: $0.71  |  Defense avg: $0.22 (self-hosted)           │
│  Pharma avg: $0.68   |  Monthly total: $8.58                       │
└────────────────────────────────────────────────────────────────────┘
```

### LangSmith for LLM Tracing

LangSmith provides trace-level visibility into every LLM call: the exact prompt sent, the response received, token counts, and latency. It's the debugging tool you reach for when a report comes back wrong and you need to see what the `report_writer` agent was actually given.

Enable it with two environment variables:

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=ai-research-platform-production
```

LangSmith captures traces automatically via LangGraph's built-in integration. No code changes required.

### Alerting Rules

```yaml
# prometheus_alerts.yaml

groups:
  - name: ai_research_platform
    rules:
      - alert: PipelineFailure
        expr: increase(pipeline_runs_total{status="failed"}[1h]) > 0
        for: 0m
        annotations:
          summary: "Pipeline run failed for vertical {{ $labels.vertical }}"
          
      - alert: LLMLatencyHigh
        expr: histogram_quantile(0.99, llm_request_duration_seconds) > 120
        for: 5m
        annotations:
          summary: "LLM p99 latency exceeds 120s — check provider status"
          
      - alert: CostBudgetExceeded
        expr: sum(pipeline_cost_usd_sum) > 50
        annotations:
          summary: "Monthly LLM cost has exceeded $50 — review token usage"
```

---

## The Enterprise Feature Roadmap

The MVP plus the production upgrades covered in this chapter give you a reliable, observable, multi-vertical research platform. What comes next depends on organizational needs, but the standard enterprise feature set follows a predictable order:

**Multi-tenant support** — Run isolated pipeline instances for different teams or clients. Each tenant gets their own source registry, LLM budget, output namespace, and database schema. The source registry YAML pattern makes this straightforward: tenant configuration is just a YAML file with an owner.

**User-facing dashboard** — Analysts don't want to run CLI commands. A web UI showing the latest reports for each vertical, with search over historical outputs and the ability to trigger ad-hoc runs, reduces the platform's dependency on technical operators.

**Approval workflows** — For regulated verticals, reports shouldn't publish automatically. An approval step (Slack notification → human review → sign-off → publish) can be added as a Temporal activity or a LangGraph conditional edge.

**Custom vertical builder** — A form-based interface for defining new verticals without editing YAML by hand. Non-technical domain experts can configure sources, focus areas, and search queries through a UI that generates the registry YAML.

**RAG over historical reports** — Store every generated report in the vector database alongside source content. Future pipelines can query prior reports for trend deltas: "How has AI adoption in pharmaceutical manufacturing changed over the last 12 months?" This makes the platform's own output a primary source.

**Webhook integrations** — Push completed reports to Slack, Teams, email distribution lists, or internal wikis automatically. A simple post-pipeline webhook call (already logged in `execution_log`) covers most integration needs.

---

## Conclusion: What You've Built

Step back.

Eight chapters ago, you started with a system design document. Now you have a working, tested, deployed multi-agent AI research platform that you can run from a single command. Let's account for what was built:

**Chapter 1** established the architecture: a six-agent pipeline organized around a shared typed state object. The decision to use LangGraph for orchestration, LiteLLM for model abstraction, and a YAML-driven source registry for vertical configuration set the foundation for everything that followed.

**Chapter 2** implemented the LangGraph graph — the `StateGraph` definition, conditional routing, checkpoint-based retry logic, and the fan-out pattern that runs analysis agents in parallel. You saw how graph-based orchestration gives you something that sequential chains can't: a visual, inspectable execution path with explicit state at every step.

**Chapter 3** built the data sourcing tier: `source_scout` reading source registries, querying APIs (SEC EDGAR, arXiv, NewsAPI), and collecting raw content. You saw how credibility scoring is built into the source metadata from the moment of collection, not retrofitted later.

**Chapter 4** added the validation and enrichment layer: `fact_checker` cross-referencing claims across sources, `deduplicator` using vector similarity to remove near-duplicates before they contaminate analysis, and relevance scoring that keeps the pipeline focused on signal.

**Chapter 5** implemented the analysis tier: four specialized agents extracting quantitative metrics, company case studies, risk signals, and trend deltas from validated sources. You saw how structured JSON output — enforced through `complete_json()` and Pydantic validation — makes LLM outputs reliable enough to feed directly into a report template.

**Chapter 6** built the report generation layer: `report_writer` synthesizing agent outputs into a structured Markdown report, and a WeasyPrint-based renderer producing publication-quality PDF output from an HTML template. The report format is reproducible, diff-able, and archivable.

**Chapter 7** covered testing: unit tests for each agent, integration tests for the full pipeline, and a mock LLM strategy that makes tests deterministic and fast. You saw how testing LLM-integrated systems requires explicit boundaries between the code you control and the model you don't.

**Chapter 8** packaged the platform: a multi-stage Dockerfile, Docker Compose for local development, structlog for structured logging, and the SQLite metadata database that records every pipeline run. The system runs automatically via cron and handles failures gracefully.

**This chapter** mapped the path from the working MVP to production grade: a model gateway for cost control and data isolation, Qdrant for persistent vector storage, PostgreSQL for concurrent-safe metadata, Temporal for durable pipeline execution, and Prometheus/Grafana for operational visibility.

### What You Have in Your Repository

```
ai-research-platform/
├── src/
│   ├── agents/           # 8 specialized agents
│   ├── config/
│   │   └── source_registries/  # 3 vertical YAML configs
│   ├── llm/              # LiteLLM abstraction layer
│   ├── tools/            # Vector store, web fetcher, API clients
│   ├── report/           # HTML template + PDF renderer
│   └── utils/            # DB, logging, metrics
├── tests/                # Unit + integration test suite
├── book/                 # This book, chapter by chapter
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

This is not a tutorial project. It's an architectural reference that demonstrates every pattern you need to build production multi-agent systems: typed shared state, conditional graph routing, LLM output validation, vector deduplication, parallel agent fan-out, and structured report generation. These patterns transfer to any domain.

### Your Next Steps

The best thing you can do in the next 48 hours:

1. **Run the finance pipeline end-to-end** with real API keys. See the report it generates. The quality will be imperfect — that's expected and useful. You'll immediately see which agent is the weakest link.

2. **Add one source to the finance registry** that you think is missing. Edit `finance.yaml`, run the pipeline, see if the new source improves the output. This is the fastest way to understand how the source quality → report quality relationship works.

3. **Read one generated report critically**. Find a factual claim that cites a source. Open that source. Verify the claim. If the claim is wrong or misrepresented, trace it back through the pipeline: was it in the validated sources? Was it in the fact-checker's output? That diagnostic process will teach you more about the system than any amount of re-reading this book.

4. **Write a test for the agent that worries you most**. The test suite in Chapter 7 gives you the pattern. Testing the agents you're least confident about is how you build confidence.

5. **Add the fourth vertical**. Healthcare, Energy, Legal — pick the one closest to your domain expertise. You'll see exactly how the YAML-driven design makes vertical expansion a 30-minute task.

### The Bigger Picture

Multi-agent AI systems are not a fad. The pattern of specialized agents — each with a narrow responsibility, communicating through a shared typed state, orchestrated by a graph — is how production AI systems are built and operated at scale today. The complexity in your repository is not accidental complexity; it's the essential complexity of the problem.

What you've learned building this platform: how to reason about LLM outputs as untrusted structured data, how to design state machines that degrade gracefully, how to validate AI-generated content through cross-referencing rather than blind trust, how to make the invisible (agent reasoning) visible through logging and tracing.

These are durable skills. The specific models, orchestration frameworks, and vector stores will change. The underlying patterns — type your state, validate outputs, observe everything, test the boundaries — won't.

The agents are running. The reports are landing. The next iteration is yours to design.

---

*End of Chapter 9 — and of this book.*
