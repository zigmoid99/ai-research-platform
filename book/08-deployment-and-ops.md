# Chapter 8: Deployment & Operations

The pipeline code works. The agents run in your terminal. Now the question is operational: how do you package this for reliable, repeatable execution — not just in your dev environment, but on a server, on a schedule, with logs you can actually read when something goes wrong at 2 AM on a Sunday?

This chapter covers the full operational stack for the MVP: containerizing the application, managing configuration across environments, scheduling weekly runs, making execution visible with structured logging, and tracking every pipeline run in a metadata database. The patterns here are practical minimums — good enough to run in production for a small team while being architecturally aligned with the full blueprint.

---

## Docker as the Deployment Unit

The first principle of operationalizing this platform: the container is the unit of deployment. Everything the pipeline needs — Python runtime, system libraries, dependencies, application code — is baked into a single image. What changes between environments (API keys, model selection, pipeline thresholds) stays outside the image in environment variables.

Here's the complete `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for WeasyPrint PDF rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    libgdk-pixbuf2.0-0 \
    libffi-dev \
    shared-mime-info \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir .

# Copy application code
COPY . .

# Create output directories
RUN mkdir -p output data

# Default command
CMD ["python", "-m", "src.cli", "--help"]
```

Walk through each decision:

**`python:3.11-slim`** is the right base for this project. The `-slim` variant strips documentation, test files, and rarely-used standard library modules, reducing the base image from ~900MB to ~130MB. Python 3.11 specifically because the codebase uses `str | None` union syntax (PEP 604), `match` statements, and relies on 3.11's improved async task performance — none of which are available in 3.10.

**The system dependency block** exists entirely for WeasyPrint. The PDF renderer that converts Jinja2 HTML reports to polished PDFs requires several GTK/Pango libraries that have no Python equivalent — they're C-level dependencies for font layout and rendering. This is the one place where the "slim" base image doesn't have what we need. The `--no-install-recommends` flag prevents apt from pulling in documentation packages and optional extras, and the `rm -rf /var/lib/apt/lists/*` cleans the apt cache from the final image layer.

**The two-stage COPY pattern** is Docker layer caching in action:

```dockerfile
COPY pyproject.toml .          # ← Only dependency spec
RUN pip install --no-cache-dir .  # ← Dependency installation (slow)

COPY . .                        # ← Application code (fast)
```

Docker builds layers sequentially and caches each one. When you change application code — which happens constantly during development — Docker detects that `pyproject.toml` hasn't changed, skips the pip install step entirely, and only re-runs the `COPY . .` layer. The first time you build on a new machine takes 3-4 minutes. Every subsequent build after a code change takes under 30 seconds.

If you copy application code first, every code change invalidates the pip install cache. You'd wait for dependency installation on every build iteration. Don't do that.

**`mkdir -p output data`** ensures these directories exist inside the container before any volume mounts apply. Without this, Docker creates the mount point as root-owned, which can cause permission failures when the container process tries to write reports to `./output`.

**The default CMD** intentionally just prints help. This forces any invocation to specify what it actually wants to do — `run --vertical finance`, `run-all`, `list-verticals`. A container that silently does something destructive on `docker run` without arguments is a footgun. The help screen is the right default.

---

## Docker Compose for Local Development

The `Dockerfile` defines the image. `docker-compose.yml` defines how you run it in context — with the right environment variables, the right volume mounts, and a clear migration path to production services.

```yaml
# AI Research Platform — MVP Docker Compose
# Simplified stack: app + ChromaDB (local) + SQLite (local)
# Production adds: Qdrant, PostgreSQL, Airflow, vLLM

version: '3.8'

services:
  app:
    build: .
    container_name: ai-research-platform
    env_file: .env
    volumes:
      - ./output:/app/output
      - ./data:/app/data
    # Run a specific vertical:
    # docker compose run app python -m src.cli run --vertical finance
    command: ["python", "-m", "src.cli", "list-verticals"]

  # Production additions (uncomment when ready):
  
  # qdrant:
  #   image: qdrant/qdrant:v1.11.0
  #   ports:
  #     - "6333:6333"
  #   volumes:
  #     - ./data/qdrant_storage:/qdrant/storage

  # postgres:
  #   image: postgres:16
  #   environment:
  #     POSTGRES_DB: ai_research
  #     POSTGRES_USER: admin
  #     POSTGRES_PASSWORD: ${DB_PASSWORD}
  #   volumes:
  #     - ./data/postgres_data:/var/lib/postgresql/data
  #   ports:
  #     - "5432:5432"
```

**`env_file: .env`** injects every variable from `.env` as a container environment variable. The application never reads `.env` directly at runtime — pydantic-settings reads environment variables, and Docker has already provided them. This means the same Docker image, with different `.env` files, behaves differently across environments. That's the correct pattern.

**The volume mounts** are the key to data persistence:

```yaml
volumes:
  - ./output:/app/output   # Reports written inside container appear on the host
  - ./data:/app/data       # ChromaDB and SQLite persist between container restarts
```

Without these mounts, every `docker compose run` starts with an empty state. ChromaDB would forget every embedding. SQLite would lose every pipeline run record. The trend synthesizer's lookback queries would always return empty. Volume mounts solve this: data written to `/app/output` or `/app/data` inside the container is actually written to `./output` and `./data` on the host filesystem, surviving container restarts and rebuilds.

**Running a pipeline with Compose:**

```bash
# Run finance vertical for the current week
docker compose run app python -m src.cli run --vertical finance

# Run all verticals
docker compose run app python -m src.cli run-all

# Run for a specific week
docker compose run app python -m src.cli run --vertical defense --week 2026-W12
```

**The commented production services** are not dead code — they're a migration map. When you're ready to swap ChromaDB embedded for Qdrant server, or SQLite for PostgreSQL, you uncomment those blocks and update three environment variables. The application code doesn't change because the vector store abstraction (`src/tools/vector_store.py`) and the database layer (`src/utils/db.py`) are the only consumers of those services.

> **Blueprint vs. MVP:** Blueprint specifies Airflow + Kubernetes + Prometheus/Grafana. MVP uses cron + Docker Compose + structlog. The migration path is clear because the pipeline is already containerized and config-driven. Adding the Qdrant and PostgreSQL services from the comments gives you a production-ready data layer in an afternoon. The agent code doesn't change.

---

## Configuration Management with pydantic-settings

Every runtime decision in the platform flows through a single configuration object defined in `src/config/settings.py`. There are no hardcoded values scattered across agent files. No `os.environ.get("OPENAI_API_KEY")` calls in the middle of business logic. One entry point for all configuration.

```python
class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    primary_model: str = "gpt-4o"
    fast_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"


class DataSourceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    newsapi_key: str = ""
    sec_edgar_email: str = "ai-research-bot@example.com"


class PipelineSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    min_sources_per_vertical: int = 5
    max_sources_per_vertical: int = 30
    source_max_age_days: int = 180
    credibility_threshold: float = 0.75
    dedup_similarity_threshold: float = 0.92
    min_corroborating_sources: int = 2
    rate_limit_seconds: float = 2.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    project_root: Path = Path(__file__).parent.parent.parent
    output_dir: Path = Path("./output")
    chroma_persist_dir: Path = Path("./data/chromadb")
    log_level: str = "INFO"
    langsmith_api_key: str = ""
    langsmith_project: str = "ai-research-platform"
    verticals: list[str] = ["finance", "defense", "pharma"]

    llm: LLMSettings = LLMSettings()
    data_sources: DataSourceSettings = DataSourceSettings()
    pipeline: PipelineSettings = PipelineSettings()


settings = Settings()
```

The module-level `settings = Settings()` is a singleton. Import it anywhere with `from src.config.settings import settings`. It's instantiated once at startup, validated immediately, and shared across the process.

### The Configuration Hierarchy

pydantic-settings applies a precedence order for where values come from:

```
Environment variable (highest priority)
    ↓
.env file
    ↓
Default value in class definition (lowest priority)
```

This hierarchy is what makes the same codebase work correctly in four different contexts without modification:

- **Developer machine**: `.env` file with personal API keys, `LOG_LEVEL=DEBUG`, small `max_sources_per_vertical`
- **Docker Compose**: `env_file: .env` injects to container environment; Docker converts these to env vars, taking precedence over any `.env` inside the image
- **CI/CD pipeline**: No `.env` file; secrets injected as environment variables by the CI system (GitHub Actions secrets, etc.)
- **Kubernetes**: ConfigMaps for non-sensitive settings, Secrets for API keys, both mounted as environment variables; no `.env` file ever touches the cluster

The application code is identical across all four. The infrastructure handles the variation.

### Nested Settings and Type Coercion

The hierarchy of `Settings` → `LLMSettings` → `DataSourceSettings` → `PipelineSettings` keeps configuration organized by domain. An agent cares about `settings.pipeline.credibility_threshold`, not about `settings.llm.primary_model` — the nesting makes that boundary explicit.

pydantic-settings also handles type coercion correctly. `CREDIBILITY_THRESHOLD=0.85` in a `.env` file is a string. The `credibility_threshold: float = 0.75` annotation tells pydantic to parse it as a float. Same for `list[str]` for `verticals` — `VERTICALS=["finance","defense"]` or `VERTICALS=finance,defense` both work. No manual `float()` or `str.split(",")` calls in your code.

If a required value is missing or has the wrong type, `Settings()` raises a `ValidationError` at startup with a clear message pointing to exactly what's wrong. The pipeline never starts with an invalid configuration.

---

## The .env File as a Contract

The `.env.example` file is documentation as code. It defines every configuration point a new developer needs to understand to run the platform, with inline comments explaining what each variable does and where to get it.

```bash
# =============================================================================
# AI Research Platform — Environment Configuration
# =============================================================================
# Copy this file to .env and fill in your values:
#   cp .env.example .env
# =============================================================================

# --- LLM Provider (choose one or both) ---
OPENAI_API_KEY=sk-your-openai-key-here
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key-here

# Primary model for complex reasoning (report writing, analysis)
PRIMARY_MODEL=gpt-4o
# Fast model for classification, scoring, validation
FAST_MODEL=gpt-4o-mini
# Embedding model
EMBEDDING_MODEL=text-embedding-3-small

# --- API Keys for Data Sources ---
# NewsAPI (https://newsapi.org/) - Free tier: 100 requests/day
NEWSAPI_KEY=your-newsapi-key-here

# SEC EDGAR requires a User-Agent with your email
SEC_EDGAR_EMAIL=your-email@example.com

# --- Vector Database ---
CHROMA_PERSIST_DIR=./data/chromadb

# --- Logging ---
LOG_LEVEL=INFO
# Optional: LangSmith tracing for debugging agent workflows
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=ai-research-platform

# --- Report Output ---
OUTPUT_DIR=./output
```

Notice what's present and what's absent. Every variable maps directly to a field in `Settings` or its sub-settings. There are no mystery variables that affect behavior through some undocumented side effect. The `LANGSMITH_API_KEY` is explicitly optional — an empty value disables tracing. The `SEC_EDGAR_EMAIL` has a placeholder that will actually work (EDGAR only needs a valid format, not authentication), so the pipeline runs immediately even without a personal email.

### The New Developer Path

From clone to running pipeline in under 5 minutes:

```bash
git clone https://github.com/your-org/ai-research-platform
cd ai-research-platform

# Step 1: Copy config template
cp .env.example .env

# Step 2: Edit .env — add OPENAI_API_KEY and NEWSAPI_KEY at minimum
# (everything else has working defaults)

# Step 3: Build and verify
docker compose build
docker compose run app python -m src.cli list-verticals

# Step 4: Run your first pipeline
docker compose run app python -m src.cli run --vertical finance
```

The `list-verticals` command in step 3 is an intentional smoke test. If the container is misconfigured — missing .env, bad volume mount, broken import — it fails here with a clear error before you've spent 40 minutes on a pipeline run that can't complete.

### What Belongs in .env and What Doesn't

`.env` is for values that vary between environments: API keys, model selection, log level, output paths. It is not the right place for values that are part of the system's design — source registry definitions, agent prompts, vertical configurations. Those belong in `data/source_registries/*.yaml` and in code. The distinction matters when you're reasoning about what a new deployment needs versus what's built into the application.

Keep `.env.example` up to date as a first-class artifact. Every time you add a new environment variable to `Settings`, add the corresponding entry to `.env.example` with a comment. The file is a contract between the application and whoever operates it.

---

## Scheduling Pipeline Runs

The platform is designed for weekly execution. The `week_id` field (e.g., `2026-W12`) is used as a partition key in both ChromaDB and SQLite — every source, every pipeline run, every trend comparison is keyed to a week. That design assumes you run once per week. You need a mechanism to make that happen reliably.

### Option A: Host Cron (MVP Minimum)

The simplest possible scheduler. Add an entry to the crontab on the machine running Docker:

```bash
# Run crontab editor
crontab -e

# Add: Run all verticals every Monday at 06:00 UTC
0 6 * * 1 cd /opt/ai-research-platform && docker compose run --rm app python -m src.cli run-all >> /var/log/ai-research.log 2>&1
```

Breaking down the cron syntax: `0 6 * * 1` means minute 0, hour 6, any day-of-month, any month, weekday 1 (Monday). Monday 6 AM UTC runs after weekend news cycles have settled and before US markets open, giving a clean weekly window for the research report.

The `--rm` flag removes the container after it exits, preventing accumulation of stopped containers on the host. The `>> /var/log/ai-research.log 2>&1` captures both stdout and stderr to a log file for post-hoc debugging.

For per-vertical runs on different schedules:

```bash
# Finance: Monday morning (market week begins)
0 6 * * 1 cd /opt/ai-research-platform && docker compose run --rm app python -m src.cli run --vertical finance

# Defense: Tuesday (federal week rhythm)
0 6 * * 2 cd /opt/ai-research-platform && docker compose run --rm app python -m src.cli run --vertical defense

# Pharma: Wednesday (journal publication cycle)
0 6 * * 3 cd /opt/ai-research-platform && docker compose run --rm app python -m src.cli run --vertical pharma
```

Staggering runs prevents simultaneous API calls to NewsAPI, which has per-day rate limits on the free tier. It also distributes OpenAI token spending across the week rather than hitting daily limits in one burst.

### Option B: Docker Cron Container

If you don't want cron on the host, run a dedicated cron container alongside the app:

```yaml
# Addition to docker-compose.yml
services:
  scheduler:
    image: alpine:3.19
    volumes:
      - /var/run/docker.sock:/var/run/docker.sock
      - ./scripts/crontab:/etc/crontabs/root
    command: crond -f -l 2
    restart: unless-stopped
```

```bash
# scripts/crontab
0 6 * * 1 docker compose -f /opt/ai-research-platform/docker-compose.yml run --rm app python -m src.cli run-all
```

This keeps all scheduling configuration inside the project rather than on the host system. The tradeoff is that you're mounting the Docker socket into a container, which carries security implications — the scheduler container can control the Docker daemon. Acceptable for a private server; not acceptable in a multi-tenant environment.

### Option C: Airflow DAG (Blueprint)

The full blueprint specifies Apache Airflow for orchestration. Here's what the DAG looks like:

```python
# dags/research_pipeline.py
from airflow import DAG
from airflow.operators.docker_operator import DockerOperator
from datetime import datetime, timedelta

with DAG(
    "ai_research_weekly",
    schedule_interval="0 6 * * 1",  # Every Monday at 6 AM UTC
    start_date=datetime(2026, 1, 6),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=30)},
) as dag:

    for vertical in ["finance", "defense", "pharma"]:
        DockerOperator(
            task_id=f"run_{vertical}",
            image="ai-research-platform:latest",
            command=f"python -m src.cli run --vertical {vertical}",
            environment={"OPENAI_API_KEY": "{{ var.value.openai_api_key }}"},
            volumes=["/opt/output:/app/output", "/opt/data:/app/data"],
            auto_remove=True,
        )
```

Airflow adds retry semantics with configurable delays, a web UI showing run history and failure reasons, alerting integrations (email, PagerDuty, Slack), and the ability to backfill missed runs. These are worth having in production. For the MVP — one pipeline, one server, one team — cron is adequate.

### Idempotency

All three scheduling approaches depend on pipeline idempotency: running the same `(vertical, week_id)` pair twice should not corrupt data.

The `week_id` partition key is the mechanism. The `sources` table has a `UNIQUE(url, week_id)` constraint — inserting the same URL twice for the same week fails silently at the database level rather than creating duplicates. The vector store uses the same `week_id` as a metadata filter — re-embedding the same content produces identical vectors that overwrite rather than accumulate.

The pipeline doesn't currently enforce idempotency at the run level (two simultaneous runs for the same vertical/week would both execute fully), but for a cron-scheduled weekly job with a 40-minute expected runtime, this is not a real risk.

---

## Structured Logging and Observability

An unobservable pipeline is an untrusted pipeline. When the finance run at 6 AM Monday produces a 1,200-word report instead of the usual 3,000, you need to be able to answer: did source collection fail? Did the fact checker reject too many sources? Did the LLM time out mid-run?

Structured logging is the answer. Every agent emits machine-parseable events with consistent fields, context variables, and severity levels. No `print()` statements. No `logging.info("starting...")`. Named events with named fields.

```python
# src/utils/logging.py
import logging
import sys

import structlog
from src.config.settings import settings


def setup_logging():
    """Configure structured logging for the platform."""
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(colors=True),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=log_level)

    # Suppress noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("litellm").setLevel(logging.WARNING)
```

### The Processor Chain

The `processors` list is a pipeline of transformations applied to every log event before it's emitted:

1. **`merge_contextvars`** — injects any thread-local context variables bound with `structlog.contextvars.bind_contextvars()`. This is how `vertical` and `week_id` appear in every log line during a pipeline run without passing them to every function.

2. **`add_log_level`** — adds the `level` field (`info`, `warning`, `error`).

3. **`StackInfoRenderer`** and **`set_exc_info`** — captures full stack traces when exceptions are passed to the logger.

4. **`TimeStamper(fmt="iso")`** — adds an ISO 8601 timestamp to every event.

5. **`ConsoleRenderer(colors=True)`** — renders events as human-readable colored output for development.

For production, swap `ConsoleRenderer` for `JSONRenderer` and you get line-delimited JSON that any log aggregation system (Datadog, Grafana Loki, CloudWatch) can ingest directly:

```python
# Production logging configuration
structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer(),  # ← Line-delimited JSON
    ],
    ...
)
```

This is a one-line change. The calling code is identical in both configurations.

### How Agents Log

Every agent in the platform follows the same pattern:

```python
logger = structlog.get_logger()

async def source_scout_node(state: PipelineState) -> dict:
    vertical = state["vertical"]
    logger.info("source_scout_start", vertical=vertical)

    # ... work ...

    logger.info(
        "source_scout_complete",
        vertical=vertical,
        total_collected=len(all_sources),
        after_scoring=len(relevant_sources),
        registry_sources=len(registry_sources),
        api_sources=len(api_sources),
    )
```

The event name is the first argument — a machine-parseable identifier like `source_scout_complete`. Everything else is a named keyword argument. This makes the logs both human-readable in the console and queryable in production:

```bash
# Console output (development)
2026-03-17 06:12:34 [info     ] source_scout_complete   vertical=finance total_collected=28 after_scoring=21

# JSON output (production, formatted for readability)
{
  "event": "source_scout_complete",
  "level": "info",
  "timestamp": "2026-03-17T06:12:34.217Z",
  "vertical": "finance",
  "total_collected": 28,
  "after_scoring": 21,
  "registry_sources": 15,
  "api_sources": 13
}
```

In a production log aggregation system, you can query `event="source_scout_complete" AND after_scoring < 5` across all runs to find weeks where source collection underperformed.

### Context Variables for Pipeline-Wide Logging

Use `structlog.contextvars` to bind `vertical` and `week_id` once at the start of a pipeline run and have them appear in every subsequent log event automatically:

```python
import structlog

async def run_pipeline(vertical: str, week_id: str | None = None) -> PipelineState:
    # Bind context at the pipeline entry point
    structlog.contextvars.bind_contextvars(
        vertical=vertical,
        week_id=week_id or "auto",
        run_id=f"{vertical}-{week_id}",
    )

    # Now every log call anywhere in the process includes these fields
    logger.info("pipeline_start")
    # ... pipeline execution ...
```

This eliminates the need to pass `vertical` and `week_id` as arguments to every agent function just so they can appear in log output. The context variables are thread-local, so concurrent runs for different verticals maintain separate context.

### LangSmith Integration

For LLM-specific visibility — what prompt did the trend synthesizer actually send? How many tokens did the fact checker consume? Why did the JSON parser fail? — LangSmith traces capture the full LLM request/response pairs.

Enable it with two lines in your `.env`:

```bash
LANGSMITH_API_KEY=ls__your_key_here
LANGSMITH_PROJECT=ai-research-platform
```

LangChain and LiteLLM automatically emit trace events to LangSmith when `LANGSMITH_API_KEY` is set. No code changes required. Each pipeline run appears as a tree of LLM calls in the LangSmith UI, with input prompts, output responses, token counts, latency, and cost per call.

This is invaluable during development and debugging. The `LANGSMITH_API_KEY` line is intentionally empty in `.env.example` — it's optional. The pipeline runs correctly without it; you just lose the trace visibility.

---

## The Metadata Database

Every pipeline run writes a record to SQLite. This serves two purposes: operational monitoring (did last Monday's run complete? how many sources did it find?) and analytical continuity (the trend synthesizer's lookback queries).

```python
# src/utils/db.py

DB_PATH = Path("./data/platform.db")


def init_db():
    """Create database tables if they don't exist."""
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vertical TEXT NOT NULL,
            week_id TEXT NOT NULL,
            status TEXT NOT NULL,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            sources_collected INTEGER DEFAULT 0,
            sources_validated INTEGER DEFAULT 0,
            case_studies_found INTEGER DEFAULT 0,
            risks_found INTEGER DEFAULT 0,
            report_word_count INTEGER DEFAULT 0,
            report_path TEXT,
            errors TEXT,        -- JSON-encoded list
            execution_log TEXT, -- JSON-encoded list
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS sources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT NOT NULL,
            title TEXT,
            domain TEXT,
            vertical TEXT,
            week_id TEXT,
            credibility_score REAL,
            fact_check_status TEXT,
            content_hash TEXT,
            collected_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(url, week_id)
        );
        
        CREATE INDEX IF NOT EXISTS idx_runs_vertical_week 
            ON pipeline_runs(vertical, week_id);
        CREATE INDEX IF NOT EXISTS idx_sources_vertical_week 
            ON sources(vertical, week_id);
    """)
    conn.commit()
    conn.close()
```

### Schema Decisions

**`errors TEXT` and `execution_log TEXT`** store JSON-encoded lists rather than separate normalized tables. This is a deliberate denormalization for the MVP. The errors list — `[{"agent": "fact_checker", "error": "API timeout"}, ...]` — is almost always read as a whole during debugging. A normalized errors table would require a JOIN on every query with no benefit at this scale. SQLite has `json_extract()` if you need to query into the JSON later.

**`UNIQUE(url, week_id)` on sources** makes deduplication a database concern rather than an application concern. Attempting to insert the same URL twice for the same week raises a `UNIQUE constraint failed` error that the application catches and ignores. This is the simplest possible idempotency guarantee for the sources table.

**The two indexes** — `idx_runs_vertical_week` and `idx_sources_vertical_week` — exist because every meaningful query filters on `(vertical, week_id)`. Without indexes, SQLite does a full table scan. With them, lookups for a single vertical across 52 weeks of history are O(log n).

### The get_prior_runs() Pattern

The trend synthesizer's historical analysis depends on one query:

```python
def get_prior_runs(vertical: str, limit: int = 12) -> list[dict]:
    """Get recent pipeline runs for trend analysis."""
    conn = get_connection()
    rows = conn.execute(
        """SELECT * FROM pipeline_runs 
           WHERE vertical = ? 
           ORDER BY created_at DESC LIMIT ?""",
        (vertical, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
```

This returns up to 12 prior runs for a vertical — approximately three months of history. The trend synthesizer uses this to compute week-over-week deltas: "last week's finance run found 23 sources and 4 case studies; this week found 19 sources and 6 case studies — case study density is up 50%."

The trend analysis is only as good as the run history. The first pipeline run establishes a baseline with no comparison data. By week four, you have enough history to detect real trends. By week twelve, the system can distinguish genuine acceleration from noise.

This is why capturing every run in the database is non-negotiable. It's not just operational logging — it's the analytical substrate for the platform's core value proposition.

### Logging a Run

```python
def log_pipeline_run(state: dict):
    """Record a pipeline run in the database."""
    conn = get_connection()
    conn.execute(
        """INSERT INTO pipeline_runs 
           (vertical, week_id, status, started_at, completed_at,
            sources_collected, sources_validated, case_studies_found,
            risks_found, report_word_count, errors, execution_log)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            state.get("vertical", ""),
            state.get("week_id", ""),
            state.get("status", ""),
            state.get("started_at", ""),
            state.get("completed_at", ""),
            len(state.get("raw_sources", [])),
            len(state.get("validated_sources", [])),
            len(state.get("case_studies", [])),
            len(state.get("risks", [])),
            len(state.get("final_report", "").split()),
            json.dumps(state.get("errors", [])),
            json.dumps(state.get("execution_log", [])),
        ),
    )
    conn.commit()
    conn.close()
```

This function is called at the end of `run_pipeline()`, after the final state is returned. It reads directly from the `PipelineState` dict — every field it needs is already present from normal pipeline execution. No additional instrumentation required.

---

## Error Handling Patterns

A pipeline that touches six external APIs, runs five LLM inference calls, and takes 40 minutes to complete will encounter failures. The question is not whether errors will happen but whether they'll stop the pipeline or be logged and routed around.

The platform has three categories of failure, each with its own handling strategy.

### API Rate Limits and Network Failures

The data collection tier — NewsAPI, SEC EDGAR, PubMed, web fetching — operates against external services with rate limits and intermittent availability. The web fetcher (`src/tools/web_fetcher.py`) enforces `rate_limit_seconds` between requests to the same domain. But even with rate limiting, you'll encounter 429 responses and connection timeouts.

The pattern in `source_scout_node` is graceful degradation:

```python
async def source_scout_node(state: PipelineState) -> dict:
    try:
        registry_sources = await _collect_from_registry(registry)
    except Exception as e:
        logger.warning("registry_fetch_failed", error=str(e)[:200])
        registry_sources = []  # Continue with API sources only

    try:
        api_sources = await _collect_from_apis(vertical, registry)
    except Exception as e:
        logger.warning("api_collection_failed", error=str(e)[:200])
        api_sources = []

    # Proceed with whatever we collected
    all_sources = registry_sources + api_sources
```

Each collection channel has its own try/except. A NewsAPI outage doesn't stop the SEC EDGAR collection. An EDGAR timeout doesn't stop the registry fetch. The pipeline proceeds with whatever sources were successfully collected, and the conditional routing in the orchestrator decides whether that's enough to continue.

For LLM calls, `src/llm/provider.py` uses LiteLLM's built-in retry logic. LiteLLM automatically retries on `RateLimitError` with exponential backoff. The `complete()` function propagates the exception after retries are exhausted — the calling agent then logs the error and returns a partial result.

### LLM Parsing Failures

The pipeline expects structured JSON from most LLM calls — lists of case studies, quantitative metrics, trend analysis objects. When the model returns malformed JSON (common with `gpt-4o-mini` on complex prompts), `complete_json()` has a fallback:

```python
async def complete_json(...) -> dict | list:
    result = await complete(...)
    
    try:
        return json.loads(result)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown code blocks
        if "```json" in result:
            json_str = result.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
        elif "```" in result:
            json_str = result.split("```")[1].split("```")[0].strip()
            return json.loads(json_str)
        raise
```

The fallback handles the most common failure mode: the model wraps its JSON response in a markdown code block even when instructed not to. If even that fails, the exception propagates to the calling agent, which catches it, logs it to `state["errors"]`, and returns a safe default (empty list, empty dict).

### The Errors and Execution Log Fields

The `PipelineState` carries two audit fields that accumulate across the run:

```python
# From state.py
errors: Annotated[list[dict], merge_lists]         # Accumulated error records
execution_log: Annotated[list[dict], merge_lists]  # Agent execution audit trail
```

Every agent appends to these lists using LangGraph's `merge_lists` reducer. An error record looks like:

```python
{
    "agent": "fact_checker",
    "error": "OpenAI RateLimitError: Rate limit exceeded",
    "vertical": "finance",
    "week_id": "2026-W12"
}
```

An execution log entry looks like:

```python
{
    "agent": "source_scout",
    "vertical": "finance",
    "total_collected": 28,
    "relevant": 21,
    "registry_sources": 15,
    "api_sources": 13
}
```

Both lists are written to the `pipeline_runs` table at the end of every run. When a report is shorter than expected, you query the database for that run's `errors` and `execution_log` to understand what happened — without needing to grep through application logs.

The CLI's summary output surfaces these automatically:

```python
errors = result.get("errors", [])
if errors:
    console.print(f"\n[yellow]Warnings/Errors ({len(errors)}):[/yellow]")
    for err in errors:
        console.print(f"  - [{err.get('agent', '?')}] {err.get('error', '?')}")
```

A developer running the CLI interactively sees error summaries immediately after every run.

---

## Health Checks and Alerting

The MVP doesn't need a Prometheus stack. It needs three simple signals that tell you whether the platform is functioning correctly.

### Did the Weekly Run Complete?

The `pipeline_runs` table is the source of truth. A simple query tells you the health of last week's runs:

```bash
# Check this week's run status
sqlite3 data/platform.db "
SELECT vertical, week_id, status, sources_validated, report_word_count
FROM pipeline_runs
WHERE week_id = '$(date +%Y-W%V)'
ORDER BY vertical;
"
```

Expected output on a healthy Monday:

```
finance|2026-W12|pipeline_complete|21|3247
defense|2026-W12|pipeline_complete|18|2891
pharma|2026-W12|pipeline_complete|24|3102
```

If a row is missing, the run didn't execute. If `status` is not `pipeline_complete`, the run failed mid-execution. If `report_word_count` is below 1,000, the pipeline completed but produced inadequate output — worth investigating even though it's not a hard failure.

Wrap this in a shell script and run it via cron after each scheduled pipeline execution to get immediate notification of failures:

```bash
#!/bin/bash
# scripts/check_run_health.sh
WEEK=$(date +%Y-W%V)
VERTICALS="finance defense pharma"

for VERTICAL in $VERTICALS; do
    STATUS=$(sqlite3 data/platform.db \
        "SELECT status FROM pipeline_runs WHERE vertical='$VERTICAL' AND week_id='$WEEK' LIMIT 1")
    
    if [ -z "$STATUS" ]; then
        echo "ALERT: No run found for $VERTICAL $WEEK" | mail -s "AI Platform Alert" ops@yourcompany.com
    elif [ "$STATUS" != "pipeline_complete" ]; then
        echo "ALERT: $VERTICAL $WEEK status=$STATUS" | mail -s "AI Platform Alert" ops@yourcompany.com
    fi
done
```

### Consecutive Failure Detection

A single failed run might be a transient API outage. Two consecutive failures suggest a systemic problem. Query for streaks:

```python
def check_consecutive_failures(vertical: str, threshold: int = 2) -> bool:
    """Return True if the last N runs all failed."""
    conn = get_connection()
    rows = conn.execute(
        """SELECT status FROM pipeline_runs
           WHERE vertical = ?
           ORDER BY created_at DESC
           LIMIT ?""",
        (vertical, threshold),
    ).fetchall()
    conn.close()
    
    if len(rows) < threshold:
        return False
    return all(r["status"] != "pipeline_complete" for r in rows)
```

If this returns `True`, something is structurally wrong — likely an API key rotation, a breaking change in an external data source, or a dependency update that broke the pipeline.

### API Spend Monitoring

The platform calls OpenAI and optionally Anthropic on every run. LangSmith tracks token consumption per run automatically if enabled. For a rough manual estimate: each full pipeline run (three verticals) consumes approximately 150,000-250,000 tokens, depending on source volume and report length. At `gpt-4o` pricing, that's $2-5 per weekly cycle, or roughly $100-250/year for the full platform.

Set a billing alert in your OpenAI dashboard. A runaway pipeline (retry loop, duplicate runs, or a coding error that sends malformed prompts) will consume an order of magnitude more tokens than expected. A $50 billing alert at the monthly level catches this before it becomes a $500 surprise.

> **Blueprint vs. MVP:** Blueprint specifies Airflow + Kubernetes + Prometheus/Grafana. MVP uses cron + Docker Compose + structlog. The migration path is clear because the pipeline is already containerized and config-driven. The SQLite metadata database and structured logs provide the observability signals you need at this scale. When weekly run volume grows from three verticals to thirty, Prometheus counters and Grafana dashboards become worth the operational overhead.

---

## Putting It Together: The Operational Runbook

Here's the complete operational procedure for a new deployment:

```bash
# 1. Clone and configure
git clone https://github.com/your-org/ai-research-platform
cd ai-research-platform
cp .env.example .env
# Edit .env with API keys

# 2. Build and verify
docker compose build
docker compose run --rm app python -m src.cli list-verticals

# 3. Initialize the database
docker compose run --rm app python -c "from src.utils.db import init_db; init_db()"

# 4. Run a test pipeline
docker compose run --rm app python -m src.cli run --vertical finance

# 5. Verify output
ls -la output/
sqlite3 data/platform.db "SELECT * FROM pipeline_runs;"

# 6. Install the cron schedule
crontab -e
# Add: 0 6 * * 1 cd /opt/ai-research-platform && docker compose run --rm app python -m src.cli run-all >> /var/log/ai-research.log 2>&1

# 7. Monitor first scheduled run
tail -f /var/log/ai-research.log
```

Steps 1-5 take about 10 minutes including Docker build time. Step 6 is a two-line crontab edit. Step 7 is patience.

The platform is operational. Weekly reports appear in `./output`. The SQLite database accumulates history. The trend synthesizer's lookback window fills up week by week. By week four, the platform is delivering the value it was designed for: not just a snapshot of this week's AI activity, but a continuously updated picture of where each vertical is moving and how fast.

---

The MVP is deployed and running. Chapter 9 covers the path from MVP to production: horizontal scaling, model self-hosting, and enterprise hardening.
