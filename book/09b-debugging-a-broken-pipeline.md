# Chapter 9b: Debugging a Broken Pipeline

You ran `docker compose run app python -m src.cli run --vertical finance` and something went wrong.

This chapter is the one you'll bookmark. Not because it's the most interesting, but because you'll need it on a Tuesday morning when a production run produces a report with two case studies and four citations instead of the expected thirty, and you have no idea why.

We'll walk through a real failure end-to-end: what the output looks like, how to trace it through the execution log, how to query the database to find the root cause, and how to fix it. The failure scenario we'll use — a fact-checker rejecting 90% of sources — is the most common class of pipeline failure you'll encounter.

---

## Reading the CLI Summary Table

Every pipeline run ends with a summary table printed to stdout. Here's what a healthy run looks like:

```
┌─────────────────────────────────────────────────┐
│         Pipeline Run: finance / 2026-W12         │
├─────────────────────────┬───────────────────────┤
│ Sources Collected       │ 47                    │
│ Sources Validated       │ 31                    │
│ Sources Deduplicated    │ 28                    │
│ Metrics Extracted       │ 23                    │
│ Case Studies Found      │ 7                     │
│ Risks Identified        │ 11                    │
│ Report Word Count       │ 4,847                 │
│ Status                  │ ✓ complete            │
└─────────────────────────┴───────────────────────┘
```

And here's what the broken run looks like:

```
┌─────────────────────────────────────────────────┐
│         Pipeline Run: finance / 2026-W12         │
├─────────────────────────┬───────────────────────┤
│ Sources Collected       │ 47                    │
│ Sources Validated       │ 3                     │
│ Sources Deduplicated    │ 3                     │
│ Metrics Extracted       │ 2                     │
│ Case Studies Found      │ 1                     │
│ Risks Identified        │ 3                     │
│ Report Word Count       │ 891                   │
│ Status                  │ ✓ complete            │
└─────────────────────────┴───────────────────────┘
```

Notice: the status is `complete`. The pipeline didn't crash. It ran to the end, generated a report, and exited zero. This is the most dangerous class of failure — a silent quality collapse. The system thinks it worked. Only a human reading the output or a monitoring alert on `sources_validated` would catch it.

The key signal is the ratio: **47 sources collected, 3 validated**. The fact-checker rejected 94% of sources. That's not noise — something is wrong.

---

## Step 1: Check the Execution Log

The execution log is stored in the `pipeline_runs` table and also printed at `DEBUG` level. Set `LOG_LEVEL=DEBUG` in your `.env` and rerun, or query the database directly:

```bash
sqlite3 data/platform.db "
  SELECT json_pretty(execution_log) 
  FROM pipeline_runs 
  WHERE vertical='finance' 
  ORDER BY started_at DESC 
  LIMIT 1;
"
```

The output will include per-agent log entries. Look for the `fact_checker` entry:

```json
[
  {
    "agent": "source_scout",
    "vertical": "finance",
    "total_collected": 47,
    "relevant": 47,
    "registry_sources": 12,
    "api_sources": 35
  },
  {
    "agent": "fact_checker",
    "vertical": "finance",
    "sources_checked": 47,
    "sources_passed": 3,
    "sources_rejected": 44,
    "rejection_reasons": {
      "single_source_claim": 31,
      "low_credibility": 11,
      "content_too_short": 2
    }
  }
]
```

Now you have a root cause: 31 sources were rejected because they contained claims that could only be traced to a single source (`single_source_claim`), and 11 were rejected for `low_credibility`.

The `single_source_claim` rejection is the fact-checker's dual-source requirement. A claim passes validation only if it appears in at least two independent sources. When 31 out of 47 sources are rejected on this basis, it usually means one of two things: either the collection ran in a period when very few sources published on the topic (a holiday week, a slow news cycle), or the API clients returned too many sources from a single provider.

---

## Step 2: Query the Database for Root Cause

The `pipeline_runs` table contains the full `errors` JSONB column alongside `execution_log`. Let's look at what errors the fact-checker logged:

```sql
SELECT 
  vertical,
  week_id,
  sources_collected,
  sources_validated,
  errors
FROM pipeline_runs
WHERE vertical = 'finance'
ORDER BY started_at DESC
LIMIT 5;
```

This gives you a history. Compare the current run against the last four weeks:

```
vertical  week_id     collected  validated  errors
--------  ----------  ---------  ---------  -------
finance   2026-W12    47         3          {"fact_checker": "dual_source_threshold_not_met: 44/47 rejected"}
finance   2026-W11    41         28         null
finance   2026-W10    39         25         null
finance   2026-W09    44         31         null
finance   2026-W08    38         27         null
```

The pattern is clear: this is a one-week anomaly. Prior weeks are consistently in the 25–31 range. The collection volume is normal (47 vs. the 38–44 range), but the validation rate collapsed.

Now look at the source breakdown for the bad week:

```bash
sqlite3 data/platform.db "
  SELECT json_extract(execution_log, '$[0].api_sources'),
         json_extract(execution_log, '$[0].registry_sources')
  FROM pipeline_runs
  WHERE vertical='finance' AND week_id='2026-W12';
"
```

```
api_sources: 35
registry_sources: 12
```

Prior weeks average about 20 API sources and 18 registry sources. This week: 35 API and 12 registry. The collection skewed heavily toward API sources — specifically NewsAPI results, which have lower credibility scores than the registry's curated whitelist. NewsAPI sources are likely all citing the same underlying press release, which explains why 31 of them triggered the `single_source_claim` rejection: they're technically different URLs but semantically the same source.

---

## Step 3: Inspect the ChromaDB Content

For content-level debugging, query ChromaDB to see what actually got stored:

```python
# Run this in a Python REPL or as a one-off script
import chromadb
from src.config.settings import settings

client = chromadb.PersistentClient(path=str(settings.data.chroma_dir))

try:
    collection = client.get_collection("finance")
    # Get the most recent documents
    results = collection.get(
        where={"week_id": "2026-W12"},
        include=["metadatas", "documents"]
    )
    for i, (meta, doc) in enumerate(zip(results["metadatas"], results["documents"])):
        print(f"\n--- Source {i+1} ---")
        print(f"URL: {meta.get('url', '?')}")
        print(f"Credibility: {meta.get('credibility_score', '?')}")
        print(f"Relevance: {meta.get('relevance_score', '?')}")
        print(f"Content preview: {doc[:200]}")
except Exception as e:
    print(f"Collection error: {e}")
```

This shows the actual content that made it through validation. If the three surviving sources are all from SEC EDGAR (credibility 0.95), that confirms the hypothesis: only the high-credibility whitelist sources passed.

---

## Step 4: Reproduce the Failure in Isolation

Once you've identified the fact-checker as the problem, test it in isolation without running the full pipeline:

```python
# src/debug/test_fact_checker.py — create this as a diagnostic utility

import asyncio
from src.agents.fact_checker import fact_check_node
from src.models.state import create_initial_state

async def debug_fact_checker(vertical: str, week_id: str):
    """
    Run the fact-checker against sources from a prior run.
    Useful for testing threshold changes without re-collecting.
    """
    # Load sources from the database rather than re-collecting
    from src.utils.db import get_prior_sources
    sources = get_prior_sources(vertical, week_id)
    
    # Build a minimal state
    state = create_initial_state(vertical)
    state["raw_sources"] = sources
    
    # Run only the fact-checker
    result = await fact_check_node(state)
    
    print(f"Sources in: {len(sources)}")
    print(f"Sources out: {len(result.get('validated_sources', []))}")
    print(f"Rejection log:")
    for entry in result.get("execution_log", []):
        if entry.get("agent") == "fact_checker":
            import json
            print(json.dumps(entry, indent=2))

asyncio.run(debug_fact_checker("finance", "2026-W12"))
```

This is the key debugging affordance the pipeline provides: because each node takes state as input and returns a state dict, you can run any single node in isolation against real data from prior runs. You don't have to re-collect 47 sources every time you tweak the validation logic.

---

## Step 5: The Fix

In this scenario, the root cause is that a NewsAPI collection spike brought in 35 sources that were mostly redundant. Two fixes are appropriate:

**Fix 1: Cap NewsAPI results per run.** In `src/tools/api_clients.py`, reduce `max_results` for NewsAPI from 10 to 5:

```python
# Before:
news_results = await search_news(query=search_queries[0], days_back=30, max_results=10)

# After — cap at 5 to prevent a single provider dominating the source set:
news_results = await search_news(query=search_queries[0], days_back=30, max_results=5)
```

**Fix 2: Add a source diversity check to the fact-checker.** Before the dual-source validation, check that the source set isn't dominated by a single provider:

```python
# src/agents/fact_checker.py — add after collecting sources

def _check_source_diversity(sources: list[dict]) -> dict:
    """
    Warn if a single domain or API provider dominates the source set.
    A healthy source set should have no single domain > 30% of sources.
    """
    from collections import Counter
    from urllib.parse import urlparse
    
    domains = [urlparse(s.get("url", "")).netloc for s in sources]
    domain_counts = Counter(domains)
    total = len(sources)
    
    warnings = []
    for domain, count in domain_counts.most_common(3):
        pct = count / total
        if pct > 0.3:
            warnings.append({
                "domain": domain,
                "count": count,
                "percentage": f"{pct:.0%}",
                "warning": "Single domain exceeds 30% of source set — dual-source validation will be impaired"
            })
    return {"diversity_warnings": warnings}
```

Log the diversity warnings early in the fact-checker's execution log so you can catch this pattern before it causes a bad report.

---

## The Debugging Toolkit

Collected in one place: every diagnostic tool referenced above.

**Database queries:**

```bash
# Last 5 runs with validation ratios
sqlite3 data/platform.db "
  SELECT vertical, week_id, sources_collected, sources_validated,
         ROUND(CAST(sources_validated AS FLOAT) / sources_collected, 2) AS validation_rate,
         status
  FROM pipeline_runs
  ORDER BY started_at DESC
  LIMIT 10;
"

# Full execution log for a specific run
sqlite3 data/platform.db "
  SELECT json_pretty(execution_log)
  FROM pipeline_runs
  WHERE vertical='finance' AND week_id='2026-W12';
"

# Runs with errors
sqlite3 data/platform.db "
  SELECT vertical, week_id, errors
  FROM pipeline_runs
  WHERE errors IS NOT NULL
  ORDER BY started_at DESC
  LIMIT 10;
"
```

**Quick health check — add to your `Makefile`:**

```makefile
db-health:
	sqlite3 data/platform.db "
	  SELECT vertical, 
	         COUNT(*) as total_runs,
	         AVG(sources_validated) as avg_validated,
	         AVG(CAST(sources_validated AS FLOAT)/sources_collected) as avg_validation_rate,
	         SUM(CASE WHEN status='complete' THEN 1 ELSE 0 END) as success_count
	  FROM pipeline_runs
	  WHERE started_at > datetime('now', '-30 days')
	  GROUP BY vertical;
	"
```

**Structural log inspection:**

```python
# Print structured logs for a run in a readable format
import sqlite3, json

conn = sqlite3.connect("data/platform.db")
row = conn.execute(
    "SELECT execution_log FROM pipeline_runs WHERE vertical=? ORDER BY started_at DESC LIMIT 1",
    ("finance",)
).fetchone()

if row and row[0]:
    log = json.loads(row[0])
    for entry in log:
        agent = entry.get("agent", "unknown")
        entry_copy = {k: v for k, v in entry.items() if k != "agent"}
        print(f"[{agent}] {json.dumps(entry_copy)}")
```

---

## Common Failure Modes and Their Signatures

| What you see in the summary | Most likely cause | Where to look |
|---|---|---|
| `Sources Validated` < 20% of `Collected` | Fact-checker threshold too strict, or source diversity issue | `execution_log.fact_checker.rejection_reasons` |
| `Metrics Extracted` = 0 with high validated count | LLM JSON parse failure in quant agent | `execution_log.quant_analyst.error` |
| `Report Word Count` < 1,000 | Report writer received sparse analysis data | `execution_log.report_writer.sections_populated` |
| Status `complete` but PDF not in `output/` | WeasyPrint / rendering error; fell back to HTML | `execution_log.report_writer.render_error` |
| Pipeline hangs at `analysis_fan_out` | LLM timeout or rate limit; fact-checker sent too many tokens | Provider dashboard, check for 429/503 errors |
| `Case Studies Found` = 0 with high validated count | All validated sources were regulatory/quantitative — no case study content | Expected for weeks with only regulatory news; check source mix |

---

## Key Takeaways

- **`status: complete` does not mean quality.** A pipeline that produces a 900-word report from 3 sources "completed" successfully. The signal you want is `sources_validated / sources_collected` as a ratio. Set a monitoring alert at < 50%.

- **Every node is independently testable.** Because nodes take state dicts and return state dicts, you can replay any single node against real historical data. This makes debugging fast: you don't need to re-run the full 30-minute pipeline to test a fact-checker threshold change.

- **The execution log is your flight recorder.** Every agent appends structured data to `execution_log`. When a run goes wrong, the log tells you exactly what each agent saw and what decision it made. Read it before guessing.

- **Source diversity is a quality metric.** A healthy run should have sources from at least 4 different domains. The fact-checker's dual-source requirement only works when the source set is genuinely diverse. A single-provider spike will reliably break it.

- **Fix the alerting before fixing the code.** A monitoring alert on validation rate catching this at 2am is more valuable than a code fix that only handles the specific scenario you've already seen.
