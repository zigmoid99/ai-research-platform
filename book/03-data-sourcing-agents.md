# Chapter 3: Building Data Sourcing Agents

Most systems get data sourcing wrong in one of two ways. The first failure mode is **too narrow**: a pipeline that only monitors RSS feeds or a single news API. It's easy to build and covers 60% of the information landscape, but it misses primary sources — SEC filings, academic preprints, regulatory guidance documents — that a human analyst would always include. The second failure mode is **too broad**: scraping everything using a generic search query, accepting any URL that looks relevant. This maximizes recall at the cost of credibility. When a fact-checker downstream sees a metric attributed to "an article on Medium," it has no way to assess whether it's real.

The Source Scout uses a three-strategy design that threads the needle:

1. **YAML registry** — A human-curated whitelist of pre-approved, credibility-scored sources per vertical. Authoritative by construction.
2. **Structured API clients** — Direct integrations with SEC EDGAR, PubMed, arXiv, and NewsAPI. Machine-readable, rate-limit-compliant, structured data.
3. **LLM scoring** — Every collected source is scored for domain relevance by a fast model before advancing to validation. High-credibility sources from the registry bypass this gate; everything else must earn its way through.

The architectural payoff is a source set that combines breadth (the registry covers regulatory, academic, and journalism sources) with quality control (LLM scoring and credibility thresholds filter noise before it reaches the expensive analysis tier).

This chapter covers how each strategy is implemented, why the credibility bypass exists, and how the rate limiter protects your relationship with data providers at scale.

---

## The Source Scout Agent Architecture

The Source Scout (`src/agents/source_scout.py`) is the first node in the pipeline and the only agent responsible for I/O with the external world. This single-responsibility boundary is intentional: by isolating all external network calls in one agent, you get a clean interface for testing (mock the Scout's output to test downstream agents in isolation), for caching (run the Scout once and replay its output during development), and for monitoring (all external failures surface in one place).

```python
async def source_scout_node(state: PipelineState) -> dict:
    """
    LangGraph node: Collect and score sources for a vertical.
    
    This is the entry point called by the LangGraph orchestrator.
    Returns a partial state update with raw_sources populated.
    """
    vertical = state["vertical"]

    registry = _load_source_registry(vertical)
    
    registry_sources = await _collect_from_registry(registry)
    api_sources = await _collect_from_apis(vertical, registry)

    all_sources = registry_sources + api_sources
    scored_sources = await _summarize_and_score_sources(vertical, all_sources)

    relevant_sources = [
        s for s in scored_sources
        if s.get("relevance_score", 0) >= 0.3 or s.get("credibility_score", 0) >= 0.8
    ]

    return {
        "raw_sources": relevant_sources,
        "status": "sources_collected",
        "execution_log": [{
            "agent": "source_scout",
            "vertical": vertical,
            "total_collected": len(all_sources),
            "relevant": len(relevant_sources),
            "registry_sources": len(registry_sources),
            "api_sources": len(api_sources),
        }],
    }
```

The `or` condition in the relevance filter is a deliberate safety net: a source passes if it has *either* a relevance score above 0.3 (the LLM's domain relevance judgment) *or* a credibility score above 0.8 (the registry's static assignment). High-credibility sources like SEC EDGAR filings (credibility 0.95) pass even when the LLM rates them as only moderately relevant, because their factual authority justifies inclusion.

---

## YAML Source Registries: Editorial Judgment Encoded Once, Propagated Automatically

The most important architectural decision in the Source Scout is deceptively simple: human-assigned credibility scores live in YAML, not in prompts. This matters because credibility judgments are stable facts — SEC EDGAR is authoritative, a random business blog is not — and encoding them once in a file means they propagate consistently through every pipeline run without relying on an LLM to rediscover them each time.

The source registry is a YAML file defining pre-approved, human-curated sources for each vertical. Think of it as a trusted supplier list: sources that have been manually vetted for authority, accuracy, and domain relevance. The finance registry (`src/config/source_registries/finance.yaml`):

```yaml
vertical: finance
description: "AI adoption intelligence for the financial services industry"

focus_areas:
  - Banking and lending AI
  - Algorithmic trading and portfolio management
  - Regulatory compliance and RegTech

sources:
  government_regulatory:
    - domain: sec.gov
      name: "SEC EDGAR"
      url: "https://efts.sec.gov/LATEST/search-index?q=%22artificial+intelligence%22..."
      type: api
      api_endpoint: "https://efts.sec.gov/LATEST/search-index"
      credibility_base: 0.95

    - domain: finra.org
      name: "FINRA"
      url: "https://www.finra.org/rules-guidance/key-topics/artificial-intelligence"
      type: web
      credibility_base: 0.92

    - domain: federalreserve.gov
      name: "Federal Reserve Research"
      url: "https://www.federalreserve.gov/econres.htm"
      type: web
      credibility_base: 0.95

  reputable_journalism:
    - domain: ft.com
      name: "Financial Times"
      url: "https://www.ft.com/artificial-intelligence"
      type: web
      credibility_base: 0.87

  search_queries:
    - "AI adoption financial services 2026"
    - "artificial intelligence banking deployment case study"
    - "LLM use cases finance compliance"
```

The `credibility_base` field is the key design element. Rather than having the LLM assess whether `sec.gov` is authoritative, that judgment is encoded once in YAML and propagates through the pipeline as `credibility_score`. It serves as a bypass condition in both the relevance filter and the fact-checker.

The four source categories reflect a deliberate credibility hierarchy: government regulatory (0.92–0.95), academic research (0.88–0.92), industry associations (0.82–0.85), and reputable journalism (0.82–0.87). The `search_queries` section isn't fetched directly — it provides seed queries for the NewsAPI client, enabling discovery beyond the whitelist.

---

## Three Collection Strategies

### Strategy 1: Registry Fetch (Web Pages)

For sources with `type: web` in the registry, the Scout fetches the page and extracts its text:

```python
async def _collect_from_registry(registry: dict) -> list[dict]:
    """Fetch content from all URLs in the source registry."""
    urls = []
    url_metadata = {}

    for category, sources in registry.get("sources", {}).items():
        if category == "search_queries":
            continue
        for source in sources:
            if source.get("type") == "web":
                url = source["url"]
                urls.append(url)
                url_metadata[url] = {
                    "category": category,
                    "credibility_score": source.get("credibility_base", 0.75),
                    "source_name": source.get("name", ""),
                }

    results = await fetch_multiple(urls, max_concurrent=3)

    for result in results:
        meta = url_metadata.get(result.get("url", ""), {})
        result.update(meta)

    return [r for r in results if r.get("success")]
```

The metadata enrichment step — `result.update(meta)` — is crucial. Before this call, each result is raw HTTP response data. After it, each result carries the `credibility_score` from the registry, which flows downstream to the fact-checker.

### Strategy 2: Structured API Clients

For sources with dedicated APIs — SEC EDGAR, PubMed, arXiv, NewsAPI — the Scout calls specific client functions. The `_collect_from_apis()` function dispatches based on vertical:

```python
async def _collect_from_apis(vertical: str, registry: dict) -> list[dict]:
    all_results = []

    if vertical == "finance":
        edgar_results = await search_sec_edgar(
            query="artificial intelligence machine learning",
            days_back=90, max_results=10,
        )
        all_results.extend(edgar_results)

        arxiv_results = await search_arxiv(
            query="artificial intelligence finance banking",
            max_results=5,
        )
        all_results.extend(arxiv_results)

    elif vertical == "pharma":
        pubmed_results = await search_pubmed(
            query="artificial intelligence drug discovery pharmaceutical",
            days_back=90, max_results=10,
        )
        all_results.extend(pubmed_results)

    # NewsAPI for all verticals
    search_queries = registry.get("sources", {}).get("search_queries", [])
    if search_queries:
        news_results = await search_news(query=search_queries[0], days_back=30, max_results=10)
        all_results.extend(news_results)

    return all_results
```

The vertical-specific branching reflects genuine differences in authoritative data sources. PubMed is essential for pharma and irrelevant to finance. SEC EDGAR is canonical for public company disclosures but has no role in defense intelligence. This logic belongs in the Source Scout, not in a generic "try every API for every vertical" approach that would waste quota and introduce noise.

---

## The Web Fetcher: `httpx` + `BeautifulSoup` with Rate Limiting

`src/tools/web_fetcher.py` implements the page-level fetch primitive. The design favors simplicity and reliability over throughput — for 30–50 pages per vertical per week, a lightweight async fetcher is more than sufficient.

```python
async def fetch_page(url: str, timeout: float = 30.0) -> dict:
    domain = urlparse(url).netloc
    await _rate_limit(domain)

    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        response = await client.get(url)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove non-content elements
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()

        # Prefer article/main tags for main content
        main_content = soup.find("article") or soup.find("main") or soup.find("body")
        text = main_content.get_text(separator="\n", strip=True) if main_content else ""

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        clean_text = "\n".join(lines)

        word_count = len(clean_text.split())
        if word_count < 50:
            result["error"] = f"Content too short ({word_count} words)"
            return result

        result["content"] = clean_text[:10000]  # Cap at 10K chars for LLM context
        result["content_hash"] = hashlib.sha256(clean_text.encode()).hexdigest()
        result["success"] = True
```

**Semantic content extraction** uses `<article>` and `<main>` tags before falling back to `<body>`, then strips navigation and boilerplate elements. This significantly improves content quality for news sites and research pages.

**The 50-word minimum** catches anti-scraping soft-blocks, login pages, and paywalled content that renders a brief error rather than actual article text.

**SHA-256 content hashing** provides a stable deduplication key used as the document ID in ChromaDB. If the same URL is fetched in two different weeks with identical content, it upserts rather than duplicates.

Rate limiting uses two mechanisms in `fetch_multiple()`:

```python
async def fetch_multiple(urls: list[str], max_concurrent: int = 5) -> list[dict]:
    semaphore = asyncio.Semaphore(max_concurrent)

    async def _limited_fetch(url: str) -> dict:
        async with semaphore:
            return await fetch_page(url)

    tasks = [_limited_fetch(url) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    ...

async def _rate_limit(domain: str):
    """Enforce rate limiting per domain."""
    now = time.time()
    last_request = _domain_last_request.get(domain, 0)
    wait_time = settings.pipeline.rate_limit_seconds - (now - last_request)

    if wait_time > 0:
        await asyncio.sleep(wait_time)

    _domain_last_request[domain] = time.time()
```

The `asyncio.Semaphore` limits total concurrent requests; the `_rate_limit()` function enforces per-domain delays (default 2 seconds). The `return_exceptions=True` in `gather` ensures a single failed fetch doesn't cancel the entire batch.

---

## API Clients: SEC EDGAR, PubMed, arXiv, and NewsAPI

`src/tools/api_clients.py` implements four integrations. The design principle: always prefer APIs over web fetching when available.

**SEC EDGAR** requires identifying your bot in the `User-Agent` header — a specific API requirement, not just courtesy:

```python
async with httpx.AsyncClient(
    headers={"User-Agent": f"AIResearchBot {settings.data_sources.sec_edgar_email}"},
) as client:
    response = await client.get("https://efts.sec.gov/LATEST/search-index", params=params)
    for hit in data.get("hits", {}).get("hits", [])[:max_results]:
        results.append({
            "filing_type": source.get("form_type", ""),
            "company": source.get("display_names", [""])[0],
            "credibility_score": 0.95,
        })
```

**PubMed** requires two sequential calls — `esearch` for IDs, `esummary` for metadata — with a mandatory 0.5-second sleep between them to respect NCBI's rate limit of 3 requests/second.

**arXiv** returns an Atom XML feed requiring namespace-aware parsing:

```python
root = ET.fromstring(response.text)
ns = {"atom": "http://www.w3.org/2005/Atom"}
for entry in root.findall("atom:entry", ns):
    title = entry.find("atom:title", ns)
```

The `ns` namespace dict is required — without it, `find("entry")` returns nothing, a silent bug that only surfaces at runtime.

---

## LLM-Powered Source Scoring and Summarization

After collection, all sources pass through batch LLM scoring:

```python
async def _summarize_and_score_sources(vertical, sources):
    batch_size = 5
    for i in range(0, len(sources), batch_size):
        batch = sources[i:i + batch_size]
        # ... build source_texts ...
        
        prompt = f"""Analyze the following sources about AI adoption in the {vertical} industry.
For each source, provide:
1. A 2-3 sentence summary focusing on AI-related facts
2. A relevance score (0.0-1.0) for AI industry intelligence
3. Key quantitative data points mentioned (if any)
4. Whether it contains a case study (company name + AI use case)

Respond as JSON: {{"sources": [
  {{"index": 1, "summary": "...", "relevance": 0.85, "metrics": ["..."], "has_case_study": false}},
]}}"""

        result = await complete_json(prompt=prompt, system_prompt="...")
        for item in result.get("sources", []):
            idx = item.get("index", 1) - 1
            if 0 <= idx < len(batch):
                batch[idx]["relevance_score"] = item.get("relevance", 0.5)
                batch[idx]["has_case_study"] = item.get("has_case_study", False)
```

**Batch size of 5** balances LLM cost and quality. Five sources at ~1000 characters each occupies roughly 5,000 tokens — comfortable for GPT-4o-mini. Batches of 20 risk context overflow and degraded attention near the end of long prompts.

The `has_case_study` flag set here is used by the Case Study Extractor agent downstream to prioritize which sources to process first, reducing LLM cost and focusing analysis where it's most likely to produce results.

Errors in individual batches are caught and skipped — partially scored sources are better than aborting the entire collection.

---

## Key Takeaways

- **Three-strategy sourcing** (registry fetch + API clients + LLM scoring) provides coverage across different information types. No single strategy alone covers the landscape.

- **YAML registries encode editorial judgment.** Credibility scores are human-assigned once and propagate automatically. They provide a stable, auditable foundation that doesn't rely on the LLM to assess source authority.

- **Always prefer APIs over web fetching** when structured endpoints exist. SEC EDGAR filings from `efts.sec.gov` are more reliable, machine-readable, and ethically cleaner than fetching HTML pages.

- **Rate limiting is first-class.** Per-domain delays and per-batch concurrency limits protect both the platform's relationship with data providers and the reliability of the collection process.

- **LLM scoring enriches, not gatekeeps.** The `has_case_study` flag and `relevance_score` guide downstream agents; the credibility bypass ensures high-authority sources always pass regardless of LLM scoring.
