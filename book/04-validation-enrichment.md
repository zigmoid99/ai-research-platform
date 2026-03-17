# Chapter 4: Validation & Enrichment Patterns

The validation tier exists because LLMs hallucinate, sources make mistakes, and the web contains a large volume of low-quality content. Before any source reaches the analysis agents, it passes through two sequential validation stages: fact-checking (cross-referencing quantitative claims for corroboration) and deduplication (vector similarity against historical content to prevent recycling prior intelligence).

---

## The Four-Stage Validation Framework

The system's validation follows a layered model where each stage applies a different quality lens:

| Stage | Agent | Question | Signal Used |
|-------|-------|----------|-------------|
| 1. Authority | Source Scout (collection) | Is this source credible? | YAML `credibility_base` score |
| 2. Relevance | Source Scout (LLM scoring) | Is this relevant to our vertical? | LLM `relevance_score` |
| 3. Factual accuracy | Fact Checker | Are the numbers corroborated? | Cross-source claim verification |
| 4. Novelty | Deduplicator | Is this genuinely new content? | Vector cosine similarity vs. history |

Stages 1 and 2 run during collection inside the Source Scout. Stages 3 and 4 are dedicated pipeline nodes. This layering means the Fact Checker and Deduplicator receive a pre-filtered candidate set, reducing their computational cost.

---

## The Fact-Check Agent: Claim Extraction and Cross-Referencing

The Fact Checker (`src/agents/fact_checker.py`) validates sources through a two-step workflow: extract all quantitative claims, then cross-reference them across the full source set to assess corroboration.

### Step 1: Claim Extraction

```python
async def _extract_claims(sources: list[dict]) -> list[dict]:
    """Extract quantitative claims from all sources using the LLM."""
    all_claims = []
    batch_size = 5

    for i in range(0, len(sources), batch_size):
        batch = sources[i:i + batch_size]

        source_texts = [
            f"Source {j+1} (URL: {src.get('url', 'unknown')}):\n{content[:1500]}\n"
            for j, src in enumerate(batch)
            for content in [src.get("content", src.get("summary", ""))]
        ]

        prompt = f"""Extract all quantitative claims about AI adoption from these sources.
A quantitative claim is any statement with a specific number, percentage, dollar amount,
time period, or measurable outcome.

Sources:
{chr(10).join(source_texts)}

Respond as JSON:
{{"claims": [
  {{"claim": "37% of Fortune 500 banks deployed LLMs", "source_index": 1,
   "metric_type": "adoption_rate", "value": "37%", "source_url": "..."}},
]}}

If no quantitative claims are found, return {{"claims": []}}."""

        result = await complete_json(
            prompt=prompt,
            system_prompt=(
                "You are a fact-verification specialist. Extract only explicit "
                "quantitative claims — do not infer or estimate numbers."
            ),
        )

        for claim in result.get("claims", []):
            src_idx = claim.get("source_index", 1) - 1
            if 0 <= src_idx < len(batch):
                claim["source_url"] = batch[src_idx].get("url", "")
                claim["source_title"] = batch[src_idx].get("title", "")
            all_claims.append(claim)

    return all_claims
```

The system prompt instructs the model to act as a "fact-verification specialist" and prohibits inferring or estimating numbers. Without this constraint, LLMs default to being helpful — which in this context means generating plausible-sounding statistics that aren't actually in the source text. "Extract only explicit" is the single most important phrase in this prompt.

### Step 2: Cross-Reference Verification

```python
async def _cross_reference_claims(claims: list[dict], sources: list[dict]) -> list[dict]:
    claims_text = "\n".join(
        f"Claim {i+1}: \"{c['claim']}\" (from: {c.get('source_url', 'unknown')})"
        for i, c in enumerate(claims)
    )
    all_source_content = "\n---\n".join(
        f"Source: {s.get('url', '')}\n{s.get('content', s.get('summary', ''))[:800]}"
        for s in sources[:20]
    )

    prompt = f"""You are a fact-checker. For each claim below, search the provided sources
to find corroborating evidence. A claim is corroborated if another independent source
mentions the same or very similar statistic (within 10% variance).

Claims to verify:
{claims_text}

Available sources for cross-reference:
{all_source_content}

For each claim, report:
- corroboration_count: How many independent sources support it
- numbers_agree: Whether values are within 10% of each other
- confidence: high/medium/low
- decision: ACCEPT, FLAG (needs review), or REJECT

Respond as JSON:
{{"verified_claims": [
  {{"claim_index": 1, "corroboration_count": 2, "numbers_agree": true,
   "confidence": "high", "decision": "ACCEPT", "notes": "..."}},
]}}"""

    result = await complete_json(
        prompt=prompt,
        system_prompt=(
            "You are an investigative journalist with 15 years experience "
            "validating data for academic publications. Be rigorous."
        ),
    )

    for verified in result.get("verified_claims", []):
        idx = verified.get("claim_index", 1) - 1
        if 0 <= idx < len(claims):
            claims[idx].update({
                "corroboration_count": verified.get("corroboration_count", 0),
                "numbers_agree": verified.get("numbers_agree", False),
                "confidence": verified.get("confidence", "low"),
                "decision": verified.get("decision", "REJECT"),
            })

    return claims
```

The 10% variance threshold is an explicit business rule, not a vague "similar." If Source A reports "AI adoption at 37%" and Source B reports "40%," the 8% variance is within threshold — corroborated. If Source B reports "50%," the 35% variance means these are different measurements, and the claim is flagged.

### Source-Level Decision Logic

```python
async def fact_check_node(state: PipelineState) -> dict:
    claims = await _extract_claims(raw_sources)
    verified_claims = await _cross_reference_claims(claims, raw_sources)

    accepted_claims = [c for c in verified_claims if c.get("decision") == "ACCEPT"]
    flagged_claims = [c for c in verified_claims if c.get("decision") == "FLAG"]

    validated_urls = set()
    for claim in accepted_claims + flagged_claims:
        validated_urls.add(claim.get("source_url", ""))

    for source in raw_sources:
        url = source.get("url", "")
        credibility = source.get("credibility_score", 0)

        if url in validated_urls or credibility >= settings.pipeline.credibility_threshold:
            source["fact_check_status"] = "passed"
            source["verified_claims"] = [c for c in verified_claims if c.get("source_url") == url]
            validated_sources.append(source)
        else:
            source["fact_check_status"] = "rejected"
            source["rejection_reason"] = "No corroborated claims and low credibility"
            rejected_sources.append(source)

    return {
        "validated_sources": validated_sources,
        "rejected_sources": rejected_sources,
        "execution_log": [{
            "agent": "fact_checker",
            "claims_extracted": len(claims),
            "claims_accepted": len(accepted_claims),
            "sources_validated": len(validated_sources),
            "sources_rejected": len(rejected_sources),
        }],
    }
```

The `or credibility >= settings.pipeline.credibility_threshold` clause is load-bearing. High-authority sources (threshold: 0.75) pass fact-checking regardless of claim corroboration. A regulatory filing is often the *only* source of a given statistic — there's no secondary source to corroborate against. The authority of `sec.gov` is itself corroboration.

---

## The Deduplication Agent: Vector Similarity Against History

The Deduplication Agent (`src/agents/deduplicator.py`) is the system's memory mechanism. Without it, weekly reports routinely recycle content from prior weeks: the same JPMorgan story, the same Federal Reserve paper. The solution: embed each source, query ChromaDB for the most similar historical document, and reject any source exceeding a cosine similarity threshold of 0.92.

```python
async def deduplication_node(state: PipelineState) -> dict:
    validated_sources = state.get("validated_sources", [])
    threshold = settings.pipeline.dedup_similarity_threshold  # 0.92

    for source in validated_sources:
        content = source.get("content", source.get("summary", source.get("content_snippet", "")))
        if not content:
            source["dedup_status"] = "no_content"
            unique_sources.append(source)
            continue

        try:
            result = await check_duplicate(vertical, content, threshold)

            if result["is_duplicate"]:
                source["dedup_status"] = "duplicate"
                source["dedup_similarity"] = result["similarity"]
                source["dedup_match_url"] = result.get("matching_url", "")
                duplicate_sources.append(source)
            else:
                source["dedup_status"] = "unique"
                unique_sources.append(source)

        except Exception as e:
            # On error, keep the source (fail open for dedup)
            logger.warning("dedup_check_error", url=source.get("url", ""), error=str(e)[:200])
            source["dedup_status"] = "error"
            unique_sources.append(source)  # Keep it

    # Index unique sources for future dedup
    if unique_sources:
        for src in unique_sources:
            src["week_id"] = week_id
        indexed_count = await store_documents(vertical, unique_sources)

    return {
        "validated_sources": unique_sources,  # Overwrites with de-duped list
        "execution_log": [{
            "agent": "deduplicator",
            "input_sources": len(validated_sources),
            "unique_sources": len(unique_sources),
            "duplicates_removed": len(duplicate_sources),
            "indexed_to_vector_db": indexed_count,
        }],
    }
```

### The "Fail Open" Design Decision

The exception handler makes an explicit architectural choice: when the ChromaDB query fails, the source is *kept*, not discarded. This is "fail open" behavior.

The alternative — "fail closed" — would discard sources when deduplication fails. If the embedding API has a brief outage, all sources from that run would be excluded and the pipeline would produce an empty report. A report with some repeated content is better than no report. This tradeoff is documented in the code comments and is correct for a weekly intelligence product where occasional repetition is tolerable but report absence is not.

After filtering, unique sources are indexed into ChromaDB with their `week_id` stamped as metadata. This is the step that makes deduplication meaningful across weeks — without indexing, the next run has nothing to compare against.

---

## ChromaDB Vector Store Operations

`src/tools/vector_store.py` wraps ChromaDB with three operations: store documents, search for similar content, and check duplicates.

### Collection-Per-Vertical Design

```python
def get_collection(vertical: str) -> chromadb.Collection:
    client = get_client()
    collection_name = f"sources_{vertical}"
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},  # Cosine similarity for dedup
    )
```

Each vertical gets its own collection, preventing cross-contamination. A healthcare article won't be flagged as a duplicate of a finance article. The `hnsw:space: cosine` metadata tells ChromaDB's index to use cosine distance — appropriate because we care about directional similarity (same topics?) rather than magnitude similarity.

### Storing Documents

```python
async def store_documents(vertical: str, documents: list[dict]) -> int:
    for i, doc in enumerate(documents):
        content = doc.get("content", doc.get("content_snippet", ""))
        doc_id = doc.get("content_hash", doc.get("url", f"doc_{i}"))

        texts.append(content[:2000])  # Limit text length for embedding
        ids.append(doc_id)
        metadatas.append({
            "url": doc.get("url", ""),
            "title": doc.get("title", ""),
            "credibility_score": doc.get("credibility_score", 0.0),
            "vertical": vertical,
            "week_id": doc.get("week_id", ""),
        })

    embeddings = await embed(texts)
    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return len(texts)
```

`upsert` rather than `add` prevents duplicate entries when the same URL is re-processed. The 2,000-character embedding cap is separate from the 10,000-character LLM context cap — embedding models represent shorter texts more accurately, and the first 2,000 characters capture a document's primary topics sufficiently for similarity detection.

### Checking for Duplicates

```python
async def check_duplicate(vertical: str, content: str, threshold: float | None = None) -> dict:
    threshold = threshold or settings.pipeline.dedup_similarity_threshold

    results = await search_similar(vertical, content, n_results=1)

    if not results:
        return {"is_duplicate": False, "similarity": 0.0, "matching_url": ""}

    top_match = results[0]
    similarity = top_match.get("similarity", 0.0)

    return {
        "is_duplicate": similarity >= threshold,
        "similarity": round(similarity, 4),
        "matching_url": top_match.get("url", ""),
        "matching_title": top_match.get("title", ""),
    }
```

Only the top-1 match is requested — for deduplication, we only need to know if *any* past document is highly similar. This keeps the operation fast and avoids over-filtering edge cases where a document is moderately similar to several past documents but highly similar to none.

The distance-to-similarity conversion in `search_similar()` is a necessary but easy-to-miss implementation detail:

```python
"similarity": 1 - results["distances"][0][i],  # ChromaDB returns distance, not similarity
```

ChromaDB returns cosine distance (0 = identical, 1 = orthogonal). The `1 - distance` conversion produces the intuitive similarity value (1.0 = identical, 0.92 = our threshold, 0.0 = completely unrelated).

---

## How `validated_sources` Flows Through the Pipeline

The `validated_sources` field is annotated with the `merge_lists` reducer:

```python
validated_sources: Annotated[list[dict], merge_lists]
```

This means LangGraph appends rather than replaces when nodes write to this field. The deduplicator handles this correctly because its output *subsets* the fact-checker's output — it returns only the unique sources, which is a strict subset of the validated_sources it received. The practical effect is that downstream agents see only the unique sources.

For a future refactoring, switching `validated_sources` to `replace_value` would be semantically cleaner. The current design works correctly only because the deduplicator strictly subsets the list, and because the pipeline is sequential.

---

## Key Takeaways

- **Four validation stages, two agents.** Authority and relevance are assessed during collection; factual accuracy and novelty are dedicated pipeline stages. Each addresses a different class of quality failure.

- **The 10% variance rule is a concrete business policy** expressed as a prompt instruction — changing it requires only a prompt edit, not a code deployment.

- **Fail open for deduplication.** When the vector store is unavailable, keep the source. A report with occasional repetition is better than no report. This is a deliberate, explicitly documented choice.

- **The credibility bypass is load-bearing.** High-authority sources pass fact-checking regardless of claim corroboration. Without this bypass, regulatory filings — which are often the sole source of a given statistic — would be systematically rejected.

- **ChromaDB's per-vertical collections** enable vertical-specific historical comparison without cross-domain noise. Each vertical accumulates its own history independently.
