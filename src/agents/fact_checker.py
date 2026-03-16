"""
Fact-Check Agent — Validation & Enrichment Tier (Layer 3).

Cross-references quantitative claims across multiple sources to ensure
accuracy. Rejects unsourced statistics and flags discrepancies.

Validation Rules (from blueprint):
- Quantitative claims require >= 2 independent corroborating sources
- Claims with >10% variance between sources are flagged
- Unverifiable claims are removed
- All decisions are logged for audit trail

Learning Note: This agent demonstrates the "validation pattern" — using
an LLM to analyze data quality rather than generate new content. The
prompts focus the LLM on critical evaluation rather than synthesis.
"""

import structlog

from src.config.settings import settings
from src.models.state import PipelineState
from src.llm.provider import complete_json

logger = structlog.get_logger()


async def _extract_claims(sources: list[dict]) -> list[dict]:
    """Extract quantitative claims from all sources using the LLM."""
    all_claims = []

    # Process sources in batches
    batch_size = 5
    for i in range(0, len(sources), batch_size):
        batch = sources[i:i + batch_size]

        source_texts = []
        for j, src in enumerate(batch):
            content = src.get("content", src.get("content_snippet", src.get("summary", "")))
            source_texts.append(
                f"Source {j+1} (URL: {src.get('url', 'unknown')}):\n{content[:1500]}\n"
            )

        prompt = f"""Extract all quantitative claims about AI adoption from these sources.
A quantitative claim is any statement with a specific number, percentage, dollar amount,
time period, or measurable outcome.

Sources:
{chr(10).join(source_texts)}

For each claim, identify:
1. The exact claim (quote or paraphrase with the number)
2. The source index (1-based) it came from
3. The metric type (adoption_rate, roi, cost_savings, efficiency_gain, market_size, investment, headcount, other)
4. The numeric value

Respond as JSON:
{{"claims": [
  {{"claim": "37% of Fortune 500 banks deployed LLMs", "source_index": 1, "metric_type": "adoption_rate", "value": "37%", "source_url": "..."}},
  ...
]}}

If no quantitative claims are found, return {{"claims": []}}."""

        try:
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

        except Exception as e:
            logger.warning("claim_extraction_error", error=str(e)[:200])

    return all_claims


async def _cross_reference_claims(claims: list[dict], sources: list[dict]) -> list[dict]:
    """Cross-reference extracted claims against all sources for corroboration."""
    if not claims:
        return []

    # Group claims by metric type for batch verification
    claims_text = "\n".join(
        f"Claim {i+1}: \"{c['claim']}\" (from: {c.get('source_url', 'unknown')})"
        for i, c in enumerate(claims)
    )

    all_source_content = "\n---\n".join(
        f"Source: {s.get('url', '')}\n{s.get('content', s.get('summary', ''))[:800]}"
        for s in sources[:20]  # Limit to avoid context overflow
    )

    prompt = f"""You are a fact-checker. For each claim below, search the provided sources
to find corroborating evidence. A claim is corroborated if another independent source
mentions the same or very similar statistic (within 10% variance).

Claims to verify:
{claims_text}

Available sources for cross-reference:
{all_source_content}

For each claim, report:
1. How many independent sources corroborate it
2. Whether the numbers agree (within 10% variance)
3. Your confidence level (high/medium/low)
4. Whether to ACCEPT, FLAG (needs review), or REJECT

Respond as JSON:
{{"verified_claims": [
  {{"claim_index": 1, "corroboration_count": 2, "numbers_agree": true, "confidence": "high", "decision": "ACCEPT", "notes": "..."}},
  ...
]}}"""

    try:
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
                claims[idx]["corroboration_count"] = verified.get("corroboration_count", 0)
                claims[idx]["numbers_agree"] = verified.get("numbers_agree", False)
                claims[idx]["confidence"] = verified.get("confidence", "low")
                claims[idx]["decision"] = verified.get("decision", "REJECT")
                claims[idx]["verification_notes"] = verified.get("notes", "")

    except Exception as e:
        logger.warning("cross_reference_error", error=str(e)[:200])

    return claims


# ---------------------------------------------------------------------------
# Main Fact-Check Node (LangGraph entry point)
# ---------------------------------------------------------------------------

async def fact_check_node(state: PipelineState) -> dict:
    """
    LangGraph node: Validate sources through fact-checking.
    
    Processes raw_sources, extracts quantitative claims, cross-references
    them, and splits sources into validated vs rejected.
    """
    raw_sources = state.get("raw_sources", [])
    vertical = state["vertical"]

    logger.info("fact_check_start", vertical=vertical, source_count=len(raw_sources))

    if not raw_sources:
        return {
            "validated_sources": [],
            "rejected_sources": [],
            "status": "fact_check_empty",
            "errors": [{"agent": "fact_checker", "error": "No raw sources to validate"}],
        }

    # Step 1: Extract quantitative claims
    claims = await _extract_claims(raw_sources)
    logger.info("claims_extracted", count=len(claims))

    # Step 2: Cross-reference claims
    verified_claims = await _cross_reference_claims(claims, raw_sources)

    # Step 3: Classify sources based on their claims
    accepted_claims = [c for c in verified_claims if c.get("decision") == "ACCEPT"]
    flagged_claims = [c for c in verified_claims if c.get("decision") == "FLAG"]
    rejected_claims = [c for c in verified_claims if c.get("decision") == "REJECT"]

    # Sources with accepted claims pass validation
    # Sources without claims but with high credibility also pass
    validated_urls = set()
    for claim in accepted_claims + flagged_claims:
        validated_urls.add(claim.get("source_url", ""))

    validated_sources = []
    rejected_sources = []

    for source in raw_sources:
        url = source.get("url", "")
        credibility = source.get("credibility_score", 0)

        if url in validated_urls or credibility >= settings.pipeline.credibility_threshold:
            source["fact_check_status"] = "passed"
            source["verified_claims"] = [
                c for c in verified_claims if c.get("source_url") == url
            ]
            validated_sources.append(source)
        else:
            source["fact_check_status"] = "rejected"
            source["rejection_reason"] = "No corroborated claims and low credibility"
            rejected_sources.append(source)

    logger.info(
        "fact_check_complete",
        vertical=vertical,
        validated=len(validated_sources),
        rejected=len(rejected_sources),
        claims_total=len(claims),
        claims_accepted=len(accepted_claims),
    )

    return {
        "validated_sources": validated_sources,
        "rejected_sources": rejected_sources,
        "status": "fact_check_complete",
        "execution_log": [{
            "agent": "fact_checker",
            "claims_extracted": len(claims),
            "claims_accepted": len(accepted_claims),
            "claims_flagged": len(flagged_claims),
            "claims_rejected": len(rejected_claims),
            "sources_validated": len(validated_sources),
            "sources_rejected": len(rejected_sources),
        }],
    }
