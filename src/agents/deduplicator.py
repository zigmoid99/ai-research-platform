"""
Deduplication Agent — Validation & Enrichment Tier (Layer 3).

Performs vector similarity search against historical content stored in the
vector database to prevent recycling prior-week information. Ensures each
weekly report contains genuinely new intelligence.

Blueprint spec:
- Cosine similarity > 0.92 indicates duplicate content
- Query against all prior weeks for the same vertical
- Tag each source with is_duplicate flag and matching prior URL

How it works:
1. For each validated source, generate an embedding of its content
2. Query the vector store for the same vertical's historical documents
3. If top match exceeds the similarity threshold → mark as duplicate
4. Store non-duplicate sources into the vector DB for future comparisons

Learning Note: This agent demonstrates the "memory pattern" — using a
vector database as long-term memory so the system avoids repeating itself
across weekly runs. This is a critical production requirement that most
tutorials skip.
"""

import structlog

from src.config.settings import settings
from src.models.state import PipelineState
from src.tools.vector_store import check_duplicate, store_documents

logger = structlog.get_logger()


async def deduplication_node(state: PipelineState) -> dict:
    """
    LangGraph node: Filter out duplicate content from validated sources.
    
    Reads validated_sources, checks each against the vector store,
    removes duplicates, and indexes the new content for future runs.
    
    Runs AFTER fact_checker and BEFORE analysis agents.
    """
    validated_sources = state.get("validated_sources", [])
    vertical = state["vertical"]
    week_id = state.get("week_id", "")
    threshold = settings.pipeline.dedup_similarity_threshold

    logger.info(
        "dedup_start",
        vertical=vertical,
        source_count=len(validated_sources),
        threshold=threshold,
    )

    if not validated_sources:
        return {
            "validated_sources": [],
            "status": "dedup_empty",
        }

    unique_sources = []
    duplicate_sources = []

    for source in validated_sources:
        content = source.get("content", source.get("summary", source.get("content_snippet", "")))
        if not content:
            # No content to compare — keep the source but flag it
            source["dedup_status"] = "no_content"
            unique_sources.append(source)
            continue

        try:
            result = await check_duplicate(vertical, content, threshold)

            if result["is_duplicate"]:
                source["dedup_status"] = "duplicate"
                source["dedup_similarity"] = result["similarity"]
                source["dedup_match_url"] = result.get("matching_url", "")
                source["dedup_match_title"] = result.get("matching_title", "")
                duplicate_sources.append(source)

                logger.debug(
                    "source_duplicate",
                    url=source.get("url", ""),
                    similarity=result["similarity"],
                    match_url=result.get("matching_url", ""),
                )
            else:
                source["dedup_status"] = "unique"
                source["dedup_similarity"] = result["similarity"]
                unique_sources.append(source)

        except Exception as e:
            # On error, keep the source (fail open for dedup)
            logger.warning(
                "dedup_check_error",
                url=source.get("url", ""),
                error=str(e)[:200],
            )
            source["dedup_status"] = "error"
            unique_sources.append(source)

    # Index unique sources into the vector store for future dedup
    indexed_count = 0
    if unique_sources:
        try:
            # Add week_id to each source before indexing
            for src in unique_sources:
                src["week_id"] = week_id

            indexed_count = await store_documents(vertical, unique_sources)
        except Exception as e:
            logger.error("dedup_index_error", error=str(e)[:200])

    logger.info(
        "dedup_complete",
        vertical=vertical,
        input_count=len(validated_sources),
        unique=len(unique_sources),
        duplicates=len(duplicate_sources),
        indexed=indexed_count,
    )

    return {
        "validated_sources": unique_sources,  # Overwrites with de-duped list
        "status": "dedup_complete",
        "execution_log": [{
            "agent": "deduplicator",
            "input_sources": len(validated_sources),
            "unique_sources": len(unique_sources),
            "duplicates_removed": len(duplicate_sources),
            "indexed_to_vector_db": indexed_count,
            "duplicate_details": [
                {
                    "url": d.get("url", ""),
                    "similarity": d.get("dedup_similarity", 0),
                    "matched": d.get("dedup_match_url", ""),
                }
                for d in duplicate_sources[:10]  # Limit log size
            ],
        }],
    }
