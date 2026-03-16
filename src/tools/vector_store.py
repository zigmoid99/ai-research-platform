"""
Vector Store Operations (ChromaDB).

Handles embedding storage, similarity search, and deduplication queries.
ChromaDB is used for the MVP because it's zero-config (no server needed).
In production, this swaps to Qdrant with payload filtering.

Key operations:
- store_documents(): Index source content with metadata
- search_similar(): Find semantically similar content
- check_duplicate(): Determine if content already exists (dedup)
"""

from pathlib import Path

import chromadb
import structlog

from src.config.settings import settings
from src.llm.provider import embed

logger = structlog.get_logger()

# Singleton client
_client: chromadb.PersistentClient | None = None


def get_client() -> chromadb.PersistentClient:
    """Get or create the ChromaDB client."""
    global _client
    if _client is None:
        persist_dir = str(settings.chroma_persist_dir)
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=persist_dir)
        logger.info("chromadb_initialized", path=persist_dir)
    return _client


def get_collection(vertical: str) -> chromadb.Collection:
    """
    Get or create a collection for a vertical.
    
    Each vertical has its own collection, matching the blueprint's
    Qdrant collection-per-vertical design.
    """
    client = get_client()
    collection_name = f"sources_{vertical}"
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},  # Cosine similarity for dedup
    )


async def store_documents(
    vertical: str,
    documents: list[dict],
) -> int:
    """
    Store source documents with embeddings in the vector database.
    
    Args:
        vertical: Industry vertical name
        documents: List of dicts with 'content', 'url', 'title', and metadata
        
    Returns:
        Number of documents stored
    """
    if not documents:
        return 0

    collection = get_collection(vertical)

    # Prepare texts for embedding
    texts = []
    ids = []
    metadatas = []

    for i, doc in enumerate(documents):
        content = doc.get("content", doc.get("content_snippet", ""))
        if not content:
            continue

        # Use content_hash or URL as ID to prevent duplicates
        doc_id = doc.get("content_hash", doc.get("url", f"doc_{i}"))

        texts.append(content[:2000])  # Limit text length for embedding
        ids.append(doc_id)
        metadatas.append({
            "url": doc.get("url", ""),
            "title": doc.get("title", ""),
            "domain": doc.get("domain", ""),
            "date": doc.get("date", doc.get("publish_date", "")),
            "credibility_score": doc.get("credibility_score", 0.0),
            "vertical": vertical,
            "week_id": doc.get("week_id", ""),
        })

    if not texts:
        return 0

    # Generate embeddings
    embeddings = await embed(texts)

    # Upsert into ChromaDB
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    logger.info("vector_store_upsert", vertical=vertical, count=len(texts))
    return len(texts)


async def search_similar(
    vertical: str,
    query_text: str,
    n_results: int = 10,
    min_credibility: float = 0.0,
) -> list[dict]:
    """
    Search for semantically similar documents in the vector store.
    
    Args:
        vertical: Industry vertical to search
        query_text: Text to find similar content for
        n_results: Maximum number of results
        min_credibility: Minimum credibility score filter
        
    Returns:
        List of dicts with document content and metadata
    """
    collection = get_collection(vertical)

    if collection.count() == 0:
        return []

    # Generate query embedding
    query_embedding = (await embed([query_text]))[0]

    # Query ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    # Format results
    formatted = []
    for i in range(len(results["ids"][0])):
        metadata = results["metadatas"][0][i]
        credibility = metadata.get("credibility_score", 0)

        if isinstance(credibility, str):
            try:
                credibility = float(credibility)
            except ValueError:
                credibility = 0.0

        if credibility >= min_credibility:
            formatted.append({
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "similarity": 1 - results["distances"][0][i],  # ChromaDB returns distance, not similarity
                **metadata,
            })

    return formatted


async def check_duplicate(
    vertical: str,
    content: str,
    threshold: float | None = None,
) -> dict:
    """
    Check if content already exists in the vector store (deduplication).
    
    Args:
        vertical: Industry vertical to check
        content: Text content to check for duplicates
        threshold: Cosine similarity threshold (default from settings)
        
    Returns:
        dict with 'is_duplicate' (bool), 'similarity' (float), 
        'matching_url' (str if duplicate found)
    """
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
