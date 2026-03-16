"""
API Clients for Structured Data Sources.

Implements API-first data collection for sources that provide structured
endpoints: SEC EDGAR, PubMed (NCBI E-utilities), arXiv, and NewsAPI.

Design Principle: Always prefer APIs over web fetching when available.
APIs provide structured data, are explicitly permitted, and are more reliable.
"""

import asyncio
import time
from datetime import datetime, timedelta

import httpx
import structlog

from src.config.settings import settings

logger = structlog.get_logger()

USER_AGENT = "AIResearchBot/1.0 (research@ai-research-platform.com)"


# ---------------------------------------------------------------------------
# SEC EDGAR — Financial filings full-text search
# ---------------------------------------------------------------------------

async def search_sec_edgar(
    query: str = "artificial intelligence",
    days_back: int = 90,
    max_results: int = 10,
) -> list[dict]:
    """
    Search SEC EDGAR full-text search for AI-related filings.
    
    Returns list of dicts with: title, url, date, filing_type, company, content_snippet
    """
    start_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    end_date = datetime.utcnow().strftime("%Y-%m-%d")

    params = {
        "q": query,
        "dateRange": "custom",
        "startdt": start_date,
        "enddt": end_date,
        "forms": "10-K,10-Q,8-K",
    }

    results = []
    try:
        async with httpx.AsyncClient(
            timeout=30,
            headers={
                "User-Agent": f"AIResearchBot {settings.data_sources.sec_edgar_email}",
            },
        ) as client:
            response = await client.get(
                "https://efts.sec.gov/LATEST/search-index",
                params=params,
            )
            response.raise_for_status()
            data = response.json()

            for hit in data.get("hits", {}).get("hits", [])[:max_results]:
                source = hit.get("_source", {})
                results.append({
                    "title": source.get("display_names", [""])[0] + " - " + source.get("form_type", ""),
                    "url": f"https://www.sec.gov/Archives/edgar/data/{source.get('file_num', '')}",
                    "date": source.get("file_date", ""),
                    "filing_type": source.get("form_type", ""),
                    "company": source.get("display_names", [""])[0],
                    "content_snippet": hit.get("highlight", {}).get("document_text", [""])[0][:500],
                    "domain": "sec.gov",
                    "collection_method": "api",
                    "credibility_score": 0.95,
                })

        logger.info("sec_edgar_search", query=query, results=len(results))
    except Exception as e:
        logger.error("sec_edgar_error", error=str(e)[:200])

    return results


# ---------------------------------------------------------------------------
# PubMed — Biomedical literature search via NCBI E-utilities
# ---------------------------------------------------------------------------

async def search_pubmed(
    query: str = "artificial intelligence drug discovery",
    days_back: int = 90,
    max_results: int = 10,
) -> list[dict]:
    """
    Search PubMed for recent AI-related publications.
    
    Uses the NCBI E-utilities API (esearch + esummary).
    Returns list of dicts with: title, url, date, authors, journal, abstract_snippet
    """
    min_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y/%m/%d")
    max_date = datetime.utcnow().strftime("%Y/%m/%d")

    results = []
    try:
        async with httpx.AsyncClient(timeout=30, headers={"User-Agent": USER_AGENT}) as client:
            # Step 1: Search for article IDs
            search_params = {
                "db": "pubmed",
                "term": query,
                "mindate": min_date,
                "maxdate": max_date,
                "datetype": "pdat",
                "retmax": max_results,
                "retmode": "json",
                "sort": "date",
            }
            search_resp = await client.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params=search_params,
            )
            search_data = search_resp.json()
            id_list = search_data.get("esearchresult", {}).get("idlist", [])

            if not id_list:
                return results

            # Step 2: Fetch article summaries
            await asyncio.sleep(0.5)  # NCBI rate limit: 3 requests/second
            summary_params = {
                "db": "pubmed",
                "id": ",".join(id_list),
                "retmode": "json",
            }
            summary_resp = await client.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                params=summary_params,
            )
            summary_data = summary_resp.json()

            for uid in id_list:
                article = summary_data.get("result", {}).get(uid, {})
                if not article or uid == "uids":
                    continue

                authors = [a.get("name", "") for a in article.get("authors", [])[:3]]
                results.append({
                    "title": article.get("title", ""),
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{uid}/",
                    "date": article.get("pubdate", ""),
                    "authors": ", ".join(authors),
                    "journal": article.get("fulljournalname", ""),
                    "content_snippet": article.get("title", ""),  # PubMed summary doesn't include abstracts
                    "domain": "pubmed.ncbi.nlm.nih.gov",
                    "collection_method": "api",
                    "credibility_score": 0.92,
                })

        logger.info("pubmed_search", query=query, results=len(results))
    except Exception as e:
        logger.error("pubmed_error", error=str(e)[:200])

    return results


# ---------------------------------------------------------------------------
# arXiv — Preprint search
# ---------------------------------------------------------------------------

async def search_arxiv(
    query: str = "artificial intelligence",
    max_results: int = 10,
) -> list[dict]:
    """
    Search arXiv for recent AI-related preprints.
    
    Returns list of dicts with: title, url, date, authors, abstract_snippet
    """
    import xml.etree.ElementTree as ET

    results = []
    try:
        async with httpx.AsyncClient(timeout=30, headers={"User-Agent": USER_AGENT}) as client:
            params = {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
            response = await client.get(
                "http://export.arxiv.org/api/query",
                params=params,
            )

            root = ET.fromstring(response.text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}

            for entry in root.findall("atom:entry", ns):
                title = entry.find("atom:title", ns)
                summary = entry.find("atom:summary", ns)
                published = entry.find("atom:published", ns)
                link = entry.find("atom:id", ns)
                authors = entry.findall("atom:author/atom:name", ns)

                results.append({
                    "title": title.text.strip() if title is not None else "",
                    "url": link.text.strip() if link is not None else "",
                    "date": published.text[:10] if published is not None else "",
                    "authors": ", ".join(a.text for a in authors[:3]),
                    "content_snippet": (summary.text.strip()[:500] if summary is not None else ""),
                    "domain": "arxiv.org",
                    "collection_method": "api",
                    "credibility_score": 0.88,
                })

        logger.info("arxiv_search", query=query, results=len(results))
    except Exception as e:
        logger.error("arxiv_error", error=str(e)[:200])

    return results


# ---------------------------------------------------------------------------
# NewsAPI — News article search
# ---------------------------------------------------------------------------

async def search_news(
    query: str = "artificial intelligence",
    days_back: int = 30,
    max_results: int = 10,
) -> list[dict]:
    """
    Search NewsAPI for recent news articles.
    
    Requires NEWSAPI_KEY in environment.
    Returns list of dicts with: title, url, date, source_name, content_snippet
    """
    api_key = settings.data_sources.newsapi_key
    if not api_key or api_key == "your-newsapi-key-here":
        logger.warning("newsapi_key_missing", msg="Skipping NewsAPI search")
        return []

    from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    results = []
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            params = {
                "q": query,
                "from": from_date,
                "sortBy": "relevancy",
                "pageSize": max_results,
                "language": "en",
                "apiKey": api_key,
            }
            response = await client.get(
                "https://newsapi.org/v2/everything",
                params=params,
            )
            data = response.json()

            for article in data.get("articles", []):
                results.append({
                    "title": article.get("title", ""),
                    "url": article.get("url", ""),
                    "date": article.get("publishedAt", "")[:10],
                    "source_name": article.get("source", {}).get("name", ""),
                    "content_snippet": article.get("description", "")[:500],
                    "domain": article.get("source", {}).get("name", "").lower().replace(" ", ""),
                    "collection_method": "api",
                    "credibility_score": 0.75,  # Default for news; adjusted by credibility scorer
                })

        logger.info("newsapi_search", query=query, results=len(results))
    except Exception as e:
        logger.error("newsapi_error", error=str(e)[:200])

    return results
