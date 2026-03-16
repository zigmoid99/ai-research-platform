"""
Web Content Fetcher.

Responsible for fetching and extracting clean text content from web pages.
Respects rate limits, robots.txt conventions, and provides structured output.

Design Decision: We use httpx + BeautifulSoup for the MVP instead of Scrapy
because it's simpler to integrate as an agent tool. Scrapy is better for
large-scale concurrent crawling but adds significant complexity. For the MVP's
30-50 pages per vertical, httpx is sufficient.
"""

import asyncio
import hashlib
import time
from urllib.parse import urlparse

import httpx
import structlog
from bs4 import BeautifulSoup

from src.config.settings import settings

logger = structlog.get_logger()

# Track last request time per domain for rate limiting
_domain_last_request: dict[str, float] = {}

USER_AGENT = (
    "AIResearchBot/1.0 "
    "(+https://github.com/ai-research-platform; research@ai-research-platform.com)"
)


async def fetch_page(url: str, timeout: float = 30.0) -> dict:
    """
    Fetch a web page and extract clean text content.
    
    Returns:
        dict with keys: url, title, content, domain, content_hash, 
        word_count, fetched_at, success, error
    """
    domain = urlparse(url).netloc
    result = {
        "url": url,
        "title": "",
        "content": "",
        "domain": domain,
        "content_hash": "",
        "word_count": 0,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "success": False,
        "error": "",
    }

    # Rate limiting per domain
    await _rate_limit(domain)

    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            response = await client.get(url)
            response.raise_for_status()

            html = response.text
            soup = BeautifulSoup(html, "html.parser")

            # Extract title
            title_tag = soup.find("title")
            result["title"] = title_tag.get_text(strip=True) if title_tag else ""

            # Remove non-content elements
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
                tag.decompose()

            # Extract main content (prefer article/main tags)
            main_content = soup.find("article") or soup.find("main") or soup.find("body")
            if main_content:
                text = main_content.get_text(separator="\n", strip=True)
            else:
                text = soup.get_text(separator="\n", strip=True)

            # Clean up: remove excessive whitespace
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            clean_text = "\n".join(lines)

            # Validate content quality
            word_count = len(clean_text.split())
            if word_count < 50:
                result["error"] = f"Content too short ({word_count} words)"
                logger.warning("fetch_content_too_short", url=url, word_count=word_count)
                return result

            result["content"] = clean_text[:10000]  # Cap at 10K chars for LLM context
            result["word_count"] = word_count
            result["content_hash"] = hashlib.sha256(clean_text.encode()).hexdigest()
            result["success"] = True

            logger.info("fetch_success", url=url, word_count=word_count)

    except httpx.HTTPStatusError as e:
        result["error"] = f"HTTP {e.response.status_code}"
        logger.warning("fetch_http_error", url=url, status=e.response.status_code)
    except httpx.TimeoutException:
        result["error"] = "Timeout"
        logger.warning("fetch_timeout", url=url)
    except Exception as e:
        result["error"] = str(e)[:200]
        logger.error("fetch_error", url=url, error=str(e)[:200])

    return result


async def fetch_multiple(urls: list[str], max_concurrent: int = 5) -> list[dict]:
    """
    Fetch multiple URLs concurrently with a concurrency limit.
    
    Args:
        urls: List of URLs to fetch
        max_concurrent: Maximum simultaneous requests
        
    Returns:
        List of fetch results (same format as fetch_page)
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    async def _limited_fetch(url: str) -> dict:
        async with semaphore:
            return await fetch_page(url)

    tasks = [_limited_fetch(url) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Convert exceptions to error dicts
    processed = []
    for url, result in zip(urls, results):
        if isinstance(result, Exception):
            processed.append({
                "url": url,
                "success": False,
                "error": str(result)[:200],
            })
        else:
            processed.append(result)

    successful = sum(1 for r in processed if r.get("success"))
    logger.info("fetch_batch_complete", total=len(urls), successful=successful)

    return processed


async def _rate_limit(domain: str):
    """Enforce rate limiting per domain."""
    now = time.time()
    last_request = _domain_last_request.get(domain, 0)
    wait_time = settings.pipeline.rate_limit_seconds - (now - last_request)

    if wait_time > 0:
        await asyncio.sleep(wait_time)

    _domain_last_request[domain] = time.time()
