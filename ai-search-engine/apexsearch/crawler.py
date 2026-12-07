"""High-concurrency async web crawler + multi-core HTML & PDF content extractor."""

from __future__ import annotations

import asyncio
import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Sequence
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from apexsearch.chunker import normalize_whitespace
from apexsearch.config import settings
from apexsearch.models import CrawledDocument, SearchResultRaw

logger = logging.getLogger(__name__)

_MAX_HTML_BYTES = 3 * 1024 * 1024
_MAX_PDF_BYTES = 10 * 1024 * 1024
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def extract_text_from_html(html: str, fallback_title: str = "") -> tuple[str, str]:
    """Extract clean article text and title using trafilatura with BeautifulSoup fallback."""
    title = fallback_title
    soup = BeautifulSoup(html, "lxml")
    if soup.title and soup.title.string:
        title = normalize_whitespace(soup.title.string) or fallback_title

    extracted = ""
    try:
        import trafilatura

        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        ) or ""
    except Exception:
        extracted = ""

    if len(extracted.split()) < 60:
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "svg"]):
            tag.decompose()
        main_node = soup.find("main") or soup.find("article") or soup.body or soup
        extracted = main_node.get_text(separator="\n")

    return title or fallback_title, normalize_whitespace(extracted)


def extract_text_from_pdf_bytes(raw_bytes: bytes) -> str:
    """Extract readable text from an in-memory PDF document."""
    try:
        import pdfplumber

        pages: List[str] = []
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for page in pdf.pages[:40]:
                txt = page.extract_text() or ""
                if txt.strip():
                    pages.append(txt)
        return normalize_whitespace("\n\n".join(pages))
    except Exception as exc:
        logger.debug("PDF extraction error: %s", exc)
        return ""


async def _fetch_single(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    executor: ThreadPoolExecutor,
    result: SearchResultRaw,
    timeout_s: float,
) -> CrawledDocument | None:
    domain = urlparse(result.url).netloc.lower()
    t0 = time.perf_counter()

    async with semaphore:
        try:
            resp = await client.get(result.url, timeout=timeout_s)
            if resp.status_code >= 400:
                return _snippet_fallback(result, domain, t0)

            content_type = resp.headers.get("content-type", "").lower()
            raw_bytes = resp.content

            loop = asyncio.get_running_loop()
            if "application/pdf" in content_type or result.url.lower().endswith(".pdf"):
                if len(raw_bytes) > _MAX_PDF_BYTES:
                    return _snippet_fallback(result, domain, t0)
                text = await loop.run_in_executor(executor, extract_text_from_pdf_bytes, raw_bytes)
                title = result.title
            elif "text/html" in content_type or "application/xhtml" in content_type or "text/plain" in content_type:
                if len(raw_bytes) > _MAX_HTML_BYTES:
                    raw_bytes = raw_bytes[:_MAX_HTML_BYTES]
                decoded = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")
                if "text/plain" in content_type:
                    title, text = result.title, normalize_whitespace(decoded)
                else:
                    title, text = await loop.run_in_executor(
                        executor, extract_text_from_html, decoded, result.title
                    )
            else:
                return _snippet_fallback(result, domain, t0)

            if len(text.split()) < 35:
                return _snippet_fallback(result, domain, t0)

            # Cap extreme single-page size while keeping abundant context
            words = text.split()
            if len(words) > 6500:
                text = " ".join(words[:6500])

            return CrawledDocument(
                url=str(resp.url),
                title=title or result.title,
                text=text,
                domain=domain,
                source_type="web",
                word_count=len(text.split()),
                fetch_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
        except Exception:
            return _snippet_fallback(result, domain, t0)


def _snippet_fallback(result: SearchResultRaw, domain: str, t0: float) -> CrawledDocument | None:
    snippet = normalize_whitespace(result.snippet)
    if len(snippet.split()) < 8:
        return None
    return CrawledDocument(
        url=result.url,
        title=result.title,
        text=snippet,
        domain=domain,
        source_type="web",
        word_count=len(snippet.split()),
        fetch_ms=round((time.perf_counter() - t0) * 1000.0, 1),
    )


async def crawl_urls_parallel(
    candidates: Sequence[SearchResultRaw],
    max_pages: int | None = None,
) -> List[CrawledDocument]:
    """Fetch and parse top candidate URLs concurrently across all CPU workers."""
    profile = settings.profile
    targets = list(candidates[: (max_pages or profile.max_crawl_pages)])
    if not targets:
        return []

    semaphore = asyncio.Semaphore(profile.max_concurrent_fetches)
    limits = httpx.Limits(
        max_connections=profile.max_concurrent_fetches + 8,
        max_keepalive_connections=profile.max_concurrent_fetches,
    )

    with ThreadPoolExecutor(max_workers=profile.cpu_workers) as executor:
        async with httpx.AsyncClient(
            headers=_BROWSER_HEADERS,
            follow_redirects=True,
            http2=True,
            limits=limits,
        ) as client:
            tasks = [
                _fetch_single(client, semaphore, executor, item, profile.crawl_timeout_s)
                for item in targets
            ]
            docs = await asyncio.gather(*tasks, return_exceptions=True)

    return [d for d in docs if isinstance(d, CrawledDocument)]
