"""Parallel multi-engine meta-search providers (free + optional premium APIs)."""

from __future__ import annotations

import asyncio
import logging
import xml.etree.ElementTree as ET
from typing import Dict, List, Sequence
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx

from apexsearch.config import settings
from apexsearch.models import SearchResultRaw

logger = logging.getLogger(__name__)

_TRACKING_PARAMS = frozenset(
    {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid"}
)


def canonicalize_url(raw_url: str) -> str:
    """Normalize URLs and strip tracking query parameters for deduplication."""
    parsed = urlparse(raw_url.strip())
    if not parsed.scheme or not parsed.netloc:
        return raw_url.strip()
    clean_query = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    path = parsed.path.rstrip("/") or "/"
    return urlunparse(
        (parsed.scheme.lower(), parsed.netloc.lower(), path, "", urlencode(clean_query), "")
    )


async def _search_duckduckgo(query: str, max_results: int) -> List[SearchResultRaw]:
    def _run() -> List[SearchResultRaw]:
        results: List[SearchResultRaw] = []
        try:
            from ddgs import DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS  # type: ignore
            except ImportError:
                return results

        try:
            with DDGS() as ddgs:
                for idx, item in enumerate(ddgs.text(query, max_results=max_results)):
                    href = item.get("href") or item.get("link") or ""
                    if not href:
                        continue
                    results.append(
                        SearchResultRaw(
                            title=item.get("title", href),
                            url=href,
                            snippet=item.get("body", "") or item.get("snippet", ""),
                            provider="duckduckgo",
                            score_hint=max(0.1, 1.0 - idx * 0.06),
                        )
                    )
        except Exception as exc:
            logger.debug("DuckDuckGo search error for %r: %s", query, exc)
        return results

    return await asyncio.to_thread(_run)


async def _search_wikipedia(client: httpx.AsyncClient, query: str, limit: int = 4) -> List[SearchResultRaw]:
    try:
        resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
            },
            timeout=6.0,
        )
        if resp.status_code != 200:
            return []
        hits = resp.json().get("query", {}).get("search", [])
        out: List[SearchResultRaw] = []
        for idx, hit in enumerate(hits):
            title = hit.get("title", "")
            if not title:
                continue
            slug = title.replace(" ", "_")
            snippet = hit.get("snippet", "").replace('<span class="searchmatch">', "").replace("</span>", "")
            out.append(
                SearchResultRaw(
                    title=f"{title} - Wikipedia",
                    url=f"https://en.wikipedia.org/wiki/{slug}",
                    snippet=snippet,
                    provider="wikipedia",
                    score_hint=max(0.2, 0.85 - idx * 0.1),
                )
            )
        return out
    except Exception as exc:
        logger.debug("Wikipedia search error: %s", exc)
        return []


async def _search_arxiv(client: httpx.AsyncClient, query: str, limit: int = 4) -> List[SearchResultRaw]:
    try:
        resp = await client.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f"all:{query}", "start": 0, "max_results": limit},
            timeout=7.0,
        )
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        out: List[SearchResultRaw] = []
        for idx, entry in enumerate(root.findall("atom:entry", ns)):
            title_el = entry.find("atom:title", ns)
            id_el = entry.find("atom:id", ns)
            summary_el = entry.find("atom:summary", ns)
            if id_el is None or not id_el.text:
                continue
            out.append(
                SearchResultRaw(
                    title=" ".join((title_el.text or "arXiv Paper").split()),
                    url=id_el.text.strip(),
                    snippet=" ".join((summary_el.text or "").split())[:500],
                    provider="arxiv",
                    score_hint=max(0.2, 0.8 - idx * 0.1),
                )
            )
        return out
    except Exception as exc:
        logger.debug("arXiv search error: %s", exc)
        return []


async def _search_hackernews(client: httpx.AsyncClient, query: str, limit: int = 4) -> List[SearchResultRaw]:
    try:
        resp = await client.get(
            "https://hn.algolia.com/api/v1/search",
            params={"query": query, "tags": "story", "hitsPerPage": limit},
            timeout=6.0,
        )
        if resp.status_code != 200:
            return []
        hits = resp.json().get("hits", [])
        out: List[SearchResultRaw] = []
        for idx, hit in enumerate(hits):
            url = hit.get("url")
            if not url:
                continue
            out.append(
                SearchResultRaw(
                    title=hit.get("title") or url,
                    url=url,
                    snippet=hit.get("story_text") or "",
                    provider="hackernews",
                    score_hint=max(0.15, 0.72 - idx * 0.08),
                )
            )
        return out
    except Exception as exc:
        logger.debug("HN search error: %s", exc)
        return []


async def _search_tavily(client: httpx.AsyncClient, query: str, max_results: int) -> List[SearchResultRaw]:
    if not settings.tavily_api_key:
        return []
    try:
        resp = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": settings.tavily_api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "advanced",
            },
            timeout=10.0,
        )
        if resp.status_code != 200:
            return []
        return [
            SearchResultRaw(
                title=item.get("title", item.get("url", "")),
                url=item["url"],
                snippet=item.get("content", ""),
                provider="tavily",
                score_hint=float(item.get("score", 0.9)),
            )
            for item in resp.json().get("results", [])
            if item.get("url")
        ]
    except Exception as exc:
        logger.debug("Tavily search error: %s", exc)
        return []


async def _search_brave(client: httpx.AsyncClient, query: str, max_results: int) -> List[SearchResultRaw]:
    if not settings.brave_api_key:
        return []
    try:
        resp = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"X-Subscription-Token": settings.brave_api_key, "Accept": "application/json"},
            params={"q": query, "count": min(20, max_results)},
            timeout=8.0,
        )
        if resp.status_code != 200:
            return []
        items = resp.json().get("web", {}).get("results", [])
        return [
            SearchResultRaw(
                title=item.get("title", item.get("url", "")),
                url=item["url"],
                snippet=item.get("description", ""),
                provider="brave",
                score_hint=max(0.2, 0.95 - idx * 0.05),
            )
            for idx, item in enumerate(items)
            if item.get("url")
        ]
    except Exception as exc:
        logger.debug("Brave search error: %s", exc)
        return []


async def _search_serper(client: httpx.AsyncClient, query: str, max_results: int) -> List[SearchResultRaw]:
    if not settings.serper_api_key:
        return []
    try:
        resp = await client.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": settings.serper_api_key, "Content-Type": "application/json"},
            json={"q": query, "num": min(20, max_results)},
            timeout=8.0,
        )
        if resp.status_code != 200:
            return []
        return [
            SearchResultRaw(
                title=item.get("title", item.get("link", "")),
                url=item["link"],
                snippet=item.get("snippet", ""),
                provider="google_serper",
                score_hint=max(0.25, 1.0 - idx * 0.05),
            )
            for idx, item in enumerate(resp.json().get("organic", []))
            if item.get("link")
        ]
    except Exception as exc:
        logger.debug("Serper search error: %s", exc)
        return []


async def _search_searxng(client: httpx.AsyncClient, query: str, max_results: int) -> List[SearchResultRaw]:
    if not settings.searxng_url:
        return []
    try:
        resp = await client.get(
            f"{settings.searxng_url.rstrip('/')}/search",
            params={"q": query, "format": "json"},
            timeout=8.0,
        )
        if resp.status_code != 200:
            return []
        return [
            SearchResultRaw(
                title=item.get("title", item.get("url", "")),
                url=item["url"],
                snippet=item.get("content", ""),
                provider="searxng",
                score_hint=max(0.2, 0.9 - idx * 0.05),
            )
            for idx, item in enumerate(resp.json().get("results", [])[:max_results])
            if item.get("url")
        ]
    except Exception as exc:
        logger.debug("SearXNG search error: %s", exc)
        return []


async def meta_search(
    queries: Sequence[str],
    results_per_query: int = 10,
    include_specialty_engines: bool = True,
) -> List[SearchResultRaw]:
    """Fan out across all configured search engines for every sub-query in parallel."""
    if not queries:
        return []

    async with httpx.AsyncClient(
        headers={"User-Agent": "ApexSearch/1.0 (+https://localhost)"},
        follow_redirects=True,
    ) as client:
        tasks = []
        for q in queries:
            tasks.append(_search_duckduckgo(q, results_per_query))
            tasks.append(_search_tavily(client, q, results_per_query))
            tasks.append(_search_brave(client, q, results_per_query))
            tasks.append(_search_serper(client, q, results_per_query))
            tasks.append(_search_searxng(client, q, results_per_query))
            if include_specialty_engines:
                tasks.append(_search_wikipedia(client, q, limit=3))
                tasks.append(_search_arxiv(client, q, limit=3))
                tasks.append(_search_hackernews(client, q, limit=3))

        batches = await asyncio.gather(*tasks, return_exceptions=True)

    deduped: Dict[str, SearchResultRaw] = {}
    for batch in batches:
        if isinstance(batch, Exception) or not batch:
            continue
        for item in batch:
            canon = canonicalize_url(item.url)
            if not canon.startswith(("http://", "https://")):
                continue
            existing = deduped.get(canon)
            if existing is None:
                deduped[canon] = item.model_copy(update={"url": canon})
            else:
                # Consensus boost when multiple queries/providers agree on a URL
                better_snippet = (
                    item.snippet if len(item.snippet) > len(existing.snippet) else existing.snippet
                )
                deduped[canon] = existing.model_copy(
                    update={
                        "score_hint": existing.score_hint + item.score_hint * 0.5,
                        "snippet": better_snippet,
                    }
                )

    ranked = sorted(deduped.values(), key=lambda r: r.score_hint, reverse=True)
    return ranked
