"""Agentic Deep Research orchestrator combining multi-hop search, hybrid GPU retrieval, and streaming LLM synthesis."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncGenerator, Dict, List, Optional, Tuple

from apexsearch.chunker import chunk_documents
from apexsearch.config import settings
from apexsearch.crawler import crawl_urls_parallel
from apexsearch.knowledge_base import LocalKnowledgeBase
from apexsearch.llm import (
    build_extractive_answer,
    complete_text,
    extract_json_list,
    resolve_provider_and_model,
    stream_chat,
)
from apexsearch.models import (
    CrawledDocument,
    RankedChunk,
    SearchEvent,
    SearchRequest,
    SourceCitation,
)
from apexsearch.retrieval import HybridRetriever, model_manager
from apexsearch.search_providers import meta_search

logger = logging.getLogger(__name__)

_SYNTHESIS_SYSTEM = """You are ApexSearch, a rigorous deep-research AI search engine.
Answer the user's question thoroughly using ONLY the provided numbered evidence sources.

Rules:
1. Cite facts inline using bracketed numbers like [1] or [2][5] immediately after the claim they support.
2. Never invent citations, URLs, numbers, or facts not present in the evidence.
3. Synthesize across multiple sources: compare perspectives, highlight exact dates, benchmarks, specifications, and caveats.
4. Structure long answers cleanly with Markdown headings, bullet points, or comparison tables when helpful.
5. If evidence is incomplete or conflicting, state explicitly what is unknown or disputed."""


def _deterministic_subqueries(query: str, count: int) -> List[str]:
    q = query.strip()
    if count <= 1:
        return [q]
    candidates = [
        q,
        f"{q} overview technical details",
        f"{q} latest benchmarks 2025 2026",
        f"{q} pros cons comparison",
        f"{q} architecture implementation",
    ]
    return candidates[:count]


async def _plan_subqueries(
    query: str,
    count: int,
    provider: Optional[str],
    model: Optional[str],
) -> List[str]:
    if count <= 1:
        return [query.strip()]

    prompt = (
        f"Break this search query into {count} distinct, focused web search queries "
        f"to gather comprehensive facts, primary sources, and technical details.\n"
        f"Return ONLY a JSON array of strings.\n\nQuery: {query}"
    )
    raw = await complete_text(
        prompt=prompt,
        system_prompt="You are a search query planner. Output valid JSON array of search query strings only.",
        provider_override=provider,
        model_override=model,
        fast=True,
        temperature=0.1,
    )
    planned = extract_json_list(raw, [])
    if not planned:
        return _deterministic_subqueries(query, count)

    # Always keep the original query first, deduplicated
    seen = {query.strip().lower()}
    final = [query.strip()]
    for item in planned:
        if item.lower() not in seen and len(final) < count:
            seen.add(item.lower())
            final.append(item)
    return final


async def _analyze_evidence_gaps(
    query: str,
    top_chunks: List[RankedChunk],
    provider: Optional[str],
    model: Optional[str],
) -> List[str]:
    """Inspect round-1 evidence and generate follow-up queries for missing details."""
    summary = "\n".join(
        f"- [{i+1}] {rc.chunk.doc_title}: {rc.chunk.text[:260]}"
        for i, rc in enumerate(top_chunks[:8])
    )
    prompt = (
        f"Original question: {query}\n\n"
        f"Evidence gathered so far:\n{summary}\n\n"
        "Identify 2 specific follow-up search queries to verify claims, fill missing numbers/dates, "
        "or check primary documentation. If the evidence is already complete, return [].\n"
        "Return ONLY a JSON array of strings."
    )
    raw = await complete_text(
        prompt=prompt,
        system_prompt="Return ONLY a JSON array of 0 to 2 follow-up search strings.",
        provider_override=provider,
        model_override=model,
        fast=True,
        temperature=0.1,
    )
    return extract_json_list(raw, [])[:2]


async def _suggest_followups(
    query: str,
    answer_preview: str,
    provider: Optional[str],
    model: Optional[str],
) -> List[str]:
    prompt = (
        f"User question: {query}\n"
        f"Answer excerpt: {answer_preview[:900]}\n\n"
        "Suggest 3 concise, high-value follow-up questions the user might ask next. "
        "Return ONLY a JSON array of 3 strings."
    )
    raw = await complete_text(
        prompt=prompt,
        system_prompt="Output ONLY a JSON array of 3 concise follow-up question strings.",
        provider_override=provider,
        model_override=model,
        fast=True,
        temperature=0.3,
    )
    parsed = extract_json_list(raw, [])
    if parsed:
        return parsed[:3]
    return [
        f"What are the main limitations or trade-offs of {query}?",
        f"How does {query} compare to top alternatives?",
        f"Show concrete implementation steps or benchmarks for {query}.",
    ]


def _build_citations_and_prompt(
    query: str, ranked: List[RankedChunk]
) -> Tuple[List[SourceCitation], List[Tuple[int, str]], str]:
    """Assign [1]..[N] citation indices per unique source URL and format LLM context."""
    url_to_index: Dict[str, int] = {}
    citations: List[SourceCitation] = []
    passages: List[Tuple[int, str]] = []
    evidence_blocks: List[str] = []

    for rc in ranked:
        url = rc.chunk.doc_url
        if url not in url_to_index:
            idx = len(citations) + 1
            url_to_index[url] = idx
            citations.append(
                SourceCitation(
                    index=idx,
                    title=rc.chunk.doc_title,
                    url=url,
                    domain=rc.chunk.domain,
                    source_type=rc.chunk.source_type,
                    snippet=rc.chunk.text[:260] + ("..." if len(rc.chunk.text) > 260 else ""),
                    relevance_score=round(rc.rerank_score, 4),
                )
            )
        idx = url_to_index[url]
        passages.append((idx, rc.chunk.text))
        evidence_blocks.append(
            f"Source [{idx}] | Title: {rc.chunk.doc_title} | URL: {url}\n{rc.chunk.text}"
        )

    context = "\n\n---\n\n".join(evidence_blocks)
    user_prompt = (
        f"Question: {query}\n\n"
        f"Retrieved & GPU-Reranked Evidence ({len(citations)} unique sources, {len(ranked)} passages):\n\n"
        f"{context}\n\n"
        "Write a comprehensive, deeply informative answer with inline citations [1], [2], etc."
    )
    return citations, passages, user_prompt


async def run_search_stream(request: SearchRequest) -> AsyncGenerator[SearchEvent, None]:
    """Execute the full AI search pipeline and yield structured real-time events."""
    t_start = time.perf_counter()
    profile = settings.profile
    retriever = HybridRetriever(model_manager)
    kb = LocalKnowledgeBase()

    provider, active_model = await resolve_provider_and_model(
        request.provider, request.model, fast=(request.mode == "fast")
    )

    try:
        # 1. Subquery Planning
        subquery_count = {
            "fast": profile.subqueries_fast,
            "balanced": profile.subqueries_balanced,
            "deep": profile.subqueries_deep,
        }[request.mode]

        yield SearchEvent(
            type="status",
            data={"stage": "planning", "message": f"Planning {subquery_count} parallel search angles ({provider}:{active_model})..."},
        )
        subqueries = await _plan_subqueries(request.query, subquery_count, provider, active_model)
        yield SearchEvent(type="subqueries", data=subqueries)

        crawled_docs: List[CrawledDocument] = []
        web_chunks = []

        # 2. Web Meta-Search + High-Concurrency Crawl
        if request.scope in {"hybrid", "web"}:
            yield SearchEvent(
                type="status",
                data={"stage": "searching", "message": f"Querying web engines across {len(subqueries)} sub-queries..."},
            )
            raw_results = await meta_search(
                subqueries,
                results_per_query=profile.results_per_query,
                include_specialty_engines=(request.mode != "fast"),
            )

            crawl_cap = {
                "fast": min(10, profile.max_crawl_pages),
                "balanced": min(18, profile.max_crawl_pages),
                "deep": profile.max_crawl_pages,
            }[request.mode]

            yield SearchEvent(
                type="status",
                data={
                    "stage": "crawling",
                    "message": f"Crawling up to {min(len(raw_results), crawl_cap)} pages concurrently ({profile.max_concurrent_fetches} sockets, {profile.cpu_workers} CPU workers)...",
                },
            )
            crawled_docs = await crawl_urls_parallel(raw_results, max_pages=crawl_cap)

        # 3. Chunking + Hybrid BM25 + GPU BGE Dense + Cross-Encoder Reranking
        yield SearchEvent(
            type="status",
            data={
                "stage": "reranking",
                "message": f"Running BM25 + {settings.embedding_model} + {settings.reranker_model}...",
            },
        )

        if crawled_docs:
            web_chunks = await asyncio.to_thread(
                chunk_documents,
                crawled_docs,
                profile.chunk_tokens,
                profile.chunk_overlap_tokens,
            )

        local_ranked: List[RankedChunk] = []
        if request.scope in {"hybrid", "local"}:
            local_ranked = await asyncio.to_thread(
                kb.query, request.query, max(4, profile.final_context_chunks // 2), True
            )

        merged_chunks = list(web_chunks) + [r.chunk for r in local_ranked]

        top_k = {
            "fast": max(6, profile.final_context_chunks // 2),
            "balanced": profile.final_context_chunks - 2,
            "deep": profile.final_context_chunks,
        }[request.mode]

        ranked = await asyncio.to_thread(
            retriever.retrieve_and_rerank,
            request.query,
            merged_chunks,
            top_k,
            profile.rerank_pool_size,
            True,
        )

        # 4. Agentic Deep Research Hop 2
        if request.mode == "deep" and request.scope in {"hybrid", "web"} and provider != "extractive":
            followup_queries = await _analyze_evidence_gaps(request.query, ranked, provider, active_model)
            if followup_queries:
                yield SearchEvent(
                    type="status",
                    data={
                        "stage": "deep_hop",
                        "message": f"Deep Research Hop 2: investigating gaps ({', '.join(followup_queries)})...",
                    },
                )
                hop2_results = await meta_search(
                    followup_queries,
                    results_per_query=max(6, profile.results_per_query - 2),
                    include_specialty_engines=True,
                )
                existing_urls = {d.url for d in crawled_docs}
                fresh_results = [r for r in hop2_results if r.url not in existing_urls]
                hop2_docs = await crawl_urls_parallel(fresh_results, max_pages=10)
                if hop2_docs:
                    crawled_docs.extend(hop2_docs)
                    hop2_chunks = await asyncio.to_thread(
                        chunk_documents,
                        hop2_docs,
                        profile.chunk_tokens,
                        profile.chunk_overlap_tokens,
                    )
                    merged_chunks.extend(hop2_chunks)
                    ranked = await asyncio.to_thread(
                        retriever.retrieve_and_rerank,
                        request.query,
                        merged_chunks,
                        top_k,
                        profile.rerank_pool_size + 12,
                        True,
                    )

        citations, passages, synthesis_prompt = _build_citations_and_prompt(request.query, ranked)
        yield SearchEvent(type="sources", data=[c.model_dump() for c in citations])

        elapsed_retrieval_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        yield SearchEvent(
            type="metrics",
            data={
                "documents_crawled": len(crawled_docs),
                "chunks_indexed": len(merged_chunks),
                "passages_selected": len(ranked),
                "retrieval_ms": elapsed_retrieval_ms,
                "provider": provider,
                "model": active_model,
                "embedding_device": model_manager.embed_device,
                "reranker_device": model_manager.rerank_device,
            },
        )

        # 5. Synthesis
        yield SearchEvent(
            type="status",
            data={"stage": "synthesizing", "message": f"Synthesizing cited answer with {provider}:{active_model}..."},
        )

        full_answer_parts: List[str] = []
        if provider == "extractive":
            answer = build_extractive_answer(request.query, citations, passages)
            full_answer_parts.append(answer)
            yield SearchEvent(type="token", data=answer)
        else:
            async for tok in stream_chat(
                prompt=synthesis_prompt,
                system_prompt=_SYNTHESIS_SYSTEM,
                provider_override=provider,
                model_override=active_model,
                fast=(request.mode == "fast"),
                temperature=0.2,
            ):
                full_answer_parts.append(tok)
                yield SearchEvent(type="token", data=tok)

        full_answer = "".join(full_answer_parts)
        followups = await _suggest_followups(request.query, full_answer, provider, active_model)
        yield SearchEvent(type="followups", data=followups)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        yield SearchEvent(type="done", data={"total_ms": total_ms})

    except Exception as exc:
        logger.exception("Search pipeline error")
        yield SearchEvent(type="error", data={"message": str(exc)})
