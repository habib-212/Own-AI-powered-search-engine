"""Pydantic data models for search requests, documents, chunks, citations, and telemetry."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["fast", "balanced", "deep"] = "deep"
    scope: Literal["hybrid", "web", "local"] = "hybrid"
    provider: Optional[str] = None
    model: Optional[str] = None


class SearchResultRaw(BaseModel):
    title: str
    url: str
    snippet: str = ""
    provider: str = "web"
    score_hint: float = 0.0


class CrawledDocument(BaseModel):
    url: str
    title: str
    text: str
    domain: str = ""
    source_type: Literal["web", "local"] = "web"
    word_count: int = 0
    fetch_ms: float = 0.0


class TextChunk(BaseModel):
    chunk_id: str
    doc_url: str
    doc_title: str
    domain: str
    source_type: Literal["web", "local"] = "web"
    chunk_index: int
    text: str
    word_count: int


class RankedChunk(BaseModel):
    chunk: TextChunk
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class SourceCitation(BaseModel):
    index: int
    title: str
    url: str
    domain: str
    source_type: Literal["web", "local"] = "web"
    snippet: str
    relevance_score: float


class SearchEvent(BaseModel):
    type: Literal[
        "status",
        "subqueries",
        "sources",
        "metrics",
        "token",
        "followups",
        "done",
        "error",
    ]
    data: Any


class HardwareStatus(BaseModel):
    cpu_cores: int
    cpu_percent: float
    ram_total_gb: float
    ram_used_gb: float
    ram_percent: float
    cuda_available: bool
    gpu_name: Optional[str] = None
    vram_total_mb: Optional[float] = None
    vram_used_mb: Optional[float] = None
    gpu_util_percent: Optional[float] = None
    gpu_temp_c: Optional[float] = None
    embedding_device: str = "unloaded"
    reranker_device: str = "unloaded"
    active_llm: str = ""


class KBStats(BaseModel):
    documents_count: int
    chunks_count: int
    knowledge_base_dir: str
    last_indexed_at: Optional[str] = None
