"""Configuration and hardware-scaled resource profiles for ApexSearch."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

ResourceProfileName = Literal["balanced", "max", "ultra"]
SearchMode = Literal["fast", "balanced", "deep"]
SourceScope = Literal["hybrid", "web", "local"]


@dataclass(frozen=True)
class ProfileTuning:
    """Concurrency, batching, and retrieval depth parameters for a resource profile."""

    max_concurrent_fetches: int
    cpu_workers: int
    embed_batch_size: int
    rerank_batch_size: int
    subqueries_fast: int
    subqueries_balanced: int
    subqueries_deep: int
    results_per_query: int
    max_crawl_pages: int
    rerank_pool_size: int
    final_context_chunks: int
    deep_research_hops: int
    crawl_timeout_s: float
    chunk_tokens: int
    chunk_overlap_tokens: int


def _detect_cpu_count() -> int:
    return max(2, os.cpu_count() or 4)


def build_profile(name: str) -> ProfileTuning:
    """Create a hardware-aware tuning profile based on host CPU cores."""
    cores = _detect_cpu_count()
    normalized = name.lower().strip()
    if normalized == "balanced":
        return ProfileTuning(
            max_concurrent_fetches=12,
            cpu_workers=max(2, cores // 2),
            embed_batch_size=32,
            rerank_batch_size=16,
            subqueries_fast=1,
            subqueries_balanced=3,
            subqueries_deep=4,
            results_per_query=8,
            max_crawl_pages=14,
            rerank_pool_size=28,
            final_context_chunks=8,
            deep_research_hops=2,
            crawl_timeout_s=10.0,
            chunk_tokens=320,
            chunk_overlap_tokens=64,
        )
    if normalized == "ultra":
        return ProfileTuning(
            max_concurrent_fetches=36,
            cpu_workers=cores,
            embed_batch_size=64,
            rerank_batch_size=32,
            subqueries_fast=2,
            subqueries_balanced=4,
            subqueries_deep=6,
            results_per_query=12,
            max_crawl_pages=36,
            rerank_pool_size=60,
            final_context_chunks=14,
            deep_research_hops=3,
            crawl_timeout_s=14.0,
            chunk_tokens=360,
            chunk_overlap_tokens=72,
        )
    # Default: "max" — aggressively uses all CPU cores + 4GB GTX 1650 safely
    return ProfileTuning(
        max_concurrent_fetches=24,
        cpu_workers=cores,
        embed_batch_size=64,
        rerank_batch_size=24,
        subqueries_fast=1,
        subqueries_balanced=3,
        subqueries_deep=5,
        results_per_query=10,
        max_crawl_pages=24,
        rerank_pool_size=45,
        final_context_chunks=12,
        deep_research_hops=2,
        crawl_timeout_s=12.0,
        chunk_tokens=340,
        chunk_overlap_tokens=64,
    )


@dataclass
class Settings:
    """Central runtime configuration loaded from environment variables."""

    resource_profile: str = os.getenv("RESOURCE_PROFILE", "max")
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "auto")
    reranker_device: str = os.getenv("RERANKER_DEVICE", "auto")
    use_fp16: bool = os.getenv("USE_FP16", "true").lower() in {"1", "true", "yes"}

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

    llm_provider: str = os.getenv("LLM_PROVIDER", "auto")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
    gemini_fast_model: str = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1")
    openai_fast_model: str = os.getenv("OPENAI_FAST_MODEL", "gpt-4.1-mini")

    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
    anthropic_fast_model: str = os.getenv("ANTHROPIC_FAST_MODEL", "claude-haiku-4-5")

    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-r1")
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")
    brave_api_key: str = os.getenv("BRAVE_API_KEY", "")
    serper_api_key: str = os.getenv("SERPER_API_KEY", "")
    searxng_url: str = os.getenv("SEARXNG_URL", "")

    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8000"))
    data_dir: Path = Path(os.getenv("DATA_DIR", "./data"))
    knowledge_base_dir: Path = Path(os.getenv("KNOWLEDGE_BASE_DIR", "./knowledge_base"))

    @property
    def profile(self) -> ProfileTuning:
        return build_profile(self.resource_profile)


settings = Settings()
