"""Multi-provider LLM router supporting Gemini, Anthropic, OpenAI, OpenRouter, Ollama, and Extractive fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import AsyncGenerator, Dict, List, Optional, Tuple

import httpx

from apexsearch.config import settings
from apexsearch.models import SourceCitation

logger = logging.getLogger(__name__)


async def is_ollama_available() -> bool:
    """Check quickly whether a local Ollama server is reachable."""
    try:
        async with httpx.AsyncClient(timeout=1.2) as client:
            resp = await client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
            return resp.status_code == 200
    except Exception:
        return False


async def list_ollama_models() -> List[str]:
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
            if resp.status_code == 200:
                return [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
    except Exception:
        pass
    return []


async def resolve_provider_and_model(
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    fast: bool = False,
) -> Tuple[str, str]:
    """Select the best available LLM provider and model."""
    req = (provider_override or settings.llm_provider or "auto").lower().strip()

    if req == "auto":
        if settings.gemini_api_key:
            req = "gemini"
        elif settings.anthropic_api_key:
            req = "anthropic"
        elif settings.openai_api_key:
            req = "openai"
        elif settings.openrouter_api_key:
            req = "openrouter"
        elif await is_ollama_available():
            req = "ollama"
        else:
            req = "extractive"

    if model_override:
        return req, model_override

    if req == "gemini":
        return "gemini", (settings.gemini_fast_model if fast else settings.gemini_model)
    if req == "anthropic":
        return "anthropic", (settings.anthropic_fast_model if fast else settings.anthropic_model)
    if req == "openai":
        return "openai", (settings.openai_fast_model if fast else settings.openai_model)
    if req == "openrouter":
        return "openrouter", settings.openrouter_model
    if req == "ollama":
        models = await list_ollama_models()
        if models and settings.ollama_model not in models:
            return "ollama", models[0]
        return "ollama", settings.ollama_model
    return "extractive", "local-rerank-synthesizer"


async def complete_text(
    prompt: str,
    system_prompt: str = "",
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    fast: bool = True,
    temperature: float = 0.2,
) -> str:
    """Run a non-streaming completion for planning, gap analysis, or followups."""
    provider, model = await resolve_provider_and_model(provider_override, model_override, fast=fast)
    if provider == "extractive":
        return ""

    chunks: List[str] = []
    async for tok in stream_chat(
        prompt=prompt,
        system_prompt=system_prompt,
        provider_override=provider,
        model_override=model,
        fast=fast,
        temperature=temperature,
    ):
        chunks.append(tok)
    return "".join(chunks)


async def stream_chat(
    prompt: str,
    system_prompt: str = "",
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    fast: bool = False,
    temperature: float = 0.25,
) -> AsyncGenerator[str, None]:
    """Stream text tokens from the selected frontier cloud or local Ollama model."""
    provider, model = await resolve_provider_and_model(provider_override, model_override, fast=fast)

    if provider == "gemini":
        async for tok in _stream_gemini(prompt, system_prompt, model, temperature):
            yield tok
        return
    if provider == "openai":
        async for tok in _stream_openai_compat(
            prompt, system_prompt, model, temperature, api_key=settings.openai_api_key, base_url=None
        ):
            yield tok
        return
    if provider == "openrouter":
        async for tok in _stream_openai_compat(
            prompt,
            system_prompt,
            model,
            temperature,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        ):
            yield tok
        return
    if provider == "anthropic":
        async for tok in _stream_anthropic(prompt, system_prompt, model, temperature):
            yield tok
        return
    if provider == "ollama":
        async for tok in _stream_ollama(prompt, system_prompt, model, temperature):
            yield tok
        return


async def _stream_gemini(
    prompt: str, system_prompt: str, model: str, temperature: float
) -> AsyncGenerator[str, None]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    config = types.GenerateContentConfig(
        system_instruction=system_prompt or None,
        temperature=temperature,
    )

    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _worker() -> None:
        try:
            for chunk in client.models.generate_content_stream(
                model=model,
                contents=prompt,
                config=config,
            ):
                if getattr(chunk, "text", None):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk.text)
        except Exception as exc:
            logger.error("Gemini stream error: %s", exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    fut = asyncio.to_thread(_worker)
    task = asyncio.create_task(fut)
    while True:
        item = await queue.get()
        if item is None:
            break
        yield item
    await task


async def _stream_openai_compat(
    prompt: str,
    system_prompt: str,
    model: str,
    temperature: float,
    api_key: str,
    base_url: Optional[str],
) -> AsyncGenerator[str, None]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
    )
    async for event in stream:
        delta = event.choices[0].delta if event.choices else None
        if delta and delta.content:
            yield delta.content


async def _stream_anthropic(
    prompt: str, system_prompt: str, model: str, temperature: float
) -> AsyncGenerator[str, None]:
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    async with client.messages.stream(
        model=model,
        max_tokens=4096,
        temperature=temperature,
        system=system_prompt or "",
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        async for text in stream.text_stream:
            yield text


async def _stream_ollama(
    prompt: str, system_prompt: str, model: str, temperature: float
) -> AsyncGenerator[str, None]:
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream(
            "POST",
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": True,
                "options": {"temperature": temperature, "num_ctx": 8192},
            },
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                payload = json.loads(line)
                content = payload.get("message", {}).get("content", "")
                if content:
                    yield content
                if payload.get("done"):
                    break


def extract_json_list(raw: str, fallback: List[str]) -> List[str]:
    """Safely parse a JSON string array from an LLM response."""
    if not raw:
        return fallback
    match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not match:
        return fallback
    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, list):
            cleaned = [str(item).strip() for item in parsed if str(item).strip()]
            return cleaned or fallback
    except Exception:
        pass
    return fallback


def build_extractive_answer(query: str, citations: List[SourceCitation], passages: List[Tuple[int, str]]) -> str:
    """Zero-API-key fallback synthesizer built directly from GPU-reranked passages."""
    if not citations or not passages:
        return (
            f"No high-confidence sources were retrieved for **{query}**. "
            "Check your network connection or add local documents to `knowledge_base/`."
        )

    lines = [
        f"### Synthesized Research Brief: {query}",
        "",
        "> *Running in local extractive mode (no cloud LLM key or local Ollama server detected). "
        "Results below are selected and ranked by BM25 + BGE neural embeddings + Cross-Encoder reranking.*",
        "",
        "#### Top Evidence Findings",
        "",
    ]
    cit_map = {c.index: c for c in citations}
    for idx, text in passages[:8]:
        cit = cit_map.get(idx)
        title = cit.title if cit else f"Source {idx}"
        excerpt = text if len(text) <= 420 else text[:417].rsplit(" ", 1)[0] + "..."
        lines.append(f"- **{title}** [{idx}]: {excerpt}")
    lines.append("")
    lines.append("*Tip: Add a `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or start local Ollama (`qwen2.5:7b`) in `.env` for full conversational reasoning.*")
    return "\n".join(lines)
