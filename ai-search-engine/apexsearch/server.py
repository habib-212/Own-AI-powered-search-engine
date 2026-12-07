"""FastAPI web server with SSE search streaming, hardware telemetry, and knowledge base endpoints."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from apexsearch.config import settings
from apexsearch.engine import run_search_stream
from apexsearch.hardware import get_hardware_status
from apexsearch.knowledge_base import LocalKnowledgeBase
from apexsearch.llm import list_ollama_models, resolve_provider_and_model
from apexsearch.models import SearchRequest
from apexsearch.retrieval import model_manager

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="ApexSearch AI Engine", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return {"status": "ApexSearch API running", "docs": "/docs"}
    return FileResponse(index_path)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="14" fill="#0b0f17"/>'
        '<circle cx="28" cy="28" r="14" fill="none" stroke="#22d3ee" stroke-width="5"/>'
        '<line x1="39" y1="39" x2="52" y2="52" stroke="#4f8cff" stroke-width="6" stroke-linecap="round"/>'
        '</svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.post("/api/search/stream")
async def search_stream(req: SearchRequest):
    async def event_generator() -> AsyncGenerator[str, None]:
        async for ev in run_search_stream(req):
            payload = json.dumps(ev.model_dump(), ensure_ascii=False)
            yield f"data: {payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/search")
async def search_sync(req: SearchRequest):
    answer_chunks = []
    sources = []
    subqueries = []
    metrics = {}
    followups = []
    error = None

    async for ev in run_search_stream(req):
        if ev.type == "token":
            answer_chunks.append(ev.data)
        elif ev.type == "sources":
            sources = ev.data
        elif ev.type == "subqueries":
            subqueries = ev.data
        elif ev.type == "metrics":
            metrics = ev.data
        elif ev.type == "followups":
            followups = ev.data
        elif ev.type == "error":
            error = ev.data

    if error:
        raise HTTPException(status_code=500, detail=error.get("message", "Search failed"))

    return {
        "query": req.query,
        "answer": "".join(answer_chunks),
        "sources": sources,
        "subqueries": subqueries,
        "metrics": metrics,
        "followups": followups,
    }


@app.get("/api/hardware")
async def hardware_status():
    provider, model = await resolve_provider_and_model()
    return get_hardware_status(
        active_llm=f"{provider}:{model}",
        embedding_device=model_manager.embed_device,
        reranker_device=model_manager.rerank_device,
    )


@app.get("/api/providers")
async def provider_status():
    active_provider, active_model = await resolve_provider_and_model()
    ollama_models = await list_ollama_models()
    return {
        "active_provider": active_provider,
        "active_model": active_model,
        "resource_profile": settings.resource_profile,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "configured": {
            "gemini": bool(settings.gemini_api_key),
            "openai": bool(settings.openai_api_key),
            "anthropic": bool(settings.anthropic_api_key),
            "openrouter": bool(settings.openrouter_api_key),
            "ollama": len(ollama_models) > 0,
            "extractive": True,
        },
        "ollama_models": ollama_models,
        "search_apis": {
            "duckduckgo": True,
            "wikipedia": True,
            "arxiv": True,
            "hackernews": True,
            "tavily": bool(settings.tavily_api_key),
            "brave": bool(settings.brave_api_key),
            "serper": bool(settings.serper_api_key),
            "searxng": bool(settings.searxng_url),
        },
    }


@app.get("/api/kb/stats")
async def kb_stats():
    return LocalKnowledgeBase().stats()


@app.post("/api/kb/reindex")
async def kb_reindex():
    return LocalKnowledgeBase().reindex(compute_embeddings=True)


@app.post("/api/kb/upload")
async def kb_upload(file: UploadFile = File(...)):
    kb = LocalKnowledgeBase()
    safe_name = Path(file.filename or "upload.txt").name
    dest = kb.kb_dir / safe_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    stats = kb.reindex(compute_embeddings=True)
    return {"uploaded": safe_name, "stats": stats.model_dump()}
