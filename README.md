[README.md](https://github.com/user-attachments/files/35987511/README.md)
# ApexSearch — Local GPU + Frontier AI Deep Search Engine

ApexSearch is a resource-maximizing AI-powered search engine built to push your local hardware (NVIDIA CUDA GPU + multi-core CPU + RAM) alongside frontier LLMs.

## Architecture Overview

1. **Query Planning & Multi-Hop Research (`apexsearch/engine.py`)**:
   - Breaks complex questions into 3–6 parallel search angles.
   - In **Deep Research** mode, runs a 2nd hop after analyzing gaps in initial evidence.
2. **Parallel Meta-Search (`apexsearch/search_providers.py`)**:
   - Fans out across DuckDuckGo, Wikipedia, arXiv, and Hacker News (plus optional Tavily, Brave, Serper, or SearXNG).
3. **High-Concurrency Async Crawler (`apexsearch/crawler.py`)**:
   - HTTP/2 parallel fetching (24–36 concurrent sockets) + multi-core HTML/PDF extraction (`trafilatura`, `BeautifulSoup4`, `pdfplumber`).
4. **Hybrid GPU + CPU Neural Retrieval (`apexsearch/retrieval.py`)**:
   - **Sparse**: `FastBM25` lexical scoring.
   - **Dense**: CUDA FP16 `BAAI/bge-large-en-v1.5` (or `BAAI/bge-m3`) embeddings + `FAISS` exact inner-product search.
   - **Fusion + Rerank**: Weighted Reciprocal Rank Fusion (`RRF`) followed by CUDA FP16 Cross-Encoder reranking (`BAAI/bge-reranker-v2-m3`).
   - Automatic VRAM guard prevents CUDA OOM on 4 GB VRAM GPUs (`GTX 1650`).
5. **Best Model Synthesis (`apexsearch/llm.py`)**:
   - Supports **Google Gemini** (`gemini-2.5-pro` / `gemini-2.5-flash`), **Anthropic Claude** (`claude-sonnet-4-5`), **OpenAI** (`gpt-4.1`), **OpenRouter** (`deepseek/deepseek-r1`), **Local Ollama** (`qwen2.5:7b`), or **Local Extractive Mode** (zero API keys required).
6. **Local Knowledge Base (`apexsearch/knowledge_base.py`)**:
   - Index PDFs, Markdown, text, and code files from `knowledge_base/` and search them alongside the live web.

## Hardware Target & Resource Profiles

Configured via `RESOURCE_PROFILE` in `.env`:
- `balanced`: Moderate concurrency & batching.
- `max` *(default)*: Uses all CPU logical cores (`8` threads), 24 concurrent HTTP/2 sockets, FP16 CUDA batching (`batch_size=64`) tuned for 4 GB VRAM + 16 GB RAM.
- `ultra`: 36 concurrent HTTP/2 sockets, 6 sub-queries, 36 crawled pages, 60-passage rerank pool.

## Quick Start (Windows PowerShell)

```powershell
cd C:\Users\ASUS\ai-search-engine
.\setup.ps1
.\run.ps1
```

Open **http://127.0.0.1:8000** in your browser.

## Optional: Use Frontier Cloud Models or Local Ollama

Edit `.env` and set any key you have:
- `GEMINI_API_KEY=...` (recommended: `gemini-2.5-pro`)
- `ANTHROPIC_API_KEY=...` (`claude-sonnet-4-5`)
- `OPENAI_API_KEY=...` (`gpt-4.1`)
- `OPENROUTER_API_KEY=...` (`deepseek/deepseek-r1`)

Or run **100% locally with Ollama** (`winget install Ollama.Ollama`):
```powershell
ollama pull qwen2.5:7b
```
ApexSearch auto-detects Ollama at `http://localhost:11434`.

## CLI Usage

```powershell
.\.venv\Scripts\python.exe -m apexsearch search "Compare CUDA flash attention vs standard attention" --mode deep
.\.venv\Scripts\python.exe -m apexsearch index
.\.venv\Scripts\python.exe -m apexsearch hardware
```
