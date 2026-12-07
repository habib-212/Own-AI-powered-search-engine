"""CLI entrypoint for ApexSearch (`serve`, `search`, `index`, `hardware`)."""

from __future__ import annotations

import argparse
import asyncio
import sys

import uvicorn
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from apexsearch.config import settings
from apexsearch.engine import run_search_stream
from apexsearch.hardware import get_hardware_status
from apexsearch.knowledge_base import LocalKnowledgeBase
from apexsearch.models import SearchRequest

console = Console()


async def _run_cli_search(query: str, mode: str, scope: str, provider: str | None) -> None:
    req = SearchRequest(query=query, mode=mode, scope=scope, provider=provider)
    answer_parts: list[str] = []
    sources = []
    metrics = {}

    console.print(Panel.fit(f"[bold cyan]ApexSearch[/bold cyan] • Mode: [yellow]{mode}[/yellow] • Scope: [green]{scope}[/green]"))

    with Live(Markdown(""), refresh_per_second=10, console=console) as live:
        async for ev in run_search_stream(req):
            if ev.type == "status":
                live.console.print(f"[dim]→ {ev.data.get('message', '')}[/dim]")
            elif ev.type == "subqueries":
                live.console.print(f"[blue]Sub-queries:[/blue] {', '.join(ev.data)}")
            elif ev.type == "sources":
                sources = ev.data
            elif ev.type == "metrics":
                metrics = ev.data
            elif ev.type == "token":
                answer_parts.append(ev.data)
                live.update(Markdown("".join(answer_parts)))
            elif ev.type == "followups":
                console.print("\n[bold magenta]Suggested Follow-ups:[/bold magenta]")
                for item in ev.data:
                    console.print(f"  • {item}")
            elif ev.type == "error":
                console.print(f"[bold red]Error:[/bold red] {ev.data.get('message')}")

    if sources:
        table = Table(title="Cited Sources", show_lines=False)
        table.add_column("#", style="cyan", width=4)
        table.add_column("Title", style="white")
        table.add_column("Domain", style="green")
        table.add_column("Rerank", style="yellow", justify="right")
        for s in sources:
            table.add_row(str(s["index"]), s["title"][:60], s["domain"], str(s["relevance_score"]))
        console.print(table)

    if metrics:
        console.print(
            f"[dim]Crawled {metrics.get('documents_crawled', 0)} docs | "
            f"{metrics.get('chunks_indexed', 0)} chunks | "
            f"Embed: {metrics.get('embedding_device')} | Rerank: {metrics.get('reranker_device')} | "
            f"LLM: {metrics.get('provider')}:{metrics.get('model')}[/dim]"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="apexsearch", description="ApexSearch AI Search Engine")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the FastAPI web UI and API server")
    serve_p.add_argument("--host", default=settings.host)
    serve_p.add_argument("--port", type=int, default=settings.port)

    search_p = sub.add_parser("search", help="Run a search query in the terminal")
    search_p.add_argument("query", help="Search question")
    search_p.add_argument("--mode", choices=["fast", "balanced", "deep"], default="deep")
    search_p.add_argument("--scope", choices=["hybrid", "web", "local"], default="hybrid")
    search_p.add_argument("--provider", default=None)

    sub.add_parser("index", help="Re-index files in knowledge_base/")
    sub.add_parser("hardware", help="Inspect CPU, RAM, and CUDA GPU availability")

    args = parser.parse_args(argv)

    if args.command == "serve":
        uvicorn.run("apexsearch.server:app", host=args.host, port=args.port, reload=False)
    elif args.command == "search":
        asyncio.run(_run_cli_search(args.query, args.mode, args.scope, args.provider))
    elif args.command == "index":
        stats = LocalKnowledgeBase().reindex(compute_embeddings=True)
        console.print(f"[green]Indexed {stats.documents_count} documents ({stats.chunks_count} chunks) from {stats.knowledge_base_dir}[/green]")
    elif args.command == "hardware":
        hw = get_hardware_status()
        console.print_json(hw.model_dump_json(indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
