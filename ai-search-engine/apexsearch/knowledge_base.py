"""Persistent local knowledge base indexer (SQLite metadata + dense embeddings + BM25)."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np

from apexsearch.chunker import chunk_documents, normalize_whitespace
from apexsearch.config import settings
from apexsearch.crawler import extract_text_from_html, extract_text_from_pdf_bytes
from apexsearch.models import CrawledDocument, KBStats, RankedChunk, TextChunk
from apexsearch.retrieval import HybridRetriever, model_manager

logger = logging.getLogger(__name__)

_SUPPORTED_TEXT_EXTS = {
    ".txt", ".md", ".rst", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".json", ".yaml", ".yml", ".toml", ".csv", ".sql", ".sh", ".ps1",
}
_SUPPORTED_HTML_EXTS = {".html", ".htm"}


def _read_local_file(path: Path) -> Optional[CrawledDocument]:
    ext = path.suffix.lower()
    text = ""
    title = path.name

    try:
        if ext == ".pdf":
            text = extract_text_from_pdf_bytes(path.read_bytes())
        elif ext in _SUPPORTED_HTML_EXTS:
            title, text = extract_text_from_html(
                path.read_text(encoding="utf-8", errors="replace"), fallback_title=path.name
            )
        elif ext in _SUPPORTED_TEXT_EXTS:
            text = normalize_whitespace(path.read_text(encoding="utf-8", errors="replace"))
        else:
            return None
    except Exception as exc:
        logger.warning("Failed reading local file %s: %s", path, exc)
        return None

    if not text or len(text.split()) < 10:
        return None

    return CrawledDocument(
        url=path.resolve().as_uri(),
        title=title,
        text=text,
        domain="local-kb",
        source_type="local",
        word_count=len(text.split()),
    )


class LocalKnowledgeBase:
    """Manages persistent indexing and hybrid retrieval over local documents."""

    def __init__(self, data_dir: Path | None = None, kb_dir: Path | None = None) -> None:
        self.data_dir = (data_dir or settings.data_dir).resolve()
        self.kb_dir = (kb_dir or settings.knowledge_base_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.kb_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.data_dir / "kb_index.sqlite3"
        self.emb_path = self.data_dir / "kb_embeddings.npy"
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_chunks (
                    seq_id INTEGER PRIMARY KEY,
                    chunk_id TEXT NOT NULL,
                    doc_url TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    word_count INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )

    def reindex(self, compute_embeddings: bool = True) -> KBStats:
        """Scan knowledge_base_dir, chunk all documents, and persist embeddings."""
        docs: List[CrawledDocument] = []
        for path in sorted(self.kb_dir.rglob("*")):
            if path.is_file():
                doc = _read_local_file(path)
                if doc is not None:
                    docs.append(doc)

        profile = settings.profile
        chunks = chunk_documents(
            docs,
            target_words=profile.chunk_tokens,
            overlap_words=profile.chunk_overlap_tokens,
        )

        embeddings: Optional[np.ndarray] = None
        if compute_embeddings and chunks:
            try:
                embeddings = model_manager.encode_texts([c.text for c in chunks], is_query=False)
            except Exception as exc:
                logger.warning("Could not compute KB neural embeddings (%s); storing lexical index only.", exc)
                embeddings = None

        now_iso = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM kb_chunks")
            conn.executemany(
                """
                INSERT INTO kb_chunks (seq_id, chunk_id, doc_url, doc_title, chunk_index, text, word_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (i, c.chunk_id, c.doc_url, c.doc_title, c.chunk_index, c.text, c.word_count)
                    for i, c in enumerate(chunks)
                ],
            )
            conn.execute(
                "INSERT OR REPLACE INTO kb_meta (key, value) VALUES ('stats', ?)",
                (
                    json.dumps(
                        {
                            "documents_count": len(docs),
                            "chunks_count": len(chunks),
                            "last_indexed_at": now_iso,
                        }
                    ),
                ),
            )

        if embeddings is not None:
            np.save(self.emb_path, embeddings)
        elif self.emb_path.exists():
            self.emb_path.unlink()

        return KBStats(
            documents_count=len(docs),
            chunks_count=len(chunks),
            knowledge_base_dir=str(self.kb_dir),
            last_indexed_at=now_iso,
        )

    def stats(self) -> KBStats:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT value FROM kb_meta WHERE key = 'stats'").fetchone()
        if not row:
            return KBStats(
                documents_count=0,
                chunks_count=0,
                knowledge_base_dir=str(self.kb_dir),
                last_indexed_at=None,
            )
        payload = json.loads(row[0])
        return KBStats(
            documents_count=payload.get("documents_count", 0),
            chunks_count=payload.get("chunks_count", 0),
            knowledge_base_dir=str(self.kb_dir),
            last_indexed_at=payload.get("last_indexed_at"),
        )

    def load_chunks_and_embeddings(self) -> tuple[List[TextChunk], Optional[np.ndarray]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT chunk_id, doc_url, doc_title, chunk_index, text, word_count FROM kb_chunks ORDER BY seq_id ASC"
            ).fetchall()

        chunks = [
            TextChunk(
                chunk_id=r[0],
                doc_url=r[1],
                doc_title=r[2],
                domain="local-kb",
                source_type="local",
                chunk_index=r[3],
                text=r[4],
                word_count=r[5],
            )
            for r in rows
        ]
        embeddings = None
        if chunks and self.emb_path.exists():
            loaded = np.load(self.emb_path)
            if len(loaded) == len(chunks):
                embeddings = loaded
        return chunks, embeddings

    def query(self, query: str, top_k: int = 6, use_neural: bool = True) -> List[RankedChunk]:
        chunks, embeddings = self.load_chunks_and_embeddings()
        if not chunks:
            return []
        retriever = HybridRetriever()
        return retriever.retrieve_and_rerank(
            query=query,
            chunks=chunks,
            top_k=top_k,
            rerank_pool_size=min(len(chunks), max(12, top_k * 3)),
            use_neural=use_neural,
            precomputed_embeddings=embeddings,
        )
