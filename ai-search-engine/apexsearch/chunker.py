"""Sentence- and paragraph-aware overlapping text chunker."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, List

from apexsearch.models import CrawledDocument, TextChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """Collapse excessive whitespace while preserving readable paragraph breaks."""
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def split_into_sentences(text: str) -> List[str]:
    """Split text on sentence endings or paragraph breaks."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts


def _hard_split_long_unit(unit: str, max_words: int) -> List[str]:
    words = unit.split()
    if len(words) <= max_words:
        return [unit]
    return [
        " ".join(words[i : i + max_words])
        for i in range(0, len(words), max_words)
    ]


def chunk_document(
    doc: CrawledDocument,
    target_words: int = 240,
    overlap_words: int = 48,
    min_words: int = 25,
) -> List[TextChunk]:
    """Split a CrawledDocument into overlapping semantic chunks."""
    raw_units = split_into_sentences(doc.text)
    if not raw_units:
        return []

    units: List[str] = []
    for unit in raw_units:
        units.extend(_hard_split_long_unit(unit, target_words))

    chunks: List[TextChunk] = []
    current_units: List[str] = []
    current_words = 0

    def _emit_chunk(unit_list: List[str], idx: int) -> TextChunk:
        chunk_text = " ".join(unit_list).strip()
        digest = hashlib.sha1(f"{doc.url}:{idx}:{chunk_text[:80]}".encode("utf-8")).hexdigest()[:12]
        return TextChunk(
            chunk_id=f"{digest}_{idx}",
            doc_url=doc.url,
            doc_title=doc.title,
            domain=doc.domain,
            source_type=doc.source_type,
            chunk_index=idx,
            text=chunk_text,
            word_count=len(chunk_text.split()),
        )

    for unit in units:
        u_words = len(unit.split())
        if current_words + u_words > target_words and current_units:
            chunks.append(_emit_chunk(current_units, len(chunks)))
            # Keep trailing sentences up to overlap_words for context continuity
            overlap_buf: List[str] = []
            overlap_count = 0
            for prev in reversed(current_units):
                p_words = len(prev.split())
                if overlap_count + p_words > overlap_words and overlap_buf:
                    break
                overlap_buf.insert(0, prev)
                overlap_count += p_words
            current_units = overlap_buf
            current_words = overlap_count

        current_units.append(unit)
        current_words += u_words

    if current_units:
        tail_words = sum(len(u.split()) for u in current_units)
        if tail_words >= min_words or not chunks:
            chunks.append(_emit_chunk(current_units, len(chunks)))
        elif chunks:
            # Merge tiny trailing fragment into previous chunk
            prev = chunks[-1]
            merged = f"{prev.text} {' '.join(current_units)}".strip()
            chunks[-1] = prev.model_copy(
                update={"text": merged, "word_count": len(merged.split())}
            )

    return chunks


def chunk_documents(
    docs: Iterable[CrawledDocument],
    target_words: int = 240,
    overlap_words: int = 48,
) -> List[TextChunk]:
    """Chunk a collection of documents."""
    all_chunks: List[TextChunk] = []
    for doc in docs:
        all_chunks.extend(
            chunk_document(doc, target_words=target_words, overlap_words=overlap_words)
        )
    return all_chunks
