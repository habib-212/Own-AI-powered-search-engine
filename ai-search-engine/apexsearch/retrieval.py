"""Hybrid retrieval engine: BM25 + GPU Dense Embeddings (FAISS) + RRF + Cross-Encoder Reranking."""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from apexsearch.config import settings
from apexsearch.hardware import free_cuda_cache, resolve_compute_device
from apexsearch.models import RankedChunk, TextChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
        "to", "was", "were", "will", "with", "what", "when", "where", "who",
        "how", "why", "which", "this", "these", "those", "or", "not",
    }
)


def tokenize_lexical(text: str) -> List[str]:
    """Fast regex tokenizer with light stopword removal for BM25."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    filtered = [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]
    return filtered if filtered else tokens


class FastBM25:
    """Zero-dependency, deterministic BM25 scorer."""

    def __init__(self, corpus_tokens: Sequence[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_freqs: List[Counter[str]] = []
        self.doc_lens: List[int] = []
        df: Counter[str] = Counter()

        for tokens in corpus_tokens:
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        self.avgdl = (sum(self.doc_lens) / self.corpus_size) if self.corpus_size else 1.0
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def get_scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float32)
        if not self.corpus_size or not query_tokens:
            return scores

        for idx, (tf_map, doc_len) in enumerate(zip(self.doc_freqs, self.doc_lens)):
            norm_len = self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
            total = 0.0
            for term in query_tokens:
                tf = tf_map.get(term, 0)
                if tf:
                    idf = self.idf.get(term, 0.0)
                    total += idf * (tf * (self.k1 + 1.0)) / (tf + norm_len)
            scores[idx] = total
        return scores


class NeuralModelManager:
    """Thread-safe lazy loader for GPU-accelerated Embedding & Cross-Encoder models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._embedder = None
        self._reranker = None
        self.embed_device: str = "unloaded"
        self.rerank_device: str = "unloaded"

    def get_embedder(self):
        with self._lock:
            if self._embedder is not None:
                return self._embedder

            from sentence_transformers import SentenceTransformer

            device = resolve_compute_device(settings.embedding_device, min_free_vram_mb=850)
            model_kwargs = {}
            if device == "cuda" and settings.use_fp16:
                import torch

                model_kwargs["torch_dtype"] = torch.float16

            logger.info("Loading embedding model %s on %s", settings.embedding_model, device)
            self._embedder = SentenceTransformer(
                settings.embedding_model,
                device=device,
                model_kwargs=model_kwargs or None,
                trust_remote_code=True,
            )
            self.embed_device = device
            return self._embedder

    def get_reranker(self):
        with self._lock:
            if self._reranker is not None:
                return self._reranker

            from sentence_transformers import CrossEncoder

            device = resolve_compute_device(settings.reranker_device, min_free_vram_mb=1100)
            automodel_args = {}
            if device == "cuda" and settings.use_fp16:
                import torch

                automodel_args["torch_dtype"] = torch.float16

            logger.info("Loading reranker model %s on %s", settings.reranker_model, device)
            try:
                self._reranker = CrossEncoder(
                    settings.reranker_model,
                    device=device,
                    max_length=512,
                    automodel_args=automodel_args or None,
                    trust_remote_code=True,
                )
            except TypeError:
                # Fallback if older sentence-transformers doesn't support automodel_args
                self._reranker = CrossEncoder(
                    settings.reranker_model,
                    device=device,
                    max_length=512,
                )
            self.rerank_device = device
            return self._reranker

    def encode_texts(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        embedder = self.get_embedder()
        prepared = list(texts)
        # BGE v1.5 models achieve optimal retrieval with the official query prefix
        if is_query and "bge-" in settings.embedding_model.lower() and "m3" not in settings.embedding_model.lower():
            prepared = [
                f"Represent this sentence for searching relevant passages: {t}"
                for t in prepared
            ]

        vecs = embedder.encode(
            prepared,
            batch_size=settings.profile.embed_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def rerank_pairs(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """Score (query, passage) pairs with the Cross-Encoder neural reranker."""
        if not passages:
            return np.zeros(0, dtype=np.float32)

        reranker = self.get_reranker()
        pairs = [(query, p) for p in passages]
        scores = reranker.predict(
            pairs,
            batch_size=settings.profile.rerank_batch_size,
            show_progress_bar=False,
        )
        free_cuda_cache()
        return np.asarray(scores, dtype=np.float32)


model_manager = NeuralModelManager()


def reciprocal_rank_fusion(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    k: int = 60,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> np.ndarray:
    """Combine dense and sparse rankings with weighted Reciprocal Rank Fusion."""
    n = len(dense_scores)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    dense_order = np.argsort(-dense_scores, kind="mergesort")
    bm25_order = np.argsort(-bm25_scores, kind="mergesort")

    dense_ranks = np.empty(n, dtype=np.float32)
    bm25_ranks = np.empty(n, dtype=np.float32)
    dense_ranks[dense_order] = np.arange(1, n + 1, dtype=np.float32)
    bm25_ranks[bm25_order] = np.arange(1, n + 1, dtype=np.float32)

    rrf = (dense_weight / (k + dense_ranks)) + (bm25_weight / (k + bm25_ranks))
    return rrf.astype(np.float32)


def _faiss_cosine_scores(doc_embeddings: np.ndarray, query_embedding: np.ndarray) -> np.ndarray:
    """Compute exact inner product (cosine on normalized vectors) via FAISS or numpy fallback."""
    if len(doc_embeddings) == 0:
        return np.zeros(0, dtype=np.float32)

    q = query_embedding.reshape(1, -1).astype(np.float32)
    docs = doc_embeddings.astype(np.float32)

    try:
        import faiss

        index = faiss.IndexFlatIP(docs.shape[1])
        index.add(docs)
        distances, indices = index.search(q, len(docs))
        scores = np.zeros(len(docs), dtype=np.float32)
        scores[indices[0]] = distances[0]
        return scores
    except ImportError:
        return (docs @ q.T).reshape(-1).astype(np.float32)


class HybridRetriever:
    """Runs BM25 + Dense Vector Search + RRF + Neural Cross-Encoder Reranking."""

    def __init__(self, manager: Optional[NeuralModelManager] = None) -> None:
        self.manager = manager or model_manager

    def retrieve_and_rerank(
        self,
        query: str,
        chunks: Sequence[TextChunk],
        top_k: int = 12,
        rerank_pool_size: int = 45,
        use_neural: bool = True,
        precomputed_embeddings: Optional[np.ndarray] = None,
    ) -> List[RankedChunk]:
        """Rank chunks using BM25 + Dense RRF, then refine top pool with Cross-Encoder."""
        if not chunks:
            return []

        tokenized_corpus = [tokenize_lexical(f"{c.doc_title} {c.text}") for c in chunks]
        bm25 = FastBM25(tokenized_corpus)
        bm25_scores = bm25.get_scores(tokenize_lexical(query))

        if use_neural:
            try:
                doc_vecs = (
                    precomputed_embeddings
                    if precomputed_embeddings is not None
                    else self.manager.encode_texts([c.text for c in chunks], is_query=False)
                )
                query_vec = self.manager.encode_texts([query], is_query=True)[0]
                dense_scores = _faiss_cosine_scores(doc_vecs, query_vec)
            except Exception as exc:
                logger.warning("Dense embedding unavailable (%s); falling back to BM25 only.", exc)
                dense_scores = np.zeros(len(chunks), dtype=np.float32)
        else:
            dense_scores = np.zeros(len(chunks), dtype=np.float32)

        rrf_scores = reciprocal_rank_fusion(
            dense_scores=dense_scores,
            bm25_scores=bm25_scores,
            dense_weight=0.62 if np.any(dense_scores) else 0.0,
            bm25_weight=0.38 if np.any(dense_scores) else 1.0,
        )

        pool_limit = min(len(chunks), max(top_k, rerank_pool_size))
        pool_indices = np.argsort(-rrf_scores, kind="mergesort")[:pool_limit]

        pool_chunks = [chunks[int(i)] for i in pool_indices]
        if use_neural:
            try:
                rerank_scores = self.manager.rerank_pairs(
                    query, [f"{c.doc_title}\n{c.text}" for c in pool_chunks]
                )
            except Exception as exc:
                logger.warning("Cross-encoder reranker unavailable (%s); using RRF scores.", exc)
                rerank_scores = np.array([rrf_scores[int(i)] for i in pool_indices], dtype=np.float32)
        else:
            rerank_scores = np.array([rrf_scores[int(i)] for i in pool_indices], dtype=np.float32)

        ranked: List[RankedChunk] = []
        for pos, orig_idx_np in enumerate(pool_indices):
            orig_idx = int(orig_idx_np)
            ranked.append(
                RankedChunk(
                    chunk=chunks[orig_idx],
                    bm25_score=float(bm25_scores[orig_idx]),
                    dense_score=float(dense_scores[orig_idx]),
                    rrf_score=float(rrf_scores[orig_idx]),
                    rerank_score=float(rerank_scores[pos]),
                )
            )

        ranked.sort(key=lambda r: r.rerank_score, reverse=True)
        return ranked[:top_k]
