import unittest
import numpy as np

from apexsearch.models import TextChunk
from apexsearch.retrieval import FastBM25, HybridRetriever, reciprocal_rank_fusion, tokenize_lexical


class TestRetrieval(unittest.TestCase):
    def test_bm25_ranks_relevant_document_first(self):
        docs = [
            tokenize_lexical("NVIDIA GTX 1650 CUDA compute capability and FP16 tensor performance"),
            tokenize_lexical("Classic chocolate chip cookie baking recipe with butter and sugar"),
            tokenize_lexical("Hybrid BM25 and vector search reciprocal rank fusion guide"),
        ]
        bm25 = FastBM25(docs)
        scores = bm25.get_scores(tokenize_lexical("CUDA FP16 GTX 1650"))
        self.assertEqual(int(np.argmax(scores)), 0)

    def test_rrf_combines_signals(self):
        dense = np.array([0.1, 0.9, 0.5], dtype=np.float32)
        bm25 = np.array([0.8, 0.7, 0.1], dtype=np.float32)
        fused = reciprocal_rank_fusion(dense, bm25)
        self.assertEqual(int(np.argmax(fused)), 1)

    def test_hybrid_retriever_lexical_fallback(self):
        chunks = [
            TextChunk(
                chunk_id="c1",
                doc_url="https://a.example",
                doc_title="Cooking",
                domain="a.example",
                chunk_index=0,
                text="Simmer tomatoes with basil and olive oil for twenty minutes.",
                word_count=10,
            ),
            TextChunk(
                chunk_id="c2",
                doc_url="https://b.example",
                doc_title="Vector Search",
                domain="b.example",
                chunk_index=0,
                text="FAISS index flat IP enables fast cosine similarity retrieval over dense embeddings.",
                word_count=12,
            ),
        ]
        retriever = HybridRetriever()
        ranked = retriever.retrieve_and_rerank(
            query="FAISS cosine similarity embeddings",
            chunks=chunks,
            top_k=2,
            use_neural=False,
        )
        self.assertEqual(ranked[0].chunk.chunk_id, "c2")


if __name__ == "__main__":
    unittest.main()
