import unittest

from apexsearch.engine import _build_citations_and_prompt, _deterministic_subqueries
from apexsearch.models import RankedChunk, TextChunk


class TestEngineHelpers(unittest.TestCase):
    def test_deterministic_subqueries(self):
        subs = _deterministic_subqueries("transformer attention", 3)
        self.assertEqual(len(subs), 3)
        self.assertEqual(subs[0], "transformer attention")

    def test_build_citations_deduplicates_urls(self):
        c1 = TextChunk(
            chunk_id="1",
            doc_url="https://site.org/a",
            doc_title="Site A",
            domain="site.org",
            chunk_index=0,
            text="First passage from Site A.",
            word_count=5,
        )
        c2 = TextChunk(
            chunk_id="2",
            doc_url="https://site.org/a",
            doc_title="Site A",
            domain="site.org",
            chunk_index=1,
            text="Second passage from Site A.",
            word_count=5,
        )
        c3 = TextChunk(
            chunk_id="3",
            doc_url="https://site.org/b",
            doc_title="Site B",
            domain="site.org",
            chunk_index=0,
            text="Passage from Site B.",
            word_count=4,
        )
        ranked = [
            RankedChunk(chunk=c1, rerank_score=0.9),
            RankedChunk(chunk=c2, rerank_score=0.8),
            RankedChunk(chunk=c3, rerank_score=0.7),
        ]
        citations, passages, prompt = _build_citations_and_prompt("test query", ranked)
        self.assertEqual(len(citations), 2)
        self.assertEqual(citations[0].index, 1)
        self.assertEqual(citations[1].index, 2)
        self.assertEqual([p[0] for p in passages], [1, 1, 2])
        self.assertIn("Source [1]", prompt)
        self.assertIn("Source [2]", prompt)


if __name__ == "__main__":
    unittest.main()
