import unittest

from apexsearch.chunker import chunk_document, normalize_whitespace
from apexsearch.models import CrawledDocument


class TestChunker(unittest.TestCase):
    def test_normalize_whitespace_preserves_lines(self):
        raw = "  Hello   world \n\n   Second   line  "
        self.assertEqual(normalize_whitespace(raw), "Hello world\nSecond line")

    def test_chunk_document_splits_with_overlap(self):
        sentences = [f"Sentence number {i} contains useful factual content for testing retrieval." for i in range(60)]
        doc = CrawledDocument(
            url="https://example.com/article",
            title="Test Article",
            text=" ".join(sentences),
            domain="example.com",
        )
        chunks = chunk_document(doc, target_words=100, overlap_words=25)
        self.assertGreater(len(chunks), 3)
        for idx, ch in enumerate(chunks):
            self.assertEqual(ch.chunk_index, idx)
            self.assertEqual(ch.doc_url, "https://example.com/article")
            self.assertGreater(ch.word_count, 0)


if __name__ == "__main__":
    unittest.main()
