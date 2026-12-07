import unittest

from apexsearch.crawler import extract_text_from_html
from apexsearch.search_providers import canonicalize_url


class TestCrawlerAndUrls(unittest.TestCase):
    def test_canonicalize_strips_utm_and_trailing_slash(self):
        url = "https://Example.com/docs/guide/?utm_source=x&id=42&utm_medium=cpc"
        self.assertEqual(canonicalize_url(url), "https://example.com/docs/guide?id=42")

    def test_extract_text_from_html_removes_scripts(self):
        html = """
        <html>
          <head><title>Deep Search Guide</title></head>
          <body>
            <script>var secret = 123;</script>
            <nav>Menu</nav>
            <main>
              <h1>Hybrid Retrieval</h1>
              <p>Combining BM25 with cross-encoder reranking improves precision dramatically across technical domains.</p>
            </main>
          </body>
        </html>
        """
        title, text = extract_text_from_html(html)
        self.assertEqual(title, "Deep Search Guide")
        self.assertIn("Hybrid Retrieval", text)
        self.assertNotIn("secret = 123", text)


if __name__ == "__main__":
    unittest.main()
