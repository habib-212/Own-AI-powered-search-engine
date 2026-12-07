# ApexSearch Local Knowledge Base

Drop PDF, Markdown (`.md`), plain text (`.txt`), CSV, JSON, or source code files into this folder.
Click **Re-index Local Docs** in the Web UI (or run `python -m apexsearch index`) to build a persistent hybrid BM25 + FAISS vector index.

ApexSearch will automatically fuse evidence from both **live web pages** and **your local files** with inline citations.
