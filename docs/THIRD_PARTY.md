# Third-Party Attributions & Licenses

This project builds on open-source libraries and adopts architectural ideas from public research and repositories. All code written in this repository is original unless explicitly attributed below.

| Dependency / Reference | License | Usage / Notes |
|---|---|---|
| `fastapi`, `pydantic`, `pydantic-settings` | MIT | Web framework & typed configuration |
| `sqlalchemy`, `alembic` | MIT | Relational data model & schema migrations |
| `faiss-cpu`, `sentence-transformers`, `rank-bm25` | MIT / Apache-2.0 | Dense vector search, embeddings, BM25 lexical index |
| `pypdf`, `python-docx`, `beautifulsoup4` | BSD / MIT | Document loaders |
| `PyJWT`, `cryptography`, `structlog`, `prometheus-client` | MIT / Apache-2.0 | IBM IAM JWT verification, structured logging, metrics |
| `react`, `vite`, `tailwindcss`, `lucide-react`, `react-markdown` | MIT / ISC | Frontend chatbot & dashboard UI |
| `docling-project/docling` (reference) | MIT | Architectural reference for layout-aware PDF/table parsing |
| `vanna-ai/vanna` (reference) | MIT | Architectural reference for schema-aware Text-to-SQL |
| `yzhao062/pyod` (reference) | BSD-2-Clause | Architectural reference for tabular outlier detection |
| `explodinggradients/ragas` & `confident-ai/deepeval` (reference) | Apache-2.0 | Evaluation metric definitions (faithfulness, context precision/recall) |
