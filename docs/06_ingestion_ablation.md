# Phase 3 — Parser & Chunking Ablation (`scripts/compare_ingestion.py`)

**Literature Basis:** *TAT-QA* (ACL 2021) and *FinSage* (`arXiv:2504.14493`) show that naive character splitting separates table cells from their column headers and units, causing financial/rate-card retrieval failures.

## Measured Comparison on Synthetic Rate Card (`rate_card.md`, 3 data rows)

| Strategy | Total Chunks | Rows Retaining Both Header & Unit (`INR`) |
|---|---:|---:|
| **Baseline: Naive Character Chunking (`chunk_size=140`, no table store)** | 3 | **0 / 3 (0%)** |
| **Upgraded: First-Class `TableStore` (summary + row-level chunks)** | 4 (1 summary + 3 row chunks) | **3 / 3 (100%)** |

**Decision:** Keep first-class `TableStore` enabled in `RAGPipeline` for all `.pdf`, `.docx`, `.xlsx`, `.csv`, and `.md` tables.
