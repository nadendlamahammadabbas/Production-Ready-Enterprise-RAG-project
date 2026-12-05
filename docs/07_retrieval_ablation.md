# Phase 4 Retrieval & Routing Ablation Report

## Scope
Evaluated multi-hop relational retrieval over the seeded synthetic finance & logistics SQLite database (`EntityGraphIndex` vs plain unstructured text search) using `scripts/ablate_retrieval.py`.

## Method
1. Generated a synthetic database with `seed_synthetic_data(..., seed=42)`.
2. Built the `EntityGraphIndex` (`Vendor <-> PO <-> GRN <-> Invoice <-> Shipment`) from the SQLite database.
3. Queried a known multi-hop entity (`PO-0001`) to retrieve its linked vendor and invoice records.

## Observed Results (`python -m scripts.ablate_retrieval`)
| Metric | Plain RAG (Unstructured Only) | Graph-Augmented (`EntityGraphIndex`) |
|---|---:|---:|
| Total graph edges indexed | — | 159 |
| Structured links found | 0 | 12 |
| Found linked invoice | False | True |
| Found linked vendor | False | True |

## Decision
Keep `EntityGraphIndex` (`src/retrieval/graph_rag.py`) wired into `BoundedAgent` (`src/agents/agent_loop.py`) for multi-hop vendor/PO/GRN/invoice/shipment queries. Plain unstructured RAG alone cannot traverse foreign-key relationships between transactional records (`0` structured links found).
