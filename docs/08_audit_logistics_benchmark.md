# Phase 5 Audit & Logistics Benchmark Evaluation

## Scope
Evaluated `FinancialAuditEngine` (`src/analytics/audit_engine.py`) and `LogisticsEngine` (`src/analytics/logistics_engine.py`) against the 10 planted, labelled anomalies in `data/synthetic/ground_truth_labels.json` (`seed=42`, `org_id="default"`) using `scripts/evaluate_audit_benchmark.py`.

## Observed Results (`python -m scripts.evaluate_audit_benchmark`)
| Metric | Value |
|---|---:|
| Planted ground-truth anomalies | 10 |
| Matched ground-truth anomalies | 10 |
| Recall on planted anomalies | 1.0000 (10/10) |
| Total flags emitted (all rules) | 26 |
| Precision across all rules | 0.3846 |
| OTIF rate | 0.9545 |
| Total demurrage days | 3 |
| Total amount at risk (INR) | 20,322,720.00 |

## Interpretation & Review-Budget Note
- **100% Recall (10/10)** across all 10 planted anomaly types (`GL_GLOBAL_OUTLIER`, `VENDOR_LOCAL_OUTLIER`, `DUPLICATE_INVOICE`, `SPLIT_INVOICE_THRESHOLD`, `THREE_WAY_MATCH_PRICE`, `OTIF_SLA_BREACH`, `GHOST_VENDOR_CHECK`, `FREIGHT_RATE_CARD_MATCH`, `NEGATIVE_STOCK_CHECK`, `GST_RATE_VALIDATION`).
- **Additional flags (16):** Low/medium hygiene flags (e.g., `GL_WEEKEND_POSTING`, `GL_ROUND_AMOUNT`, `STOCKOUT_RISK`, `BANK_REC_UNMATCHED`) fire on background synthetic records, reflecting realistic audit false-positive/review-budget pressure. `BoundedFlagExplainer` (`batch_size <= 5`) ranks `critical`/`high` flags first for human review.
