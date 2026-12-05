"""Phase 6 tests for GroundedResponse schema and strict JSON parser."""

from __future__ import annotations

import json

from src.generation.grounded_schema import (
    GROUNDED_FINANCE_LOGISTICS_PROMPT,
    GroundedResponse,
    parse_grounded_response,
)
from src.ingestion.chunker import Chunk


class TestGroundedSchema:
    def test_parses_strict_json_payload(self) -> None:
        payload = {
            "answer": "Invoice INV-001 totals 23600.00 INR [Source 1].",
            "citations": [
                {"source": "inv_001.pdf", "ref": "p.1", "excerpt": "Total: 23600.00 INR"}
            ],
            "numbers": [
                {"value": "23600.00", "source": "document", "ref": "inv_001.pdf#p.1", "unit": "INR"}
            ],
            "confidence": 0.92,
            "assumptions": ["GST rate assumed 18% per HSN 8471."],
            "limitations": ["Single invoice checked; bank payment not yet reconciled."],
        }
        res = parse_grounded_response(f"```json\n{json.dumps(payload)}\n```")
        assert isinstance(res, GroundedResponse)
        assert res.confidence == 0.92
        assert len(res.numbers) == 1
        assert res.numbers[0].value == "23600.00"
        assert "flags for human review" in GROUNDED_FINANCE_LOGISTICS_PROMPT

    def test_falls_back_gracefully_on_plain_prose(self) -> None:
        chunk = Chunk(
            text="Freight rate card is 14000 INR.",
            chunk_id="c1",
            doc_id="d1",
            chunk_index=0,
            metadata={"filename": "rate_card.csv", "page": 1},
        )
        res = parse_grounded_response(
            "The contracted rate is 14000 INR [Source 1].",
            ranked_chunks=[(chunk, 0.9)],
        )
        assert res.badge == "Needs review"
        assert len(res.citations) == 1
        assert res.citations[0].source == "rate_card.csv"
