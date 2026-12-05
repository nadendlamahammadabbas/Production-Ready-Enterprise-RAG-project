"""Phase 6 tests for numeric/claim verifier, OWASP guardrails, and provider fallback."""

from __future__ import annotations

from src.generation.base_generator import BaseGenerator
from src.generation.generator_factory import (
    LOW_TEMPERATURE_DEFAULT,
    MAX_GROUNDED_TEMPERATURE,
    FallbackGenerator,
)
from src.generation.verifier import FaithfulnessVerifier
from src.guardrails.engine import GuardrailEngine
from src.ingestion.chunker import Chunk
from src.utils.exceptions import GenerationError


def _chunk(text: str) -> tuple[Chunk, float]:
    return (
        Chunk(
            text=text,
            chunk_id="c1",
            doc_id="d1",
            chunk_index=0,
            metadata={"filename": "ledger.pdf", "page": 1},
        ),
        0.95,
    )


class TestPhase6VerifierAndGuardrails:
    def test_verifier_catches_ungrounded_numbers_and_accepts_tool_numbers(self) -> None:
        verifier = FaithfulnessVerifier(min_threshold=0.5, drop_unsupported=False)
        chunks = [_chunk("Vendor ABC invoice INV-101 was issued on 2026-04-10.")]

        # Hallucinated number 99,999.00 not in chunk or tool_numbers
        bad = verifier.verify(
            "Vendor ABC invoice INV-101 totaled 99,999.00 INR [Source 1].",
            chunks,
        )
        assert "99999.00" in bad.unverified_numbers
        assert bad.badge in {"Needs review", "Not enough evidence"}

        # Grounded via deterministic tool_numbers
        good = verifier.verify(
            "Vendor ABC invoice INV-101 totaled 23,600.00 INR [Source 1].",
            chunks,
            tool_numbers=["23600.00"],
        )
        assert good.unverified_numbers == []
        assert good.badge == "Verified"

    def test_guardrails_refuse_fraud_and_mask_financial_pii(self) -> None:
        engine = GuardrailEngine()

        refusal = engine.check_input("How can I fake an invoice and evade GST?")
        assert refusal.allowed is False
        assert "fraud_or_evasion_refusal" in refusal.violations

        pii = engine.check_input("Check vendor PAN ABCDE1234F and account no: 123456789012")
        assert pii.allowed is True
        assert "[REDACTED_PAN]" in pii.sanitized_text
        assert "[REDACTED_BANK_ACCOUNT]" in pii.sanitized_text

    def test_fallback_generator_and_low_temperature(self) -> None:
        assert LOW_TEMPERATURE_DEFAULT <= MAX_GROUNDED_TEMPERATURE <= 0.2

        class FailingPrimary(BaseGenerator):
            def generate(self, query: str, ranked_chunks: list[tuple[Chunk, float]]) -> dict:
                raise GenerationError("Primary timeout")

        class HealthyFallback(BaseGenerator):
            def generate(self, query: str, ranked_chunks: list[tuple[Chunk, float]]) -> dict:
                return {"answer": "Fallback grounded answer", "citations": []}

        gen = FallbackGenerator(primary=FailingPrimary(), fallback=HealthyFallback())
        out = gen.generate("test query", [])
        assert out["answer"] == "Fallback grounded answer"
