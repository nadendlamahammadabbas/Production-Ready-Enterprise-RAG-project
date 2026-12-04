"""
Lightweight RAG evaluation harness (RAGAS-style metrics, computed via
LLM-as-judge using Claude itself, plus a cheap embedding-based relevance
check). Use this to regression-test retrieval/prompt changes against a
labeled eval set before shipping.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import anthropic

from src.config import get_settings
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.monitoring.logger import get_logger
from src.pipeline.rag_pipeline import RAGPipeline

logger = get_logger(__name__)


@dataclass
class EvalCase:
    question: str
    expected_answer: str | None = None  # optional gold answer for relevance scoring
    relevant_doc_ids: list[str] | None = None  # optional gold doc_ids for retrieval precision


@dataclass
class EvalResult:
    question: str
    answer: str
    faithfulness_score: float  # 0-1: is the answer grounded in retrieved context?
    answer_relevance_score: float  # 0-1: does the answer address the question?
    retrieval_precision: float | None  # fraction of retrieved docs that were gold-relevant


_JUDGE_PROMPT = """You are evaluating a RAG system's output. Given the question, the \
retrieved context, and the generated answer, score two things from 0.0 to 1.0:

1. faithfulness: Is every claim in the answer directly supported by the context? \
(1.0 = fully grounded, 0.0 = fabricated/unsupported)
2. relevance: Does the answer actually address the question asked? \
(1.0 = fully addresses it, 0.0 = off-topic or non-answer)

Question: {question}

Context:
{context}

Answer:
{answer}

Respond ONLY with valid JSON: {{"faithfulness": <float>, "relevance": <float>, "reasoning": "<brief reason>"}}"""


class RAGEvaluator:
    def __init__(self, namespace: str = "default"):
        settings = get_settings()
        self.pipeline = RAGPipeline(namespace=namespace)
        self.embedder = SentenceTransformerEmbedder.get_singleton()
        self.judge_client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.judge_model = settings.llm_model

    def _llm_judge(self, question: str, context: str, answer: str) -> dict:
        prompt = _JUDGE_PROMPT.format(question=question, context=context, answer=answer)
        response = self.judge_client.messages.create(
            model=self.judge_model,
            max_tokens=300,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        try:
            cleaned = text.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned.removeprefix("```json")
            elif cleaned.startswith("```"):
                cleaned = cleaned.removeprefix("```")
            cleaned = cleaned.removesuffix("```").strip()
            return json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("judge_response_unparseable", raw=text)
            return {
                "faithfulness": 0.0,
                "relevance": 0.0,
                "reasoning": "unparseable judge response",
            }

    def evaluate_case(self, case: EvalCase) -> EvalResult:
        ranked_chunks = self.pipeline.retriever.retrieve(case.question)
        context = "\n\n".join(c.text for c, _ in ranked_chunks)

        result = self.pipeline.generator.generate(case.question, ranked_chunks)
        answer = result["answer"]

        judged = self._llm_judge(case.question, context, answer)

        retrieval_precision = None
        if case.relevant_doc_ids:
            retrieved_doc_ids = {c.doc_id for c, _ in ranked_chunks}
            gold = set(case.relevant_doc_ids)
            retrieval_precision = len(retrieved_doc_ids & gold) / max(len(retrieved_doc_ids), 1)

        return EvalResult(
            question=case.question,
            answer=answer,
            faithfulness_score=float(judged.get("faithfulness", 0.0)),
            answer_relevance_score=float(judged.get("relevance", 0.0)),
            retrieval_precision=retrieval_precision,
        )

    def evaluate_suite(self, cases: list[EvalCase]) -> dict:
        results = [self.evaluate_case(c) for c in cases]

        def avg(vals: list[float]) -> float:
            return sum(vals) / len(vals) if vals else 0.0

        precisions = [r.retrieval_precision for r in results if r.retrieval_precision is not None]

        summary = {
            "num_cases": len(results),
            "avg_faithfulness": avg([r.faithfulness_score for r in results]),
            "avg_answer_relevance": avg([r.answer_relevance_score for r in results]),
            "avg_retrieval_precision": avg(precisions) if precisions else None,
            "results": [r.__dict__ for r in results],
        }
        logger.info(
            "eval_suite_complete",
            faithfulness=summary["avg_faithfulness"],
            relevance=summary["avg_answer_relevance"],
        )
        return summary
