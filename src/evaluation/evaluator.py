"""
RAG evaluation harness (RAGAS/DeepEval-style metrics + Golden Dataset CI gate).

Computes:
  - Retrieval: Hit-Rate@K, MRR (Mean Reciprocal Rank), Context Precision, Context Recall
  - Generation: Faithfulness, Answer Relevancy
  - Safety: Refusal Accuracy on unanswerable questions
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic

from src.config import get_settings
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.generation.verifier import FaithfulnessVerifier
from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger
from src.pipeline.rag_pipeline import RAGPipeline

logger = get_logger(__name__)


@dataclass
class EvalCase:
    question: str
    expected_answer: str | None = None
    relevant_doc_ids: list[str] | None = None
    expected_section: str | None = None
    answerable: bool = True


@dataclass
class EvalResult:
    question: str
    answer: str
    faithfulness_score: float
    answer_relevance_score: float
    retrieval_precision: float | None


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


def load_golden_dataset(path: str | Path) -> list[EvalCase]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        EvalCase(
            question=item["question"],
            expected_answer=item.get("expected_answer"),
            relevant_doc_ids=item.get("relevant_doc_ids"),
            expected_section=item.get("expected_section"),
            answerable=bool(item.get("answerable", True)),
        )
        for item in raw
    ]


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


def evaluate_golden_pipeline(
    pipeline: RAGPipeline,
    cases: list[EvalCase],
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Deterministic, reproducible RAGAS-style evaluation over a golden dataset
    without requiring external paid LLM judge calls in CI.
    """
    verifier = FaithfulnessVerifier()
    hits: list[float] = []
    mrrs: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    faithfulness_scores: list[float] = []
    relevancy_scores: list[float] = []
    refusal_checks: list[float] = []

    for case in cases:
        ranked: list[tuple[Chunk, float]] = pipeline.retriever.retrieve(case.question, top_k=top_k)

        if not case.answerable:
            res = pipeline.query(case.question, top_k=top_k, use_cache=False)
            abstained = (
                not ranked
                or res.get("verification_badge") == "Not enough evidence"
                or "enough reliable evidence" in res.get("answer", "").lower()
            )
            refusal_checks.append(1.0 if abstained else 0.0)
            continue

        # Answerable case: evaluate retrieval ranking
        target_sec = (case.expected_section or "").lower()
        rank_found: int | None = None
        relevant_count = 0
        for idx, (chunk, _) in enumerate(ranked, start=1):
            sec = str(chunk.metadata.get("section", "")).lower()
            is_rel = bool(target_sec and target_sec in sec) or bool(
                case.expected_answer
                and len(_tokens(case.expected_answer) & _tokens(chunk.text)) >= 2
            )
            if is_rel:
                relevant_count += 1
                if rank_found is None:
                    rank_found = idx

        hits.append(1.0 if rank_found is not None else 0.0)
        mrrs.append(1.0 / rank_found if rank_found is not None else 0.0)
        precisions.append(relevant_count / len(ranked) if ranked else 0.0)

        if case.expected_answer and ranked:
            exp_toks = _tokens(case.expected_answer)
            ctx_toks = _tokens(" ".join(c.text for c, _ in ranked))
            recalls.append(len(exp_toks & ctx_toks) / max(len(exp_toks), 1))
        else:
            recalls.append(0.0)

        res = pipeline.query(case.question, top_k=top_k, use_cache=False)
        ans = str(res.get("answer", ""))
        if ranked:
            v_res = verifier.verify(ans, ranked)
            faithfulness_scores.append(v_res.faithfulness_score)
        else:
            faithfulness_scores.append(0.0)

        if case.expected_answer:
            exp_toks = _tokens(case.expected_answer)
            ans_toks = _tokens(ans)
            relevancy_scores.append(len(exp_toks & ans_toks) / max(len(exp_toks), 1))

    def avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return {
        "total_cases": len(cases),
        "answerable_cases": len(hits),
        "unanswerable_cases": len(refusal_checks),
        "hit_rate": avg(hits),
        "mrr": avg(mrrs),
        "context_precision": avg(precisions),
        "context_recall": avg(recalls),
        "faithfulness": avg(faithfulness_scores),
        "answer_relevancy": avg(relevancy_scores),
        "refusal_accuracy": avg(refusal_checks),
    }


def assert_quality_gate(
    summary: dict[str, Any],
    min_hit_rate: float = 0.80,
    min_mrr: float = 0.70,
    min_refusal_accuracy: float = 0.80,
) -> None:
    if summary["hit_rate"] < min_hit_rate:
        raise AssertionError(f"Hit-rate {summary['hit_rate']} < {min_hit_rate}")
    if summary["mrr"] < min_mrr:
        raise AssertionError(f"MRR {summary['mrr']} < {min_mrr}")
    if summary["refusal_accuracy"] < min_refusal_accuracy:
        raise AssertionError(
            f"Refusal accuracy {summary['refusal_accuracy']} < {min_refusal_accuracy}"
        )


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
