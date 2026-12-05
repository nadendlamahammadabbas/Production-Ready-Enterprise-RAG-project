#!/usr/bin/env python
"""
Runs the evaluation suite against a JSON file of test cases and prints a
summary report. Wire this into CI to catch retrieval/prompt regressions.

eval_cases.json format:
[
  {"question": "What is our refund policy?", "expected_answer": "...", "relevant_doc_ids": ["abc123"]},
  ...
]

Usage:
    python scripts/run_eval.py --cases eval_cases.json --namespace default
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.evaluator import EvalCase, RAGEvaluator
from src.monitoring.logger import configure_logging

configure_logging()


def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation suite")
    parser.add_argument("--cases", type=str, required=True, help="Path to eval_cases.json")
    parser.add_argument("--namespace", type=str, default="default")
    args = parser.parse_args()

    raw_cases = json.loads(Path(args.cases).read_text())
    cases = [EvalCase(**c) for c in raw_cases]

    evaluator = RAGEvaluator(namespace=args.namespace)
    summary = evaluator.evaluate_suite(cases)

    print("\n=== RAG Evaluation Summary ===")
    print(f"Cases evaluated:        {summary['num_cases']}")
    print(f"Avg faithfulness:       {summary['avg_faithfulness']:.3f}")
    print(f"Avg answer relevance:   {summary['avg_answer_relevance']:.3f}")
    if summary["avg_retrieval_precision"] is not None:
        print(f"Avg retrieval precision:{summary['avg_retrieval_precision']:.3f}")

    # Fail CI if quality drops below threshold
    if summary["avg_faithfulness"] < 0.7:
        print("\nFAILED: faithfulness below threshold (0.7)")
        sys.exit(1)


if __name__ == "__main__":
    main()
