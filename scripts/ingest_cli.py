#!/usr/bin/env python
"""
CLI for batch ingestion — run this to load a folder of documents without
going through the API (useful for initial corpus load, cron jobs, CI).

Usage:
    python scripts/ingest_cli.py --dir ./data/raw --namespace default
    python scripts/ingest_cli.py --file ./report.pdf --namespace legal
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline.rag_pipeline import RAGPipeline
from src.monitoring.logger import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Batch-ingest documents into the RAG index")
    parser.add_argument("--dir", type=str, help="Directory of documents to ingest")
    parser.add_argument("--file", type=str, help="Single file to ingest")
    parser.add_argument("--namespace", type=str, default="default", help="Tenant/namespace")
    args = parser.parse_args()

    if not args.dir and not args.file:
        parser.error("Provide either --dir or --file")

    pipeline = RAGPipeline(namespace=args.namespace)

    if args.dir:
        result = pipeline.ingest_directory(args.dir)
    else:
        result = pipeline.ingest_file(args.file)

    print(f"Ingestion complete: {result}")


if __name__ == "__main__":
    main()
