"""Shared FastAPI dependencies (pipeline registry, IBM clients)."""

from __future__ import annotations

from src.pipeline.rag_pipeline import RAGPipeline

_pipelines: dict[str, RAGPipeline] = {}


def get_pipeline(namespace: str = "default") -> RAGPipeline:
    if namespace not in _pipelines:
        _pipelines[namespace] = RAGPipeline(namespace=namespace)
    return _pipelines[namespace]
