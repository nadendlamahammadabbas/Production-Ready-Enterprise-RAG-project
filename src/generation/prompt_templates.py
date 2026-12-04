"""
Prompt construction. The system prompt strongly constrains the model to
ground answers in retrieved context only — the #1 requirement for
enterprise RAG (avoiding hallucination and unsupported claims).
"""

from src.ingestion.chunker import Chunk

SYSTEM_PROMPT = """You are an enterprise knowledge assistant. Answer the user's question \
using ONLY the information in the provided context documents.

Rules:
1. If the context does not contain enough information to answer, say so explicitly — \
do not use outside knowledge or make assumptions.
2. Always cite which source(s) you used, referencing them as [Source N].
3. Be precise and concise. Do not pad the answer with generic filler.
4. If sources conflict, point out the conflict rather than picking one silently.
5. Never fabricate facts, numbers, names, or citations."""


def build_context_block(ranked_chunks: list[tuple[Chunk, float]]) -> str:
    blocks = []
    for i, (chunk, score) in enumerate(ranked_chunks, start=1):
        source = chunk.metadata.get("filename", "unknown")
        blocks.append(f"[Source {i}] (from: {source}, relevance: {score:.3f})\n{chunk.text}")
    return "\n\n".join(blocks)


def build_user_message(query: str, ranked_chunks: list[tuple[Chunk, float]]) -> str:
    context = build_context_block(ranked_chunks)
    return f"""Context documents:
{context}

Question: {query}

Answer the question using only the context above, citing sources as [Source N]."""
