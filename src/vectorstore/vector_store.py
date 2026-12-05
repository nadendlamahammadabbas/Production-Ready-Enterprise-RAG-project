"""
FAISS vector store wrapper implementing `BaseVectorStore`. Handles:
- Safe JSON metadata persistence (with legacy pickle read fallback)
- Per-namespace isolation (multi-tenant enterprise use case)
- Content-hash dedupe (`has_document`) & filename lookup (`find_doc_ids_by_filename`)
- Add / search / delete-by-doc_id
"""

from __future__ import annotations

import json
import pickle
import threading

import faiss
import numpy as np

from src.config import get_settings
from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger
from src.monitoring.metrics import INDEX_SIZE
from src.utils.exceptions import VectorStoreError
from src.vectorstore.base import BaseVectorStore

logger = get_logger(__name__)


class FAISSVectorStore(BaseVectorStore):
    """
    Uses IndexIDMap2 over IndexFlatIP (exact inner-product search on
    normalized vectors == cosine similarity). Flat index is used for
    correctness/simplicity; swap to IndexIVFFlat/HNSW or Qdrant for >1M vectors.
    """

    def __init__(self, namespace: str = "default", dim: int | None = None):
        settings = get_settings()
        self.namespace = namespace
        self.dim = dim or settings.embedding_dim
        self.index_dir = settings.vector_index_dir / namespace
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "index.faiss"
        self.json_meta_path = self.index_dir / "metadata.json"
        self.legacy_meta_path = self.index_dir / "metadata.pkl"

        self._lock = threading.RLock()
        self._next_id = 0
        self.id_to_chunk: dict[int, Chunk] = {}
        self.docid_to_faiss_ids: dict[str, list[int]] = {}

        self._load_or_create()

    def _load_or_create(self) -> None:
        if self.index_path.exists() and (
            self.json_meta_path.exists() or self.legacy_meta_path.exists()
        ):
            try:
                self.index = faiss.read_index(str(self.index_path))
                if self.json_meta_path.exists():
                    with open(self.json_meta_path, encoding="utf-8") as f:
                        state = json.load(f)
                    self.id_to_chunk = {int(k): Chunk(**v) for k, v in state["id_to_chunk"].items()}
                    self.docid_to_faiss_ids = state["docid_to_faiss_ids"]
                    self._next_id = int(state["next_id"])
                else:
                    # Legacy pickle fallback — will be saved as JSON on next write
                    with open(self.legacy_meta_path, "rb") as f:
                        state = pickle.load(f)
                    self.id_to_chunk = state["id_to_chunk"]
                    self.docid_to_faiss_ids = state["docid_to_faiss_ids"]
                    self._next_id = state["next_id"]
                logger.info("vector_index_loaded", namespace=self.namespace, size=self.index.ntotal)
            except Exception as e:
                raise VectorStoreError(
                    f"Failed to load index for namespace '{self.namespace}': {e}"
                ) from e
        else:
            base_index = faiss.IndexFlatIP(self.dim)
            self.index = faiss.IndexIDMap2(base_index)
            logger.info("vector_index_created", namespace=self.namespace, dim=self.dim)

        INDEX_SIZE.labels(namespace=self.namespace).set(self.index.ntotal)

    def save(self) -> None:
        with self._lock:
            try:
                faiss.write_index(self.index, str(self.index_path))
                serialized = {
                    "next_id": self._next_id,
                    "docid_to_faiss_ids": self.docid_to_faiss_ids,
                    "id_to_chunk": {
                        str(fid): {
                            "text": c.text,
                            "chunk_id": c.chunk_id,
                            "doc_id": c.doc_id,
                            "chunk_index": c.chunk_index,
                            "metadata": c.metadata,
                        }
                        for fid, c in self.id_to_chunk.items()
                    },
                }
                with open(self.json_meta_path, "w", encoding="utf-8") as f:
                    json.dump(serialized, f, ensure_ascii=False)
            except Exception as e:
                raise VectorStoreError(f"Failed to persist index: {e}") from e

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("chunks and embeddings length mismatch")
        if len(chunks) == 0:
            return

        with self._lock:
            ids = np.arange(self._next_id, self._next_id + len(chunks)).astype("int64")
            self.index.add_with_ids(embeddings, ids)

            for faiss_id, chunk in zip(ids, chunks):
                fid = int(faiss_id)
                self.id_to_chunk[fid] = chunk
                self.docid_to_faiss_ids.setdefault(chunk.doc_id, []).append(fid)

            self._next_id += len(chunks)
            INDEX_SIZE.labels(namespace=self.namespace).set(self.index.ntotal)

        logger.info(
            "vectors_added",
            namespace=self.namespace,
            count=len(chunks),
            total=self.index.ntotal,
        )

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> list[tuple[Chunk, float]]:
        with self._lock:
            if self.index.ntotal == 0:
                return []
            query_vec = query_embedding.reshape(1, -1).astype("float32")
            scores, ids = self.index.search(query_vec, min(top_k, self.index.ntotal))
            results: list[tuple[Chunk, float]] = []
            for score, idx in zip(scores[0], ids[0]):
                if idx == -1:
                    continue
                chunk = self.id_to_chunk.get(int(idx))
                if chunk is not None:
                    results.append((chunk, float(score)))
            return results

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to a doc_id (e.g. on document re-upload/deletion)."""
        with self._lock:
            faiss_ids = self.docid_to_faiss_ids.pop(doc_id, [])
            if not faiss_ids:
                return 0
            self.index.remove_ids(np.array(faiss_ids, dtype="int64"))
            for fid in faiss_ids:
                self.id_to_chunk.pop(fid, None)
            INDEX_SIZE.labels(namespace=self.namespace).set(self.index.ntotal)
        logger.info(
            "document_deleted", namespace=self.namespace, doc_id=doc_id, count=len(faiss_ids)
        )
        return len(faiss_ids)

    def has_document(self, doc_id: str) -> bool:
        with self._lock:
            return doc_id in self.docid_to_faiss_ids and len(self.docid_to_faiss_ids[doc_id]) > 0

    def find_doc_ids_by_filename(self, filename: str) -> list[str]:
        with self._lock:
            matched: set[str] = set()
            for chunk in self.id_to_chunk.values():
                if chunk.metadata.get("filename") == filename:
                    matched.add(chunk.doc_id)
            return sorted(matched)

    def all_chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self.id_to_chunk.values())

    @property
    def size(self) -> int:
        return int(self.index.ntotal)
