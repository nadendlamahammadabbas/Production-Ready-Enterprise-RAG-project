"""
FAISS vector store wrapper. Handles:
- persistence to disk (index + metadata sidecar)
- per-namespace isolation (multi-tenant enterprise use case)
- add / search / delete-by-doc_id
"""

from __future__ import annotations

import pickle
import threading

import faiss
import numpy as np

from src.config import get_settings
from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger
from src.monitoring.metrics import INDEX_SIZE
from src.utils.exceptions import VectorStoreError

logger = get_logger(__name__)


class FAISSVectorStore:
    """
    Uses IndexIDMap2 over IndexFlatIP (exact inner-product search on
    normalized vectors == cosine similarity). Flat index is used for
    correctness/simplicity; swap to IndexIVFFlat/HNSW for >1M vectors.
    """

    def __init__(self, namespace: str = "default", dim: int | None = None):
        settings = get_settings()
        self.namespace = namespace
        self.dim = dim or settings.embedding_dim
        self.index_dir = settings.vector_index_dir / namespace
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "index.faiss"
        self.meta_path = self.index_dir / "metadata.pkl"

        self._lock = threading.Lock()  # FAISS index mutation is not thread-safe
        self._next_id = 0
        self.id_to_chunk: dict[int, Chunk] = {}
        self.docid_to_faiss_ids: dict[str, list[int]] = {}

        self._load_or_create()

    def _load_or_create(self) -> None:
        if self.index_path.exists() and self.meta_path.exists():
            try:
                self.index = faiss.read_index(str(self.index_path))
                with open(self.meta_path, "rb") as f:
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
                with open(self.meta_path, "wb") as f:
                    pickle.dump(
                        {
                            "id_to_chunk": self.id_to_chunk,
                            "docid_to_faiss_ids": self.docid_to_faiss_ids,
                            "next_id": self._next_id,
                        },
                        f,
                    )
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
            "vectors_added", namespace=self.namespace, count=len(chunks), total=self.index.ntotal
        )

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> list[tuple[Chunk, float]]:
        if self.index.ntotal == 0:
            return []
        query_embedding = query_embedding.reshape(1, -1).astype("float32")
        scores, ids = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        results = []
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
            id_array = np.array(faiss_ids, dtype="int64")
            self.index.remove_ids(id_array)
            for fid in faiss_ids:
                self.id_to_chunk.pop(fid, None)
            INDEX_SIZE.labels(namespace=self.namespace).set(self.index.ntotal)
        logger.info(
            "document_deleted",
            namespace=self.namespace,
            doc_id=doc_id,
            chunks_removed=len(faiss_ids),
        )
        return len(faiss_ids)

    def all_chunks(self) -> list[Chunk]:
        """Needed by BM25 index to build/rebuild its corpus."""
        return list(self.id_to_chunk.values())

    @property
    def size(self) -> int:
        return self.index.ntotal
