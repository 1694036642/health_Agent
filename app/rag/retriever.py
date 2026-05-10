"""
Retrieval strategies for RAG.

Supports:
1. DenseRetriever - FAISS vector similarity search
2. BM25Retriever - Sparse keyword-based retrieval
3. HybridRetriever - Ensemble of dense + sparse with weighted fusion
"""

import logging
import pickle
from pathlib import Path
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.core.config import KB_DIR
from app.rag.embedding import create_embeddings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# BM25 disk cache
# ---------------------------------------------------------------------------
BM25_CACHE_PATH = KB_DIR / ".bm25_cache.pkl"


def _save_bm25(bm25: BM25Retriever):
    """Persist BM25 retriever to disk."""
    try:
        with open(BM25_CACHE_PATH, "wb") as f:
            pickle.dump(bm25, f)
        logger.info(f"BM25 cache saved ({BM25_CACHE_PATH})")
    except Exception as e:
        logger.warning(f"Failed to cache BM25: {e}")


def _load_bm25() -> BM25Retriever | None:
    """Load BM25 retriever from disk cache."""
    if not BM25_CACHE_PATH.exists():
        return None
    try:
        with open(BM25_CACHE_PATH, "rb") as f:
            bm25 = pickle.load(f)
        logger.info(f"BM25 cache loaded ({bm25.index.count()} docs)")
        return bm25
    except Exception as e:
        logger.warning(f"Failed to load BM25 cache: {e}")
        return None


# ---------------------------------------------------------------------------
# Retriever classes
# ---------------------------------------------------------------------------


class DenseRetriever(BaseRetriever):
    """FAISS-based dense vector retriever."""

    vector_store: FAISS | None = None
    k: int = 5

    def _get_relevant_documents(self, query: str) -> list[Document]:
        if self.vector_store is None:
            return []
        return self.vector_store.similarity_search(query, k=self.k)


class BM25Retriever_(BaseRetriever):
    """BM25 sparse keyword retriever for Chinese text."""

    bm25: Any = None
    k: int = 5

    def _get_relevant_documents(self, query: str) -> list[Document]:
        if self.bm25 is None:
            return []
        return self.bm25.invoke(query)[: self.k]


class HybridRetriever(BaseRetriever):
    """Ensemble retriever combining dense + sparse with RRF fusion."""

    dense_retriever: DenseRetriever | None = None
    bm25_retriever: BM25Retriever_ | None = None
    k: int = 5
    dense_weight: float = 0.6
    bm25_weight: float = 0.4

    def _get_relevant_documents(self, query: str) -> list[Document]:
        from collections import Counter

        all_docs: list[Document] = []
        scores: Counter = Counter()

        if self.dense_retriever:
            dense_results = self.dense_retriever._get_relevant_documents(query)
            for rank, doc in enumerate(dense_results):
                key = doc.page_content[:100]
                scores[key] += self.dense_weight / (rank + 1)
                all_docs.append(doc)

        if self.bm25_retriever:
            bm25_results = self.bm25_retriever._get_relevant_documents(query)
            for rank, doc in enumerate(bm25_results):
                key = doc.page_content[:100]
                scores[key] += self.bm25_weight / (rank + 1)
                all_docs.append(doc)

        # Deduplicate by content fingerprint
        seen = set()
        ranked = []
        for doc in sorted(all_docs, key=lambda d: scores[d.page_content[:100]], reverse=True):
            key = doc.page_content[:100]
            if key not in seen:
                seen.add(key)
                ranked.append(doc)

        return ranked[: self.k]


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


class RetrieverManager:
    """Manages retriever lifecycle: build, load, switch strategies."""

    def __init__(self):
        self._dense_store: FAISS | None = None
        self._bm25: BM25Retriever | None = None
        self._documents: list[Document] | None = None
        self._current: BaseRetriever | None = None

    # -- public properties ---------------------------------------------------

    @property
    def retriever(self) -> BaseRetriever | None:
        return self._current

    @property
    def total_vectors(self) -> int:
        if self._dense_store is not None:
            return self._dense_store.index.ntotal
        return 0

    @property
    def is_bm25_available(self) -> bool:
        return self._bm25 is not None

    # -- dense (FAISS) -------------------------------------------------------

    def build_or_load_dense(self, documents: list[dict] | None = None):
        """Build or load FAISS index from cache."""
        index_path = KB_DIR / ".vector_index"

        if index_path.exists():
            logger.info("Loading cached FAISS index...")
            try:
                embeddings = create_embeddings()
                self._dense_store = FAISS.load_local(
                    str(index_path), embeddings, allow_dangerous_deserialization=True
                )
                logger.info(f"Loaded {self._dense_store.index.ntotal} vectors")
            except Exception as e:
                logger.warning(f"Failed to load cached index (embedding model unavailable): {e}")
                self._dense_store = None
        elif documents:
            try:
                self._build_dense(documents)
            except Exception as e:
                logger.warning(f"Failed to build dense index (embedding model unavailable): {e}")
                self._dense_store = None
        else:
            logger.warning("No documents and no cached index found")

    def _build_dense(self, documents: list[dict]):
        """Build FAISS index from documents (batched to avoid OOM)."""
        import math
        from langchain_core.documents import Document as LCDocument
        from app.rag.chunking import create_chunker

        lc_docs = [LCDocument(page_content=d["content"], metadata=d["metadata"]) for d in documents]
        chunker = create_chunker("recursive", chunk_size=300, chunk_overlap=50)
        split_docs = chunker.split_documents(lc_docs)
        logger.info(f"Split into {len(split_docs)} chunks")
        print(f"  → 分块后: {len(split_docs)} 个文本块", flush=True)

        embeddings = create_embeddings()
        batch_size = 1000
        total = len(split_docs)
        n_batches = math.ceil(total / batch_size)

        print(f"  开始分批嵌入 (共{n_batches}批, 每批{batch_size}条)...", flush=True)
        for i in range(0, total, batch_size):
            batch = split_docs[i : i + batch_size]
            batch_no = i // batch_size + 1
            print(f"  嵌入第 {batch_no}/{n_batches} 批 ({len(batch)} 条)...", flush=True)
            if self._dense_store is None:
                self._dense_store = FAISS.from_documents(batch, embeddings)
            else:
                self._dense_store.add_documents(batch)
            print(f"    ✓ 累计 {self._dense_store.index.ntotal} 个向量", flush=True)

        print(f"  索引构建完成: {self._dense_store.index.ntotal} 个向量", flush=True)

        index_path = KB_DIR / ".vector_index"
        self._dense_store.save_local(str(index_path))
        logger.info(f"Index cached to {index_path}")

    # -- BM25 ----------------------------------------------------------------

    def build_bm25(self, documents: list[dict] | None = None):
        """Build BM25 retriever (or load from cache)."""
        # Try disk cache first
        cached = _load_bm25()
        if cached is not None:
            self._bm25 = cached
            return

        # Build from documents
        if documents:
            lc_docs = [Document(page_content=d["content"], metadata=d["metadata"]) for d in documents]
            self._bm25 = BM25Retriever.from_documents(lc_docs, k=5)
            _save_bm25(self._bm25)
            logger.info(f"BM25 retriever built with {len(lc_docs)} docs")
        else:
            self._bm25 = None
            logger.info("No documents for BM25 construction")

    # -- retriever creation --------------------------------------------------

    def create_retriever(self, strategy: str = "dense", k: int = 5, **kwargs) -> BaseRetriever:
        """Create retriever by strategy name.

        Args:
            strategy: "dense", "bm25", "hybrid"
            k: Number of results to return

        Raises:
            ValueError: If the required index is not initialized.
        """
        if strategy == "dense":
            if self._dense_store is None:
                raise ValueError("Dense store not initialized")
            retriever = DenseRetriever(vector_store=self._dense_store, k=k)
            self._current = retriever
            return retriever

        elif strategy == "bm25":
            if self._bm25 is None:
                raise ValueError("BM25 retriever not initialized")
            retriever = BM25Retriever_(bm25=self._bm25, k=k)
            self._current = retriever
            return retriever

        elif strategy == "hybrid":
            if self._dense_store is None:
                raise ValueError("Dense store not initialized for hybrid")
            if self._bm25 is None:
                raise ValueError("BM25 retriever must be initialized for hybrid")
            dense = DenseRetriever(vector_store=self._dense_store, k=k)
            bm25 = BM25Retriever_(bm25=self._bm25, k=k)
            retriever = HybridRetriever(
                dense_retriever=dense,
                bm25_retriever=bm25,
                k=k,
                dense_weight=kwargs.get("dense_weight", 0.6),
                bm25_weight=kwargs.get("bm25_weight", 0.4),
            )
            self._current = retriever
            return retriever

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def set_dense_store(self, store: FAISS):
        """Replace the dense store (used after knowledge import)."""
        self._dense_store = store
        if self._dense_store is not None and self._bm25 is not None:
            self.create_retriever("hybrid")
        elif self._dense_store is not None:
            self.create_retriever("dense")


# Global singleton
retriever_manager = RetrieverManager()
