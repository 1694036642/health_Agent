"""
Re-ranking for RAG.

Uses cross-encoder models to re-rank retrieved documents,
significantly improving precision over pure embedding similarity.
"""

import logging
from typing import Any

import numpy as np
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Available re-ranker models by key
RERANKER_MODELS = {
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    "bge-reranker-large": "BAAI/bge-reranker-large",
    "bge-reranker-base": "BAAI/bge-reranker-base",
}


class CrossEncoderReranker:
    """Re-rank documents using a cross-encoder model.

    Cross-encoders jointly encode query + document pair for
    much higher relevance scoring than bi-encoder similarity.
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "cpu", **kwargs):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._tokenizer = None

    def _lazy_load(self):
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            logger.info(f"Loading reranker model: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                torch_dtype="auto" if self.device != "cpu" else None,
            )
            self._model.eval()
            logger.info("Reranker model loaded")
        except Exception as e:
            logger.warning(f"Failed to load cross-encoder, falling back to BGE reranker: {e}")
            self._load_bge_fallback()

    def _load_bge_fallback(self):
        """Fallback using FlagReranker (sentence-transformers based)."""
        try:
            from FlagEmbedding import FlagReranking
            self._bge_reranker = FlagReranking(self.model_name, use_fp16=False)
            logger.info("FlagReranker loaded as fallback")
        except ImportError:
            logger.error("FlagReranking not installed. Install: pip install -U FlagEmbedding")
            raise

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int | None = None,
    ) -> list[tuple[Document, float]]:
        """Re-rank documents by relevance to query.

        Returns list of (document, score) sorted descending by score.
        """
        if not documents:
            return []

        top_k = top_k or len(documents)

        # Try BGE reranker path
        try:
            return self._rerank_with_bge_reranker(query, documents, top_k)
        except Exception:
            pass

        # Fallback to transformer cross-encoder
        try:
            return self._rerank_with_cross_encoder(query, documents, top_k)
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return [(doc, 0.0) for doc in documents[:top_k]]

    def _rerank_with_bge_reranker(self, query: str, documents: list[Document], top_k: int):
        """Use FlagReranking for BGE reranker."""
        pairs = [[query, doc.page_content] for doc in documents]
        scores = self._bge_reranker.compute_score(pairs)
        if isinstance(scores, float):
            scores = [scores]

        scored = list(zip(documents, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def _rerank_with_cross_encoder(self, query: str, documents: list[Document], top_k: int):
        """Use HuggingFace cross-encoder."""
        self._lazy_load()

        import torch

        pairs = [[query, doc.page_content] for doc in documents]
        inputs = self._tokenizer(
            pairs, padding=True, truncation=True, return_tensors="pt", max_length=512
        )

        with torch.no_grad():
            outputs = self._model(**inputs)
            scores = outputs.logits.squeeze(-1).tolist()

        if isinstance(scores, float):
            scores = [scores]

        scored = list(zip(documents, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def rerank_with_scores(self, query: str, documents: list[Document], top_k: int | None = None):
        """Re-rank and return only top_k documents (scores discarded)."""
        scored = self.rerank(query, documents, top_k)
        return [doc for doc, _ in scored]


class RerankerPipeline:
    """Full RAG pipeline: retrieve → re-rank → return."""

    def __init__(
        self,
        retriever,
        reranker: CrossEncoderReranker | None = None,
    ):
        self.retriever = retriever
        self.reranker = reranker or CrossEncoderReranker()

    def search(self, query: str, k: int = 5, rerank_k: int | None = None) -> list[Document]:
        """Retrieve and optionally re-rank."""
        # Initial retrieval with larger pool for re-ranking
        pool_k = k * 3 if self.reranker else k
        docs = self.retriever.invoke(query)[:pool_k]

        if self.reranker and len(docs) > 1:
            docs = self.reranker.rerank_with_scores(query, docs, top_k=k)

        return docs[:k]


# Default global instance
reranker = CrossEncoderReranker()
