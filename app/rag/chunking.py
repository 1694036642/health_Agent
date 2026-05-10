"""
Advanced chunking strategies for RAG.

Strategies:
1. RecursiveChunker - Hierarchical splitting with multiple separators
2. SemanticChunker - Sentence boundary aware with embedding similarity
3. ChineseChunker - Optimized for Chinese text (medical domain)
"""

import logging
import re
from typing import Callable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class RecursiveChunker:
    """Recursive character text splitter with configurable chunk sizes."""

    def __init__(
        self,
        chunk_size: int = 300,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", "；", "，", "、", " "]

    def split_documents(self, documents: list[Document]) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
        )
        return splitter.split_documents(documents)

    def split_text(self, text: str) -> list[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
        )
        return splitter.split_text(text)


class ChineseMedicalChunker:
    """Chunker optimized for Chinese medical Q&A text.

    Preserves Q&A pairs when possible, splits only when exceeding max_length.
    """

    def __init__(self, max_length: int = 500, min_length: int = 50):
        self.max_length = max_length
        self.min_length = min_length
        # Chinese sentence-ending punctuation
        self.sentence_end = re.compile(r"[。！？!?\n]")

    def split_documents(self, documents: list[Document]) -> list[Document]:
        result = []
        for doc in documents:
            chunks = self._split_content(doc.page_content)
            for chunk in chunks:
                result.append(Document(page_content=chunk, metadata=doc.metadata.copy()))
        return result

    def _split_content(self, text: str) -> list[str]:
        if len(text) <= self.max_length:
            return [text]

        # Try to split on sentence boundaries
        sentences = self.sentence_end.split(text)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        current = ""
        for sent in sentences:
            if len(current) + len(sent) < self.max_length:
                current += sent + "。"
            else:
                if current:
                    chunks.append(current)
                current = sent + "。" if len(sent) < self.max_length else sent[: self.max_length]

        if current and len(current) >= self.min_length:
            chunks.append(current)

        return chunks if chunks else [text[: self.max_length]]


class SemanticChunker:
    """Split text at semantic boundaries using embedding similarity.

    Groups consecutive sentences where cosine similarity between
    their embeddings stays above a threshold.
    """

    def __init__(
        self,
        embedding_fn: Callable[[str], list[float]],
        threshold: float = 0.6,
        max_chunk_size: int = 500,
        buffer_size: int = 1,
    ):
        self.embedding_fn = embedding_fn
        self.threshold = threshold
        self.max_chunk_size = max_chunk_size
        self.buffer_size = buffer_size  # sentences to look ahead

    def split_text(self, text: str) -> list[str]:
        sentences = re.split(r"(?<=[。！？!?\n])\s*", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) <= 1:
            return [text]

        chunks = []
        current = [sentences[0]]
        current_emb = self.embedding_fn(sentences[0])

        for i in range(1, len(sentences)):
            sent_emb = self.embedding_fn(sentences[i])

            from numpy import dot
            from numpy.linalg import norm

            sim = dot(current_emb, sent_emb) / (norm(current_emb) * norm(sent_emb) + 1e-8)

            if sim < self.threshold or len("".join(current)) > self.max_chunk_size:
                chunks.append("".join(current))
                current = [sentences[i]]
                current_emb = sent_emb
            else:
                current.append(sentences[i])
                # Rolling average of embedding
                current_emb = [
                    (a + b) / 2 for a, b in zip(current_emb, sent_emb)
                ]

        if current:
            chunks.append("".join(current))

        return chunks


def create_chunker(
    strategy: str = "recursive",
    chunk_size: int = 300,
    chunk_overlap: int = 50,
    **kwargs,
) -> RecursiveChunker | ChineseMedicalChunker:
    """Factory function for chunkers."""
    if strategy == "chinese_medical":
        return ChineseMedicalChunker(
            max_length=kwargs.get("max_length", 500),
            min_length=kwargs.get("min_length", 50),
        )
    if strategy == "semantic":
        logger.warning("SemanticChunker requires embedding_fn at call time, use the class directly")
    return RecursiveChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=kwargs.get("separators"),
    )
