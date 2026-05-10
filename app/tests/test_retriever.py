"""Tests for retriever modules."""

from app.rag.retriever import DenseRetriever, BM25Retriever_, HybridRetriever


class TestDenseRetriever:
    def test_empty_store(self):
        retriever = DenseRetriever(k=5)
        assert retriever._get_relevant_documents("test") == []

    def test_with_store_after_init(self):
        """Set vector_store after init to avoid pydantic type validation."""
        from langchain_core.documents import Document

        class FakeStore:
            """Duck-typed FAISS-like object."""
            def similarity_search(self, query, k=5):
                return [Document(page_content=f"result for {query}")]

        retriever = DenseRetriever(k=2)
        object.__setattr__(retriever, "vector_store", FakeStore())
        docs = retriever._get_relevant_documents("test")
        assert len(docs) == 1
        assert "test" in docs[0].page_content


class TestBM25Retriever:
    def test_empty(self):
        retriever = BM25Retriever_(k=5)
        assert retriever._get_relevant_documents("test") == []


class TestHybridRetriever:
    def test_only_dense(self):
        from langchain_core.documents import Document

        class FakeStore:
            def similarity_search(self, query, k=5):
                return [Document(page_content="dense result")]

        dense = DenseRetriever(k=2)
        object.__setattr__(dense, "vector_store", FakeStore())

        hybrid = HybridRetriever(k=2, dense_weight=1.0, bm25_weight=0.0)
        object.__setattr__(hybrid, "dense_retriever", dense)
        docs = hybrid._get_relevant_documents("test")
        assert len(docs) == 1
        assert "dense" in docs[0].page_content
