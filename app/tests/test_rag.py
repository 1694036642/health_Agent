"""Tests for RAG modules: chunking, embedding, reranker, evaluation metrics."""

from app.rag.chunking import RecursiveChunker, ChineseMedicalChunker


class TestRecursiveChunker:
    def test_split_text(self):
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10, separators=[" "])
        text = "A " * 200  # spaces as separators
        chunks = chunker.split_text(text)
        # RecursiveCharacterTextSplitter merges tokens up to chunk_size
        assert all(len(c) <= 120 for c in chunks)  # chunk_size + overlap

    def test_split_empty(self):
        chunker = RecursiveChunker()
        chunks = chunker.split_text("")
        assert chunks == []

    def test_chinese_split(self):
        chunker = RecursiveChunker(
            chunk_size=100, chunk_overlap=10,
            separators=["\n\n", "。", "；", "，"],
        )
        text = "今天天气很好。我们去公园散步。然后回家吃饭。"
        chunks = chunker.split_text(text)
        assert len(chunks) >= 1


class TestChineseMedicalChunker:
    def test_short_text(self):
        chunker = ChineseMedicalChunker(max_length=500)
        text = "患者咳嗽三天，伴有发热。"
        chunks = chunker._split_content(text)
        assert chunks == [text]

    def test_long_text(self):
        chunker = ChineseMedicalChunker(max_length=30, min_length=10)
        text = "患者咳嗽三天，伴有发热。体温38.5度。需要进一步检查血常规。建议休息。多喝水。"
        chunks = chunker._split_content(text)
        assert len(chunks) >= 2


class TestRAGEvaluationMetrics:
    def test_mrr_perfect(self):
        ranked = [[1, 1, 1], [1, 0, 0], [0, 0, 1]]
        from app.rag.evaluation import mean_reciprocal_rank
        mrr = mean_reciprocal_rank(ranked)
        assert 0 < mrr <= 1

    def test_mrr_no_relevant(self):
        from app.rag.evaluation import mean_reciprocal_rank
        assert mean_reciprocal_rank([[0, 0], [0, 0]]) == 0.0

    def test_ndcg_at_k(self):
        from app.rag.evaluation import ndcg_at_k
        ranked = [[3, 2, 1], [1, 0, 1]]
        ndcg = ndcg_at_k(ranked, k=3)
        assert 0 <= ndcg <= 1

    def test_map(self):
        from app.rag.evaluation import mean_average_precision
        ranked = [[1, 0, 1], [0, 1, 0]]
        map_score = mean_average_precision(ranked)
        assert 0 <= map_score <= 1

    def test_hit_rate(self):
        from app.rag.evaluation import hit_rate
        assert hit_rate([[0, 0, 1], [0, 0, 0]], k=3) == 0.5
        assert hit_rate([[0, 0, 0], [0, 0, 0]], k=3) == 0.0

    def test_precision_recall_at_k(self):
        from app.rag.evaluation import precision_at_k, recall_at_k
        ranked = [[1, 1, 0, 0], [1, 0, 1, 0]]
        p = precision_at_k(ranked, k=4)
        r = recall_at_k(ranked, k=4)
        assert 0 <= p <= 1
        assert 0 <= r <= 1

    def test_faithfulness_scorer_heuristic(self):
        from app.rag.evaluation import FaithfulnessScorer
        scorer = FaithfulnessScorer()
        result = scorer.score(
            "患者应该多喝水并休息。",
            ["医生建议患者多喝水休息。多喝水有助于恢复。"],
        )
        assert "faithfulness_score" in result
        assert 0 <= result["faithfulness_score"] <= 1

    def test_answer_relevance_scorer_heuristic(self):
        from app.rag.evaluation import AnswerRelevanceScorer
        scorer = AnswerRelevanceScorer()
        result = scorer.score("发烧怎么办？", "建议休息和多喝水。")
        assert "relevance_score" in result

    def test_evaluator_full_report(self):
        from app.rag.evaluation import RAGEvaluator
        evaluator = RAGEvaluator()
        report = evaluator.full_report(
            questions=["test"],
            answers=["answer"],
            contexts_list=[["context"]],
            retrieved_docs=[["doc1", "doc2"]],
            relevant_docs=[["doc1"]],
        )
        assert "mrr" in report
        assert "ndcg@5" in report
        assert "avg_faithfulness" in report
        assert "num_queries" in report
