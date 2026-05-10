"""
RAG Evaluation Metrics.

Implements standard RAG evaluation metrics:
- Faithfulness / Answer Fidelity
- Answer Relevance
- Context Precision
- Context Recall
- MRR (Mean Reciprocal Rank)
- NDCG (Normalized Discounted Cumulative Gain)
- MAP (Mean Average Precision)
- Hit Rate
"""

import logging
import math
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ============================================================
#  Retrieval Metrics
# ============================================================

def mean_reciprocal_rank(ranked_relevant: list[list[int]]) -> float:
    """MRR = mean of 1/rank for first relevant document in each query.

    Args:
        ranked_relevant: For each query, a list where 1 = relevant, 0 = not.
    Returns:
        MRR score (0-1).
    """
    if not ranked_relevant:
        return 0.0
    reciprocal_ranks = []
    for ranking in ranked_relevant:
        for rank, rel in enumerate(ranking, 1):
            if rel:
                reciprocal_ranks.append(1.0 / rank)
                break
        else:
            reciprocal_ranks.append(0.0)
    return float(np.mean(reciprocal_ranks))


def ndcg_at_k(ranked_relevant: list[list[int]], k: int = 5) -> float:
    """NDCG@K - Normalized Discounted Cumulative Gain.

    Args:
        ranked_relevant: For each query, list of relevance scores (binary or graded).
        k: Cutoff rank.
    Returns:
        Mean NDCG@K across all queries.
    """
    if not ranked_relevant:
        return 0.0

    def _dcg(scores: list[float], k: int) -> float:
        scores = scores[:k]
        if not scores:
            return 0.0
        return scores[0] + sum(
            s / math.log2(i + 1) for i, s in enumerate(scores[1:], 2)
        )

    ndcgs = []
    for ranking in ranked_relevant:
        ranking = ranking[:k]
        if not ranking:
            ndcgs.append(0.0)
            continue
        dcg = _dcg(ranking, k)
        ideal = sorted(ranking, reverse=True)
        idcg = _dcg(ideal, k)
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(ndcgs))


def mean_average_precision(ranked_relevant: list[list[int]]) -> float:
    """MAP - Mean Average Precision across queries.

    Args:
        ranked_relevant: For each query, list where 1 = relevant, 0 = not.
    Returns:
        MAP score (0-1).
    """
    if not ranked_relevant:
        return 0.0

    aps = []
    for ranking in ranked_relevant:
        total_relevant = sum(ranking)
        if total_relevant == 0:
            aps.append(0.0)
            continue
        correct = 0
        precisions = []
        for rank, rel in enumerate(ranking, 1):
            if rel:
                correct += 1
                precisions.append(correct / rank)
        aps.append(float(np.mean(precisions)) if precisions else 0.0)

    return float(np.mean(aps))


def hit_rate(ranked_relevant: list[list[int]], k: int = 5) -> float:
    """Hit Rate@K: fraction of queries with at least one relevant doc in top-k.

    Args:
        ranked_relevant: For each query, list where 1 = relevant, 0 = not.
        k: Cutoff rank.
    Returns:
        Hit rate (0-1).
    """
    if not ranked_relevant:
        return 0.0
    hits = sum(1 for ranking in ranked_relevant if any(ranking[:k]))
    return hits / len(ranked_relevant)


def precision_at_k(ranked_relevant: list[list[int]], k: int = 5) -> float:
    """Precision@K: fraction of relevant docs in top-k results."""
    if not ranked_relevant:
        return 0.0
    precisions = [sum(r[:k]) / k for r in ranked_relevant]
    return float(np.mean(precisions))


def recall_at_k(ranked_relevant: list[list[int]], k: int = 5) -> float:
    """Recall@K: fraction of all relevant docs found in top-k."""
    if not ranked_relevant:
        return 0.0
    recalls = []
    for ranking in ranked_relevant:
        total_relevant = sum(ranking)
        if total_relevant == 0:
            recalls.append(0.0)
        else:
            recalls.append(sum(ranking[:k]) / total_relevant)
    return float(np.mean(recalls))


# ============================================================
#  Generation Metrics (LLM-as-judge)
# ============================================================

class FaithfulnessScorer:
    """Evaluate whether the generated answer is faithful to the context
    (i.e., no hallucinations / unsupported claims).

    Scores are 0.0 (fully unfaithful) to 1.0 (fully faithful).
    Uses LLM to decompose answer into claims and verify each against context.
    """

    def __init__(self, llm=None):
        self.llm = llm

    def score(self, answer: str, contexts: list[str]) -> dict[str, Any]:
        """Score faithfulness of answer given contexts.

        Returns dict with:
        - faithfulness_score: float 0-1
        - total_claims: int
        - supported_claims: int
        - unsupported_statements: list[str]
        """
        if not self.llm:
            return self._heuristic_score(answer, contexts)

        claim_prompt = f"""请将下面的回答分解为独立的事实陈述（claims），每行一个：

回答：{answer}

仅输出事实陈述，每行一个："""

        try:
            import json

            claims_text = self._call_llm(claim_prompt)
            claims = [c.strip().strip("- ") for c in claims_text.strip().split("\n") if c.strip()]

            if not claims:
                return {"faithfulness_score": 1.0, "total_claims": 0, "supported_claims": 0, "unsupported_statements": []}

            context_text = "\n\n".join(contexts[:3])  # top-3 contexts
            verify_prompt = f"""判断以下每个陈述是否被上下文支持。对每个陈述，输出 "支持" 或 "不支持" 并附简要原因。

上下文：
{context_text[:2000]}

陈述列表：
{chr(10).join(f'{i+1}. {c}' for i, c in enumerate(claims))}

按格式输出：
1. 支持/不支持: 原因
2. 支持/不支持: 原因
..."""

            verify_text = self._call_llm(verify_prompt)
            unsupported = []
            for line in verify_text.strip().split("\n"):
                if "不支持" in line:
                    unsupported.append(line)

            supported = len(claims) - len(unsupported)
            score = supported / len(claims) if claims else 1.0

            return {
                "faithfulness_score": round(score, 4),
                "total_claims": len(claims),
                "supported_claims": supported,
                "unsupported_statements": unsupported,
            }

        except Exception as e:
            logger.warning(f"Faithfulness scoring via LLM failed: {e}")
            return self._heuristic_score(answer, contexts)

    def _heuristic_score(self, answer: str, contexts: list[str]) -> dict[str, Any]:
        """Heuristic fallback: word overlap between answer and context."""
        if not answer or not contexts:
            return {"faithfulness_score": 0.0, "total_claims": 0, "supported_claims": 0, "unsupported_statements": []}

        context_text = " ".join(contexts)
        answer_words = set(self._tokenize(answer))
        context_words = set(self._tokenize(context_text))

        if not answer_words:
            return {"faithfulness_score": 1.0, "total_claims": 1, "supported_claims": 1, "unsupported_statements": []}

        overlap = answer_words & context_words
        score = len(overlap) / len(answer_words) if answer_words else 1.0

        return {
            "faithfulness_score": round(min(score, 1.0), 4),
            "total_claims": len(answer_words),
            "supported_claims": len(overlap),
            "unsupported_statements": list(answer_words - context_words)[:10],
        }

    def _tokenize(self, text: str) -> list[str]:
        import re
        # Simple Chinese + English tokenization
        tokens = re.findall(r"[一-鿿\w]+", text)
        return [t for t in tokens if len(t) > 1]

    def _call_llm(self, prompt: str) -> str:
        if hasattr(self.llm, "invoke"):
            result = self.llm.invoke(prompt)
            if hasattr(result, "content"):
                return result.content
            return str(result)
        return prompt


class AnswerRelevanceScorer:
    """Score how well the generated answer addresses the question."""

    def __init__(self, llm=None):
        self.llm = llm

    def score(self, question: str, answer: str) -> dict[str, Any]:
        """Score answer relevance.

        Returns dict with relevance_score (0-1) and explanation.
        """
        if not self.llm:
            return self._heuristic_score(question, answer)

        prompt = f"""请评估以下回答与问题的相关性。给出 0-10 的分数。

问题：{question}
回答：{answer}

仅输出分数（0-10）和简短原因，格式：分数: X/10, 原因: ..."""

        try:
            result = self._call_llm(prompt)
            import re
            match = re.search(r"(\d+)\s*/?\s*10", result)
            if match:
                score = int(match.group(1)) / 10.0
            else:
                score = 0.5
            return {"relevance_score": round(score, 4), "explanation": result[:200]}
        except Exception as e:
            logger.warning(f"Answer relevance scoring failed: {e}")
            return self._heuristic_score(question, answer)

    def _heuristic_score(self, question: str, answer: str) -> dict[str, Any]:
        """Word overlap heuristic."""
        import re
        q_words = set(re.findall(r"[一-鿿\w]+", question))
        a_words = set(re.findall(r"[一-鿿\w]+", answer))
        if not q_words:
            return {"relevance_score": 0.5, "explanation": "Heuristic: no question words"}
        overlap = len(q_words & a_words) / len(q_words)
        return {"relevance_score": round(min(overlap, 1.0), 4), "explanation": "Heuristic word overlap"}

    def _call_llm(self, prompt: str) -> str:
        if hasattr(self.llm, "invoke"):
            result = self.llm.invoke(prompt)
            if hasattr(result, "content"):
                return result.content
            return str(result)
        return prompt


# ============================================================
#  Composite Evaluator
# ============================================================

class RAGEvaluator:
    """Composite RAG evaluation pipeline."""

    def __init__(self, llm=None):
        self.faithfulness = FaithfulnessScorer(llm=llm)
        self.relevance = AnswerRelevanceScorer(llm=llm)

    def evaluate_retrieval(
        self,
        queries: list[str],
        retrieved_docs: list[list[str]],
        relevant_docs: list[list[str]],
    ) -> dict[str, float]:
        """Evaluate retrieval quality given ground-truth relevance judgments.

        Args:
            queries: List of query strings.
            retrieved_docs: For each query, list of retrieved doc IDs or contents.
            relevant_docs: For each query, list of ground-truth relevant doc IDs/contents.

        Returns dict of metric names to scores.
        """
        # Convert to binary relevance judgments
        relevance_judgments = []
        for retrieved, relevant in zip(retrieved_docs, relevant_docs):
            relevant_set = set(r[:100] for r in relevant)
            judgments = [1 if r[:100] in relevant_set else 0 for r in retrieved]
            relevance_judgments.append(judgments)

        return {
            "mrr": mean_reciprocal_rank(relevance_judgments),
            "ndcg@5": ndcg_at_k(relevance_judgments, k=5),
            "ndcg@10": ndcg_at_k(relevance_judgments, k=10),
            "map": mean_average_precision(relevance_judgments),
            "hit_rate@5": hit_rate(relevance_judgments, k=5),
            "precision@5": precision_at_k(relevance_judgments, k=5),
            "recall@5": recall_at_k(relevance_judgments, k=5),
        }

    def evaluate_generation(
        self,
        questions: list[str],
        answers: list[str],
        contexts_list: list[list[str]],
    ) -> dict[str, float]:
        """Evaluate generation quality.

        Args:
            questions: List of user questions.
            answers: List of generated answers.
            contexts_list: For each answer, list of retrieved context strings.

        Returns dict of metric names to average scores.
        """
        faith_scores = []
        relevance_scores = []

        for q, a, ctx in zip(questions, answers, contexts_list):
            faith = self.faithfulness.score(a, ctx)
            rel = self.relevance.score(q, a)
            faith_scores.append(faith.get("faithfulness_score", 0))
            relevance_scores.append(rel.get("relevance_score", 0))

        return {
            "avg_faithfulness": round(float(np.mean(faith_scores)), 4),
            "avg_answer_relevance": round(float(np.mean(relevance_scores)), 4),
            "faithfulness_scores": faith_scores,
            "relevance_scores": relevance_scores,
        }

    def full_report(
        self,
        questions: list[str],
        answers: list[str],
        contexts_list: list[list[str]],
        retrieved_docs: list[list[str]],
        relevant_docs: list[list[str]],
    ) -> dict[str, Any]:
        """Full RAG evaluation report combining retrieval and generation metrics."""
        retrieval_metrics = self.evaluate_retrieval(questions, retrieved_docs, relevant_docs)
        generation_metrics = self.evaluate_generation(questions, answers, contexts_list)
        return {
            **retrieval_metrics,
            **generation_metrics,
            "num_queries": len(questions),
        }
