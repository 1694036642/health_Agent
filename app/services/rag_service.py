"""RAG business logic service."""

import json
import logging

from fastapi.responses import StreamingResponse

from app.rag import search_knowledge, is_ready, stats
from app.rag.retriever import retriever_manager
from app.rag.reranker import reranker
from app.agents.medical_agent import create_llm

logger = logging.getLogger(__name__)


class RAGService:
    """Handles RAG query, retrieval configuration, and evaluation."""

    @staticmethod
    def get_stats() -> dict:
        return stats()

    @staticmethod
    def get_retrieval_config() -> dict:
        current = retriever_manager.retriever
        return {
            "ready": is_ready(),
            "total_vectors": retriever_manager.total_vectors,
            "current_strategy": current.__class__.__name__ if current else None,
        }

    @staticmethod
    async def query_stream(query: str, k: int = 5, use_reranker: bool = False):
        """Execute RAG query, return SSE stream."""
        if not is_ready() or retriever_manager.retriever is None:
            from fastapi import HTTPException
            raise HTTPException(503, "知识库正在加载中，请稍后再试")

        retriever = retriever_manager.retriever

        # Get documents
        pool = retriever.invoke(query)
        if not pool:
            pool = []
        else:
            pool = pool[: k * 3] if use_reranker else pool[:k]

        # Re-rank if enabled
        if use_reranker and len(pool) > 1:
            reranked = reranker.rerank_with_scores(query, pool, top_k=k)
            context_docs = reranked[:k]
        else:
            context_docs = pool[:k]

        # Format context
        parts = []
        for i, doc in enumerate(context_docs, 1):
            t = doc.metadata.get("type", "")
            label = {"medical_qa": "医疗问答", "hospital": "医疗机构", "price": "价格信息"}.get(t, "参考")
            parts.append(f"── {label} {i} ──\n{doc.page_content}")

        context_text = "\n\n".join(parts)

        async def generate():
            yield f"data: {json.dumps({'type': 'context', 'content': context_text}, ensure_ascii=False)}\n\n"

            prompt = f"""你是一个医疗健康助手。请基于以下检索到的知识回答用户的问题。

检索到的相关知识：
{context_text}

用户问题：{query}

请基于检索到的知识回答。如果知识不足以回答，诚实告知。注意你提供的是参考信息，不能替代专业医疗诊断。"""

            llm = create_llm()
            try:
                async for chunk in llm.astream(prompt):
                    if hasattr(chunk, "content") and chunk.content:
                        yield f"data: {json.dumps({'type': 'token', 'content': chunk.content}, ensure_ascii=False)}\n\n"
            except Exception as e:
                logger.exception("RAG streaming error")
                yield f"data: {json.dumps({'type': 'error', 'content': f'生成回答时出错: {str(e)}'}, ensure_ascii=False)}\n\n"

            yield f"data: {json.dumps({'type': 'done', 'content': ''}, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @staticmethod
    async def simple_query(query: str, k: int = 5) -> tuple[str, list[dict]]:
        """Simple synchronous-style query (no streaming)."""
        return search_knowledge(query, k)
