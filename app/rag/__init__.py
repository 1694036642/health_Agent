"""
RAG public API.

Initializes the retriever manager on startup (async, non-blocking) and exposes
search_knowledge, init_knowledge_base, is_ready, stats.
"""

import logging
import threading

from app.core.config import KB_DIR
from app.rag.retriever import retriever_manager

logger = logging.getLogger(__name__)

_ready = False
_loading = False
_total_docs = 0


def search_knowledge(query: str, k: int = 5) -> tuple[str, list[dict]]:
    """Search knowledge base. Returns (formatted_text, raw_results)."""
    if not _ready or retriever_manager.retriever is None:
        return "知识库尚未加载，请稍后再试。", []

    try:
        results = retriever_manager.retriever.invoke(query)
        if not results:
            return "未找到相关信息，请换个问法试试。", []

        parts = []
        raw = []
        for i, doc in enumerate(results[:k], 1):
            t = doc.metadata.get("type", "")
            label = {"medical_qa": "医疗问答", "hospital": "医疗机构", "price": "价格信息"}.get(t, "参考")
            header = f"── {label} {i} ──"
            parts.append(f"{header}\n{doc.page_content}")
            raw.append({"type": t, "content": doc.page_content[:200], "score": doc.metadata.get("score", "")})

        return "\n\n".join(parts), raw
    except Exception as e:
        logger.error(f"检索错误: {e}")
        return f"检索出错: {e}", []


def search_knowledge_text(query: str, k: int = 5) -> str:
    """Search and return plain text."""
    text, _ = search_knowledge(query, k)
    return text


def _build_kb_background():
    """Build knowledge base in background thread."""
    global _ready, _total_docs, _loading

    try:
        index_path = KB_DIR / ".vector_index"
        if index_path.exists():
            logger.info("Loading cached vector index...")
            retriever_manager.build_or_load_dense()
            retriever_manager.build_bm25()
        else:
            logger.info("Step 1/4: Loading documents from knowledge base...")
            print("[KB] Step 1/4: Loading documents...", flush=True)
            from app.rag.loader import load_all_documents
            docs = load_all_documents()
            if not docs:
                logger.warning("No documents found in knowledge base directory")
                print("[KB] No documents found, skipping.", flush=True)
                _loading = False
                return
            logger.info(f"Step 1/4: Loaded {len(docs)} documents")

            logger.info("Step 2/4: Building FAISS vector index (embeddings)...")
            print(f"[KB] Step 2/4: Building FAISS index with {len(docs)} docs...", flush=True)
            retriever_manager.build_or_load_dense(documents=docs)
            logger.info("Step 2/4: FAISS index done")

            logger.info("Step 3/4: Building BM25 sparse index...")
            print("[KB] Step 3/4: Building BM25 index...", flush=True)
            retriever_manager.build_bm25(documents=docs)
            logger.info("Step 3/4: BM25 index done")

        logger.info("Step 4/4: Creating hybrid retriever...")
        print("[KB] Step 4/4: Creating hybrid retriever...", flush=True)

        if retriever_manager.total_vectors > 0 and retriever_manager.is_bm25_available:
            retriever_manager.create_retriever("hybrid", k=5)
            _total_docs = retriever_manager.total_vectors
            _ready = True
            msg = f"知识库就绪: {_total_docs} 个向量（混合检索模式）"
            logger.info(msg)
            print(f"[KB] {msg}", flush=True)
        elif retriever_manager.total_vectors > 0:
            retriever_manager.create_retriever("dense", k=5)
            _total_docs = retriever_manager.total_vectors
            _ready = retriever_manager.retriever is not None
            msg = f"知识库就绪: {_total_docs} 个向量（稠密检索模式）"
            logger.info(msg)
            print(f"[KB] {msg}", flush=True)
        else:
            logger.warning("知识库构建完成但没有向量数据")
            print("[KB] No vector data available", flush=True)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        logger.error(f"知识库初始化失败: {e}\n{tb}")
        print(f"[KB ERROR] {e}", flush=True)
        print(tb, flush=True)
    _loading = False


def init_knowledge_base() -> bool:
    """Initialize on startup. Non-blocking.

    The actual index build runs in a background thread.
    Use is_ready() / stats() to check progress.
    """
    global _loading
    if _loading:
        return False

    # Fast path: load cached indices directly
    index_path = KB_DIR / ".vector_index"
    if index_path.exists():
        try:
            retriever_manager.build_or_load_dense()
            retriever_manager.build_bm25()
            if retriever_manager.total_vectors > 0:
                global _ready, _total_docs
                _total_docs = retriever_manager.total_vectors
                # Use hybrid if BM25 available, otherwise dense
                if retriever_manager.is_bm25_available:
                    retriever_manager.create_retriever("hybrid", k=5)
                    _ready = True
                    logger.info(f"知识库已从缓存加载: {_total_docs} 个向量（混合检索模式）")
                else:
                    retriever_manager.create_retriever("dense", k=5)
                    _ready = retriever_manager.retriever is not None
                    logger.info(f"知识库已从缓存加载: {_total_docs} 个向量（稠密检索模式）")
                return _ready
        except Exception as e:
            logger.warning(f"缓存加载失败，重新构建: {e}")

    # Full build in background (downloads embedding model)
    _loading = True
    thread = threading.Thread(target=_build_kb_background, daemon=True, name="kb-builder")
    thread.start()
    logger.info("知识库正在后台构建中，应用已就绪")
    return False


def is_ready() -> bool:
    return _ready


def stats() -> dict:
    return {"ready": _ready, "vectors": _total_docs, "loading": _loading}
