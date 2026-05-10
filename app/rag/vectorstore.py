import logging

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import KB_DIR
from app.rag.embedding import create_embeddings
from app.rag.loader import load_all_documents

logger = logging.getLogger(__name__)


def build_vector_store(documents: list[dict]):
    """Build FAISS vector store, save to disk, return vector store."""
    if not documents:
        logger.error("没有文档可索引")
        return None

    lc_docs = [Document(page_content=d["content"], metadata=d["metadata"]) for d in documents]

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50, separators=["\n\n", "\n", "。"])
    split_docs = splitter.split_documents(lc_docs)
    logger.info(f"  分块后: {len(split_docs)} 个片段")

    logger.info("  下载嵌入模型并建立索引（首次较慢，约2-5分钟）...")
    embeddings = create_embeddings()

    import math
    batch_size = 1000
    total = len(split_docs)
    n_batches = math.ceil(total / batch_size)
    vs = None
    for i in range(0, total, batch_size):
        batch = split_docs[i : i + batch_size]
        batch_no = i // batch_size + 1
        print(f"  嵌入第 {batch_no}/{n_batches} 批 ({len(batch)} 条)...", flush=True)
        if vs is None:
            vs = FAISS.from_documents(batch, embeddings)
        else:
            vs.add_documents(batch)
        print(f"    ✓ 累计 {vs.index.ntotal} 个向量", flush=True)
    logger.info(f"  索引完成: {vs.index.ntotal} 个向量")

    index_path = KB_DIR / ".vector_index"
    vs.save_local(str(index_path))
    logger.info(f"  索引已缓存到 {index_path}")

    return vs


def load_vector_store():
    """Load cached index, or build from scratch."""
    index_path = KB_DIR / ".vector_index"
    if index_path.exists():
        embeddings = create_embeddings()
        logger.info("加载本地缓存的向量索引...")
        vs = FAISS.load_local(str(index_path), embeddings, allow_dangerous_deserialization=True)
        logger.info(f"  加载完成: {vs.index.ntotal} 个向量")
        return vs
    else:
        logger.info("首次运行，构建向量索引...")
        docs = load_all_documents()
        return build_vector_store(docs)
