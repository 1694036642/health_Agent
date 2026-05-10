import logging

from fastapi import APIRouter, Depends, Query

from app.core.security import get_current_user
from app.database.models import User
from app.schemas.chat import RAGRequest
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag", tags=["rag"])


@router.post("/query")
async def rag_query(body: RAGRequest, user: User = Depends(get_current_user)):
    return await RAGService.query_stream(
        query=body.query,
        k=body.k,
        use_reranker=True,
    )


@router.get("/stats")
async def rag_stats_route(user: User = Depends(get_current_user)):
    return RAGService.get_retrieval_config()
