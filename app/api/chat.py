import logging

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import get_current_user
from app.database.session import get_db
from app.database.models import User
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService
from app.agents.medical_agent import create_agent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])

# Global agent instance
agent = None


def init_agent():
    global agent
    if agent is None:
        agent = create_agent()
    return agent


@router.post("")
async def chat(
    req: ChatRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    global agent
    if agent is None:
        agent = init_agent()

    service = ChatService(db, agent)
    return await service.chat_stream(req.conversation_id, user.id, req.message)
