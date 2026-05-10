from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import get_current_user
from app.database.session import get_db
from app.database.models import User
from app.schemas.chat import NewConversationRequest
from app.services.chat_service import ChatService
from app.api.chat import agent

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


@router.get("")
async def list_conversations(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = ChatService(db, agent)
    return await service.list_conversations(user.id)


@router.post("")
async def create_conversation_route(
    body: NewConversationRequest | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = ChatService(db, agent)
    return await service.create_conversation(user.id, body.title if body else "New conversation")


@router.get("/{conv_id}")
async def get_conversation_route(
    conv_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = ChatService(db, agent)
    return await service.get_conversation(conv_id, user.id)


@router.delete("/{conv_id}")
async def delete_conversation_route(
    conv_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = ChatService(db, agent)
    return await service.delete_conversation(conv_id, user.id)
