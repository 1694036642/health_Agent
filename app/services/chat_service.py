"""Chat business logic service."""

import json
import logging
from datetime import datetime, timezone
from typing import AsyncGenerator

from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.crud import (
    get_conversation,
    create_conversation as db_create_conversation,
    list_user_conversations,
    get_conversation_messages,
    save_message,
    delete_conversation as db_delete_conversation,
)
from app.memory import store_short_term_memory
from app.agents.medical_agent import stream_agent_response

logger = logging.getLogger(__name__)


class ChatService:
    """Handles conversation and chat message business logic."""

    def __init__(self, db: AsyncSession, agent):
        self.db = db
        self.agent = agent

    async def list_conversations(self, user_id: int):
        convs = await list_user_conversations(self.db, user_id)
        return [
            {
                "id": c.id,
                "title": c.title,
                "created_at": c.created_at.isoformat(),
                "updated_at": c.updated_at.isoformat(),
                "message_count": len(c.messages),
            }
            for c in convs
        ]

    async def create_conversation(self, user_id: int, title: str = "New conversation"):
        conv = await db_create_conversation(self.db, user_id, title)
        return {
            "id": conv.id,
            "title": conv.title,
            "created_at": conv.created_at.isoformat(),
            "updated_at": conv.updated_at.isoformat(),
            "messages": [],
        }

    async def get_conversation(self, conv_id: str, user_id: int):
        from fastapi import HTTPException

        conv = await get_conversation(self.db, conv_id, user_id)
        if not conv:
            raise HTTPException(404, "Conversation not found")

        msgs = await get_conversation_messages(self.db, conv_id)
        return {
            "id": conv.id,
            "title": conv.title,
            "created_at": conv.created_at.isoformat(),
            "messages": [
                {"role": m.role, "content": m.content, "created_at": m.created_at.isoformat()}
                for m in msgs
            ],
        }

    async def delete_conversation(self, conv_id: str, user_id: int):
        from fastapi import HTTPException

        deleted = await db_delete_conversation(self.db, conv_id, user_id)
        if not deleted:
            raise HTTPException(404, "Conversation not found")

        # Clean Redis memory
        try:
            from app.database.session import get_redis
            redis = await get_redis()
            await redis.delete(f"memory:{user_id}:{conv_id}:recent")
        except Exception:
            pass

        return {"ok": True}

    async def chat_stream(self, conv_id: str, user_id: int, message: str):
        """Process chat message and return SSE streaming response."""
        from fastapi import HTTPException

        if self.agent is None:
            raise HTTPException(503, "Agent is not available")

        conv = await get_conversation(self.db, conv_id, user_id)
        if not conv:
            raise HTTPException(404, "Conversation not found")

        # Save user message
        await save_message(self.db, conv_id, "user", message)

        # Update timestamp & auto-title
        conv.updated_at = datetime.now(timezone.utc)
        if conv.title == "New conversation":
            conv.title = (message[:60] + "…") if len(message) > 60 else message
        await self.db.commit()

        # Redis short-term memory
        await store_short_term_memory(user_id, conv_id, "user", message)

        # Load history
        db_messages = [
            {"role": m.role, "content": m.content}
            for m in await get_conversation_messages(self.db, conv_id)
        ]

        async def generate():
            full_reply = ""
            try:
                async for event in stream_agent_response(self.agent, db_messages):
                    yield event
                    try:
                        data = json.loads(event[6:])
                        if data["type"] == "token":
                            full_reply += data["content"]
                    except Exception:
                        pass
            finally:
                if full_reply.strip():
                    await save_message(self.db, conv_id, "assistant", full_reply)
                    await store_short_term_memory(user_id, conv_id, "assistant", full_reply)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
