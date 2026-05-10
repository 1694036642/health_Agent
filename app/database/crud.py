from sqlalchemy import select, delete, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database.models import User, Conversation, Message, new_conversation_id


# ---- User ----

async def get_user_by_username(db: AsyncSession, username: str) -> User | None:
    result = await db.execute(select(User).where(User.username == username))
    return result.scalar_one_or_none()


async def get_user_by_id(db: AsyncSession, user_id: int) -> User | None:
    result = await db.execute(select(User).where(User.id == user_id))
    return result.scalar_one_or_none()


async def count_users(db: AsyncSession) -> int:
    result = await db.execute(select(func.count(User.id)))
    return result.scalar()


async def create_user(db: AsyncSession, username: str, password_hash: str, display_name: str, role: str) -> User:
    user = User(username=username, password_hash=password_hash, display_name=display_name, role=role)
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


async def list_all_users(db: AsyncSession):
    result = await db.execute(
        select(User)
        .options(selectinload(User.conversations))
        .order_by(User.created_at.desc())
    )
    return result.scalars().all()


async def update_user_role(db: AsyncSession, user_id: int, role: str) -> User | None:
    user = await get_user_by_id(db, user_id)
    if user:
        user.role = role
        await db.commit()
    return user


async def delete_user_cascade(db: AsyncSession, user_id: int) -> bool:
    user = await get_user_by_id(db, user_id)
    if not user:
        return False
    await db.execute(delete(Conversation).where(Conversation.user_id == user.id))
    await db.delete(user)
    await db.commit()
    return True


# ---- Conversation ----

async def create_conversation(db: AsyncSession, user_id: int, title: str = "New conversation") -> Conversation:
    conv = Conversation(id=new_conversation_id(), user_id=user_id, title=title)
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return conv


async def get_conversation(db: AsyncSession, conv_id: str, user_id: int) -> Conversation | None:
    result = await db.execute(
        select(Conversation).where(Conversation.id == conv_id, Conversation.user_id == user_id)
    )
    return result.scalar_one_or_none()


async def list_user_conversations(db: AsyncSession, user_id: int):
    result = await db.execute(
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .options(selectinload(Conversation.messages))
        .order_by(Conversation.updated_at.desc())
    )
    return result.scalars().all()


async def delete_conversation(db: AsyncSession, conv_id: str, user_id: int) -> bool:
    conv = await get_conversation(db, conv_id, user_id)
    if not conv:
        return False
    await db.delete(conv)
    await db.commit()
    return True


async def update_conversation_title(db: AsyncSession, conv: Conversation):
    """Touch updated_at and auto-title if still default."""
    from datetime import datetime, timezone

    conv.updated_at = datetime.now(timezone.utc)
    await db.commit()


# ---- Message ----

async def save_message(db: AsyncSession, conversation_id: str, role: str, content: str) -> Message:
    msg = Message(conversation_id=conversation_id, role=role, content=content)
    db.add(msg)
    await db.commit()
    return msg


async def get_conversation_messages(db: AsyncSession, conversation_id: str):
    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at)
    )
    return result.scalars().all()
