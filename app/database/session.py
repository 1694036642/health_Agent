"""
Database session management.

Supports:
- MySQL (async via aiomysql) — production
- SQLite (async via aiosqlite) — local dev, no server needed
"""

import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.core.config import settings

logger = logging.getLogger(__name__)

# Determine if we're using SQLite
_is_sqlite = settings.database_url.startswith("sqlite")

# SQLite needs special connect args
_connect_args = {}
if _is_sqlite:
    _connect_args["check_same_thread"] = False

engine = create_async_engine(
    settings.database_url,
    echo=False,
    pool_size=10 if not _is_sqlite else 1,
    max_overflow=20 if not _is_sqlite else 0,
    connect_args=_connect_args if _is_sqlite else {},
)


class Base(DeclarativeBase):
    pass


async def init_db():
    """Create all tables. Safe to call on every startup (CREATE IF NOT EXISTS)."""
    from app.database.models import User, Conversation, Message  # noqa: F401

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created / verified (engine: %s)", "SQLite" if _is_sqlite else "MySQL")


async def get_db():
    """Get an async database session.

    Yields:
        AsyncSession: A new database session.
    """
    async_session = async_sessionmaker(engine, expire_on_commit=False)
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()


_redis = None


async def get_redis():
    """Get the Redis connection.

    Returns a redis instance, or None if Redis is not configured/available.
    """
    global _redis

    if not settings.redis_url:
        logger.debug("Redis URL not configured, skipping")
        return None

    if _redis is not None:
        return _redis

    try:
        import redis.asyncio as aioredis

        _redis = aioredis.from_url(settings.redis_url, decode_responses=True, socket_connect_timeout=3)
        await _redis.ping()
        logger.info("Redis connected")
        return _redis
    except Exception as e:
        logger.warning("Redis not available (running without Redis): %s", e)
        _redis = None  # Don't retry on every call
        return None


async def close_redis():
    global _redis
    if _redis is not None:
        try:
            await _redis.close()
        except Exception:
            pass
        _redis = None


async def close_db():
    await engine.dispose()
