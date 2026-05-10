import json
import logging

from app.database.session import get_redis

logger = logging.getLogger(__name__)

MEMORY_TTL = 3600 * 4  # 4 hours
MAX_MEMORY_MSGS = 10


async def store_short_term_memory(user_id: int, conv_id: str, role: str, content: str):
    """Store recent messages in Redis for quick context retrieval."""
    try:
        redis = await get_redis()
        if redis is None:
            return  # Redis not available, skip
        key = f"memory:{user_id}:{conv_id}:recent"
        entry = json.dumps({"role": role, "content": content[:500]}, ensure_ascii=False)
        await redis.lpush(key, entry)
        await redis.ltrim(key, 0, MAX_MEMORY_MSGS - 1)
        await redis.expire(key, MEMORY_TTL)
    except Exception as e:
        logger.warning("Redis memory store failed: %s", e)


async def get_short_term_memory(user_id: int, conv_id: str) -> list[dict]:
    """Retrieve recent short-term memory from Redis."""
    try:
        redis = await get_redis()
        if redis is None:
            return []
        key = f"memory:{user_id}:{conv_id}:recent"
        items = await redis.lrange(key, 0, -1)
        return [json.loads(item) for item in reversed(items)]
    except Exception:
        return []
