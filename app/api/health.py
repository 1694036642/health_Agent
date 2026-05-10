"""
Health check and readiness endpoints for Kubernetes / Docker health probes.
"""

import logging

from fastapi import APIRouter

from app.core.response import api_response
from app.rag import is_ready as kb_is_ready
from app.rag import stats as kb_stats

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get("/health")
async def health():
    """Liveness probe — always returns 200 if the process is alive."""
    return api_response({"status": "alive"})


@router.get("/ready")
async def readiness():
    """Readiness probe — returns 200 only when all dependencies are ready."""
    issues: list[str] = []

    # Check database connectivity
    try:
        from app.database.session import get_db
        from sqlalchemy import text

        async for session in get_db():
            await session.execute(text("SELECT 1"))
            break
    except Exception as e:
        issues.append(f"database: {e}")

    # Check Redis
    try:
        from app.database.session import get_redis

        redis = await get_redis()
        if redis is None:
            issues.append("redis: not configured")
        else:
            await redis.ping()
    except Exception as e:
        issues.append(f"redis: {e}")

    # Check knowledge base
    kb_ready = kb_is_ready()
    kb_info = kb_stats()

    if not kb_ready:
        issues.append("knowledge_base: not ready")

    result = {
        "status": "ready" if not issues else "degraded",
        "dependencies": {
            "database": "ok" if "database" not in str(issues) else "error",
            "redis": "ok" if "redis" not in str(issues) else "error",
            "knowledge_base": {
                "ready": kb_ready,
                "vectors": kb_info.get("vectors", 0),
            },
        },
    }

    if issues:
        result["issues"] = issues

    from app.core.response import api_response as ok

    return ok(result)
