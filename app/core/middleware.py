"""
Application middleware.

Includes:
1. Request logging (method, path, duration, status)
2. Global exception handler (structured error codes)
3. Rate limiting (Redis-backed for multi-worker support)
4. Request size / input validation
"""

import logging
import time
from collections import defaultdict
from typing import Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import settings

logger = logging.getLogger(__name__)


# ============================================================
#  Request Logging Middleware
# ============================================================

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log all requests with method, path, duration, and status code."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.time()
        response = await call_next(request)
        duration = time.time() - start

        logger.info(
            "request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration=round(duration, 4),
            query=str(request.url.query) if request.url.query else None,
        )
        return response


# ============================================================
#  Global Exception Handler
# ============================================================

class AppException(Exception):
    """Base application exception with status code and detail."""

    def __init__(self, status_code: int = 500, detail: str = "Internal server error"):
        self.status_code = status_code
        self.detail = detail


async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch all unhandled exceptions and return a structured JSON response."""
    from app.core.errors import AppError, ErrorCode

    # Our structured errors
    if isinstance(exc, AppError):
        return JSONResponse(content=exc.to_dict(), status_code=exc.status_code)

    # Legacy AppException
    if isinstance(exc, AppException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": 50000, "message": "internal error", "detail": exc.detail},
        )

    # HTTPException from FastAPI / Starlette
    if isinstance(exc, Exception):
        from fastapi import HTTPException
        if isinstance(exc, HTTPException):
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "code": exc.status_code * 100,
                    "message": "http_error",
                    "detail": exc.detail,
                },
            )

    # Log unexpected errors with traceback
    logger.exception("unhandled_exception", error=str(exc))
    return JSONResponse(
        status_code=500,
        content={"code": 50000, "message": "internal error", "detail": "Internal server error"},
    )


# ============================================================
#  Rate Limiter (Redis-backed, falls back to in-memory)
# ============================================================

class RateLimiter:
    """Sliding window rate limiter.

    Uses Redis when available, falls back to in-memory dict.
    Thread/process-safe only when using Redis backend.
    """

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._memory_store: dict[str, list[float]] = defaultdict(list)

    async def check(self, ip: str) -> bool:
        """Check if request is allowed. Returns True if under limit."""
        # Try Redis first
        try:
            return await self._check_redis(ip)
        except Exception:
            return self._check_memory(ip)

    async def _check_redis(self, ip: str) -> bool:
        from app.database.session import get_redis

        redis = await get_redis()
        if redis is None:
            return self._check_memory(ip)
        key = f"ratelimit:{ip}"
        now = time.time()
        window_start = now - self.window_seconds

        # Remove old entries and add current timestamp
        await redis.zremrangebyscore(key, 0, window_start)
        await redis.zadd(key, {str(now): now})
        await redis.expire(key, self.window_seconds * 2)

        count = await redis.zcard(key)
        return count <= self.max_requests

    def _check_memory(self, ip: str) -> bool:
        now = time.time()
        window_start = now - self.window_seconds
        self._memory_store[ip] = [t for t in self._memory_store[ip] if t > window_start]

        if len(self._memory_store[ip]) >= self.max_requests:
            return False

        self._memory_store[ip].append(now)
        return True

    async def reset(self, ip: str | None = None):
        try:
            from app.database.session import get_redis

            redis = await get_redis()
            if ip:
                await redis.delete(f"ratelimit:{ip}")
            else:
                # Pattern scan (expensive, avoid in production)
                cursor = 0
                while True:
                    cursor, keys = await redis.scan(cursor, match="ratelimit:*")
                    if keys:
                        await redis.delete(*keys)
                    if cursor == 0:
                        break
        except Exception:
            if ip:
                self._memory_store.pop(ip, None)
            else:
                self._memory_store.clear()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limiting middleware using Redis-backed rate limiter."""

    def __init__(self, app: FastAPI, max_requests: int = 60, window_seconds: int = 60):
        super().__init__(app)
        self.limiter = RateLimiter(max_requests, window_seconds)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip static files and health checks
        if request.url.path in ("/", "/health", "/ready", "/docs", "/openapi.json"):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"

        if not await self.limiter.check(client_ip):
            logger.warning("rate_limit_exceeded", ip=client_ip, path=request.url.path)
            return JSONResponse(
                status_code=429,
                content={
                    "code": 42900,
                    "message": "too many requests",
                    "detail": "Please try again later.",
                },
                headers={"Retry-After": str(self.limiter.window_seconds)},
            )

        return await call_next(request)


# ============================================================
#  Input Validation Middleware
# ============================================================

MAX_BODY_SIZE = 100_000  # 100 KB
MAX_MESSAGE_LENGTH = 10_000  # characters


class InputValidationMiddleware(BaseHTTPMiddleware):
    """Validate request body size and chat message length."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip validation for static files and streaming endpoints
        path = request.url.path
        if path in ("/", "/health", "/ready", "/docs", "/openapi.json") or path.startswith("/uploads/"):
            return await call_next(request)

        # Check Content-Length
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_BODY_SIZE:
            return JSONResponse(
                status_code=413,
                content={
                    "code": 42203,
                    "message": "payload too large",
                    "detail": f"Request body exceeds {MAX_BODY_SIZE // 1000}KB limit",
                },
            )

        # Validate chat message length
        if path.endswith("/api/chat") and request.method == "POST":
            try:
                body = await request.json()
                message = body.get("message", "")
                if len(message) > MAX_MESSAGE_LENGTH:
                    return JSONResponse(
                        status_code=422,
                        content={
                            "code": 42201,
                            "message": "message too long",
                            "detail": {
                                "max_length": MAX_MESSAGE_LENGTH,
                                "received": len(message),
                            },
                        },
                    )
            except Exception:
                pass

        return await call_next(request)


# ============================================================
#  Setup helper
# ============================================================

def setup_middleware(app: FastAPI):
    """Register all middleware on the FastAPI app."""
    app.add_middleware(InputValidationMiddleware)
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        RateLimitMiddleware,
        max_requests=60,
        window_seconds=60,
    )
    app.add_exception_handler(Exception, global_exception_handler)
    logger.info(
        "middleware_registered",
        middleware=["request_logging", "rate_limiting", "input_validation", "exception_handler"],
    )
