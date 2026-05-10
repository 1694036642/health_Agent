"""
Structured error codes for the AI Chat API.

All API errors return:
    {"code": <int>, "message": <str>, "detail": <any>}

Code ranges:
    40xxx — Client errors (auth, validation, rate limit)
    50xxx — Server errors (internal, external service)
"""

from enum import IntEnum


class ErrorCode(IntEnum):
    """Canonical error codes."""

    # --- 200 — Success (for reference) ---
    SUCCESS = 0

    # --- 40xxx — Client errors ---
    UNAUTHORIZED = 40100
    TOKEN_EXPIRED = 40101
    TOKEN_INVALID = 40102
    FORBIDDEN = 40300
    ADMIN_REQUIRED = 40301
    NOT_FOUND = 40400
    CONVERSATION_NOT_FOUND = 40401
    USER_NOT_FOUND = 40402
    RATE_LIMITED = 42900

    # --- 42xxx — Validation ---
    VALIDATION_ERROR = 42200
    MESSAGE_TOO_LONG = 42201
    INVALID_FILE_TYPE = 42202
    FILE_TOO_LARGE = 42203
    USERNAME_TAKEN = 42210
    INVALID_CREDENTIALS = 42211

    # --- 50xxx — Server errors ---
    INTERNAL_ERROR = 50000
    AGENT_UNAVAILABLE = 50300
    KB_NOT_READY = 50301
    LLM_ERROR = 50200
    DB_ERROR = 50201
    REDIS_ERROR = 50202

    # --- 52xxx — External service ---
    EMBEDDING_ERROR = 52000
    RERANKER_ERROR = 52001


class AppError(Exception):
    """Application-level error with code, message, and optional detail.

    Usage:
        raise AppError(ErrorCode.NOT_FOUND, "Conversation not found")
        raise AppError(ErrorCode.MESSAGE_TOO_LONG, detail={"max_length": 10000})
    """

    def __init__(
        self,
        code: ErrorCode,
        message: str = "",
        detail: object = None,
        status_code: int | None = None,
    ):
        self.code = code
        self.message = message or code.name.lower().replace("_", " ")
        self.detail = detail
        self.status_code = status_code or (int(str(code)[:3]) if code >= 40000 else 500)
        super().__init__(self.message)

    def to_dict(self) -> dict:
        return {
            "code": self.code.value,
            "message": self.message,
            "detail": self.detail,
        }
