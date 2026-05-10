"""
Unified API response format.

All endpoints should return responses wrapped in these helpers
to guarantee a consistent envelope:

Success:  {"code": 0, "message": "success", "data": <payload>}
Error:    {"code": <int>, "message": <str>, "detail": <any>}
"""

from typing import Any

from fastapi.responses import JSONResponse, StreamingResponse

from app.core.errors import AppError, ErrorCode


def api_response(data: Any = None, message: str = "success") -> dict:
    """Build a success response dict."""
    return {
        "code": ErrorCode.SUCCESS,
        "message": message,
        "data": data,
    }


def api_ok(data: Any = None, message: str = "success") -> JSONResponse:
    """Return a 200 JSON success response."""
    return JSONResponse(content=api_response(data, message))


def api_created(data: Any = None, message: str = "created") -> JSONResponse:
    """Return a 201 JSON created response."""
    return JSONResponse(content=api_response(data, message), status_code=201)


def api_deleted(message: str = "deleted") -> JSONResponse:
    """Return a 200 deletion response."""
    return JSONResponse(content=api_response(None, message))


def api_error(
    code: ErrorCode,
    message: str = "",
    detail: object = None,
    status_code: int | None = None,
) -> JSONResponse:
    """Return a JSON error response from an error code."""
    status = status_code or (int(str(code.value)[:3]) if code.value >= 40000 else 500)
    return JSONResponse(
        content={
            "code": code.value,
            "message": message or code.name.lower().replace("_", " "),
            "detail": detail,
        },
        status_code=status,
    )


def api_from_app_error(err: AppError) -> JSONResponse:
    """Convert an AppError to a JSON response."""
    return JSONResponse(content=err.to_dict(), status_code=err.status_code)


def api_stream(headers: dict[str, str] | None = None) -> StreamingResponse:
    """Helper to build a streaming response with standard SSE headers."""
    return StreamingResponse(
        content=None,  # caller provides generator via .body_iterator
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            **(headers or {}),
        },
    )
