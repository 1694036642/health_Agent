from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from app.core.config import STATIC_DIR

router = APIRouter(tags=["pages"])


def serve_html(filename: str) -> HTMLResponse:
    path = STATIC_DIR / filename
    if not path.exists():
        from fastapi import HTTPException
        raise HTTPException(404, "Page not found")
    return HTMLResponse(path.read_text(encoding="utf-8"))


@router.get("/")
async def index():
    return serve_html("index.html")


@router.get("/rag")
async def rag_page():
    return serve_html("rag.html")


@router.get("/login")
async def login_page():
    return serve_html("login.html")


@router.get("/register")
async def register_page():
    return serve_html("register.html")


@router.get("/admin")
async def admin_page():
    return serve_html("admin.html")
