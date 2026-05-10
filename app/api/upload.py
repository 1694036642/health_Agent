"""
File upload API.

Supports:
1. Upload files (images, documents) to the uploads directory
2. Import documents into the knowledge base (CSV, XLSX, TXT, PDF)
3. List uploaded files
4. Delete uploaded files
"""

import logging
import os
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app.core.config import UPLOAD_DIR
from app.core.security import get_current_user
from app.database.models import User

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/upload", tags=["upload"])

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".txt", ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".md"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB


@router.post("")
async def upload_file(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
):
    """Upload a file to the uploads directory."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return JSONResponse(
            status_code=400,
            content={"detail": f"File type {ext} not allowed. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"},
        )

    # Read content and check size
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        return JSONResponse(status_code=400, content={"detail": f"File exceeds {MAX_FILE_SIZE // (1024*1024)}MB limit"})

    # Ensure user-upload directory exists
    user_dir = UPLOAD_DIR / str(user.id)
    user_dir.mkdir(parents=True, exist_ok=True)

    # Save file (avoid overwrites)
    filepath = user_dir / (file.filename or "unnamed")
    counter = 1
    while filepath.exists():
        stem = filepath.stem
        filepath = user_dir / f"{stem}_{counter}{filepath.suffix}"
        counter += 1

    filepath.write_bytes(content)

    logger.info("User %s uploaded: %s (%d bytes)", user.id, filepath.name, len(content))

    return {
        "filename": filepath.name,
        "size": len(content),
        "path": str(filepath.relative_to(UPLOAD_DIR.parent)),
        "url": f"/uploads/{user.id}/{filepath.name}",
    }


@router.post("/knowledge")
async def import_knowledge(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
):
    """Import a file into the knowledge base (admin only). CSV/XLSX/TXT supported."""
    from fastapi import HTTPException

    if user.role != "admin":
        raise HTTPException(403, "Admin access required")

    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".csv", ".xlsx", ".xls", ".txt"):
        raise HTTPException(400, "Only CSV, XLSX, XLS, TXT files can be imported to knowledge base")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(400, f"File exceeds {MAX_FILE_SIZE // (1024*1024)}MB limit")

    # Save to knowledgebase and trigger re-index
    from app.core.config import KB_DIR

    kb_file = KB_DIR / (file.filename or "imported.txt")
    kb_file.write_bytes(content)
    logger.info("Knowledge import: %s saved to knowledgebase", kb_file.name)

    # Trigger re-index
    from app.rag.vectorstore import load_vector_store
    from app.rag.retriever import retriever_manager

    try:
        # Load the new vector store with updated documents
        store = load_vector_store()
        if store:
            retriever_manager.set_dense_store(store)
            logger.info("Knowledge base re-indexed after import")
            return {
                "filename": kb_file.name,
                "status": "imported",
                "message": "File imported and knowledge base re-indexed",
            }
    except Exception as e:
        logger.error("Re-index failed: %s", e)
        return {
            "filename": kb_file.name,
            "status": "imported",
            "message": f"File saved but re-index failed: {e}",
        }

    return {"filename": kb_file.name, "status": "imported"}


@router.get("")
async def list_uploads(
    user: User = Depends(get_current_user),
):
    """List uploaded files for the current user."""
    user_dir = UPLOAD_DIR / str(user.id)
    if not user_dir.exists():
        return {"files": []}

    files = []
    for f in sorted(user_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if f.is_file():
            files.append({
                "name": f.name,
                "size": f.stat().st_size,
                "modified": f.stat().st_mtime,
                "url": f"/uploads/{user.id}/{f.name}",
            })

    return {"files": files}


@router.delete("/{filename}")
async def delete_upload(
    filename: str,
    user: User = Depends(get_current_user),
):
    """Delete an uploaded file."""
    filepath = UPLOAD_DIR / str(user.id) / filename
    if not filepath.exists() or not filepath.is_file():
        from fastapi import HTTPException
        raise HTTPException(404, "File not found")

    os.remove(filepath)
    logger.info("User %s deleted: %s", user.id, filename)
    return {"ok": True}
