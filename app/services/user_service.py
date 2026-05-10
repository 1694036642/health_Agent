"""User business logic service."""

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import hash_password, create_token
from app.database.crud import (
    get_user_by_username,
    get_user_by_id,
    count_users,
    create_user,
    list_all_users,
    update_user_role,
    delete_user_cascade,
)

logger = logging.getLogger(__name__)


class UserService:
    """Handles user registration, authentication, and management."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def register(self, username: str, password: str, display_name: str = ""):
        """Register a new user. Returns token + user dict."""
        from fastapi import HTTPException

        existing = await get_user_by_username(self.db, username)
        if existing:
            raise HTTPException(400, "Username already exists")

        if len(password) < 6:
            raise HTTPException(400, "Password must be at least 6 characters")

        total = await count_users(self.db)
        role = "admin" if total == 0 else "user"

        user = await create_user(
            self.db,
            username=username,
            password_hash=hash_password(password),
            display_name=display_name or username,
            role=role,
        )

        token = create_token(user.id, user.role)
        return {
            "token": token,
            "user": {
                "id": user.id,
                "username": user.username,
                "display_name": user.display_name,
                "role": user.role,
            },
        }

    async def login(self, username: str, password: str):
        """Authenticate user. Returns token + user dict."""
        from fastapi import HTTPException

        user = await get_user_by_username(self.db, username)
        if not user:
            raise HTTPException(401, "Invalid username or password")

        from app.core.security import verify_password
        if not verify_password(password, user.password_hash):
            raise HTTPException(401, "Invalid username or password")

        if not user.is_active:
            raise HTTPException(403, "Account is disabled")

        token = create_token(user.id, user.role)
        return {
            "token": token,
            "user": {
                "id": user.id,
                "username": user.username,
                "display_name": user.display_name,
                "role": user.role,
            },
        }

    async def get_profile(self, user_id: int):
        """Get user profile dict."""
        user = await get_user_by_id(self.db, user_id)
        if not user:
            from fastapi import HTTPException
            raise HTTPException(404, "User not found")
        return {
            "id": user.id,
            "username": user.username,
            "display_name": user.display_name,
            "role": user.role,
            "created_at": user.created_at.isoformat(),
        }

    async def list_users(self):
        """List all users (admin)."""
        users = await list_all_users(self.db)
        return [
            {
                "id": u.id,
                "username": u.username,
                "display_name": u.display_name,
                "role": u.role,
                "is_active": u.is_active,
                "created_at": u.created_at.isoformat(),
                "conversation_count": len(u.conversations),
            }
            for u in users
        ]

    async def change_role(self, target_user_id: int, new_role: str, requester_id: int):
        """Change user role (admin only, cannot change self)."""
        from fastapi import HTTPException

        if new_role not in ("admin", "user"):
            raise HTTPException(400, "Role must be 'admin' or 'user'")

        if target_user_id == requester_id:
            raise HTTPException(400, "Cannot change your own role")

        user = await update_user_role(self.db, target_user_id, new_role)
        if not user:
            raise HTTPException(404, "User not found")
        return {"ok": True}

    async def delete_user(self, target_user_id: int, requester_id: int):
        """Delete user (admin only, cannot delete self)."""
        from fastapi import HTTPException

        if target_user_id == requester_id:
            raise HTTPException(400, "Cannot delete yourself")

        deleted = await delete_user_cascade(self.db, target_user_id)
        if not deleted:
            raise HTTPException(404, "User not found")
        return {"ok": True}
