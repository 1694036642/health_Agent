from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import require_admin
from app.database.session import get_db
from app.database.models import User
from app.schemas.auth import UpdateRoleRequest
from app.services.user_service import UserService

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/users")
async def list_users(admin: User = Depends(require_admin), db: AsyncSession = Depends(get_db)):
    service = UserService(db)
    return await service.list_users()


@router.patch("/users/{user_id}/role")
async def update_user_role_route(
    user_id: int,
    body: UpdateRoleRequest,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    service = UserService(db)
    return await service.change_role(user_id, body.role, admin.id)


@router.delete("/users/{user_id}")
async def delete_user_route(
    user_id: int,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    service = UserService(db)
    return await service.delete_user(user_id, admin.id)
