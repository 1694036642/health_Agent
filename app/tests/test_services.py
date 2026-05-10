"""Tests for service layer (using mocks)."""

from unittest.mock import AsyncMock, MagicMock, patch


class TestUserService:
    @patch("app.services.user_service.get_user_by_username")
    @patch("app.services.user_service.count_users")
    @patch("app.services.user_service.create_user")
    async def test_register(self, mock_create, mock_count, mock_get):
        from app.services.user_service import UserService

        mock_get.return_value = None
        mock_count.return_value = 0
        mock_user = MagicMock()
        mock_user.id = 1
        mock_user.role = "admin"
        mock_user.username = "test"
        mock_user.display_name = "Test"
        mock_create.return_value = mock_user

        db = AsyncMock()
        service = UserService(db)
        result = await service.register("test", "password123", "Test")

        assert result["user"]["username"] == "test"
        assert result["user"]["role"] == "admin"
        assert "token" in result

    @patch("app.services.user_service.get_user_by_username")
    async def test_login_invalid(self, mock_get):
        from app.services.user_service import UserService
        from fastapi import HTTPException

        mock_get.return_value = None
        db = AsyncMock()

        import pytest
        with pytest.raises(HTTPException) as exc:
            service = UserService(db)
            await service.login("nonexistent", "password")
        assert exc.value.status_code == 401
