"""
Shared test fixtures for AI Chat.

Provides:
- Async test client for FastAPI
- Test database session (in-memory SQLite for speed)
- Authenticated user fixtures
"""

import asyncio
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import NullPool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database.models import User
from app.core.security import hash_password, create_token


# ============================================================
#  Event loop — one per session for asyncio compatibility
# ============================================================

@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# ============================================================
#  Database — use SQLite for test speed
# ============================================================

_engine = None
_test_session_factory = None


def _get_test_engine():
    global _engine
    if _engine is None:
        _engine = create_async_engine(
            "sqlite+aiosqlite:///:memory:",
            echo=False,
            poolclass=NullPool,
        )
    return _engine


@pytest_asyncio.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """Create a fresh in-memory SQLite database for each test."""
    from app.database.session import Base

    engine = _get_test_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


# ============================================================
#  FastAPI test client
# ============================================================

@pytest_asyncio.fixture
async def client() -> AsyncGenerator[AsyncClient, None]:
    """HTTP test client against the real FastAPI app."""
    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ============================================================
#  Mock authentication
# ============================================================

@pytest.fixture
def sample_user(db_session: AsyncSession) -> User:
    """Create a sample regular user in the test DB."""
    user = User(
        username="testuser",
        password_hash=hash_password("password123"),
        display_name="Test User",
        role="user",
    )
    db_session.add(user)
    db_session.commit()
    return user


@pytest.fixture
def sample_admin(db_session: AsyncSession) -> User:
    """Create a sample admin user in the test DB."""
    user = User(
        username="adminuser",
        password_hash=hash_password("admin123"),
        display_name="Admin User",
        role="admin",
    )
    db_session.add(user)
    db_session.commit()
    return user


@pytest.fixture
def user_token(sample_user: User) -> str:
    """JWT token for the sample regular user."""
    return create_token(sample_user.id, sample_user.role)


@pytest.fixture
def admin_token(sample_admin: User) -> str:
    """JWT token for the sample admin user."""
    return create_token(sample_admin.id, sample_admin.role)


@pytest.fixture
def auth_headers(user_token: str) -> dict:
    """Authorization headers for a regular user."""
    return {"Authorization": f"Bearer {user_token}"}


@pytest.fixture
def admin_headers(admin_token: str) -> dict:
    """Authorization headers for an admin user."""
    return {"Authorization": f"Bearer {admin_token}"}


# ============================================================
#  Mocks for external services
# ============================================================

@pytest.fixture(autouse=True)
def mock_redis():
    """Mock Redis connections for all tests to avoid needing a Redis server."""
    with patch("app.database.session.get_redis") as mock:
        redis_mock = AsyncMock()
        redis_mock.ping.return_value = True
        redis_mock.get.return_value = None
        redis_mock.set.return_value = True
        redis_mock.delete.return_value = True
        redis_mock.lpush.return_value = 1
        redis_mock.ltrim.return_value = True
        redis_mock.expire.return_value = True
        redis_mock.lrange.return_value = []
        mock.return_value = redis_mock
        yield


@pytest.fixture(autouse=True)
def mock_embeddings():
    """Mock HuggingFace embeddings for test speed."""
    with patch("app.rag.embedding.create_embeddings") as mock:
        mock_emb = MagicMock()
        mock_emb.embed_query.return_value = [0.1] * 384
        mock_emb.embed_documents.return_value = [[0.1] * 384]
        mock.return_value = mock_emb
        yield


@pytest.fixture(autouse=True)
def mock_kb():
    """Mock knowledge base readiness."""
    with patch("app.rag.is_ready", return_value=True), \
         patch("app.rag.stats", return_value={"ready": True, "vectors": 1000}), \
         patch("app.rag.search_knowledge", return_value=("mock result", [])):
        yield
