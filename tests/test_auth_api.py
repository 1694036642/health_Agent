"""Integration tests for auth endpoints."""

import pytest


@pytest.mark.asyncio
async def test_health(client):
    """Smoke test: app is running."""
    resp = await client.get("/health")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_register_and_login(client):
    """Test full auth flow: register → login → access /me."""
    # Register
    resp = await client.post(
        "/api/auth/register",
        json={"username": "newuser", "password": "test123456", "display_name": "New"},
    )
    assert resp.status_code == 200
    data = resp.json()
    # Response could be wrapped or direct
    token = data.get("token") or (data.get("data") or {}).get("token")
    assert token is not None

    # Login
    resp = await client.post(
        "/api/auth/login",
        json={"username": "newuser", "password": "test123456"},
    )
    assert resp.status_code == 200

    # Access /me
    token = resp.json().get("token")
    if not token:
        token = resp.json().get("data", {}).get("token")
    headers = {"Authorization": f"Bearer {token}"}
    resp = await client.get("/api/auth/me", headers=headers)
    assert resp.status_code == 200
