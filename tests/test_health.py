"""Integration tests for health check endpoints."""

import pytest


@pytest.mark.asyncio
async def test_health_endpoint(client):
    """GET /health should return 200 with status 'alive'."""
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["code"] == 0
    assert data["data"]["status"] == "alive"


@pytest.mark.asyncio
async def test_ready_endpoint(client):
    """GET /ready should return 200 with dependency status."""
    response = await client.get("/ready")
    assert response.status_code == 200
    data = response.json()
    assert "dependencies" in data.get("data", {})
