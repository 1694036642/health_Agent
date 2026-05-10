"""Tests for core modules: config, security, middleware."""

from app.core.config import settings, ROOT_DIR, STATIC_DIR


class TestConfig:
    def test_settings_have_defaults(self):
        assert settings.jwt_algorithm == "HS256"
        assert settings.access_token_expire_hours == 48
        assert settings.llm_provider in ("openai", "deepseek")

    def test_paths_exist(self):
        assert ROOT_DIR.exists()
        assert STATIC_DIR is not None


class TestSecurity:
    def test_hash_and_verify(self):
        from app.core.security import hash_password, verify_password
        pw = "test_password_123"
        h = hash_password(pw)
        assert h != pw
        assert verify_password(pw, h)
        assert not verify_password("wrong", h)

    def test_create_and_decode_token(self):
        from app.core.security import create_token, decode_token
        token = create_token(1, "admin")
        payload = decode_token(token)
        assert payload["sub"] == "1"
        assert payload["role"] == "admin"

    def test_decode_invalid_token(self):
        from app.core.security import decode_token
        from fastapi import HTTPException
        import jwt
        try:
            decode_token("invalid-token")
        except HTTPException as e:
            assert e.status_code == 401


class TestRateLimiter:
    def test_rate_limiter_allows(self):
        from app.core.middleware import RateLimiter
        limiter = RateLimiter(max_requests=5, window_seconds=60)
        assert limiter.check("test-ip")
        assert limiter.check("test-ip")

    def test_rate_limiter_blocks(self):
        from app.core.middleware import RateLimiter
        limiter = RateLimiter(max_requests=3, window_seconds=60)
        assert limiter.check("block-ip")
        assert limiter.check("block-ip")
        assert limiter.check("block-ip")
        assert not limiter.check("block-ip")

    def test_rate_limiter_reset(self):
        from app.core.middleware import RateLimiter
        limiter = RateLimiter(max_requests=1, window_seconds=60)
        assert limiter.check("reset-ip")
        assert not limiter.check("reset-ip")
        limiter.reset("reset-ip")
        assert limiter.check("reset-ip")
