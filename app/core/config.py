"""
Application configuration via Pydantic Settings v2.

Loads from environment variables / .env file with type validation.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM Provider ---
    llm_provider: str = Field("openai", description="openai | deepseek")
    llm_temperature: float = Field(0.7, ge=0.0, le=1.0)

    # --- DeepSeek ---
    deepseek_api_key: str = Field("", description="DeepSeek API key")
    deepseek_model: str = Field("deepseek-chat")
    deepseek_api_base: str = Field("https://api.deepseek.com")

    # --- OpenAI ---
    openai_api_key: str = Field("", description="OpenAI API key")
    openai_model: str = Field("gpt-4o-mini")

    # --- Database ---
    # For local dev without MySQL, uses SQLite by default:
    #   "sqlite+aiosqlite:///./data/dev.db"
    # For production MySQL:
    #   "mysql+aiomysql://user:pass@host:3306/dbname"
    database_url: str = Field(
        "sqlite+aiosqlite:///./data/dev.db",
        description="Async database DSN (SQLite for dev, MySQL for production)",
    )
    redis_url: str = Field(
        "redis://:123456@localhost:6379/0",
        description="Redis connection string (leave empty to disable)",
    )

    # --- JWT ---
    jwt_secret: str = Field(
        "ai-chat-jwt-secret-change-in-production",
        description="JWT signing secret (change in production!)",
    )
    jwt_algorithm: str = Field("HS256")
    access_token_expire_hours: int = Field(48, ge=1, le=720)

    # --- Server ---
    host: str = Field("0.0.0.0")
    port: int = Field(8000, ge=1024, le=65535)
    log_level: str = Field("INFO")

    # --- CORS ---
    cors_origins: str = Field(
        "http://localhost:8000,http://127.0.0.1:8000",
        description="Comma-separated allowed CORS origins",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()

# --- Paths ---
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
STATIC_DIR = ROOT_DIR / "static"
UPLOAD_DIR = ROOT_DIR / "uploads"
VECTORSTORE_DIR = ROOT_DIR / "vectorstore"
KB_DIR = ROOT_DIR / "knowledgebase"
