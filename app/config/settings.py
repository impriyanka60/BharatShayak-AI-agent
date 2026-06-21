from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Groq
    groq_api_key: str = ""

    # Models — 8B instant for cheap classification, 70B for reasoning & response
    orchestrator_model: str = "llama-3.3-70b-versatile"
    intent_model: str = "llama-3.3-70b-versatile"
    response_model: str = "llama-3.3-70b-versatile"

    # Application
    app_name: str = "Bharat Sahayak AI"
    app_version: str = "0.1.0"
    debug: bool = False

    # API
    api_prefix: str = "/api/v1"

    # Memory — swap to "redis" or "postgres" for production persistence
    memory_type: str = "in_memory"
    redis_url: str = "redis://localhost:6379"
    database_url: str = ""

    # CORS
    cors_origins: list[str] = ["*"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
