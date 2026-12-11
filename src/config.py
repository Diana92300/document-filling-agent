from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

OPENAI_REASONING_EFFORT = "low"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_model: str = "gpt-5.4-mini"
    openai_api_key: SecretStr | None = None

    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_requests_per_minute: int = Field(default=10, ge=1)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_max_concurrency: int = Field(default=1, ge=1, le=4)
    expose_data_values: bool = False

    output_dir: str = "data/output"

    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5433
    postgres_user: str | None = None
    postgres_password: SecretStr | None = None
    postgres_db: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
