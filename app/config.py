from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки из переменных окружения и файла .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: SecretStr = SecretStr("ollama")
    llm_model: str = "kartograf-qwen"
    llm_structured_mode: Literal["json_schema", "json_object"] = "json_schema"
    llm_reasoning_effort: str = ""
    llm_require_parameters: bool = False
    llm_timeout_seconds: float = Field(180, gt=0)
    llm_max_tokens: int = Field(4096, gt=0)
    llm_repair_attempts: int = Field(1, ge=0, le=3)


@lru_cache
def get_settings() -> Settings:
    return Settings()
