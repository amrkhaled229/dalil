"""Settings read from environment variables or a local `.env` file.

Secrets never live in code or in committed config: `.env` is gitignored, and `.env.example` lists every key.
On Kaggle or Colab, set the same names as notebook secrets.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `GEMINI_API_KEY=` in .env means "not set", not an empty key
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    hf_token: SecretStr | None = Field(default=None, validation_alias="HF_TOKEN")
    data_dir: Path = Field(default=Path("data"), validation_alias="DALIL_DATA_DIR")
    results_dir: Path = Field(default=Path("results"), validation_alias="DALIL_RESULTS_DIR")
    fetch_contact: str | None = Field(default=None, validation_alias="DALIL_FETCH_CONTACT")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The process-wide settings, read once."""
    return Settings()
