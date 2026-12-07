from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="GLASSBOX_",
        extra="ignore",
    )

    github_token: str | None = Field(default=None, validation_alias="GITHUB_TOKEN")
    data_dir: Path = Path("./data")
    embed_daily_budget: int = 100
    llm_backend: Literal["mock", "copilot_sdk", "github_models"] = "mock"
