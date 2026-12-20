"""Settings loaded from the environment and a local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_data_dir() -> Path:
    return Path.home() / "mixlab-data"


@dataclass(frozen=True)
class Settings:
    database_url: str | None
    data_dir: Path
    separation_model: str
    whisper_model: str

    @property
    def schema_path(self) -> Path:
        return REPO_ROOT / "db" / "schema.sql"


def load_settings(env_file: Path | None = None) -> Settings:
    load_dotenv(env_file or REPO_ROOT / ".env", override=False)
    return Settings(
        database_url=os.environ.get("DATABASE_URL"),
        data_dir=Path(os.environ.get("MIXLAB_DATA_DIR") or _default_data_dir()),
        separation_model=os.environ.get("MIXLAB_SEPARATION_MODEL", "htdemucs"),
        whisper_model=os.environ.get("MIXLAB_WHISPER_MODEL", "small"),
    )
