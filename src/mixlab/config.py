"""Settings loaded from the environment and a local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


def default_root() -> Path:
    """Processing root: one sub folder per processed track lives under ``<root>/tracks``."""
    if os.name == "nt":
        return Path(r"C:\mixlabdb")
    return Path.home() / "mixlabdb"


@dataclass(frozen=True)
class Settings:
    database_url: str | None
    data_dir: Path  # the processing root (MIXLAB_ROOT)
    separation_model: str
    whisper_model: str

    @property
    def schema_path(self) -> Path:
        return REPO_ROOT / "db" / "schema.sql"

    @property
    def root(self) -> Path:
        return self.data_dir

    @property
    def tracks_dir(self) -> Path:
        return self.data_dir / "tracks"


def load_settings(env_file: Path | None = None) -> Settings:
    load_dotenv(env_file or REPO_ROOT / ".env", override=False)
    return Settings(
        database_url=os.environ.get("DATABASE_URL"),
        # MIXLAB_DATA_DIR (the old hash-addressed layout) is deliberately not read any more.
        data_dir=Path(os.environ.get("MIXLAB_ROOT") or default_root()),
        separation_model=os.environ.get("MIXLAB_SEPARATION_MODEL", "htdemucs"),
        whisper_model=os.environ.get("MIXLAB_WHISPER_MODEL", "small"),
    )
