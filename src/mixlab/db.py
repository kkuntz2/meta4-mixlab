"""Database setup: create the role and database, apply the schema, write .env."""

from __future__ import annotations

import getpass
import secrets
from pathlib import Path

import psycopg
from psycopg import sql

from .config import REPO_ROOT, load_settings

APP_ROLE = "mixlab"
APP_DB = "mixlab"


def apply_schema(database_url: str, schema_path: Path) -> int:
    """Apply the idempotent schema and return the recorded schema version."""
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(schema_path.read_text(encoding="utf-8"))
        row = conn.execute("SELECT max(version) FROM schema_version").fetchone()
    return int(row[0])


def create_role_and_db(
    host: str, port: int, superuser: str, superuser_password: str, app_password: str
) -> str:
    """Create the app role and database if missing. Returns the app DATABASE_URL."""
    admin_url = f"postgresql://{superuser}:{superuser_password}@{host}:{port}/postgres"
    with psycopg.connect(admin_url, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (APP_ROLE,)).fetchone()
        if exists:
            conn.execute(
                sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {}").format(
                    sql.Identifier(APP_ROLE), sql.Literal(app_password)
                )
            )
        else:
            conn.execute(
                sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {}").format(
                    sql.Identifier(APP_ROLE), sql.Literal(app_password)
                )
            )
        db_exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (APP_DB,)
        ).fetchone()
        if not db_exists:
            conn.execute(
                sql.SQL("CREATE DATABASE {} OWNER {} ENCODING 'UTF8'").format(
                    sql.Identifier(APP_DB), sql.Identifier(APP_ROLE)
                )
            )
    return f"postgresql://{APP_ROLE}:{app_password}@{host}:{port}/{APP_DB}"


def write_env(env_path: Path, values: dict[str, str]) -> None:
    """Set keys in .env, keeping any other lines already there."""
    lines: list[str] = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()
    keys = set(values)
    kept = [ln for ln in lines if ln.split("=", 1)[0].strip() not in keys]
    kept.extend(f"{k}={v}" for k, v in values.items())
    env_path.write_text("\n".join(kept) + "\n", encoding="utf-8")


def init(host: str = "localhost", port: int = 5432, superuser: str = "postgres") -> None:
    settings = load_settings()
    env_path = REPO_ROOT / ".env"
    if settings.database_url:
        print("DATABASE_URL already set; applying schema only.")
        version = apply_schema(settings.database_url, settings.schema_path)
        print(f"Schema version {version} applied.")
        return
    su_password = getpass.getpass(f"Password for PostgreSQL superuser '{superuser}': ")
    app_password = secrets.token_urlsafe(24)
    try:
        url = create_role_and_db(host, port, superuser, su_password, app_password)
    except psycopg.OperationalError as exc:
        if "password authentication failed" in str(exc):
            raise SystemExit(
                f"Wrong password for '{superuser}'. If you never set one, open PowerShell as "
                "administrator and run scripts\\windows\\reset-pg-password.ps1, then try again."
            ) from exc
        raise
    version = apply_schema(url, settings.schema_path)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    write_env(env_path, {"DATABASE_URL": url, "MIXLAB_DATA_DIR": str(settings.data_dir)})
    print(f"Created role and database '{APP_DB}', schema version {version}.")
    print(f"Wrote {env_path} (keep it private; it is git-ignored).")
    print(f"Data folder: {settings.data_dir}")
