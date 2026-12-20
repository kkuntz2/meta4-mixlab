"""Command line entry point: `mixlab doctor`, `mixlab db init`, `mixlab db migrate`."""

from __future__ import annotations

import argparse
import sys

from . import db, doctor
from .config import load_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mixlab")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check tools, packages, database and disk")

    p_db = sub.add_parser("db", help="database setup")
    db_sub = p_db.add_subparsers(dest="db_cmd", required=True)
    p_init = db_sub.add_parser("init", help="create role and database, apply schema, write .env")
    p_init.add_argument("--host", default="localhost")
    p_init.add_argument("--port", type=int, default=5432)
    p_init.add_argument("--superuser", default="postgres")
    db_sub.add_parser("migrate", help="apply db/schema.sql to DATABASE_URL")

    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        return doctor.run()
    if args.cmd == "db" and args.db_cmd == "init":
        db.init(args.host, args.port, args.superuser)
        return 0
    if args.cmd == "db" and args.db_cmd == "migrate":
        settings = load_settings()
        if not settings.database_url:
            print("DATABASE_URL is not set. Run `mixlab db init` first.", file=sys.stderr)
            return 1
        print(
            f"Schema version {db.apply_schema(settings.database_url, settings.schema_path)} applied."
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
