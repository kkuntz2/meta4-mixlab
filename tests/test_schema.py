"""Applies db/schema.sql twice to a scratch database when TEST_DATABASE_URL is set."""

import os

import psycopg
import pytest

from mixlab import db
from mixlab.config import REPO_ROOT

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


def test_schema_is_idempotent_and_usable() -> None:
    schema = REPO_ROOT / "db" / "schema.sql"
    assert db.apply_schema(URL, schema) == 1
    assert db.apply_schema(URL, schema) == 1
    with psycopg.connect(URL, autocommit=True) as conn:
        track_id = conn.execute(
            "INSERT INTO tracks (content_hash, file_path, original_name, kind, tags) "
            "VALUES ('h-test', 'x.wav', 'x.wav', 'acapella', '{conscious}') "
            "ON CONFLICT (content_hash) DO UPDATE SET title = NULL RETURNING id"
        ).fetchone()[0]
        stem_id = conn.execute(
            "INSERT INTO stems (track_id, stem, model, file_path) VALUES (%s, 'vocals', 'official', 'v.flac') "
            "ON CONFLICT (track_id, stem, model) DO UPDATE SET file_path = EXCLUDED.file_path RETURNING id",
            (track_id,),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO loops (stem_id, track_id, start_bar, length_bars, chroma) "
            "VALUES (%s, %s, 1, 8, %s) ON CONFLICT DO NOTHING",
            (stem_id, track_id, [0.0] * 12),
        )
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "INSERT INTO loops (stem_id, track_id, start_bar, length_bars) VALUES (%s, %s, 1, 3)",
                (stem_id, track_id),
            )
        conn.execute("DELETE FROM tracks WHERE content_hash = 'h-test'")
