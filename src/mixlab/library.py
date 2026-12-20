"""Track library: add files, process them, store and read results in Postgres."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from .pipeline import audio, pairs
from .pipeline.analyse import PIPELINE_VERSION
from .pipeline.process import Options, Result, analyse_track

log = logging.getLogger(__name__)


@dataclass
class Added:
    track_id: int
    content_hash: str
    is_new: bool
    name: str


def add_file(
    conn: psycopg.Connection,
    data_dir: Path,
    src: Path,
    kind: str = "full",
    tags: list[str] | None = None,
    title: str | None = None,
    artist: str | None = None,
    rights_note: str | None = None,
) -> Added:
    """Copy a file into the library (deduplicated by content hash) and register it."""
    h = audio.sha256_file(src)
    row = conn.execute("SELECT id FROM tracks WHERE content_hash = %s", (h,)).fetchone()
    if row:
        return Added(row[0], h, False, src.name)
    info = audio.probe(src)
    tdir = audio.track_dir(data_dir, h)
    original = audio.copy_original(src, tdir)
    audio.decode_to_work(original, tdir / "work.flac")
    row = conn.execute(
        """
        INSERT INTO tracks (content_hash, file_path, original_name, title, artist, album, year,
                            kind, duration_sec, sample_rate, channels, tags, rights_note)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (
            h,
            audio.rel(data_dir, original),
            src.name,
            title or info.title or src.stem,
            artist or info.artist,
            info.album,
            info.year,
            kind,
            info.duration_sec,
            info.sample_rate,
            info.channels,
            tags or [],
            rights_note,
        ),
    ).fetchone()
    conn.commit()
    return Added(row[0], h, True, src.name)


def work_path(conn: psycopg.Connection, data_dir: Path, track_id: int) -> tuple[Path, str, str]:
    row = conn.execute(
        "SELECT content_hash, file_path, kind FROM tracks WHERE id = %s", (track_id,)
    ).fetchone()
    if not row:
        raise LookupError(f"track {track_id} not found")
    h, stored, kind = row
    tdir = audio.track_dir(data_dir, h)
    work = tdir / "work.flac"
    if not work.exists():
        audio.decode_to_work(audio.absolute(data_dir, stored), work)
    return work, kind, h


def process(conn: psycopg.Connection, data_dir: Path, track_id: int, opts: Options) -> Result:
    work, kind, h = work_path(conn, data_dir, track_id)
    result = analyse_track(work, kind, audio.track_dir(data_dir, h) / "stems", opts)
    save_result(conn, data_dir, track_id, result)
    update_pairs(conn, track_id)
    return result


def save_result(conn: psycopg.Connection, data_dir: Path, track_id: int, r: Result) -> int:
    with conn.transaction():
        stem_ids: dict[str, int] = {}
        for name, path in r.stem_paths.items():
            stem_ids[name] = conn.execute(
                """
                INSERT INTO stems (track_id, stem, model, file_path, bleed_per_bar)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (track_id, stem, model)
                DO UPDATE SET file_path = EXCLUDED.file_path,
                              bleed_per_bar = EXCLUDED.bleed_per_bar,
                              created_at = now()
                RETURNING id
                """,
                (track_id, name, r.stem_model, audio.rel(data_dir, path), Jsonb(r.bleed[name])),
            ).fetchone()[0]

        conn.execute("UPDATE analyses SET is_current = false WHERE track_id = %s", (track_id,))
        analysis_id = conn.execute(
            """
            INSERT INTO analyses (track_id, pipeline_version, bpm, tempo_curve, beats, downbeats,
                                  time_signature, key, key_confidence, camelot, sections,
                                  bar_features, lyrics, gate)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                track_id,
                PIPELINE_VERSION,
                round(r.grid.bpm, 3),
                Jsonb(r.grid.tempo_curve()),
                Jsonb(r.grid.beats),
                Jsonb(r.grid.downbeats),
                [r.grid.beats_per_bar, 4],
                r.key,
                r.key_confidence,
                r.camelot,
                Jsonb(r.sections),
                Jsonb(r.bar_features),
                Jsonb(r.lyrics),
                Jsonb(r.gate),
            ),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO warp_maps (track_id, analysis_id, points) VALUES (%s, %s, %s)",
            (track_id, analysis_id, Jsonb(r.grid.warp_points(r.duration_sec))),
        )

        conn.execute("DELETE FROM loops WHERE track_id = %s", (track_id,))
        with (
            conn.cursor() as cur,
            cur.copy(
                """
                COPY loops (stem_id, track_id, start_bar, length_bars, section_label, energy,
                            vocal_activity, onset_density, brightness, chroma, lyric_text,
                            hook_score, repetition, bleed)
                FROM STDIN
                """
            ) as copy,
        ):
            for lp in r.loops:
                copy.write_row(
                    (
                        stem_ids[lp.stem],
                        track_id,
                        lp.start_bar,
                        lp.length_bars,
                        lp.section_label,
                        lp.energy,
                        lp.vocal_activity,
                        lp.onset_density,
                        lp.brightness,
                        lp.chroma,
                        lp.lyric_text,
                        lp.hook_score,
                        lp.repetition,
                        lp.bleed,
                    )
                )
    return analysis_id


def update_pairs(conn: psycopg.Connection, track_id: int) -> int:
    """Score this track against every other analysed track, both directions."""
    rows = conn.execute(
        "SELECT track_id, bpm, camelot FROM analyses WHERE is_current AND bpm > 0"
    ).fetchall()
    current = {r[0]: (r[1], r[2]) for r in rows}
    if track_id not in current:
        return 0
    n = 0
    with conn.transaction():
        for other, (bpm_o, cam_o) in current.items():
            if other == track_id:
                continue
            bpm_t, cam_t = current[track_id]
            for a, b, ba, ca, bb, cb in (
                (track_id, other, bpm_t, cam_t, bpm_o, cam_o),
                (other, track_id, bpm_o, cam_o, bpm_t, cam_t),
            ):
                s = pairs.score(ba, ca, bb, cb)
                conn.execute(
                    """
                    INSERT INTO pair_scores (track_a, track_b, tempo_ratio, key_distance,
                                             best_transpose, compatibility, details)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (track_a, track_b) DO UPDATE SET
                        tempo_ratio = EXCLUDED.tempo_ratio,
                        key_distance = EXCLUDED.key_distance,
                        best_transpose = EXCLUDED.best_transpose,
                        compatibility = EXCLUDED.compatibility,
                        details = EXCLUDED.details,
                        computed_at = now()
                    """,
                    (
                        a,
                        b,
                        s["tempo_ratio"],
                        s["key_distance"],
                        s["best_transpose"],
                        s["compatibility"],
                        Jsonb(s["details"]),
                    ),
                )
                n += 1
    return n


def list_tracks(conn: psycopg.Connection) -> list[tuple]:
    return conn.execute(
        """
        SELECT t.id, t.kind, coalesce(t.artist, ''), coalesce(t.title, t.original_name),
               round(t.duration_sec::numeric, 1), a.bpm, a.key, a.camelot,
               (SELECT count(*) FROM loops l WHERE l.track_id = t.id),
               coalesce(jsonb_array_length(a.gate -> 'warnings'), 0)
        FROM tracks t
        LEFT JOIN analyses a ON a.track_id = t.id AND a.is_current
        ORDER BY t.id
        """
    ).fetchall()


def unprocessed_ids(conn: psycopg.Connection) -> list[int]:
    rows = conn.execute(
        """
        SELECT t.id FROM tracks t
        WHERE NOT EXISTS (SELECT 1 FROM analyses a WHERE a.track_id = t.id AND a.is_current)
          AND t.kind <> 'mix'
        ORDER BY t.id
        """
    ).fetchall()
    return [r[0] for r in rows]
