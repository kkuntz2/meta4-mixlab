"""Track library: add files, process them, store and read results in Postgres."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from . import layout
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
    folder: Path


def add_file(
    conn: psycopg.Connection,
    root: Path,
    src: Path,
    kind: str = "full",
    tags: list[str] | None = None,
    title: str | None = None,
    artist: str | None = None,
    rights_note: str | None = None,
) -> Added:
    """Register a file and give it its own folder under ``<root>/tracks``.

    Deduplicated by content hash: adding the same audio again returns the existing track.
    """
    src = src.resolve()
    h = audio.sha256_file(src)
    row = conn.execute("SELECT id, folder FROM tracks WHERE content_hash = %s", (h,)).fetchone()
    if row and row[1]:
        return Added(row[0], h, False, src.name, layout.absolute(root, row[1]))
    if row:
        # Added before track folders existed: move it into the new layout.
        folder = adopt_legacy(conn, root, row[0], src)
        return Added(row[0], h, False, src.name, folder)

    info = audio.probe(src)
    title = title or info.title or src.stem
    artist = artist or info.artist
    with conn.transaction():
        track_id = conn.execute(
            """
            INSERT INTO tracks (content_hash, file_path, original_name, source_path, title,
                                artist, album, year, kind, duration_sec, sample_rate, channels,
                                tags, rights_note)
            VALUES (%s, '', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                h,
                src.name,
                str(src),
                title,
                artist,
                info.album,
                info.year,
                kind,
                info.duration_sec,
                info.sample_rate,
                info.channels,
                tags or [],
                rights_note,
            ),
        ).fetchone()[0]
        folder = _materialise(conn, root, track_id, src, artist, title)
    write_manifest(conn, root, track_id)
    return Added(track_id, h, True, src.name, folder)


def _materialise(
    conn: psycopg.Connection, root: Path, track_id: int, src: Path, artist: str | None, title: str
) -> Path:
    folder = layout.track_folder(root, layout.folder_name(track_id, artist, title))
    source = audio.copy_original(src, folder)
    audio.decode_to_work(source, folder / "work.flac")
    conn.execute(
        "UPDATE tracks SET folder = %s, file_path = %s WHERE id = %s",
        (layout.rel(root, folder), layout.rel(root, source), track_id),
    )
    return folder


def adopt_legacy(conn: psycopg.Connection, root: Path, track_id: int, src: Path) -> Path:
    """Give a track registered without a folder one, from the file being added now."""
    artist, title = conn.execute(
        "SELECT artist, coalesce(title, original_name) FROM tracks WHERE id = %s", (track_id,)
    ).fetchone()
    with conn.transaction():
        conn.execute(
            "UPDATE tracks SET source_path = coalesce(source_path, %s) WHERE id = %s",
            (str(src), track_id),
        )
        folder = _materialise(conn, root, track_id, src, artist, title)
        # Old stems and analyses point at files that are not in the folder: redo them.
        conn.execute("DELETE FROM stems WHERE track_id = %s", (track_id,))
        conn.execute("DELETE FROM analyses WHERE track_id = %s", (track_id,))
    write_manifest(conn, root, track_id)
    return folder


def track_folder(conn: psycopg.Connection, root: Path, track_id: int) -> tuple[Path, str]:
    row = conn.execute("SELECT folder, kind FROM tracks WHERE id = %s", (track_id,)).fetchone()
    if not row:
        raise LookupError(f"track {track_id} not found")
    if not row[0]:
        raise LookupError(
            f"track {track_id} has no folder under {root}; add its file again with `mixlab add`"
        )
    return layout.absolute(root, row[0]), row[1]


def work_path(conn: psycopg.Connection, root: Path, track_id: int) -> tuple[Path, str, Path]:
    folder, kind = track_folder(conn, root, track_id)
    work = folder / "work.flac"
    if not work.exists():
        stored = conn.execute("SELECT file_path FROM tracks WHERE id = %s", (track_id,)).fetchone()
        audio.decode_to_work(layout.absolute(root, stored[0]), work)
    return work, kind, folder


def process(conn: psycopg.Connection, root: Path, track_id: int, opts: Options) -> Result:
    work, kind, folder = work_path(conn, root, track_id)
    result = analyse_track(work, kind, folder / "stems", opts)
    save_result(conn, root, track_id, result)
    update_pairs(conn, track_id)
    write_manifest(conn, root, track_id)
    write_analysis_files(folder, track_id, result)
    return result


def write_manifest(conn: psycopg.Connection, root: Path, track_id: int) -> Path:
    """Write ``track.json``: the folder's link back to its database rows."""
    t = conn.execute(
        """
        SELECT id, content_hash, folder, file_path, source_path, original_name, title, artist,
               album, year, kind, duration_sec, sample_rate, channels, tags, rights_note, added_at
        FROM tracks WHERE id = %s
        """,
        (track_id,),
    ).fetchone()
    keys = [
        "track_id",
        "content_hash",
        "folder",
        "source_file",
        "source_path",
        "original_name",
        "title",
        "artist",
        "album",
        "year",
        "kind",
        "duration_sec",
        "sample_rate",
        "channels",
        "tags",
        "rights_note",
        "added_at",
    ]
    data = dict(zip(keys, t, strict=True))
    a = conn.execute(
        "SELECT id, pipeline_version, created_at FROM analyses WHERE track_id = %s AND is_current",
        (track_id,),
    ).fetchone()
    data["analysis"] = (
        {"analysis_id": a[0], "pipeline_version": a[1], "created_at": a[2]} if a else None
    )
    data["stems"] = [
        {"stem_id": r[0], "stem": r[1], "model": r[2], "file": r[3]}
        for r in conn.execute(
            "SELECT id, stem, model, file_path FROM stems WHERE track_id = %s ORDER BY stem",
            (track_id,),
        ).fetchall()
    ]
    data["n_loops"] = conn.execute(
        "SELECT count(*) FROM loops WHERE track_id = %s", (track_id,)
    ).fetchone()[0]
    data["database"] = "tracks.id = track_id; stems, analyses, loops and pair_scores join on it"
    path = layout.absolute(root, t[2]) / layout.MANIFEST
    layout.write_json(path, data)
    return path


def _rel_or_abs(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def write_analysis_files(folder: Path, track_id: int, r: Result) -> None:
    """Human-readable mirror of the analysis next to the stems."""
    bounds = r.grid.bar_bounds(r.duration_sec)
    layout.write_json(
        folder / layout.ANALYSIS,
        {
            "track_id": track_id,
            "pipeline_version": PIPELINE_VERSION,
            "bpm": round(r.grid.bpm, 3),
            "beats_per_bar": r.grid.beats_per_bar,
            "n_bars": r.n_bars,
            "key": r.key,
            "camelot": r.camelot,
            "key_confidence": r.key_confidence,
            "stem_model": r.stem_model,
            "stems": {n: _rel_or_abs(p, folder) for n, p in r.stem_paths.items()},
            "sections": r.sections,
            "bars_sec": [round(float(x), 4) for x in bounds],
            "beats": r.grid.beats,
            "downbeats": r.grid.downbeats,
            "lyrics": r.lyrics,
            "gate": r.gate,
        },
    )
    rows = []
    for lp in r.loops:
        row = {k: getattr(lp, k) for k in vars(lp) if k != "chroma"}
        row["start_sec"] = round(float(bounds[lp.start_bar]), 4)
        row["end_sec"] = round(float(bounds[lp.start_bar + lp.length_bars]), 4)
        rows.append(row)
    layout.write_loops_csv(folder / layout.LOOPS, rows)


def save_result(conn: psycopg.Connection, root: Path, track_id: int, r: Result) -> int:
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
                (track_id, name, r.stem_model, layout.rel(root, path), Jsonb(r.bleed[name])),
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
