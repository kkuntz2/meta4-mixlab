"""Study mixes and write skills, with Postgres and the processing root behind it.

A studied mix is a library track of kind ``mix`` plus a ``golden_mixes`` row. Its folder keeps
``study.json`` (readable result) and ``study.npz`` (features), so adding songs or marks later
does not repeat the slow part.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

from .. import layout, library
from ..mix.context import load_sources
from . import align, distil, features, study

log = logging.getLogger(__name__)

SKILLS = "skills"
FEATURES = "study.npz"
FEATURES_VERSION = 1


@dataclass
class Studied:
    track_id: int
    title: str
    folder: Path
    data: dict


def _features(work: Path, cache: Path, backend: str, force: bool) -> tuple:
    if cache.exists() and not force:
        with np.load(cache) as z:
            if int(z["version"]) == FEATURES_VERSION and str(z["backend"]) == backend:
                return z["power"], z["rms_db"], z["bounds"]
    bounds = features.mix_bounds(work, backend)
    y = features.load_mono(work)
    power, rms_db = features.slot_power(y, bounds), features.bar_rms_db(y, bounds)
    np.savez(cache, power=power, rms_db=rms_db, bounds=bounds, backend=backend,
             version=FEATURES_VERSION)  # fmt: skip
    return power, rms_db, bounds


def processed_songs(conn: psycopg.Connection) -> list[int]:
    rows = conn.execute(
        """
        SELECT t.id FROM tracks t JOIN analyses a ON a.track_id = t.id AND a.is_current
        WHERE t.kind <> 'mix' ORDER BY t.id
        """
    ).fetchall()
    return [r[0] for r in rows]


def study_mix(
    conn: psycopg.Connection,
    root: Path,
    track_id: int,
    songs: list[int] | None = None,
    marks: list[dict] | None = None,
    backend: str = "beat_this",
    force: bool = False,
) -> Studied:
    """Measure a mix already in the library. Songs and marks add to those given earlier."""
    work, _, folder = library.work_path(conn, root, track_id)
    title = conn.execute(
        "SELECT coalesce(title, original_name) FROM tracks WHERE id = %s", (track_id,)
    ).fetchone()[0]
    row = conn.execute(
        "SELECT source_ids, study FROM golden_mixes WHERE track_id = %s", (track_id,)
    ).fetchone()
    old_songs, old = (row[0], row[1] or {}) if row else ([], {})
    song_ids = sorted({*old_songs, *(songs or [])} - {track_id})
    all_marks = list(old.get("marks") or [])
    all_marks += [m for m in marks or [] if m not in all_marks]
    sources = load_sources(conn, root, song_ids)
    conn.commit()  # nothing stays locked during the long part

    power, rms_db, bounds = _features(work, folder / FEATURES, backend, force)
    data = {
        "schema": study.STUDY_SCHEMA,
        "track_id": track_id,
        "title": title,
        "grid": backend,
        **study.measure(power, rms_db, bounds),
        "marks": all_marks,
    }
    if sources:
        aligned = align.align(power, 240 / np.diff(bounds), [align.load_song(s) for s in sources])
        data["aligned"] = aligned
        if aligned["clips"]:
            data["transitions"] = study.transitions(aligned, data["bars"])
    data["examples"] = study.examples(data, all_marks)

    layout.write_json(folder / "study.json", data)
    conn.execute(
        """
        INSERT INTO golden_mixes (track_id, source_ids, recovered, study, status)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (track_id) DO UPDATE SET source_ids = EXCLUDED.source_ids,
            recovered = EXCLUDED.recovered, study = EXCLUDED.study,
            status = CASE WHEN golden_mixes.status IN ('confirmed', 'held_out')
                          THEN golden_mixes.status ELSE EXCLUDED.status END
        """,
        (
            track_id,
            song_ids,
            Jsonb(data["aligned"]) if data.get("aligned") else None,
            Jsonb(data),
            "aligned" if data.get("transitions") else "new",
        ),
    )
    conn.commit()
    return Studied(track_id, title, folder, data)


def learn_skill(
    conn: psycopg.Connection,
    root: Path,
    name: str,
    mix_ids: list[int] | None = None,
    base: str | None = None,
    notes: str = "",
) -> tuple[Path, dict, list[str]]:
    """Write ``<root>/skills/<name>`` from studied mixes (all of them unless ids are given)."""
    rows = conn.execute(
        """
        SELECT track_id, study FROM golden_mixes
        WHERE study IS NOT NULL AND status <> 'held_out' ORDER BY track_id
        """
    ).fetchall()
    studies = {r[0]: r[1] for r in rows}
    missing = [i for i in mix_ids or [] if i not in studies]
    if missing:
        raise LookupError(f"not studied yet: {missing}; run `mixlab study` on them first")
    chosen = [studies[i] for i in (mix_ids or studies)]
    folder = root / SKILLS / name
    learned = distil.write_skill(folder, chosen, base, notes)
    return folder, learned, [s["title"] for s in chosen]
