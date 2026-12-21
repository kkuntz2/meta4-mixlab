"""Gather what the arranger needs to know about the chosen, already-processed tracks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psycopg

from .. import layout

TOP_LOOPS_PER_STEM = 8


@dataclass
class Source:
    """One processed track as the arranger and renderer see it."""

    track_id: int
    ref: str  # short id used in arrangement.json, e.g. "t3"
    title: str
    artist: str | None
    kind: str
    bpm: float
    beats_per_bar: int
    key: str
    camelot: str
    n_bars: int
    warp: list[dict]  # [{bar, source_sec}], n_bars + 1 points
    stems: dict[str, Path]  # absolute paths
    stem_model: str
    sections: list[dict]
    lyrics_by_bar: dict[int, str] = field(default_factory=dict)
    top_loops: dict[str, list[dict]] = field(default_factory=dict)
    stem_db: dict[str, list[float]] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def bar_seconds(self, bar: int) -> float:
        return float(self.warp[bar]["source_sec"])


class NotProcessed(LookupError):
    pass


def load_sources(conn: psycopg.Connection, root: Path, track_ids: list[int]) -> list[Source]:
    sources = []
    for tid in track_ids:
        row = conn.execute(
            """
            SELECT t.title, t.original_name, t.artist, t.kind, t.tags,
                   a.id, a.bpm, a.time_signature, a.key, a.camelot, a.sections, a.lyrics,
                   a.bar_features, w.points
            FROM tracks t
            JOIN analyses a ON a.track_id = t.id AND a.is_current
            JOIN warp_maps w ON w.analysis_id = a.id
            WHERE t.id = %s
            """,
            (tid,),
        ).fetchone()
        if not row:
            raise NotProcessed(
                f"track {tid} is not processed yet; run `mixlab process {tid}` first"
            )
        (title, orig, artist, kind, tags, _analysis_id, bpm, ts, key, cam, sections, lyrics,
         feats, warp) = row  # fmt: skip
        stems = conn.execute(
            "SELECT stem, model, file_path FROM stems WHERE track_id = %s ORDER BY created_at",
            (tid,),
        ).fetchall()
        if not stems:
            raise NotProcessed(f"track {tid} has no stems; run `mixlab process {tid}`")
        model = stems[-1][1]
        stem_paths = {s: layout.absolute(root, p) for s, m, p in stems if m == model}
        missing = [str(p) for p in stem_paths.values() if not p.exists()]
        if missing:
            raise NotProcessed(f"track {tid}: stem files missing: {missing[:3]}")
        src = Source(
            track_id=tid,
            ref=f"t{tid}",
            title=title or orig,
            artist=artist,
            kind=kind,
            bpm=float(bpm),
            beats_per_bar=int((ts or [4])[0]),
            key=key,
            camelot=cam,
            n_bars=len(warp) - 1,
            warp=warp,
            stems=stem_paths,
            stem_model=model,
            sections=sections or [],
            tags=list(tags or []),
            stem_db=(feats or {}).get("stems_db") or {},
        )
        if lyrics:
            bounds = np.array([p["source_sec"] for p in warp])
            for seg in lyrics:
                mid = (seg["start_sec"] + seg["end_sec"]) / 2
                i = int(np.searchsorted(bounds, mid, side="right")) - 1
                if 0 <= i < src.n_bars:
                    src.lyrics_by_bar[i] = (
                        src.lyrics_by_bar.get(i, "") + " " + seg["text"]
                    ).strip()
        loops = conn.execute(
            """
            SELECT stem, start_bar, length_bars, hook_score, energy, section_label, lyric_text
            FROM (
                SELECT s.stem, l.start_bar, l.length_bars, l.hook_score, l.energy,
                       l.section_label, l.lyric_text,
                       row_number() OVER (PARTITION BY s.stem ORDER BY l.hook_score DESC) AS rn
                FROM loops l JOIN stems s ON s.id = l.stem_id
                WHERE l.track_id = %s AND s.model = %s AND l.length_bars IN (4, 8, 16)
            ) x WHERE rn <= %s
            ORDER BY stem, hook_score DESC
            """,
            (tid, model, TOP_LOOPS_PER_STEM),
        ).fetchall()
        for stem, start, length, hook, energy, label, text in loops:
            src.top_loops.setdefault(stem, []).append(
                {
                    "src_bar": start,
                    "bars": length,
                    "hook": round(hook or 0, 2),
                    "db": round(energy or 0, 1),
                    "section": label,
                    **({"lyric": text[:120]} if text else {}),
                }
            )
        sources.append(src)
    return sources


def pair_scores(conn: psycopg.Connection, track_ids: list[int]) -> list[dict]:
    rows = conn.execute(
        """
        SELECT track_a, track_b, tempo_ratio, best_transpose, compatibility
        FROM pair_scores WHERE track_a = ANY(%s) AND track_b = ANY(%s)
        ORDER BY compatibility DESC
        """,
        (track_ids, track_ids),
    ).fetchall()
    return [
        {
            "base": f"t{a}",
            "other": f"t{b}",
            "stretch_other": round(r, 4),
            "transpose_other": t,
            "compatibility": round(c, 2),
        }
        for a, b, r, t, c in rows
    ]


def stem_activity(src: Source, stem: str) -> str:
    """Compact per-8-bar activity string for a stem: '#' loud, '+' present, '.' quiet."""
    db = src.stem_db.get(stem)
    if not db:
        return ""
    out = []
    for i in range(0, len(db), 8):
        v = float(np.mean(db[i : i + 8]))
        out.append("#" if v > -24 else "+" if v > -40 else ".")
    return "".join(out)


def describe(src: Source) -> dict:
    """The JSON the arranger reads for one source."""
    return {
        "ref": src.ref,
        "title": src.title,
        "artist": src.artist,
        "kind": src.kind,
        "tags": src.tags,
        "bpm": round(src.bpm, 2),
        "beats_per_bar": src.beats_per_bar,
        "key": src.key,
        "camelot": src.camelot,
        "bars": src.n_bars,
        "stems": sorted(src.stems),
        "stem_activity_per_8_bars": {s: stem_activity(src, s) for s in sorted(src.stems)},
        "sections": [
            {
                k: s[k]
                for k in ("label", "start_bar", "end_bar", "energy", "vocal", "group")
                if k in s
            }
            for s in src.sections
        ],
        "lyrics_by_bar": {str(k): v for k, v in sorted(src.lyrics_by_bar.items())},
        "top_loops": src.top_loops,
    }
