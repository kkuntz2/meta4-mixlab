"""Pick tracks from the library when the owner gives only a prompt."""

from __future__ import annotations

import json

import psycopg

from . import arrange

MAX_TRACKS = 8

SELECT_SCHEMA = {
    "type": "object",
    "required": ["track_ids", "why"],
    "properties": {
        "track_ids": {"type": "array", "items": {"type": "integer"}},
        "why": {"type": "string"},
    },
}

SELECT_SYSTEM = f"""\
You choose which songs from a DJ's library go into one mashup. Read the request, the style and
the library, then reply with one JSON object: {{"track_ids": [int], "why": str}}.

- Choose 2 to {MAX_TRACKS} tracks, normally 2 to 4. Use only ids from the library.
- Someone must carry the vocal and someone must carry the low end.
- Prefer tempos that match at half, same or double time within about 6%, and Camelot keys that
  are equal or one step apart (a shift of up to 3 semitones is possible).
- What the request asks for matters more than a perfect technical match.
- `why` is one or two plain sentences for the owner.
"""


def _share_on(db: list[float] | None, above: float = -35.0) -> float:
    return round(sum(v > above for v in db) / len(db), 2) if db else 0.0


def catalogue(conn: psycopg.Connection) -> list[dict]:
    rows = conn.execute(
        """
        SELECT t.id, t.artist, coalesce(t.title, t.original_name), t.kind, t.tags,
               a.bpm, a.camelot, a.bar_features -> 'stems_db'
        FROM tracks t JOIN analyses a ON a.track_id = t.id AND a.is_current
        WHERE t.kind <> 'mix' ORDER BY t.id
        """
    ).fetchall()
    return [
        {
            "id": tid,
            "artist": artist,
            "title": title,
            "kind": kind,
            "tags": tags,
            "bpm": round(bpm or 0, 1),
            "camelot": camelot,
            "vocals_in": _share_on((db or {}).get("vocals")),
            "bass_in": _share_on((db or {}).get("bass")),
        }
        for tid, artist, title, kind, tags, bpm, camelot, db in rows
    ]


def by_rules(conn: psycopg.Connection, tracks: list[dict]) -> tuple[list[int], str]:
    """The most compatible pair with a vocal on one side and bass on the other."""
    info = {t["id"]: t for t in tracks}
    rows = conn.execute("SELECT track_a, track_b, compatibility FROM pair_scores").fetchall()
    scored = [
        (score * (0.2 + info[b]["vocals_in"]) * (0.2 + info[a]["bass_in"]), a, b)
        for a, b, score in rows
        if a in info and b in info and score is not None
    ]
    if not scored:
        return [tracks[0]["id"]], "Only one processed track is available."
    _, a, b = max(scored)
    return [a, b], "Best tempo and key match with a vocal over a bass track (no AI)."


def choose(
    conn: psycopg.Connection,
    prompt: str,
    skill_text: str | None,
    use_claude: bool,
    model: str | None = None,
) -> tuple[list[int], str]:
    tracks = catalogue(conn)
    if not tracks:
        raise LookupError("the library has no processed tracks; run `mixlab add` first")
    if len(tracks) == 1 or not use_claude:
        return by_rules(conn, tracks)
    user = (
        f"Request from the owner:\n{prompt.strip()}\n\nStyle:\n{skill_text or '(none given)'}\n\n"
        "Library (JSON; vocals_in and bass_in are the share of bars where that stem plays):\n"
        + "\n".join(json.dumps(t, ensure_ascii=False) for t in tracks)
    )
    reply, _ = arrange.call_claude(SELECT_SYSTEM, user, model, 300, SELECT_SCHEMA)
    known = {t["id"] for t in tracks}
    picked = [i for i in dict.fromkeys(reply.get("track_ids") or []) if i in known]
    if not picked:
        raise arrange.ArrangerError("Claude chose no tracks from the library; name the ids instead")
    return picked[:MAX_TRACKS], str(reply.get("why") or "")
