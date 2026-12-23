"""Make a mashup from processed tracks: arrange (skill or system prompt + your prompt) and render.

Output goes to ``<root>/mixes/<run id> <title>/``::

    arrangement.json   source of truth: sources, warp maps, sections, clips, master
    mix.wav            rendered audio (24-bit, 44.1 kHz)
    system_prompt.md   exactly what the arranger was told
    prompt.md          your request plus the track data it saw
    report.json        validation warnings, loudness, timings
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from .. import layout
from . import arrange, render, select
from .context import Source, load_sources, pair_scores

MIXES = "mixes"
SKILLS = "skills"  # written by `mixlab learn`
SCHEMA = "mixlab.arrangement/1"


@dataclass
class MixRequest:
    track_ids: list[int]
    prompt: str
    skill: str | None = None
    system_override: str | None = None
    arranger: str = "claude"  # claude | rules
    model: str | None = None
    bars: int | None = None
    dry_run: bool = False
    target_lufs: float | None = None


@dataclass
class MixResult:
    run_id: int
    folder: Path
    wav: Path | None
    errors: list[str]
    warnings: list[str]
    report: dict


def build_document(plan: arrange.Plan, req: MixRequest, sources: list[Source], root: Path) -> dict:
    data = plan.data
    transpose = data.get("transpose") or {}
    clips = []
    for i, c in enumerate(data.get("clips") or [], start=1):
        clips.append({"id": f"c{i:03d}", "src_bars_per_bar": 1, "gain_db": 0.0, **c})
    return {
        "schema": SCHEMA,
        "title": data.get("title") or " x ".join(s.title for s in sources),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "prompt": req.prompt,
        "skill": req.skill,
        "system_override": bool(req.system_override),
        "arranger": plan.arranger,
        "model": req.model,
        "transport": {"bpm": data.get("bpm"), "beats_per_bar": 4},
        "sources": [
            {
                "ref": s.ref,
                "track_id": s.track_id,
                "title": s.title,
                "artist": s.artist,
                "bpm": round(s.bpm, 3),
                "key": s.key,
                "camelot": s.camelot,
                "transpose": int(transpose.get(s.ref, 0)),
                "stem_model": s.stem_model,
                "stems": {k: layout.rel(root, p) for k, p in sorted(s.stems.items())},
                "warp": s.warp,
            }
            for s in sources
        ],
        "sections": data.get("sections") or [],
        "clips": clips,
        "notes": data.get("notes", ""),
        "validation": {
            "errors": plan.errors,
            "warnings": plan.warnings,
            "style": plan.style_notes,
        },
    }


def _clip_ok(clip: dict, bpm: float, sources: list[Source]) -> bool:
    errors, _ = arrange.validate({"bpm": bpm, "clips": [clip]}, sources)
    return not [e for e in errors if not e.startswith("source ")]


def _master_settings(rules: dict, req: MixRequest) -> dict:
    m = ((rules.get("processing") or {}).get("master")) or {}
    mono = (rules.get("rules") or {}).get("low_end_mono_below_hz", 120)
    return {
        "target_lufs": req.target_lufs if req.target_lufs is not None else m.get("target_lufs", -9),
        "ceiling_db": m.get("ceiling_dbtp", -1.0),
        "mono_below_hz": mono,
    }


def run(conn: psycopg.Connection, root: Path, req: MixRequest) -> MixResult:
    if not req.prompt or not req.prompt.strip():
        raise ValueError("a prompt is required")
    t_start = time.perf_counter()
    skill_text, rules = None, {}
    if req.skill:
        skill_text, rules = arrange.load_skill(req.skill, root / SKILLS)
    picked = None
    if not req.track_ids:
        use_claude = req.arranger == "claude" and not req.dry_run
        style = req.system_override or skill_text
        req.track_ids, picked = select.choose(conn, req.prompt, style, use_claude, req.model)
    sources = load_sources(conn, root, req.track_ids)
    system = arrange.system_prompt(skill_text, req.system_override)
    user = arrange.user_prompt(
        req.prompt, sources, pair_scores(conn, req.track_ids), req.bars, recent_feedback(conn)
    )

    run_id = conn.execute(
        """
        INSERT INTO runs (prompt, skill, runner, model, status, track_ids)
        VALUES (%s, %s, %s, %s, 'running', %s) RETURNING id
        """,
        (
            req.prompt,
            req.skill or ("system-override" if req.system_override else "none"),
            "claude-code-headless" if req.arranger == "claude" else req.arranger,
            req.model,
            req.track_ids,
        ),
    ).fetchone()[0]
    conn.commit()
    title_hint = " x ".join(s.title for s in sources)
    folder = root / MIXES / layout.folder_name(run_id, None, title_hint)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "system_prompt.md").write_text(system, encoding="utf-8")
    (folder / "prompt.md").write_text(user, encoding="utf-8")

    if req.dry_run:
        conn.execute(
            "UPDATE runs SET status='done', stats=%s, finished_at=now() WHERE id=%s",
            (Jsonb({"dry_run": True}), run_id),
        )
        conn.commit()
        return MixResult(run_id, folder, None, [], [], {"dry_run": True})

    try:
        t_arr = time.perf_counter()
        if req.arranger == "claude":
            plan = arrange.arrange_claude(sources, system, user, rules, req.model)
        elif req.arranger == "rules":
            plan = arrange.arrange_rules(sources, req.prompt, rules)
        else:
            raise ValueError(f"unknown arranger {req.arranger!r}")
        arrange_sec = time.perf_counter() - t_arr
        for i, raw in enumerate(plan.raw, start=1):
            (folder / f"claude_reply_{i}.json").write_text(raw, encoding="utf-8")

        doc = build_document(plan, req, sources, root)
        bpm = float(doc["transport"]["bpm"] or 0) or sources[0].bpm
        playable = [c for c in doc["clips"] if _clip_ok(c, bpm, sources)]
        dropped = len(doc["clips"]) - len(playable)
        if dropped:
            plan.warnings.append(f"{dropped} invalid clips were left out of the render")
        if not playable:
            raise arrange.ArrangerError("no playable clips: " + "; ".join(plan.errors[:5]))
        master = _master_settings(rules, req)
        doc["master"] = master
        layout.write_json(folder / "arrangement.json", doc)

        t_render = time.perf_counter()
        wav = folder / "mix.wav"
        render_doc = {**doc, "transport": {**doc["transport"], "bpm": bpm}, "clips": playable}
        stats = render.render(render_doc, sources, wav, **master)
        report = {
            "run_id": run_id,
            "arranger": plan.arranger,
            "attempts": plan.attempts,
            "errors": plan.errors,
            "warnings": plan.warnings,
            "style_notes": plan.style_notes,
            "track_ids": req.track_ids,
            "picked_because": picked,
            "render": stats,
            "timings": {
                "arrange_sec": round(arrange_sec, 1),
                "render_sec": round(time.perf_counter() - t_render, 1),
                "total_sec": round(time.perf_counter() - t_start, 1),
            },
        }
        layout.write_json(folder / "report.json", report)
        conn.execute(
            """
            INSERT INTO arrangements (run_id, doc, scores, is_selected, render_dir)
            VALUES (%s, %s, %s, true, %s)
            """,
            (run_id, Jsonb(doc), Jsonb({"validation": doc["validation"]}),
             layout.rel(root, folder)),
        )  # fmt: skip
        conn.execute(
            "UPDATE runs SET status='done', stats=%s, finished_at=now() WHERE id=%s",
            (Jsonb(report), run_id),
        )
        conn.commit()
        return MixResult(run_id, folder, wav, plan.errors, plan.warnings, report)
    except Exception as e:
        conn.rollback()
        conn.execute(
            "UPDATE runs SET status='failed', error=%s, finished_at=now() WHERE id=%s",
            (f"{type(e).__name__}: {e}", run_id),
        )
        conn.commit()
        raise


def rate(
    conn: psycopg.Connection, run_id: int, score: int, section: str | None, notes: str | None
) -> int:
    """Store the owner's rating. Returns how many ratings this mix has."""
    row = conn.execute(
        "SELECT id, doc FROM arrangements WHERE run_id = %s ORDER BY is_selected DESC, id DESC",
        (run_id,),
    ).fetchone()
    if not row:
        raise LookupError(f"mix {run_id} not found, or it never finished")
    names = [s["name"] for s in row[1].get("sections") or []]
    if section and section not in names:
        raise LookupError(f"mix {run_id} has no section {section!r}; it has {names}")
    conn.execute(
        "INSERT INTO ratings (arrangement_id, section_id, score, notes) VALUES (%s, %s, %s, %s)",
        (row[0], section, score, notes),
    )
    n = conn.execute(
        "SELECT count(*) FROM ratings WHERE arrangement_id = %s", (row[0],)
    ).fetchone()[0]
    conn.commit()
    return n


def recent_feedback(conn: psycopg.Connection, limit: int = 12) -> list[str]:
    """Ratings of earlier mixes as sentences for the arranger."""
    rows = conn.execute(
        """
        SELECT a.doc ->> 'title', r.section_id, r.score, r.notes, a.doc ->> 'prompt'
        FROM ratings r JOIN arrangements a ON a.id = r.arrangement_id
        ORDER BY r.created_at DESC, r.id DESC LIMIT %s
        """,
        (limit,),
    ).fetchall()
    out = []
    for title, section, score, notes, prompt in rows:
        where = f"section {section!r} of " if section else ""
        line = f"{score}/5 for {where}{title!r} (asked for: {(prompt or '')[:160]!r})"
        out.append(f"{line}: {notes}" if notes else line)
    return out


def rerender(conn: psycopg.Connection, root: Path, arrangement_path: Path) -> dict:
    """Render an arrangement.json again, e.g. after editing it by hand."""
    doc = json.loads(arrangement_path.read_text(encoding="utf-8"))
    ids = [s["track_id"] for s in doc["sources"]]
    sources = load_sources(conn, root, ids)
    by_id = {s.track_id: s for s in sources}
    for s in doc["sources"]:  # keep the refs the document uses
        by_id[s["track_id"]].ref = s["ref"]
    plan = {
        "bpm": doc["transport"]["bpm"],
        "sections": doc.get("sections"),
        "clips": doc["clips"],
        "transpose": {s["ref"]: s.get("transpose", 0) for s in doc["sources"]},
    }
    errors, warnings = arrange.validate(plan, sources)
    if errors:
        raise arrange.ArrangerError("arrangement has errors:\n- " + "\n- ".join(errors))
    m = doc.get("master") or {}
    stats = render.render(
        plan,
        sources,
        arrangement_path.parent / "mix.wav",
        target_lufs=m.get("target_lufs", -9),
        ceiling_db=m.get("ceiling_db", -1.0),
        mono_below_hz=m.get("mono_below_hz", 120),
    )
    return {"warnings": warnings, **stats}
