"""Command line entry point.

Setup:    mixlab doctor | mixlab db init | mixlab db migrate
Library:  mixlab add FILES... | mixlab process [IDS...] | mixlab tracks | mixlab show ID
Timing:   mixlab bench FILE
Explore:  mixlab explore   (local web page to browse tracks and play their stems)
Learning: mixlab study MIXES... [--songs IDS|all] [--love "12:30 why"]   measure DJ mixes
          mixlab learn NAME [--base SKILL]                              turn them into a skill
Mixing:   mixlab mix [IDS...] --skill NAME | --system-file FILE  --prompt TEXT
          mixlab render <mix folder or arrangement.json>
          mixlab rate MIX 1-5 [--section NAME] [--notes TEXT]

Processed tracks live under the processing root (MIXLAB_ROOT, default C:\\mixlabdb on
Windows), one folder per track: <root>\\tracks\\0001 Artist - Title. ``--root`` overrides it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from . import db, doctor
from .config import Settings, load_settings
from .pipeline import audio
from .pipeline.process import Options

KINDS = ("full", "acapella", "instrumental", "stem", "mix")


def _add_pipeline_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("pipeline")
    g.add_argument("--separator", choices=("demucs", "hpss"), default="demucs")
    g.add_argument("--model", help="Demucs model (default: MIXLAB_SEPARATION_MODEL or htdemucs)")
    g.add_argument("--beats", choices=("beat_this", "librosa"), default="beat_this")
    g.add_argument("--bpm", type=float, help="tempo hint, useful for acapellas")
    g.add_argument("--no-lyrics", action="store_true", help="skip Whisper lyrics")
    g.add_argument(
        "--offline",
        action="store_true",
        help="no model downloads: hpss stems, librosa beats, no lyrics (smoke tests only)",
    )


def _options(args: argparse.Namespace, settings: Settings) -> Options:
    if args.offline:
        return Options(separator="hpss", beats="librosa", bpm_hint=args.bpm, lyrics=False)
    return Options(
        separator=args.separator,
        separation_model=args.model or settings.separation_model,
        beats=args.beats,
        bpm_hint=args.bpm,
        lyrics=not args.no_lyrics,
        whisper_model=settings.whisper_model,
    )


def _connect(settings: Settings):
    import psycopg

    if not settings.database_url:
        print("DATABASE_URL is not set. Run `mixlab db init` first.", file=sys.stderr)
        raise SystemExit(1)
    return psycopg.connect(settings.database_url)


def _expand(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in audio.AUDIO_EXTS)
        elif p.exists():
            files.append(p)
        else:
            print(f"not found: {p}", file=sys.stderr)
    return files


def _print_result(track_id: int, r) -> None:
    t = r.timings
    print(
        f"  track {track_id}: {r.grid.bpm:.1f} BPM, {r.key} ({r.camelot}), {r.n_bars} bars, "
        f"{len(r.sections)} sections, {len(r.loops)} loops, stems={r.stem_model}, "
        f"{sum(t.values()):.0f}s"
    )
    for w in r.gate["warnings"]:
        print(f"    WARN {w}")


def cmd_add(args: argparse.Namespace, settings: Settings) -> int:
    from . import library

    files = _expand(args.files)
    if not files:
        return 1
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    new_ids = []
    with _connect(settings) as conn:
        for f in files:
            added = library.add_file(
                conn, settings.root, f, args.kind, tags, args.title, args.artist, args.rights
            )
            state = "added" if added.is_new else "already in library"
            print(f"{added.track_id:>5}  {state}: {f.name}")
            print(f"       folder: {added.folder}")
            new_ids.append(added.track_id)
        if args.no_process:
            return 0
        return _process_ids(conn, settings, new_ids, _options(args, settings), args.force)


def _process_ids(conn, settings: Settings, ids: list[int], opts: Options, force: bool) -> int:
    from . import library

    pending = set(library.unprocessed_ids(conn))
    failed = 0
    for tid in ids:
        if tid not in pending and not force:
            print(f"  track {tid}: already analysed (use --force to redo)")
            continue
        print(f"Processing track {tid} ...", flush=True)
        try:
            _print_result(tid, library.process(conn, settings.root, tid, opts))
        except Exception as e:  # noqa: BLE001 - report and continue with the batch
            conn.rollback()
            failed += 1
            print(f"  track {tid}: FAILED {type(e).__name__}: {e}", file=sys.stderr)
    return 1 if failed else 0


def cmd_process(args: argparse.Namespace, settings: Settings) -> int:
    from . import library

    with _connect(settings) as conn:
        ids = args.ids or library.unprocessed_ids(conn)
        if not ids:
            print("Nothing to process.")
            return 0
        return _process_ids(
            conn, settings, ids, _options(args, settings), args.force or bool(args.ids)
        )


def cmd_tracks(args: argparse.Namespace, settings: Settings) -> int:
    from . import library

    with _connect(settings) as conn:
        rows = library.list_tracks(conn)
    print(
        f"{'id':>5}  {'kind':<12} {'bpm':>6}  {'key':<10} {'cam':<4} {'loops':>6} {'warn':>4}  title"
    )
    for tid, kind, artist, title, _dur, bpm, key, cam, n_loops, n_warn in rows:
        name = f"{artist} - {title}" if artist else title
        bpm_s = f"{bpm:.1f}" if bpm else "-"
        print(
            f"{tid:>5}  {kind:<12} {bpm_s:>6}  {key or '-':<10} {cam or '-':<4} "
            f"{n_loops:>6} {n_warn:>4}  {name}"
        )
    return 0


def cmd_show(args: argparse.Namespace, settings: Settings) -> int:
    with _connect(settings) as conn:
        row = conn.execute(
            """
            SELECT t.id, t.kind, t.artist, t.title, a.bpm, a.key, a.camelot, a.key_confidence,
                   a.time_signature, a.sections, a.gate, a.lyrics, t.folder
            FROM tracks t JOIN analyses a ON a.track_id = t.id AND a.is_current
            WHERE t.id = %s
            """,
            (args.id,),
        ).fetchone()
        if not row:
            print(f"track {args.id} has no analysis yet", file=sys.stderr)
            return 1
        hooks = conn.execute(
            """
            SELECT s.stem, l.start_bar, l.length_bars, l.hook_score, l.energy, l.lyric_text
            FROM loops l JOIN stems s ON s.id = l.stem_id
            WHERE l.track_id = %s AND l.length_bars IN (4, 8)
            ORDER BY s.stem, l.hook_score DESC
            """,
            (args.id,),
        ).fetchall()
        pairs = conn.execute(
            """
            SELECT p.track_b, coalesce(t.title, t.original_name), p.compatibility,
                   p.tempo_ratio, p.best_transpose
            FROM pair_scores p JOIN tracks t ON t.id = p.track_b
            WHERE p.track_a = %s ORDER BY p.compatibility DESC LIMIT 5
            """,
            (args.id,),
        ).fetchall()
    tid, kind, artist, title, bpm, key, cam, kconf, ts, sections, gate, lyrics, folder = row
    folder_path = str(settings.root / folder) if folder else None
    if args.json:
        print(
            json.dumps(
                {
                    "id": tid,
                    "folder": folder_path,
                    "bpm": bpm,
                    "key": key,
                    "camelot": cam,
                    "sections": sections,
                    "gate": gate,
                },
                indent=2,
            )
        )
        return 0
    print(f"{tid} [{kind}] {artist or ''} - {title}")
    print(f"  folder: {folder_path or '(none: add the file again)'}")
    print(f"  {bpm:.2f} BPM  {ts[0]}/{ts[1]}  {key} ({cam}, confidence {kconf:.3f})")
    print(f"  backends: {gate.get('backends')}  timings: {gate.get('timings')}")
    for w in gate.get("warnings", []):
        print(f"  WARN {w}")
    print("  sections:")
    for s in sections:
        print(
            f"    bars {s['start_bar']:>3}-{s['end_bar']:<3} {s['label']:<12} group {s['group']} "
            f"energy {s['energy']:+.2f} vocal {s['vocal']:.2f}"
        )
    print("  top loops (4 and 8 bars):")
    seen: dict[str, int] = {}
    for stem, start, length, hook, energy, text in hooks:
        if seen.get(stem, 0) >= 3:
            continue
        seen[stem] = seen.get(stem, 0) + 1
        lyric = f'  "{text[:50]}"' if text else ""
        print(f"    {stem:<11} bar {start:>3} x{length:<2} hook {hook:.2f} {energy:6.1f} dB{lyric}")
    if pairs:
        print("  best partners (this track as base):")
        for b, name, compat, ratio, shift in pairs:
            print(f"    {b:>4} {name[:40]:<40} {compat:.2f}  stretch x{ratio:.3f}  {shift:+d} st")
    if lyrics:
        print(f"  lyrics: {len(lyrics)} lines")
    return 0


def cmd_mix(args: argparse.Namespace, settings: Settings) -> int:
    from . import mix

    system = args.system
    if args.system_file:
        system = Path(args.system_file).read_text(encoding="utf-8")
    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not args.skill and not system:
        print("Give --skill NAME, or --system / --system-file to override it.", file=sys.stderr)
        return 2
    req = mix.MixRequest(
        track_ids=args.ids,
        prompt=prompt,
        skill=args.skill,
        system_override=system,
        arranger=args.arranger,
        model=args.model,
        bars=args.bars,
        dry_run=args.dry_run,
        target_lufs=args.lufs,
    )
    with _connect(settings) as conn:
        try:
            res = mix.run(conn, settings.root, req)
        except (LookupError, FileNotFoundError, ValueError, RuntimeError) as e:
            print(f"mix failed: {e}", file=sys.stderr)
            return 1
    if req.dry_run:
        print(f"Dry run {res.run_id}: prompts written to {res.folder}")
        return 0
    r = res.report["render"]
    if res.report["picked_because"] is not None:
        print(f"Picked tracks {res.report['track_ids']}: {res.report['picked_because']}")
    print(
        f"Mix {res.run_id}: {r['bars']} bars, {r['seconds']:.0f}s, {r['clips']} clips, "
        f"{r['output_lufs']} LUFS  ({res.report['timings']['total_sec']}s)"
    )
    print(f"  {res.wav}")
    for e in res.errors:
        print(f"  ERROR {e}")
    for w in res.warnings:
        print(f"  WARN {w}")
    for n in res.report["style_notes"]:
        print(f"  STYLE {n}")
    print(f'  Rate it: mixlab rate {res.run_id} 1-5 --notes "what worked, what didn\'t"')
    print("  Edit arrangement.json and run `mixlab render` on the folder to re-render.")
    return 0


def cmd_render(args: argparse.Namespace, settings: Settings) -> int:
    from . import mix

    path = Path(args.path)
    if path.is_dir():
        path = path / "arrangement.json"
    with _connect(settings) as conn:
        try:
            stats = mix.rerender(conn, settings.root, path)
        except (LookupError, ValueError, RuntimeError) as e:
            print(f"render failed: {e}", file=sys.stderr)
            return 1
    print(
        f"Rendered {path.parent / 'mix.wav'}: {stats['seconds']:.0f}s, {stats['output_lufs']} LUFS"
    )
    for w in stats["warnings"]:
        print(f"  WARN {w}")
    return 0


def _print_study(s) -> None:
    from .learn.distil import describe, profile

    d = s.data
    print(f"  mix {s.track_id}: {d['minutes']:g} min, {d['bars']} bars, {len(d['drops'])} drops")
    for line in describe(profile([d])):
        print(f"    {line}")
    if a := d.get("aligned"):
        names = ", ".join(f"{x['title']} ({x['bars_found']} bars)" for x in a["sources"])
        print(
            f"    Songs found: {names or 'none'}. They explain {a['bars_explained']:.0%} of the mix."
        )
        if a["not_found"]:
            print(f"    Not found in this mix: {', '.join(x['title'] for x in a['not_found'])}")
        if a["uncertain"]:
            print(
                f"    Only a drum match, not counted: {', '.join(x['title'] for x in a['uncertain'])}"
            )
    print("    Moments to check by ear (mark them with --love or --hate):")
    for e in d["examples"]:
        print(f"      {e['time']:>8}  {e['feeling']:<8} {e['note']}")
    print(f"    {s.folder / 'study.json'}")


def cmd_study(args: argparse.Namespace, settings: Settings) -> int:
    from . import library
    from .learn import service
    from .learn.study import parse_mark

    try:
        marks = [parse_mark(t, "love") for t in args.love]
        marks += [parse_mark(t, "hate") for t in args.hate]
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    # An existing file wins over an id, so a mix named "12" still works by path.
    ids = [int(m) for m in args.mixes if m.isdigit() and not Path(m).exists()]
    files = _expand([m for m in args.mixes if not (m.isdigit() and not Path(m).exists())])
    if not ids and not files:
        return 1
    if marks and len(ids) + len(files) != 1:
        print("Use --love and --hate with one mix at a time.", file=sys.stderr)
        return 2
    failed = 0
    with _connect(settings) as conn:
        if args.songs == ["all"]:
            songs = service.processed_songs(conn)
        elif all(s.isdigit() for s in args.songs):
            songs = [int(s) for s in args.songs]
        else:
            print("--songs takes track ids or `all`.", file=sys.stderr)
            return 2
        for f in files:
            added = library.add_file(conn, settings.root, f, "mix")
            conn.commit()
            ids.append(added.track_id)
        for tid in dict.fromkeys(ids):
            print(f"Studying mix {tid} ...", flush=True)
            try:
                _print_study(
                    service.study_mix(
                        conn, settings.root, tid, songs, marks, args.beats, args.force
                    )
                )
            except Exception as e:  # noqa: BLE001 - report and continue with the batch
                conn.rollback()
                failed += 1
                print(f"  mix {tid}: FAILED {type(e).__name__}: {e}", file=sys.stderr)
    return 1 if failed else 0


def cmd_learn(args: argparse.Namespace, settings: Settings) -> int:
    from .learn import distil, service

    notes = args.notes or ""
    if args.notes_file:
        notes = Path(args.notes_file).read_text(encoding="utf-8")
    with _connect(settings) as conn:
        try:
            folder, learned, titles = service.learn_skill(
                conn, settings.root, args.name, args.mixes, args.base, notes
            )
        except (LookupError, FileNotFoundError, ValueError) as e:
            print(f"learn failed: {e}", file=sys.stderr)
            return 1
    print(f"Skill {args.name!r} from {len(titles)} mix(es): {', '.join(titles)}")
    for line in distil.describe(learned):
        print(f"  {line}")
    print(f"  {folder}")
    print(f'  Try it: mixlab mix --skill {args.name} --prompt "..."')
    return 0


def cmd_rate(args: argparse.Namespace, settings: Settings) -> int:
    from . import mix

    with _connect(settings) as conn:
        try:
            n = mix.rate(conn, args.mix, args.score, args.section, args.notes)
        except LookupError as e:
            print(e, file=sys.stderr)
            return 1
    print(f"Saved. Mix {args.mix} has {n} rating(s); the next mix will take them into account.")
    return 0


def cmd_bench(args: argparse.Namespace, settings: Settings) -> int:
    import subprocess

    from .pipeline.process import analyse_track

    src = Path(args.file)
    info = audio.probe(src)
    secs = min(args.seconds, info.duration_sec)
    start = max(0.0, (info.duration_sec - secs) / 2)
    opts = _options(args, settings)
    with tempfile.TemporaryDirectory() as tmp:
        excerpt = Path(tmp) / "excerpt.flac"
        subprocess.run(
            [
                audio.tool("ffmpeg"),
                "-v",
                "error",
                "-y",
                "-ss",
                f"{start:.2f}",
                "-t",
                f"{secs:.2f}",
                "-i",
                str(src),
                "-ac",
                "2",
                "-ar",
                str(audio.SR),
                "-c:a",
                "flac",
                "-sample_fmt",
                "s32",
                str(excerpt),
            ],
            check=True,
        )
        r = analyse_track(excerpt, args.kind, Path(tmp) / "stems", opts)
    total = sum(r.timings.values())
    factor = total / secs
    print(
        f"Benchmark on {secs:.0f}s of {src.name}  ({opts.separator}/{opts.beats}"
        f"{'/lyrics' if opts.lyrics else ''})"
    )
    for k, v in r.timings.items():
        print(f"  {k:<13} {v:7.1f}s  ({v / secs:.2f}x track length)")
    print(f"  total         {total:7.1f}s  ({factor:.2f}x track length)")
    per_song = factor * 240
    print(
        f"  => about {per_song / 60:.1f} min per 4-minute song, "
        f"{int(8 * 3600 // per_song)} songs in an 8-hour overnight batch"
    )
    print(f"  result: {r.grid.bpm:.1f} BPM, {r.key} ({r.camelot}), {len(r.loops)} loops")
    for w in r.gate["warnings"]:
        print(f"  WARN {w}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mixlab")
    parser.add_argument(
        "--root", help="processing root for track folders (default: MIXLAB_ROOT or C:\\mixlabdb)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check tools, packages, database and disk")

    p_db = sub.add_parser("db", help="database setup")
    db_sub = p_db.add_subparsers(dest="db_cmd", required=True)
    p_init = db_sub.add_parser("init", help="create role and database, apply schema, write .env")
    p_init.add_argument("--host", default="localhost")
    p_init.add_argument("--port", type=int, default=5432)
    p_init.add_argument("--superuser", default="postgres")
    db_sub.add_parser("migrate", help="apply db/schema.sql to DATABASE_URL")

    p_add = sub.add_parser("add", help="add audio files or folders to the library and process them")
    p_add.add_argument("files", nargs="+")
    p_add.add_argument("--kind", choices=KINDS, default="full")
    p_add.add_argument("--tags", help="comma separated, e.g. conscious,boom-bap")
    p_add.add_argument("--title")
    p_add.add_argument("--artist")
    p_add.add_argument("--rights", help="where the file came from, e.g. 'Bandcamp purchase'")
    p_add.add_argument("--no-process", action="store_true", help="only copy and register")
    p_add.add_argument("--force", action="store_true", help="re-analyse tracks already done")
    _add_pipeline_args(p_add)

    p_proc = sub.add_parser("process", help="separate and analyse tracks (default: all pending)")
    p_proc.add_argument("ids", nargs="*", type=int)
    p_proc.add_argument("--force", action="store_true")
    _add_pipeline_args(p_proc)

    sub.add_parser("tracks", help="list the library")
    p_show = sub.add_parser("show", help="show one track's analysis, top loops and partners")
    p_show.add_argument("id", type=int)
    p_show.add_argument("--json", action="store_true")

    p_bench = sub.add_parser("bench", help="time the pipeline on an excerpt (no database)")
    p_bench.add_argument("file")
    p_bench.add_argument("--seconds", type=float, default=60.0)
    p_bench.add_argument("--kind", choices=KINDS, default="full")
    _add_pipeline_args(p_bench)

    p_exp = sub.add_parser(
        "explore", help="open the source explorer: browse tracks and listen to their stems"
    )
    p_exp.add_argument("--port", type=int, default=8765)
    p_exp.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    p_mix = sub.add_parser(
        "mix", help="arrange processed tracks with a skill and your prompt, render a WAV"
    )
    p_mix.add_argument("ids", nargs="*", type=int,
                       help="processed track ids (see `tracks`); leave out to have them picked")  # fmt: skip
    style = p_mix.add_mutually_exclusive_group()
    style.add_argument("--skill", help="skill name under skills/ (e.g. conscious-bass) or path")
    style.add_argument("--system", help="system prompt text that replaces the skill")
    style.add_argument("--system-file", help="file with a system prompt that replaces the skill")
    req_prompt = p_mix.add_mutually_exclusive_group(required=True)
    req_prompt.add_argument("--prompt", help="what you want from this mix")
    req_prompt.add_argument("--prompt-file", help="file with the prompt")
    p_mix.add_argument("--arranger", choices=("claude", "rules"), default="claude",
                       help="claude: Claude Code on your plan; rules: no-AI test layout")  # fmt: skip
    p_mix.add_argument("--model", help="Claude model alias, e.g. opus or sonnet")
    p_mix.add_argument("--bars", type=int, help="target length in bars")
    p_mix.add_argument("--lufs", type=float, help="master loudness (default from the skill)")
    p_mix.add_argument("--dry-run", action="store_true",
                       help="write the prompts to the mix folder without calling Claude")  # fmt: skip

    p_render = sub.add_parser(
        "render", help="re-render a mix folder after editing arrangement.json"
    )
    p_render.add_argument("path")

    p_rate = sub.add_parser("rate", help="rate a finished mix; later mixes learn from it")
    p_rate.add_argument("mix", type=int, help="mix number, e.g. 1 for mixes/0001 ...")
    p_rate.add_argument("score", type=int, choices=range(1, 6))
    p_rate.add_argument("--section", help="rate one section by name instead of the whole mix")
    p_rate.add_argument("--notes", help="what worked and what didn't")

    p_study = sub.add_parser("study", help="measure how long DJ mixes are built")
    p_study.add_argument("mixes", nargs="+", help="mix files, folders, or ids already added")
    p_study.add_argument("--songs", nargs="+", default=[], metavar="ID",
                         help="processed tracks to look for in the mix, or `all`")  # fmt: skip
    p_study.add_argument("--love", action="append", default=[], metavar="'12:30 WHY'",
                         help="a moment you love; repeat for more")  # fmt: skip
    p_study.add_argument("--hate", action="append", default=[], metavar="'12:30 WHY'")
    p_study.add_argument("--beats", choices=("beat_this", "librosa"), default="beat_this")
    p_study.add_argument("--force", action="store_true", help="measure the audio again")

    p_learn = sub.add_parser("learn", help="turn studied mixes into a skill for `mix --skill`")
    p_learn.add_argument("name", help="skill name, e.g. my-automix")
    p_learn.add_argument("--mixes", nargs="+", type=int, metavar="ID", help="default: all studied")
    p_learn.add_argument("--base", help="built-in skill to build on, e.g. conscious-bass")
    p_learn.add_argument("--notes", help="what you want that numbers can't show")
    p_learn.add_argument("--notes-file")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    if args.root:
        settings = replace(settings, data_dir=Path(args.root))
    handlers = {
        "add": cmd_add,
        "process": cmd_process,
        "tracks": cmd_tracks,
        "show": cmd_show,
        "bench": cmd_bench,
        "mix": cmd_mix,
        "render": cmd_render,
        "rate": cmd_rate,
        "study": cmd_study,
        "learn": cmd_learn,
    }
    if args.cmd in handlers:
        try:
            return handlers[args.cmd](args, settings)
        except audio.ToolMissing as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
    if args.cmd == "explore":
        from .explorer import serve

        serve(settings.root, port=args.port, open_browser=not args.no_browser)
        return 0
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
