"""Turn processed tracks plus a prompt into an arrangement.

Two arrangers:
- ``claude``: Claude Code headless (``claude -p``) signed in with the owner's plan. Draws from
  the plan's usage limits; no API key. Personal use only: never wire this to anyone else's login.
- ``rules``: a deterministic layout from the skill's section list. No AI; for smoke tests and
  as a fallback when Claude Code is unavailable.

The arranger returns a *plan* (sections and clips). ``validate`` checks it against the sources;
the claude arranger gets up to two repair rounds with the errors fed back.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..config import REPO_ROOT
from ..learn.critique import critique
from .context import Source, describe

log = logging.getLogger(__name__)

SKILLS_DIR = REPO_ROOT / "skills"
RATES = (0.5, 1, 2)
MAX_REPAIRS = 2

PLAN_SCHEMA: dict = {
    "type": "object",
    "required": ["title", "bpm", "sections", "clips"],
    "properties": {
        "title": {"type": "string"},
        "bpm": {"type": "number"},
        "transpose": {"type": "object", "additionalProperties": {"type": "integer"}},
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "start_bar", "bars"],
                "properties": {
                    "name": {"type": "string"},
                    "start_bar": {"type": "integer"},
                    "bars": {"type": "integer"},
                    "energy": {"type": "number"},
                },
            },
        },
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["source", "stem", "src_bar", "bars", "start_bar"],
                "properties": {
                    "source": {"type": "string"},
                    "stem": {"type": "string"},
                    "src_bar": {"type": "integer"},
                    "bars": {"type": "integer"},
                    "start_bar": {"type": "integer"},
                    "src_bars_per_bar": {"type": "number", "enum": [0.5, 1, 2]},
                    "gain_db": {"type": "number"},
                    "fade_in_beats": {"type": "number"},
                    "fade_out_beats": {"type": "number"},
                    "hpf_hz": {"type": "number"},
                    "lpf_hz": {"type": "number"},
                    "why": {"type": "string"},
                },
            },
        },
        "notes": {"type": "string"},
    },
}

CONTRACT = """\
## Output contract (always applies)

Reply with one JSON object and nothing else, matching this shape:

{"title": str, "bpm": number, "transpose": {"<source ref>": int semitones},
 "sections": [{"name": str, "start_bar": int, "bars": int, "energy": 0..1}],
 "clips": [{"source": "<ref>", "stem": "<stem name>", "src_bar": int, "bars": int,
            "start_bar": int, "src_bars_per_bar": 0.5|1|2, "gain_db": number,
            "fade_in_beats": number, "fade_out_beats": number,
            "hpf_hz": number, "lpf_hz": number, "why": str}],
 "notes": str}

Meaning:
- Everything is on ONE output grid at `bpm`. `start_bar` and `bars` count output bars.
- A clip plays `stem` of `source` starting at source bar `src_bar` (from that source's own
  beat grid) and is time-stretched to fill `bars` output bars. `src_bars_per_bar` is how many
  source bars fill one output bar: 1 normally, 2 when the source is double the output tempo
  (e.g. a 174 BPM bed under an 87 BPM vocal), 0.5 when it is half. The source span used is
  `bars * src_bars_per_bar` and must lie inside the source's bars.
- To repeat a loop, place several clips with the same `src_bar`.
- `transpose` shifts a whole source in semitones (keep it within +-3; 0 if keys already fit).
- `hpf_hz`/`lpf_hz` are optional static filters on the clip (e.g. lpf 400 for a filtered intro).
- Only use stems listed for each source. Only use the sources given.
- Sections must tile the arrangement from bar 0 without gaps. Clips start on section-friendly
  bars (multiples of 4 unless it is a deliberate stutter).
- `why` is one short sentence per clip; the owner reads these when editing.
"""

BASE_SYSTEM = """\
You are an arranger for DJ mashups. You receive already-analysed source tracks (beat grid,
key, sections, per-stem activity, best loops, lyrics by bar) and a request from the owner.
You write a complete arrangement plan that a renderer turns into audio. You do not render
or create sounds yourself: every sound comes from the given stems.

Craft rules:
- Pick the output tempo from the source whose vocal carries the track, then pair others at
  the nearest of half, same or double time. Keep vocal stretch small (under about 6%).
- Keep verses as whole lines (4, 8 or 16 bars from a phrase start). Chop only hooks.
- Never stack two sub/bass sources or two kick (drums_low) sources at the same time.
  Never play two lead vocals at once unless it is deliberate call and response.
- Build energy with contrast: sparse intros, builds that add layers or open filters, full
  drops, breakdowns, and a clear ending. Aim for 64 to 128 bars unless asked otherwise.
- Use stem_activity to avoid placing silent stretches: '#' loud, '+' present, '.' quiet,
  one character per 8 source bars.
"""


@dataclass
class Plan:
    data: dict
    arranger: str
    system_prompt: str
    user_prompt: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    attempts: int = 1
    raw: list[str] = field(default_factory=list)
    style_notes: list[str] = field(default_factory=list)  # differences from the learned style


# --- prompts ------------------------------------------------------------------------


def load_skill(name_or_path: str, learned_dir: Path | None = None) -> tuple[str, dict]:
    """Return (text for the system prompt, parsed rules) for a skill folder or SKILL.md path.

    Skills written by `mixlab learn` live in ``learned_dir`` and win over built-in ones.
    """
    p = Path(name_or_path)
    homes = [d for d in (learned_dir, SKILLS_DIR) if d and d.is_dir()]
    named = next((d / name_or_path for d in homes if (d / name_or_path).is_dir()), None)
    folder = p if p.is_dir() else p.parent if p.suffix else named or SKILLS_DIR / name_or_path
    skill_md = folder / "SKILL.md" if folder.is_dir() else p
    if not skill_md.exists():
        known = sorted({d.name for home in homes for d in home.iterdir() if d.is_dir()})
        raise FileNotFoundError(f"skill {name_or_path!r} not found; known skills: {known}")
    text = skill_md.read_text(encoding="utf-8")
    rules: dict = {}
    rules_file = skill_md.parent / "rules.yaml"
    if rules_file.exists():
        raw = rules_file.read_text(encoding="utf-8")
        rules = yaml.safe_load(raw) or {}
        text += "\n\n## Machine rules (rules.yaml)\n\n```yaml\n" + raw + "\n```\n"
    return text, rules


def system_prompt(skill_text: str | None, override: str | None) -> str:
    if override:
        return override.strip() + "\n\n" + CONTRACT
    parts = [BASE_SYSTEM]
    if skill_text:
        parts.append("## Style skill\n\n" + skill_text)
    parts.append(CONTRACT)
    return "\n\n".join(parts)


def user_prompt(
    prompt: str,
    sources: list[Source],
    pairs: list[dict],
    bars: int | None,
    feedback: list[str] | None = None,
) -> str:
    payload = {"sources": [describe(s) for s in sources], "pair_scores": pairs}
    length = f"\nTarget length: about {bars} output bars.\n" if bars else ""
    past = ""
    if feedback:
        past = "\nThe owner's ratings of earlier mixes, newest first. Learn from them:\n- "
        past += "\n- ".join(feedback) + "\n"
    head = f"Request from the owner:\n{prompt.strip()}\n{length}{past}\nSources (JSON):\n"
    return head + json.dumps(payload, ensure_ascii=False, indent=1)


# --- validation ---------------------------------------------------------------------


def stretch_pct(src: Source, bpm: float, rate: float) -> float:
    """How far the source is stretched (in %) to sit on the output grid at this rate."""
    effective = src.bpm / rate
    return abs(effective / bpm - 1) * 100


def validate(data: dict, sources: list[Source], rules: dict | None = None) -> tuple[list, list]:
    errors: list[str] = []
    warnings: list[str] = []
    by_ref = {s.ref: s for s in sources}
    bpm = data.get("bpm")
    if not isinstance(bpm, int | float) or not 60 <= bpm <= 200:
        errors.append(f"bpm must be between 60 and 200, got {bpm!r}")
        bpm = 120.0
    for ref, t in (data.get("transpose") or {}).items():
        if ref not in by_ref:
            errors.append(f"transpose names unknown source {ref!r}")
        elif not isinstance(t, int) or abs(t) > 4:
            errors.append(f"transpose for {ref} must be an integer within +-4, got {t!r}")

    clips = data.get("clips") or []
    if not clips:
        errors.append("no clips")
    end = 0
    caps = ((rules or {}).get("tempo") or {}).get("max_stretch_pct") or {}
    roles = (rules or {}).get("roles") or {}
    stretched: dict[tuple[str, str], str] = {}
    stretch_count: dict[tuple[str, str], int] = {}
    for i, c in enumerate(clips):
        tag = f"clip {i} ({c.get('source')}/{c.get('stem')})"
        src = by_ref.get(c.get("source"))
        if src is None:
            errors.append(f"{tag}: unknown source; use one of {sorted(by_ref)}")
            continue
        if c.get("stem") not in src.stems:
            errors.append(f"{tag}: stem not available; {src.ref} has {sorted(src.stems)}")
            continue
        rate = c.get("src_bars_per_bar", 1)
        if rate not in RATES:
            errors.append(f"{tag}: src_bars_per_bar must be 0.5, 1 or 2")
            continue
        bars, sb, st = c.get("bars"), c.get("src_bar"), c.get("start_bar")
        if not all(isinstance(v, int) for v in (bars, sb, st)) or bars < 1 or sb < 0 or st < 0:
            errors.append(f"{tag}: bars, src_bar and start_bar must be integers, bars >= 1")
            continue
        span = bars * rate
        if sb + span > src.n_bars + 1e-9:
            errors.append(
                f"{tag}: source bars {sb}..{sb + span:g} run past the end ({src.n_bars} bars)"
            )
        if span != int(span):
            errors.append(f"{tag}: bars * src_bars_per_bar must be a whole number of bars")
        end = max(end, st + bars)
        pct = stretch_pct(src, bpm, rate)
        role = next((r for r, stems in roles.items() if c["stem"] in stems), None)
        cap = caps.get(role) if role else None
        key = (src.ref, c["stem"])
        if cap is not None and pct > cap:
            stretched[key] = f"stretched {pct:.1f}% (skill cap for {role} is {cap}%)"
        elif pct > 12:
            stretched[key] = f"stretched {pct:.1f}%; expect artefacts"
        if key in stretched:
            stretch_count[key] = stretch_count.get(key, 0) + 1
    for (ref, stem), msg in stretched.items():
        warnings.append(f"{ref}/{stem}: {msg} ({stretch_count[(ref, stem)]} clips)")

    sections = data.get("sections") or []
    pos = 0
    for s in sorted(sections, key=lambda s: s.get("start_bar", 0)):
        if s.get("start_bar") != pos:
            warnings.append(f"section {s.get('name')!r} starts at {s.get('start_bar')}, not {pos}")
        pos = (s.get("start_bar") or 0) + (s.get("bars") or 0)
    if sections and pos < end:
        warnings.append(f"sections end at bar {pos} but clips run to bar {end}")

    # Low-end and vocal collisions between different sources.
    for stem_set, what in ((("sub", "bass"), "sub/bass"), (("drums_low",), "kick"),
                           (("vocals",), "lead vocal")):  # fmt: skip
        spans = [
            (c["start_bar"], c["start_bar"] + c["bars"], c["source"])
            for c in clips
            if c.get("stem") in stem_set
            and c.get("source") in by_ref
            and isinstance(c.get("bars"), int)
            and isinstance(c.get("start_bar"), int)
        ]
        for a in range(len(spans)):
            for b in range(a + 1, len(spans)):
                (s1, e1, r1), (s2, e2, r2) = spans[a], spans[b]
                if r1 != r2 and s1 < e2 and s2 < e1:
                    warnings.append(f"{what} from {r1} and {r2} overlap at bars {max(s1, s2)}+")
    used = {c.get("source") for c in clips}
    for s in sources:
        if s.ref not in used:
            warnings.append(f"source {s.ref} ({s.title}) is not used")
    return errors, warnings


# --- arrangers ----------------------------------------------------------------------


class ArrangerError(RuntimeError):
    pass


def find_claude() -> str:
    exe = shutil.which("claude")
    if not exe:
        raise ArrangerError(
            "Claude Code (`claude`) is not on PATH. Install it and run `claude` once to sign in "
            "with your plan, or use `--arranger rules` for a non-AI test layout."
        )
    return exe


def call_claude(
    system: str, user: str, model: str | None, timeout: int, schema: dict | None = None
) -> tuple[dict, str]:
    exe = find_claude()
    with tempfile.TemporaryDirectory() as tmp:
        sys_file = Path(tmp) / "system.md"
        sys_file.write_text(system, encoding="utf-8")
        cmd = [
            exe,
            "-p",
            "--output-format",
            "json",
            "--tools",
            "",
            "--no-session-persistence",
            "--system-prompt-file",
            str(sys_file),
            "--json-schema",
            json.dumps(schema or PLAN_SCHEMA, separators=(",", ":")),
        ]
        if model:
            cmd += ["--model", model]
        proc = subprocess.run(
            cmd,
            input=user,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            cwd=tmp,
            check=False,
        )
    raw = proc.stdout.strip()
    try:
        envelope = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ArrangerError(
            f"claude returned no JSON (exit {proc.returncode}): {(proc.stderr or raw)[:500]}"
        ) from e
    if envelope.get("is_error"):
        raise ArrangerError(f"claude failed: {envelope.get('result')}")
    data = envelope.get("structured_output")
    if not isinstance(data, dict):
        data = parse_json_text(envelope.get("result") or "")
    return data, raw


def parse_json_text(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    start, stop = t.find("{"), t.rfind("}")
    if start < 0 or stop < 0:
        raise ArrangerError(f"no JSON object in reply: {text[:300]}")
    return json.loads(t[start : stop + 1])


def arrange_claude(
    sources: list[Source],
    system: str,
    user: str,
    rules: dict | None,
    model: str | None = None,
    timeout: int = 900,
) -> Plan:
    data, raw = call_claude(system, user, model, timeout)
    errors, warnings = validate(data, sources, rules)
    plan = Plan(data, "claude-code-headless", system, user, errors, warnings, 1, [raw])
    while plan.errors and plan.attempts <= MAX_REPAIRS:
        log.warning("arrangement has %d errors; asking for a fix", len(plan.errors))
        repair = (
            user
            + "\n\nYour previous arrangement:\n"
            + json.dumps(plan.data, ensure_ascii=False)
            + "\n\nIt failed validation. Fix these errors and return the full corrected JSON:\n- "
            + "\n- ".join(plan.errors)
        )
        data, raw = call_claude(system, repair, model, timeout)
        plan.data = data
        plan.errors, plan.warnings = validate(data, sources, rules)
        plan.attempts += 1
        plan.raw.append(raw)
    learned = (rules or {}).get("learned")
    if not plan.errors:
        plan.style_notes = critique(plan.data, learned)
    if plan.style_notes:
        _revise_style(plan, sources, rules, model, timeout)
    return plan


def _revise_style(
    plan: Plan, sources: list[Source], rules: dict, model: str | None, timeout: int
) -> None:
    """One more pass with the style notes. Keeps the first plan if the new one is no better."""
    log.warning("arrangement differs from the learned style; asking for one revision")
    request = (
        plan.user_prompt
        + "\n\nYour previous arrangement:\n"
        + json.dumps(plan.data, ensure_ascii=False)
        + "\n\nIt is valid, but differs from how the studied mixes are built. Improve it and "
        "return the full JSON. Leave a point alone only if the request calls for it:\n- "
        + "\n- ".join(plan.style_notes)
    )
    plan.attempts += 1
    try:
        data, raw = call_claude(plan.system_prompt, request, model, timeout)
    except (ArrangerError, json.JSONDecodeError, subprocess.TimeoutExpired) as e:
        plan.warnings.append(f"style revision failed, kept the first version: {e}")
        return
    plan.raw.append(raw)
    errors, warnings = validate(data, sources, rules)
    notes = [] if errors else critique(data, rules.get("learned"))
    if not errors and len(notes) < len(plan.style_notes):
        plan.data, plan.warnings, plan.style_notes = data, warnings, notes


DEFAULT_SECTIONS = [
    {"name": "intro", "bars": 8, "energy": 0.25},
    {"name": "verse", "bars": 16, "energy": 0.5},
    {"name": "build", "bars": 8, "energy": 0.7},
    {"name": "drop", "bars": 16, "energy": 1.0},
    {"name": "breakdown", "bars": 8, "energy": 0.3},
    {"name": "drop_2", "bars": 16, "energy": 1.0},
    {"name": "outro", "bars": 8, "energy": 0.3},
]

# stems per section for the rules arranger: (role, stem, extra clip fields)
RULE_LAYERS = {
    "intro": [("bed", "other", {"lpf_hz": 600})],
    "verse": [("bed", "drums_high", {}), ("bed", "bass", {}), ("hero", "vocals", {})],
    "build": [("bed", "drums", {"hpf_hz": 300}), ("bed", "other", {}), ("hero", "vocals", {})],
    "drop": [("bed", "drums", {}), ("bed", "bass", {}), ("bed", "other", {}),
             ("hero", "vocals", {})],
    "breakdown": [("hero", "vocals", {}), ("bed", "other", {"lpf_hz": 1200})],
    "outro": [("bed", "other", {"lpf_hz": 800})],
}  # fmt: skip


def _vocal_weight(s: Source) -> float:
    if s.kind == "acapella":
        return 1e9
    act = s.stem_db.get("vocals") or []
    return sum(1 for v in act if v > -35)


def arrange_rules(sources: list[Source], prompt: str, rules: dict | None) -> Plan:
    hero = max(sources, key=_vocal_weight)
    beds = [s for s in sources if s is not hero and "drums" in s.stems] or [hero]
    bpm = round(hero.bpm, 2)
    skill_sections = (rules or {}).get("sections")
    sections, pos = [], 0
    for s in skill_sections or DEFAULT_SECTIONS:
        sections.append({"name": s["name"], "start_bar": pos, "bars": int(s["bars"]),
                         "energy": s["energy"] if isinstance(s.get("energy"), int | float)
                         else 0.7})  # fmt: skip
        pos += int(s["bars"])

    clips = []
    for idx, sec in enumerate(sections):
        kind = sec["name"].rstrip("_0123456789")
        layers = RULE_LAYERS.get(kind, RULE_LAYERS["drop"])
        bed = beds[min(idx // 4, len(beds) - 1)] if "2" not in sec["name"] else beds[-1]
        for role, stem, extra in layers:
            src = hero if role == "hero" else bed
            if stem not in src.stems:
                continue
            rate = min(RATES, key=lambda r: abs((src.bpm / r) / bpm - 1))
            loops = [lp for lp in src.top_loops.get(stem, []) if lp["bars"] in (4, 8)]
            loop_bars = loops[0]["bars"] if loops else 4
            out_len = int(loop_bars / rate) or 1
            src_bar = loops[0]["src_bar"] if loops else 0
            if src_bar + out_len * rate > src.n_bars:
                src_bar = max(0, int(src.n_bars - out_len * rate))
            if stem == "vocals":
                # play the vocal forward through the song instead of looping one phrase
                src_bar = min(sec["start_bar"], max(0, src.n_bars - sec["bars"]))
                out_len = min(sec["bars"], int(src.n_bars / rate))
            b = 0
            while b < sec["bars"] and out_len > 0:
                n = min(out_len, sec["bars"] - b)
                clips.append({"source": src.ref, "stem": stem, "src_bar": src_bar,
                              "bars": n, "start_bar": sec["start_bar"] + b,
                              "src_bars_per_bar": rate, "gain_db": 0.0,
                              "why": f"rules arranger: {stem} for {sec['name']}", **extra})  # fmt: skip
                b += n
    data = {"title": " x ".join(s.title for s in sources), "bpm": bpm, "transpose": {},
            "sections": sections, "clips": clips,
            "notes": "Deterministic test layout (no AI). Prompt not interpreted: " + prompt}  # fmt: skip
    errors, warnings = validate(data, sources, rules)
    notes = [] if errors else critique(data, (rules or {}).get("learned"))
    return Plan(data, "rules", "", prompt, errors, warnings, style_notes=notes)
