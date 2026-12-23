"""Combine studies into a style skill the arranger can follow.

The skill has two halves: ``rules.yaml`` with a ``learned`` block of measured ranges that
``critique`` checks, and ``SKILL.md`` with the same facts in words plus worked examples. Taste
that cannot be measured comes from an optional base skill and from the owner's own notes.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import yaml

from ..config import REPO_ROOT

RANGES = (
    "bars_between_changes",
    "low_end_out_before_drop",
    "bars_between_drops",
    "energy_by_phrase",
    "energy_step",
)
SONG_RANGES = (
    "overlap_bars",
    "vocal_run_bars",
    "bars_per_song",
    "key_steps_between_songs",
)
SHARES = ("low_end_share", "drops_with_silence", "changes_on_4_bar_steps")
SONG_SHARES = ("bars_with_two_or_more_songs", "bass_from_two_songs")
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
MAX_EXAMPLES = 6


def _pool(ranges: list[dict | None]) -> dict | None:
    """Average quartiles so that one very long mix does not outvote the others."""
    got = [r for r in ranges if r]
    if not got:
        return None
    out = {k: round(float(np.mean([r[k] for r in got])), 2) for k in ("p25", "median", "p75")}
    return {**out, "n": sum(r["n"] for r in got), "mixes": len(got)}


def _mean(values: list) -> float | None:
    got = [v for v in values if v is not None]
    return round(float(np.mean(got)), 2) if got else None


def profile(studies: list[dict]) -> dict:
    songs = [s["transitions"] for s in studies if s.get("transitions")]
    out: dict = {
        "mixes": [s["title"] for s in studies],
        "bars_measured": sum(s["bars"] for s in studies),
        "bpm": _pool([s["bpm"] for s in studies]),
        "energy_arc": [
            round(float(x), 2) for x in np.mean([s["energy_arc"] for s in studies], axis=0)
        ],
    }
    out |= {k: _pool([s[k] for s in studies]) for k in RANGES}
    out |= {k: _mean([s[k] for s in studies]) for k in SHARES}
    if songs:
        out |= {k: _pool([t[k] for t in songs]) for k in SONG_RANGES}
        out |= {k: _mean([t[k] for t in songs]) for k in SONG_SHARES}
        stacks: dict[str, float] = {}
        for t in songs:
            for s in t["stacks"]:
                stacks[s["layers"]] = stacks.get(s["layers"], 0) + s["share"] / len(songs)
        out["stacks"] = [
            {"layers": k, "share": round(v, 2)}
            for k, v in sorted(stacks.items(), key=lambda kv: -kv[1])[:6]
        ]
        enter: dict[str, int] = {}
        for t in songs:
            for k, v in t["songs_enter_on"].items():
                enter[k] = enter.get(k, 0) + v
        out["songs_enter_on"] = dict(sorted(enter.items(), key=lambda kv: -kv[1]))
        out["bass_swaps_seen"] = sum(len(t["bass_swaps"]) for t in songs)
    return {k: v for k, v in out.items() if v is not None}


def _range(r: dict, unit: str = "bars") -> str:
    return f"{r['p25']:g} to {r['p75']:g} {unit} (typically {r['median']:g})"


def describe(p: dict) -> list[str]:
    """The profile as sentences. Only says what was measured."""
    out = []
    if r := p.get("bpm"):
        out.append(f"Tempo sits around {r['median']:g} BPM ({r['p25']:g} to {r['p75']:g}).")
    if r := p.get("bars_between_changes"):
        out.append(f"Something audibly changes every {_range(r)}.")
    if r := p.get("low_end_out_before_drop"):
        out.append(f"Before a drop, the low end is held back for {_range(r)}.")
    if (v := p.get("drops_with_silence")) is not None:
        out.append(f"{v:.0%} of drops have a gap of half a beat or more right before the hit.")
    if r := p.get("bars_between_drops"):
        out.append(f"Drops come {_range(r)} apart.")
    if (v := p.get("low_end_share")) is not None:
        out.append(f"The low end is present in {v:.0%} of bars, and absent on purpose in the rest.")
    if r := p.get("energy_by_phrase"):
        out.append(
            f"Phrase energy usually ranges from {r['p25']:g} to {r['p75']:g} on a 0-1 scale."
        )
    arc = " ".join(f"{x:.1f}" for x in p["energy_arc"])
    out.append(f"Energy from start to end, in ten steps: {arc}.")
    if r := p.get("overlap_bars"):
        out.append(f"Two songs overlap for {_range(r)} at a time.")
    if (v := p.get("bars_with_two_or_more_songs")) is not None:
        out.append(f"At least two songs play together in {v:.0%} of bars.")
    if (v := p.get("bass_from_two_songs")) is not None:
        out.append(f"Bass from two songs at once happens in only {v:.0%} of bars.")
    if r := p.get("vocal_run_bars"):
        out.append(f"A vocal runs uninterrupted for {_range(r)}.")
    if r := p.get("bars_per_song"):
        out.append(f"Each song is used for {_range(r)} in total.")
    if r := p.get("key_steps_between_songs"):
        out.append(f"Overlapping songs are {_range(r, 'steps')} apart on the Camelot wheel.")
    if p.get("stacks"):
        parts = "; ".join(f"{s['layers']} ({s['share']:.0%})" for s in p["stacks"])
        out.append(f"Most common stacks when songs overlap, one side per song: {parts}.")
    if p.get("songs_enter_on"):
        parts = ", ".join(f"{k} ({v})" for k, v in p["songs_enter_on"].items())
        out.append(f"Songs come in on these of their own sections: {parts}.")
    return out


def _example_text(mix: str, e: dict) -> str:
    heading = {"love": "LOVED", "hate": "DISLIKED, avoid this"}.get(e["feeling"], "standout moment")
    lines = [f"### {mix} at {e['time']} ({heading})"]
    if e["note"]:
        by = "" if e["feeling"] == "measured" else "Owner's note: "
        lines.append(f"{by}{e['note']}")
    lines.append("")
    for s in e["steps"]:
        row = f"- bar {s['from_bar']:+d}: energy {s['energy']:g}, low end in {s['low_end_bars']}/8"
        if s["changes"]:
            row += ", change at " + ", ".join(f"{c:+d}" for c in s["changes"])
        if s["layers"]:
            row += "; " + "; ".join(s["layers"])
        lines.append(row)
    return "\n".join(lines)


def _pick_examples(studies: list[dict]) -> list[tuple[str, dict]]:
    """All marked moments, then measured ones taken from each mix in turn."""
    every = [(s["title"], e) for s in studies for e in s["examples"]]
    marked = [x for x in every if x[1]["feeling"] != "measured"]
    pools = [[(s["title"], e) for e in s["examples"] if e["feeling"] == "measured"]
             for s in studies]  # fmt: skip
    depth = max(map(len, pools), default=0)
    rest = [p[i] for i in range(depth) for p in pools if i < len(p)]
    return marked + rest[: max(0, MAX_EXAMPLES - len(marked))]


def write_skill(
    folder: Path, studies: list[dict], base: str | None = None, notes: str = ""
) -> dict:
    """Write SKILL.md and rules.yaml. Returns the learned profile."""
    if not NAME.fullmatch(folder.name):
        raise ValueError(f"skill name {folder.name!r} must be lowercase letters, digits and dashes")
    if not studies:
        raise ValueError("no studied mixes to learn from; run `mixlab study` first")
    learned = profile(studies)
    rules: dict = {}
    base_text = ""
    if base:
        base_dir = REPO_ROOT / "skills" / base
        if not (base_dir / "SKILL.md").exists():
            raise FileNotFoundError(f"base skill {base!r} not found under {base_dir.parent}")
        base_text = (base_dir / "SKILL.md").read_text(encoding="utf-8")
        if (base_dir / "rules.yaml").exists():
            rules = yaml.safe_load((base_dir / "rules.yaml").read_text(encoding="utf-8")) or {}
    rules |= {"name": folder.name, "learned_from": learned.pop("mixes"), "learned": learned}

    text = [f"# {folder.name}", ""]
    text += [f"Learned from {len(studies)} DJ mix(es): {', '.join(rules['learned_from'])}.", ""]
    text += ["Invent a new arrangement with these habits. Never copy a mix's song order.", ""]
    if notes.strip():
        text += ["## What the owner wants", "", notes.strip(), ""]
    text += ["## Measured habits", "", *[f"- {line}" for line in describe(learned)], ""]
    text += [
        "Where these numbers disagree with other guidance below, the numbers win. The mixes run",
        "much longer than a mashup, so compress the arc but keep the local timing.",
        "",
        "## Worked examples",
        "",
        "Bars count from the moment itself (+0), in eight-bar steps.",
        "",
    ]
    text += ["\n\n".join(_example_text(m, e) for m, e in _pick_examples(studies)), ""]
    if base_text:
        text += [f"## Base style: {base}", "", re.sub(r"^# .*\n+", "", base_text), ""]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text("\n".join(text), encoding="utf-8")
    header = "# Written by `mixlab learn`. Running it again replaces this file.\n"
    body = yaml.safe_dump(rules, sort_keys=False, allow_unicode=True, width=100)
    (folder / "rules.yaml").write_text(header + body, encoding="utf-8")
    return learned
