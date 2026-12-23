"""Measure how one long mix is built.

``measure`` needs only the mix. ``transitions`` adds what the DJ did with each song when
``align`` has recovered the layers. Bar numbers are zero-based on the mix's own grid.
"""

from __future__ import annotations

import itertools
import re

import numpy as np

from ..pipeline import analyse
from . import features

STUDY_SCHEMA = "mixlab.study/1"
PHRASE = 8

LOW_OUT_DB = 9.0  # low end this far below its local level counts as taken out
DROP_CONTEXT = 64
EXAMPLE_BEFORE, EXAMPLE_AFTER = 48, 32
MAX_EXAMPLES = 4


def spread(values, digits: int = 2) -> dict | None:
    """Quartiles, or None when there is nothing to measure."""
    v = [float(x) for x in values if x is not None and np.isfinite(x)]
    if not v:
        return None
    lo, mid, hi = np.percentile(v, [25, 50, 75])
    return {"p25": round(lo, digits), "median": round(mid, digits), "p75": round(hi, digits),
            "n": len(v)}  # fmt: skip


def clock(sec: float) -> str:
    s = int(sec)
    return (
        f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"
    )


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-6)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def energy_curve(rms_db: np.ndarray, low_db: np.ndarray, busy: np.ndarray) -> np.ndarray:
    """0..1 per bar. A mastered mix barely changes in level, so low end and movement count too."""
    raw = _z(np.maximum(rms_db, rms_db.max() - 40))
    raw = raw + 0.7 * _z(np.maximum(low_db, low_db.max() - 40)) + 0.5 * _z(busy)
    lo, hi = np.percentile(raw, [2, 98])
    return np.clip((raw - lo) / (hi - lo + 1e-6), 0, 1)


def low_end_out(low_db: np.ndarray) -> np.ndarray:
    n = len(low_db)
    out = np.zeros(n, dtype=bool)
    for i in range(n):
        near = low_db[max(0, i - DROP_CONTEXT) : i + DROP_CONTEXT]
        out[i] = low_db[i] < np.percentile(near, 75) - LOW_OUT_DB
    return out


def change_points(power: np.ndarray, min_gap: int = 4) -> list[int]:
    """Bars where the material changes: sound before and after differ more than usual."""
    n = len(power)
    if n < 3 * min_gap:
        return []
    db = 10 * np.log10(power.mean(axis=1) + 1e-6 * power.max() + features.EPS)
    rhythm = np.sqrt(power.reshape(n, features.SLOTS, 4, -1).sum(axis=3)).reshape(n, -1)
    rhythm /= rhythm.max() + features.EPS
    feats = np.hstack([_z(db) / np.sqrt(db.shape[1]), _z(rhythm) / np.sqrt(rhythm.shape[1])])
    w = min_gap
    cum = np.vstack([np.zeros(feats.shape[1]), np.cumsum(feats, axis=0)])
    nov = np.zeros(n)
    for b in range(w, n - w + 1):
        left = (cum[b] - cum[b - w]) / w
        right = (cum[b + w] - cum[b]) / w
        nov[b] = np.linalg.norm(left - right)
    inner = nov[w : n - w + 1]
    threshold = np.median(inner) + 0.5 * inner.std()
    picked: list[int] = []
    for b in np.argsort(-nov):
        if nov[b] < threshold:
            break
        if all(abs(b - p) >= min_gap for p in picked):
            picked.append(int(b))
    return sorted(picked)


def find_drops(power: np.ndarray, rms_db: np.ndarray, low_db: np.ndarray, energy: np.ndarray,
               busy: np.ndarray, times: np.ndarray) -> list[dict]:  # fmt: skip
    """Places where the low end returns after being held back."""
    out = low_end_out(low_db)
    # A single bar of bass inside a gap does not end the gap.
    for a, b in _runs(~out):
        if b - a == 1 and a > 0 and b < len(out):
            out[a] = True
    drops = []
    slot_db = 10 * np.log10(power.sum(axis=2) + features.EPS)  # (bars, slots)
    for a, b in _runs(out):
        if b >= len(out) - 2 or a == 0:
            continue
        stays = float((~out[b : b + 4]).mean())
        if stays < 0.75:
            continue
        # Silence right before the hit, counted back in 16ths from the downbeat.
        body = np.median(slot_db[max(0, b - 4) : b])
        gap = 0
        for v in slot_db[max(0, b - 2) : b].ravel()[::-1]:
            if v > body - 15:
                break
            gap += 1
        before = slice(max(0, b - 8), b)
        rise = np.polyfit(np.arange(b - before.start), busy[before], 1)[0] if b >= 4 else 0.0
        lift = float(energy[b : b + 4].mean() - energy[max(0, b - 4) : b].mean())
        drops.append(
            {
                "bar": b,
                "time": clock(times[b]),
                "low_end_out_bars": b - a,
                "energy_lift": round(lift, 2),
                "level_lift_db": round(float(rms_db[b : b + 4].mean() - rms_db[before].mean()), 1),
                "silence_beats": round(gap * 4 / features.SLOTS, 2),
                "build_gets_busier": bool(rise > 0),
            }
        )
    return drops


def sections_between(changes: list[int], n: int, energy: np.ndarray, low_out: np.ndarray,
                     chroma: np.ndarray, times: np.ndarray) -> list[dict]:  # fmt: skip
    out = []
    for a, b in itertools.pairwise([0, *changes, n]):
        key, camelot, conf = analyse.detect_key(chroma[a:b].mean(axis=0))
        out.append(
            {
                "start_bar": a,
                "bars": b - a,
                "time": clock(times[a]),
                "energy": round(float(energy[a:b].mean()), 2),
                "low_end": round(float(1 - low_out[a:b].mean()), 2),
                "key": key,
                "camelot": camelot,
                "key_confidence": conf,
            }
        )
    return out


def measure(power: np.ndarray, rms_db: np.ndarray, bounds: np.ndarray) -> dict:
    n = len(power)
    bands = features.band_db(power)
    low = 10 * np.log10(10 ** (bands["sub"] / 10) + 10 ** (bands["bass"] / 10))
    busy = features.movement(power)
    energy = energy_curve(rms_db, low, busy)
    out = low_end_out(low)
    changes = change_points(power)
    drops = find_drops(power, rms_db, low, energy, busy, bounds)
    bpm = _smooth(240 / np.diff(bounds), 9)
    sections = sections_between(changes, n, energy, out, features.chroma(power), bounds)

    phrase_energy = [float(energy[i : i + PHRASE].mean()) for i in range(0, n - PHRASE + 1, PHRASE)]
    arc = np.interp(np.linspace(0, n - 1, 10), np.arange(n), _smooth(energy, min(n, 33) | 1))
    tempo_moves = [
        clock(bounds[i])
        for i in range(8, n - 8, 8)
        if abs(np.median(bpm[i : i + 8]) / np.median(bpm[i - 8 : i]) - 1) > 0.04
    ]
    gaps = np.diff(changes)
    return {
        "bars": n,
        "minutes": round(float(bounds[-1] - bounds[0]) / 60, 1),
        "bpm": spread(bpm, 1),
        "tempo_moves_at": tempo_moves,
        "energy_arc": [round(float(x), 2) for x in arc],
        "energy_by_phrase": spread(phrase_energy),
        "energy_step": spread(np.abs(np.diff(phrase_energy))),
        "bars_between_changes": spread(gaps, 1),
        "changes_on_4_bar_steps": round(float(np.mean(gaps % 4 == 0)), 2) if len(gaps) else None,
        "low_end_share": round(float(1 - out.mean()), 2),
        "bars_between_drops": spread(np.diff([d["bar"] for d in drops]), 1),
        "low_end_out_before_drop": spread([d["low_end_out_bars"] for d in drops], 1),
        "drops_with_silence": round(float(np.mean([d["silence_beats"] >= 0.5 for d in drops])), 2)
        if drops
        else None,
        "drops": drops,
        "sections": sections,
        "bars_energy": [round(float(e), 2) for e in energy],
        "bars_low_end": [int(not x) for x in out],
        "bars_sec": [round(float(t), 3) for t in bounds],
    }


# --- what the DJ did with the songs -------------------------------------------------


def _steady(on: np.ndarray, bars: int = 4) -> np.ndarray:
    """Close gaps of up to ``bars``, then drop runs shorter than that: both are detection noise."""
    out = on.copy()
    for a, b in _runs(~on):
        if a > 0 and b < len(on) and b - a <= bars:
            out[a:b] = True
    for a, b in _runs(out):
        if b - a < bars:
            out[a:b] = False
    return out


def _role(stems: set[str]) -> str:
    names = [s for s in ("vocals", "drums", "bass", "other") if s in stems]
    return "full song" if len(names) == 4 else "+".join(names)


def _transposed(source: dict) -> str:
    return analyse.transpose_camelot(source["camelot"], source["transpose"])


def transitions(aligned: dict, n_bars: int) -> dict:
    """Overlaps, bass hand-overs and stacks from recovered clips."""
    sources = {s["ref"]: s for s in aligned["sources"]}
    playing = {r: {s: np.zeros(n_bars, bool) for s in ("vocals", "drums", "bass", "other")}
               for r in sources}  # fmt: skip
    for c in aligned["clips"]:
        a = c["start_bar"]
        playing[c["source"]][c["stem"]][a : a + c["bars"]] = True
    any_on = {r: _steady(np.any(list(p.values()), axis=0)) for r, p in playing.items()}
    count = np.sum(list(any_on.values()), axis=0) if any_on else np.zeros(n_bars, int)

    overlaps, swaps, stacks, keys = [], [], {}, []
    for r1, r2 in itertools.combinations(sources, 2):
        for a, b in _runs(any_on[r1] & any_on[r2]):
            if b - a < 2:
                continue
            overlaps.append(b - a)
            keys.append(
                analyse.camelot_distance(_transposed(sources[r1]), _transposed(sources[r2]))
            )
            for x, y in ((r1, r2), (r2, r1)):
                for i in range(max(1, a - 1), min(n_bars, b + 1)):
                    before = playing[x]["bass"][i - 1] and not playing[y]["bass"][i - 1]
                    after = playing[y]["bass"][i] and not playing[x]["bass"][i]
                    if before and after:
                        swaps.append({"bar": i, "from": x, "to": y, "bars_into_overlap": i - a})
    for i in range(n_bars):
        if count[i] < 2:
            continue
        parts = sorted(
            _role({s for s, on in playing[r].items() if on[i]}) for r in sources if any_on[r][i]
        )
        if "" in parts:  # inside a closed gap
            continue
        name = " / ".join(parts)
        stacks[name] = stacks.get(name, 0) + 1

    entries: dict[str, int] = {}
    for r, source in sources.items():
        for a, _ in _runs(any_on[r]):
            first = [c for c in aligned["clips"]
                     if c["source"] == r and a <= c["start_bar"] < a + 4]  # fmt: skip
            if not first:
                continue
            bar = first[0]["src_bar"]
            for s in source["sections"]:
                if s["start_bar"] <= bar < s["end_bar"]:
                    entries[s["label"]] = entries.get(s["label"], 0) + 1
    clash = [playing[a]["bass"] & playing[b]["bass"] for a, b in itertools.combinations(sources, 2)]
    active = count > 0
    total = max(1, int(active.sum()))
    top = sorted(stacks.items(), key=lambda kv: -kv[1])[:6]
    return {
        "songs": len(sources),
        "bars_with_two_or_more_songs": round(float((count >= 2).sum()) / total, 2),
        "overlap_bars": spread(overlaps, 1),
        "bass_swaps": swaps,
        "bass_from_two_songs": round(float(np.any(clash, axis=0).sum()) / total, 3)
        if clash
        else 0.0,
        "vocal_run_bars": spread([c["bars"] for c in aligned["clips"] if c["stem"] == "vocals"], 1),
        "bars_per_song": spread([int(v.sum()) for v in any_on.values()], 1),
        "stacks": [
            {"layers": k, "share": round(v / max(1, sum(stacks.values())), 2)} for k, v in top
        ],
        "songs_enter_on": dict(sorted(entries.items(), key=lambda kv: -kv[1])),
        "key_steps_between_songs": spread(keys, 1),
    }


# --- moments ------------------------------------------------------------------------

_MARK = re.compile(r"^\s*(?:(\d+):)?(\d{1,3}):(\d{2})\s*(.*)$")


def parse_mark(text: str, feeling: str) -> dict:
    """'1:02:30 the vocal lands alone' -> seconds and note."""
    m = _MARK.match(text)
    if not m or int(m[3]) > 59:
        raise ValueError(f"mark {text!r} must start with a time such as 12:30 or 1:02:30")
    return {
        "feeling": feeling,
        "sec": int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3]),
        "note": m[4].strip(" -:"),
    }


def excerpt(study: dict, centre: int, before: int = EXAMPLE_BEFORE, after: int = EXAMPLE_AFTER):
    """What happens around a bar, in eight-bar steps counted from that bar."""
    aligned = study.get("aligned") or {}
    titles = {s["ref"]: s["title"] for s in aligned.get("sources", [])}
    rows = []
    for off in range(-before, after, PHRASE):
        a, b = centre + off, centre + off + PHRASE
        if a < 0 or b > study["bars"]:
            continue
        parts: dict[str, set] = {}
        for c in aligned.get("clips", []):
            shared = min(b, c["start_bar"] + c["bars"]) - max(a, c["start_bar"])
            if shared >= PHRASE / 2:
                parts.setdefault(c["source"], set()).add(c["stem"])
        rows.append(
            {
                "from_bar": off,
                "energy": round(float(np.mean(study["bars_energy"][a:b])), 2),
                "low_end_bars": int(sum(study["bars_low_end"][a:b])),
                "changes": [s["start_bar"] - centre for s in study["sections"]
                            if a <= s["start_bar"] < b and s["start_bar"] > 0],
                "layers": [f"{titles[r]}: {_role(v)}" for r, v in parts.items()],
            }
        )  # fmt: skip
    return rows


def examples(study: dict, marks: list[dict]) -> list[dict]:
    """Marked moments first, then the biggest drops, then the biggest changes in energy."""
    times = np.asarray(study["bars_sec"])
    out = []
    for m in marks:
        if not times[0] <= m["sec"] <= times[-1]:
            raise ValueError(
                f"mark at {clock(m['sec'])} is outside the mix ({clock(times[-1])} long)"
            )
        bar = min(study["bars"] - 1, int(np.searchsorted(times, m["sec"], side="right")) - 1)
        # People mark the moment they noticed, so snap back to the drop or change behind it.
        events = [d["bar"] for d in study["drops"]] + [s["start_bar"] for s in study["sections"]]
        near = [e for e in events if -8 <= e - bar <= 2]
        bar = max(near) if near else bar
        out.append({**m, "bar": bar, "time": clock(m["sec"]), "steps": excerpt(study, bar)})
    if len(out) < MAX_EXAMPLES:
        taken = [e["bar"] for e in out]
        found = [
            (d["bar"], f"low end returns after {d['low_end_out_bars']} bars")
            for d in sorted(study["drops"], key=lambda d: -d["energy_lift"])
        ]
        curve = np.asarray(study["bars_energy"])
        steps = [(float(np.mean(curve[b : b + 4]) - np.mean(curve[b - 4 : b])), b)
                 for b in (s["start_bar"] for s in study["sections"]) if b >= 4]  # fmt: skip
        for step, b in sorted(steps, key=lambda s: -abs(s[0])):
            found.append((b, f"energy {'rises' if step > 0 else 'falls'} by {abs(step):.2f}"))
        for bar, note in found:
            if len(out) >= MAX_EXAMPLES:
                break
            if all(abs(bar - t) >= 32 for t in taken):
                taken.append(bar)
                out.append({"feeling": "measured", "bar": bar, "time": clock(times[bar]),
                            "note": note, "steps": excerpt(study, bar)})  # fmt: skip
    return out
