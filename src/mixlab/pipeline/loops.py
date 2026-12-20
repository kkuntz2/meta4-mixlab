"""Cut every stem into bar-aligned loops and score them.

Loops are offsets into the stem file (start bar and length), not new audio files.
Lengths 1, 2 and 4 start on multiples of their length; 8 and 16 start on any 4-bar phrase.
Silent slices are skipped. ``hook_score`` (v0 heuristic) favours slices that repeat
across the track and carry energy, and for vocals, slices with lyrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analyse import SILENCE_DB, BarTable

LENGTHS = (1, 2, 4, 8, 16)
REPEAT_SIMILARITY = 0.95


@dataclass
class Loop:
    stem: str
    start_bar: int
    length_bars: int
    section_label: str | None
    energy: float
    vocal_activity: float
    onset_density: float
    brightness: float
    chroma: list[float]
    lyric_text: str | None
    hook_score: float
    repetition: int
    bleed: float


def starts_for(length: int, n_bars: int) -> range:
    step = min(length, 4)
    return range(0, n_bars - length + 1, step)


def bleed_per_bar(stem: BarTable, others: list[BarTable]) -> np.ndarray:
    """Estimate leakage: how closely a stem's spectral shape follows the other stems.

    0 means the stem looks unlike everything else in that bar; values near 1 mean it looks
    like the rest of the mix (likely bleed). Rough, but enough to rank vocal takes.
    """
    if not others:
        return np.zeros(len(stem.rms_db))
    rest = np.mean([o.mel for o in others], axis=0)
    a = stem.mel - stem.mel.mean(axis=1, keepdims=True)
    b = rest - rest.mean(axis=1, keepdims=True)
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    den[den == 0] = 1.0
    return np.clip(num / den, 0.0, 1.0)


def _section_at(sections: list[dict], bar: int) -> str | None:
    for s in sections:
        if s["start_bar"] <= bar < s["end_bar"]:
            return s["label"]
    return None


def _signature(t: BarTable, a: int, b: int) -> np.ndarray:
    v = np.concatenate([t.chroma[a:b].ravel(), t.mfcc[a:b, 1:].ravel() / 50.0])
    return v / (np.linalg.norm(v) or 1.0)


def build(
    stem_name: str,
    table: BarTable,
    sections: list[dict],
    lyrics_bars: list[str] | None,
    bleed: np.ndarray,
    vocal_table: BarTable | None,
) -> list[Loop]:
    n = len(table.rms_db)
    loops: list[Loop] = []
    for length in LENGTHS:
        starts = [
            s for s in starts_for(length, n) if table.rms_db[s : s + length].max() > SILENCE_DB
        ]
        if not starts:
            continue
        sigs = np.array([_signature(table, s, s + length) for s in starts])
        sims = sigs @ sigs.T
        reps = (sims > REPEAT_SIMILARITY).sum(axis=1) - 1
        energies = np.array([float(table.rms_db[s : s + length].mean()) for s in starts])
        e_rank = energies.argsort().argsort() / max(len(starts) - 1, 1)
        r_norm = reps / max(int(reps.max()), 1)
        for i, s in enumerate(starts):
            sl = slice(s, s + length)
            text = None
            if lyrics_bars is not None and stem_name == "vocals":
                text = " ".join(t for t in lyrics_bars[sl] if t) or None
            voc = float(vocal_table.active[sl].mean()) if vocal_table is not None else 0.0
            if stem_name == "vocals":
                hook = 0.45 * r_norm[i] + 0.3 * e_rank[i] + 0.25 * voc
            else:
                hook = 0.6 * r_norm[i] + 0.4 * e_rank[i]
            loops.append(
                Loop(
                    stem=stem_name,
                    start_bar=s,
                    length_bars=length,
                    section_label=_section_at(sections, s),
                    energy=round(float(energies[i]), 2),
                    vocal_activity=round(voc, 3),
                    onset_density=round(float(table.onsets_per_beat[sl].mean()), 3),
                    brightness=round(float(table.centroid_hz[sl].mean()), 1),
                    chroma=[round(float(x), 4) for x in table.chroma[sl].mean(axis=0)],
                    lyric_text=text,
                    hook_score=round(float(hook), 4),
                    repetition=int(reps[i]),
                    bleed=round(float(bleed[sl].mean()), 3),
                )
            )
    return loops
