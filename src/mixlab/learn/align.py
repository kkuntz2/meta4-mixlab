"""Find which stems of which library songs play in each bar of a mix.

Two steps, both on slot power (see ``features``):

1. *Path*: compare every bar of the mix with every bar of the song, over a few tempo ratios,
   transpositions and beat offsets, then follow the best diagonal with Viterbi. A diagonal is
   the song playing forward; a jump is a cut or a loop. Stems are compared separately, so an
   acapella over someone else's beat can still be found.
2. *Layers*: with the paths known, explain each mix bar as a non-negative sum of the stems that
   could be playing. The weights say which stems the DJ kept, and where the bass changes hands.

The idea follows published mix-to-track subsequence alignment (arXiv 2008.10267), done on
stems so the result speaks the same language as ``arrangement.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import features
from .features import N_BANDS, SLOTS

STEMS = ("vocals", "drums", "bass", "other")
RATES = (0.5, 1, 2)  # source bars per mix bar
MAX_TRANSPOSE = 3
MAX_STRETCH = 0.15
MATCH_SLOTS = 8

SMOOTH_BARS = 4
PRESENT_Z = 3.5  # how far above background a match must be, in standard deviations
JUMP_COST = 12.0
SWITCH_COST = 6.0
MIN_RUN_BARS = 4
ON_GAIN = 0.15  # power relative to a typical playing stem (about -8 dB)
DRUMS_ON_GAIN = 0.1  # limiting and timing error both shave drum hits
MAX_GAIN = 6.0
EXTEND_BARS = 16  # look this far past a found run for quiet fades


@dataclass
class Song:
    track_id: int
    title: str
    bpm: float
    camelot: str
    sections: list[dict]
    stems: dict[str, np.ndarray]  # slot power per stem

    @property
    def ref(self) -> str:
        return f"t{self.track_id}"

    @property
    def n_bars(self) -> int:
        return len(next(iter(self.stems.values())))


@dataclass
class Path_:
    """Where a song plays. ``src_bar[m]`` is the (fractional) source bar, or -1 when absent."""

    song: Song
    rate: float
    transpose: int
    offset_beats: int
    src_index: np.ndarray
    found: np.ndarray
    score: float
    templates: dict[str, np.ndarray] = field(repr=False, default_factory=dict)

    def source_bar(self, index: int) -> float:
        return index * self.rate + self.offset_beats / 4


def load_song(source) -> Song:
    """Slot power for a processed track (a ``mixlab.mix.context.Source``)."""
    bounds = np.array([p["source_sec"] for p in source.warp], dtype=float)
    stems = {
        s: features.slot_power(features.load_mono(Path(source.stems[s])), bounds)
        for s in STEMS
        if s in source.stems
    }
    if not stems:
        raise ValueError(f"track {source.track_id} has none of the stems {STEMS}")
    return Song(source.track_id, source.title, source.bpm, source.camelot, source.sections, stems)


def retime(power: np.ndarray, rate: float, offset_beats: int) -> np.ndarray:
    """Re-slice source slots into virtual bars that each last one mix bar."""
    flat = power.reshape(-1, N_BANDS)[offset_beats * SLOTS // 4 :]
    if rate == 2:
        flat = flat[: len(flat) // 2 * 2].reshape(-1, 2, N_BANDS).mean(axis=1)
    elif rate == 0.5:
        flat = np.repeat(flat, 2, axis=0)
    n = len(flat) // SLOTS
    return flat[: n * SLOTS].reshape(n, SLOTS, N_BANDS)


def shift(power: np.ndarray, semitones: int) -> np.ndarray:
    if not semitones:
        return power
    out = np.zeros_like(power)
    if semitones > 0:
        out[..., semitones:] = power[..., :-semitones]
    else:
        out[..., :semitones] = power[..., -semitones:]
    return out


def _fingerprint(power: np.ndarray) -> np.ndarray:
    """Unit vector per bar of what is distinctive about it, ignoring overall tone."""
    p = power.reshape(len(power), MATCH_SLOTS, SLOTS // MATCH_SLOTS, N_BANDS).mean(axis=2)
    peak = float(p.max())
    if peak <= 0:
        return np.zeros((len(p), MATCH_SLOTS * N_BANDS), dtype=np.float32)
    level = 10 * np.log10(p.sum(axis=(1, 2)) + features.EPS)
    db = 10 * np.log10(np.maximum(p, peak * 1e-6))
    db = (db - db.mean(axis=(0, 1), keepdims=True)).reshape(len(p), -1)
    db -= db.mean(axis=1, keepdims=True)
    db /= np.linalg.norm(db, axis=1, keepdims=True) + 1e-6
    db[level < level.max() - 40] = 0
    return db.astype(np.float32)


def _diagonal_mean(sim: np.ndarray, length: int) -> np.ndarray:
    """Average ``length`` steps along the diagonal, centred, ignoring cells off the edge."""
    m, s = sim.shape
    total = np.zeros_like(sim)
    count = np.zeros_like(sim)
    for k in range(-(length // 2), length - length // 2):
        a0, a1 = max(0, -k), min(m, m - k)
        b0, b1 = max(0, -k), min(s, s - k)
        if a1 <= a0 or b1 <= b0:
            continue
        total[a0:a1, b0:b1] += sim[a0 + k : a1 + k, b0 + k : b1 + k]
        count[a0:a1, b0:b1] += 1
    return total / np.maximum(count, length / 2)


def _evidence(mix_fp: np.ndarray, song: Song, rate: float, semis: int, offset: int) -> np.ndarray:
    """(mix bars, virtual bars) match strength in standard deviations, best stem wins."""
    whole = sum(song.stems.values())
    signals = [whole, *song.stems.values()] if len(song.stems) > 1 else [whole]
    best = None
    for power in signals:
        fp = _fingerprint(shift(retime(power, rate, offset), semis))
        z = _diagonal_mean(mix_fp @ fp.T, SMOOTH_BARS)
        # Spread from the lower half: true matches sit on top and must not hide themselves.
        mid, low = np.percentile(z, [50, 16])
        z = (z - mid) / max(mid - low, 0.01)
        best = z if best is None else np.maximum(best, z)
    return best


def _combo_score(z: np.ndarray) -> float:
    per_bar = np.sort(z.max(axis=1))[::-1]
    return float(per_bar[: max(8, min(32, len(per_bar)))].mean())


def _viterbi(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best source index per mix bar, -1 when the song is not playing."""
    m, s = z.shape
    reward = z - PRESENT_Z
    score = reward[0] - SWITCH_COST
    absent = 0.0
    # back[i, j]: previous state. -1 absent, otherwise a source index. Column s is "absent".
    back = np.zeros((m, s + 1), dtype=np.int32)
    back[0] = -1
    for i in range(1, m):
        top = int(np.argmax(score))
        forward = np.concatenate([[-np.inf], score[:-1]])
        jump, enter = score[top] - JUMP_COST, absent - SWITCH_COST
        prev = np.arange(s) - 1
        best = forward
        for value, state in ((jump, top), (enter, -1)):
            better = value > best
            prev = np.where(better, state, prev)
            best = np.where(better, value, best)
        back[i, :s] = prev
        stay_absent = absent >= score[top] - SWITCH_COST
        back[i, s] = -1 if stay_absent else top
        absent = max(absent, score[top] - SWITCH_COST)
        score = best + reward[i]
    path = np.full(m, -1, dtype=np.int32)
    state = -1 if absent >= score.max() else int(np.argmax(score))
    for i in range(m - 1, -1, -1):
        path[i] = state
        state = int(back[i, state if state >= 0 else s])
    return path, path >= 0


def _extend(path: np.ndarray, found: np.ndarray, n_src: int) -> np.ndarray:
    """Continue each run a little both ways so quiet fades can be tested for layers."""
    out = path.copy()
    m = len(path)
    for i in np.flatnonzero(found):
        for step in (-1, 1):
            j = i + step
            if not 0 <= j < m or found[j]:
                continue
            for k in range(1, EXTEND_BARS + 1):
                j, src = i + step * k, path[i] + step * k
                if not 0 <= j < m or found[j] or not 0 <= src < n_src:
                    break
                if out[j] < 0:
                    out[j] = src
    return out


def find_path(mix_power: np.ndarray, mix_bpm: np.ndarray, song: Song) -> Path_ | None:
    mix_fp = _fingerprint(mix_power)
    lo, hi = np.percentile(mix_bpm, [5, 95])
    best: tuple[float, float, int, int] | None = None
    for rate in RATES:
        native = song.bpm / rate
        if native * (1 + MAX_STRETCH) < lo or native * (1 - MAX_STRETCH) > hi:
            continue
        for offset in range(int(4 * rate)):
            if song.n_bars - offset / 4 < 4 * rate:
                continue
            for semis in range(-MAX_TRANSPOSE, MAX_TRANSPOSE + 1):
                score = _combo_score(_evidence(mix_fp, song, rate, semis, offset))
                if best is None or score > best[0]:
                    best = (score, rate, semis, offset)
    if best is None:
        return None
    score, rate, semis, offset = best
    z = _evidence(mix_fp, song, rate, semis, offset)
    path, found = _viterbi(z)
    # Very short runs are chance matches.
    edges = np.flatnonzero(np.diff(np.concatenate([[0], found.astype(int), [0]])))
    for a, b in edges.reshape(-1, 2):
        if b - a < MIN_RUN_BARS:
            path[a:b], found[a:b] = -1, False
    if not found.any():
        return None
    templates = {s: shift(retime(p, rate, offset), semis) for s, p in song.stems.items()}
    index = _extend(path, found, z.shape[1])
    return Path_(song, rate, semis, offset, index, found, score, templates)


def layer_gains(mix_power: np.ndarray, paths: list[Path_]) -> dict[tuple[str, str], np.ndarray]:
    """Weight of every candidate stem in every mix bar, where 1 is a typical playing stem."""
    from scipy.optimize import nnls

    m = len(mix_power)
    gains = {(p.song.ref, s): np.zeros(m) for p in paths for s in p.templates}
    loudest = []  # gain of the stem that explains most of each bar
    for i in range(m):
        cols, names, certain = [], [], []
        for p in paths:
            j = p.src_index[i]
            if j < 0:
                continue
            for s, t in p.templates.items():
                if t[j].sum() > 0:
                    cols.append(t[j].ravel())
                    names.append((p.song.ref, s))
                    certain.append(p.found[i])
        if not cols:
            continue
        target = mix_power[i].ravel()
        # Error relative to each band's level, so quiet highs count as well as loud bass. Not
        # relative to each slot: beat tracking is a few milliseconds off, which would punish drums.
        tone = mix_power[i].mean(axis=0)
        weight = np.tile(1 / (tone + 1e-3 * target.max() + features.EPS), SLOTS)
        a = np.stack(cols, axis=1) * weight[:, None]
        scale = np.linalg.norm(a, axis=0) + 1e-12
        g, _ = nnls(a / scale, target * weight)
        for k, gain in zip(names, g / scale, strict=True):
            gains[k][i] = gain
        explained = np.where(certain, g, 0)
        if explained.max() > 0:
            top = int(np.argmax(explained))
            loudest.append(g[top] / scale[top])
    # Mastering applies one overall gain, so the same reference suits every song.
    ref = float(np.median(loudest)) if loudest else 1.0
    return {k: v / ref for k, v in gains.items()}


def _median3(x: np.ndarray) -> np.ndarray:
    p = np.pad(x, 1, mode="edge")
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]]), axis=0)


def layers(gains: dict, paths: list[Path_]) -> list[dict]:
    """Merge bars where a stem is heard into clips.

    A gain far above every other stem is a near-silent stem standing in for something else, so
    it does not count. Clips outside the bars where the song was recognised are dropped too,
    unless they lead into or out of one.
    """
    by_ref = {p.song.ref: p for p in paths}
    out = []
    for (ref, stem), values in gains.items():
        p = by_ref[ref]
        level = _median3(np.where(values > MAX_GAIN, 0, values))
        on = (level >= (DRUMS_ON_GAIN if stem == "drums" else ON_GAIN)) & (p.src_index >= 0)
        start = None
        for i in range(len(on) + 1):
            contiguous = (
                start is not None
                and i < len(on)
                and on[i]
                and p.src_index[i] == p.src_index[i - 1] + 1
            )
            if contiguous:
                continue
            if start is not None and i - start >= 2 and p.found[start:i].any():
                out.append(
                    {
                        "source": ref,
                        "stem": stem,
                        "start_bar": int(start),
                        "bars": int(i - start),
                        "src_bar": round(p.source_bar(int(p.src_index[start])), 2),
                        "src_bars_per_bar": p.rate,
                        "gain_db": round(20 * np.log10(np.sqrt(level[start:i].mean())), 1),
                    }
                )
            start = i if i < len(on) and on[i] else None
    return sorted(out, key=lambda c: (c["start_bar"], c["source"], c["stem"]))


def align(mix_power: np.ndarray, mix_bpm: np.ndarray, songs: list[Song]) -> dict:
    """Recover sources and clips. Songs that are not in the mix are listed as not found."""
    paths = [p for p in (find_path(mix_power, mix_bpm, s) for s in songs) if p]
    clips = layers(layer_gains(mix_power, paths), paths) if paths else []
    # Drum patterns are generic, so drums alone do not identify a song. Refit without those
    # songs, because they took bars away from the ones that are really playing.
    sure = {c["source"] for c in clips if c["stem"] != "drums"}
    uncertain = [p.song for p in paths if p.song.ref not in sure]
    if uncertain:
        paths = [p for p in paths if p.song.ref in sure]
        clips = layers(layer_gains(mix_power, paths), paths) if paths else []
    heard = {c["source"] for c in clips}
    maybe = {s.ref for s in uncertain}
    return {
        "sources": [
            {
                "ref": p.song.ref,
                "track_id": p.song.track_id,
                "title": p.song.title,
                "camelot": p.song.camelot,
                "transpose": p.transpose,
                "src_bars_per_bar": p.rate,
                "match": round(p.score, 1),
                "bars_found": int(p.found.sum()),
                "sections": p.song.sections,
            }
            for p in paths
            if p.song.ref in heard
        ],
        "clips": clips,
        "not_found": [
            {"track_id": s.track_id, "title": s.title}
            for s in songs
            if s.ref not in heard and s.ref not in maybe
        ],
        "uncertain": [{"track_id": s.track_id, "title": s.title} for s in uncertain],
        "bars_explained": round(
            float(np.mean([any(p.found[i] for p in paths) for i in range(len(mix_power))]))
            if paths
            else 0.0,
            3,
        ),
    }
