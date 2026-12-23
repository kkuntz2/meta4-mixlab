"""Songs with distinct material in every phrase, for testing mix analysis against a known answer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from mixlab.mix.context import Source

SR = 44100


def _hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _add(out: np.ndarray, at: float, sound: np.ndarray) -> None:
    a = int(at * SR)
    b = min(len(out), a + len(sound))
    if b > a:
        out[a:b] += sound[: b - a]


def _tone(midi: float, sec: float, decay: float, harmonics: int) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    env = np.minimum(t / 0.005, 1) * np.exp(-t / decay) * np.minimum((sec - t) / 0.01, 1)
    return env * sum(np.sin(2 * np.pi * _hz(midi) * h * t) / h for h in range(1, harmonics + 1))


def song_stems(seed: int, bpm: float, bars: int, root: int) -> dict[str, np.ndarray]:
    """Mono stems. Patterns are redrawn every four bars; vocals never repeat."""
    rng = np.random.default_rng(seed)
    step = 60 / bpm / 4
    n = int(bars * 16 * step * SR)
    stems = {s: np.zeros(n) for s in ("drums", "bass", "other", "vocals")}
    scale = [0, 3, 5, 7, 10]
    for bar in range(bars):
        t0 = bar * 16 * step
        if bar % 4 == 0:
            kick = sorted({0, *rng.choice(16, 3, replace=False).tolist()})
            hats = rng.random(16) < 0.6
            notes = rng.choice(scale, 16)
            hits = rng.random(16) < 0.4
            hits[0] = True
            chord = int(rng.choice(scale))
        for s in range(16):
            at = t0 + s * step
            if s in kick:
                t = np.arange(int(0.2 * SR)) / SR
                body = np.sin(2 * np.pi * (45 * t + 4 * (1 - np.exp(-t * 35)))) * np.exp(-t / 0.08)
                _add(stems["drums"], at, 0.9 * body)
            if s in (4, 12):
                k = int(0.12 * SR)
                _add(
                    stems["drums"], at, 0.3 * rng.standard_normal(k) * np.exp(-np.arange(k) / 1500)
                )
            if hats[s]:
                k = int(0.04 * SR)
                noise = np.diff(rng.standard_normal(k + 1))
                _add(stems["drums"], at, 0.12 * noise * np.exp(-np.arange(k) / 400))
            if hits[s]:
                _add(stems["bass"], at, 0.5 * _tone(root - 12 + notes[s], step * 1.9, 0.3, 3))
            if rng.random() < 0.45:
                note = root + 24 + rng.choice(scale) + 12 * rng.integers(0, 2)
                _add(stems["vocals"], at, 0.22 * _tone(note, step * 1.5, 0.25, 10))
        for iv in (0, 3, 7):
            _add(stems["other"], t0, 0.09 * _tone(root + 12 + chord + iv, 16 * step, 1.5, 5))
    return stems


def source(folder: Path, ref: int, seed: int, bpm: float, bars: int, root: int) -> Source:
    stems = {}
    for name, y in song_stems(seed, bpm, bars, root).items():
        stems[name] = folder / f"t{ref}_{name}.flac"
        sf.write(stems[name], np.stack([y, y], axis=1) * 0.5, SR, subtype="PCM_24")
    bar = 240 / bpm
    return Source(
        track_id=ref, ref=f"t{ref}", title=f"song {ref}", artist=None, kind="full", bpm=bpm,
        beats_per_bar=4, key="A minor", camelot="8A", n_bars=bars,
        warp=[{"bar": i, "source_sec": i * bar} for i in range(bars + 1)],
        stems=stems, stem_model="test",
        sections=[
            {"label": "intro", "start_bar": 0, "end_bar": 8},
            {"label": "drop", "start_bar": 8, "end_bar": bars},
        ],
    )  # fmt: skip


def clip(ref: int, stem: str, src_bar: int, bars: int, start_bar: int, **extra) -> dict:
    return {"source": f"t{ref}", "stem": stem, "src_bar": src_bar, "bars": bars,
            "start_bar": start_bar, **extra}  # fmt: skip
