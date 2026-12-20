"""Synthetic test songs: kick, hats, bass, chords and an optional 'vocal' line."""

from __future__ import annotations

import numpy as np

SR = 44100
A4 = 440.0


def _midi(m: float) -> float:
    return A4 * 2 ** ((m - 69) / 12)


def _env(n: int, attack: float = 0.005, decay: float = 0.3) -> np.ndarray:
    t = np.arange(n) / SR
    return np.minimum(t / attack, 1.0) * np.exp(-t / decay)


def song(
    bpm: float = 120.0,
    bars: int = 16,
    root_midi: int = 45,  # A2
    minor: bool = True,
    vocals: bool = True,
    drums: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Return a stereo float32 array (2, samples)."""
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    n = int(bars * 4 * beat * SR) + SR
    out = np.zeros(n, dtype=np.float64)
    third = 3 if minor else 4
    # i - iv - v - i progression, one chord per bar
    prog = [0, 5, 7, 0]
    for bar in range(bars):
        root = root_midi + prog[bar % 4]
        bar_start = bar * 4 * beat
        quiet = bar < 4  # intro without drums
        for b in range(4):
            t0 = int((bar_start + b * beat) * SR)
            if drums and not quiet and b in (0, 2):
                k = int(0.25 * SR)
                tt = np.arange(k) / SR
                kick = np.sin(2 * np.pi * (50 + 100 * np.exp(-tt * 30)) * tt) * _env(k, 0.001, 0.12)
                out[t0 : t0 + k] += 0.9 * kick
            if drums and not quiet:
                for h in (0.0, 0.5):
                    th = t0 + int(h * beat * SR)
                    k = int(0.05 * SR)
                    out[th : th + k] += 0.15 * rng.standard_normal(k) * _env(k, 0.001, 0.01)
            # bass on each beat
            k = int(beat * SR * 0.9)
            tt = np.arange(k) / SR
            out[t0 : t0 + k] += 0.35 * np.sin(2 * np.pi * _midi(root) * tt) * _env(k, 0.01, 0.4)
        # sustained chord per bar
        k = int(4 * beat * SR)
        tt = np.arange(k) / SR
        t0 = int(bar_start * SR)
        for iv in (12, 12 + third, 19):
            out[t0 : t0 + k] += 0.08 * np.sin(2 * np.pi * _midi(root + iv) * tt) * _env(k, 0.05, 3)
        if vocals and 4 <= bar < bars - 2:
            melody = [24, 24 + third, 24 + 7, 24 + third]
            for b in range(4):
                tv = int((bar_start + b * beat) * SR)
                k = int(beat * SR * 0.8)
                tt = np.arange(k) / SR
                f = _midi(root_midi + melody[b] + prog[bar % 4] % 12)
                vib = 1 + 0.01 * np.sin(2 * np.pi * 5.5 * tt)
                out[tv : tv + k] += 0.2 * np.sin(2 * np.pi * f * vib * tt) * _env(k, 0.03, 0.6)
    out /= np.max(np.abs(out)) * 1.1
    return np.stack([out, out]).astype(np.float32)
