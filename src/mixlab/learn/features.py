"""Per-bar features for long recordings.

A DJ mix can run for hours, so audio is read as 22 kHz mono and spectra are computed a few
bars at a time. The core representation is *slot power*: energy in 16 slots per bar and 96
semitone-wide bands. It is indexed by musical time and pitch, so a song can be compared with a
mix that plays it at another tempo or in another key.
"""

from __future__ import annotations

import itertools
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from ..pipeline import analyse, audio

SR = 22050
N_FFT = 2048
HOP = 256
SLOTS = 16
MIDI_LOW = 24  # 32.7 Hz
N_BANDS = 96  # eight octaves
EPS = 1e-10

GRID_WINDOW_SEC = 480.0
GRID_MARGIN_SEC = 10.0

# Band index ranges: sub below about 90 Hz, bass to 250 Hz, mid to 2 kHz, high above.
BANDS = {"sub": (0, 18), "bass": (18, 36), "mid": (36, 72), "high": (72, 96)}


def load_mono(path: Path) -> np.ndarray:
    """Decode any file to 22 kHz mono float32 with ffmpeg."""
    cmd = [audio.tool("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0"]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(out.stdout, dtype=np.float32)


# --- grid ---------------------------------------------------------------------------


def regularise(downbeats: np.ndarray) -> np.ndarray:
    """Fill bars the tracker missed (long breakdowns) and drop doubled downbeats.

    Bar length is judged locally, because the tempo of a mix moves over time.
    """
    d = np.unique(np.asarray(downbeats, dtype=float))
    if len(d) < 4:
        return d
    gaps = np.diff(d)
    local = np.array([np.median(gaps[max(0, i - 8) : i + 9]) for i in range(len(gaps))])
    out = [d[0]]
    for t, bar in zip(d[1:], local, strict=True):
        gap = t - out[-1]
        if gap < 0.6 * bar:
            continue
        n = max(1, round(gap / bar))
        start = out[-1]
        out += [start + gap * k / n for k in range(1, n + 1)]
    return np.array(out)


def mix_bounds(work: Path, backend: str = "beat_this") -> np.ndarray:
    """Bar boundaries in seconds, tracked in overlapping windows so tempo may change."""
    info = sf.info(str(work))
    total = info.duration
    found: list[np.ndarray] = []
    start = 0.0
    while True:
        stop = min(total, start + GRID_WINDOW_SEC)
        frames = int((stop - start) * info.samplerate)
        y, _ = sf.read(
            str(work),
            start=int(start * info.samplerate),
            frames=frames,
            dtype="float32",
            always_2d=True,
        )
        mono = y.mean(axis=1)
        if backend == "beat_this":
            grid = analyse.grid_beat_this(mono)
        else:
            grid = analyse.grid_librosa(mono, None, None)
        t = np.asarray(grid.downbeats, dtype=float) + start
        lo = start + (GRID_MARGIN_SEC if start > 0 else 0.0)
        hi = stop - (GRID_MARGIN_SEC if stop < total else 0.0)
        found.append(t[(t >= lo) & (t < hi)])
        if stop >= total:
            break
        start = stop - 2 * GRID_MARGIN_SEC
    bounds = regularise(np.concatenate(found))
    if len(bounds) < 9:
        raise ValueError(f"only {len(bounds)} bars found; is this a beat-based mix?")
    end = bounds[-1] + float(np.median(np.diff(bounds[-9:])))
    return np.append(bounds, end) if end <= total else bounds


# --- slot power ---------------------------------------------------------------------


def _band_matrix() -> np.ndarray:
    """(fft bins, bands) weights. Low bands are narrower than a bin, so they interpolate."""
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    step = freqs[1]
    m = np.zeros((len(freqs), N_BANDS), dtype=np.float32)
    for b in range(N_BANDS):
        centre = 440.0 * 2 ** ((MIDI_LOW + b - 69) / 12)
        width = centre * (2 ** (1 / 24) - 2 ** (-1 / 24))
        half = max(step, width)
        w = np.maximum(0.0, 1 - np.abs(freqs - centre) / half)
        m[:, b] = w / w.sum() * width / step
    return m


def slot_power(y: np.ndarray, bounds: np.ndarray, chunk_bars: int = 64) -> np.ndarray:
    """Power per bar, slot and band: float32 array (bars, SLOTS, N_BANDS)."""
    import librosa

    n = len(bounds) - 1
    out = np.zeros((n, SLOTS, N_BANDS), dtype=np.float32)
    matrix = _band_matrix()
    for a in range(0, n, chunk_bars):
        b = min(n, a + chunk_bars)
        first = max(0, int(bounds[a] * SR) - N_FFT)
        last = min(len(y), int(bounds[b] * SR) + N_FFT)
        if last - first < N_FFT:
            continue
        spec = np.abs(librosa.stft(y[first:last], n_fft=N_FFT, hop_length=HOP)) ** 2
        power = spec.T @ matrix
        cum = np.vstack([np.zeros((1, N_BANDS)), np.cumsum(power, axis=0, dtype=np.float64)])
        for i in range(a, b):
            edges = np.linspace(bounds[i], bounds[i + 1], SLOTS + 1)
            f = np.clip(np.round((edges * SR - first) / HOP).astype(int), 0, len(power))
            size = np.maximum(np.diff(f), 1)[:, None]
            out[i] = (cum[f[1:]] - cum[f[:-1]]) / size
    return out


def bar_rms_db(y: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    edges = np.clip((bounds * SR).astype(int), 0, len(y))
    out = np.full(len(bounds) - 1, -100.0)
    for i, (a, b) in enumerate(itertools.pairwise(edges)):
        if b > a:
            out[i] = 10 * np.log10(float(np.mean(y[a:b] ** 2)) + EPS)
    return out


def band_db(power: np.ndarray) -> dict[str, np.ndarray]:
    return {
        name: 10 * np.log10(power[:, :, a:b].sum(axis=2).mean(axis=1) + EPS)
        for name, (a, b) in BANDS.items()
    }


def movement(power: np.ndarray) -> np.ndarray:
    """How busy each bar is: mean upward change in level between slots, in dB."""
    db = 10 * np.log10(power.reshape(-1, N_BANDS) + 1e-6 * power.max() + EPS)
    rise = np.maximum(np.diff(db, axis=0, prepend=db[:1]), 0).mean(axis=1)
    return rise.reshape(-1, SLOTS).mean(axis=1)


def chroma(power: np.ndarray) -> np.ndarray:
    """(bars, 12) pitch-class energy from about 130 Hz to 2 kHz, C first."""
    amp = np.sqrt(power[:, :, 24:72].mean(axis=1))
    return amp.reshape(len(power), 4, 12).sum(axis=1)
