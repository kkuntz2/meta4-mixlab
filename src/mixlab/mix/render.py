"""Render an arrangement to a stereo WAV.

Every clip is cut from its stem using the source's warp map (source bar -> seconds), then
time-stretched and pitch-shifted with Rubber Band (via pedalboard) to land exactly on the
output grid. The master folds the low end to mono, normalises loudness and limits.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from ..pipeline import audio
from .context import Source

log = logging.getLogger(__name__)

CLICK_FADE_SEC = 0.004
TAIL_SEC = 2.0


def bar_seconds(bpm: float, beats_per_bar: int = 4) -> float:
    return beats_per_bar * 60.0 / bpm


def _fade(n: int, fade_in: int, fade_out: int) -> np.ndarray:
    env = np.ones(n, dtype=np.float32)
    if fade_in > 0:
        k = min(fade_in, n)
        env[:k] *= np.linspace(0, 1, k, dtype=np.float32)
    if fade_out > 0:
        k = min(fade_out, n)
        env[n - k :] *= np.linspace(1, 0, k, dtype=np.float32)
    return env


def render_clip(
    stem_audio: np.ndarray, src: Source, clip: dict, bpm: float, transpose: int
) -> np.ndarray:
    import pedalboard

    rate = clip.get("src_bars_per_bar", 1)
    span = round(clip["bars"] * rate)
    t0 = src.bar_seconds(clip["src_bar"])
    t1 = src.bar_seconds(min(clip["src_bar"] + span, src.n_bars))
    seg = stem_audio[:, int(t0 * audio.SR) : int(t1 * audio.SR)]
    target = round(clip["bars"] * bar_seconds(bpm) * audio.SR)
    if seg.shape[1] < 16 or target < 16:
        return np.zeros((2, max(target, 0)), dtype=np.float32)
    factor = seg.shape[1] / target
    if abs(factor - 1) > 1e-4 or transpose:
        seg = pedalboard.time_stretch(
            np.ascontiguousarray(seg, dtype=np.float32),
            audio.SR,
            stretch_factor=float(factor),
            pitch_shift_in_semitones=float(transpose),
        )
    if seg.shape[1] < target:
        seg = np.pad(seg, ((0, 0), (0, target - seg.shape[1])))
    seg = seg[:, :target].astype(np.float32)

    effects = []
    if clip.get("hpf_hz"):
        effects.append(pedalboard.HighpassFilter(cutoff_frequency_hz=float(clip["hpf_hz"])))
    if clip.get("lpf_hz"):
        effects.append(pedalboard.LowpassFilter(cutoff_frequency_hz=float(clip["lpf_hz"])))
    if effects:
        seg = pedalboard.Pedalboard(effects)(seg, audio.SR)

    beat = 60.0 / bpm
    click = int(CLICK_FADE_SEC * audio.SR)
    fin = max(click, int(float(clip.get("fade_in_beats") or 0) * beat * audio.SR))
    fout = max(click, int(float(clip.get("fade_out_beats") or 0) * beat * audio.SR))
    gain = 10 ** (float(clip.get("gain_db") or 0) / 20)
    return seg * _fade(seg.shape[1], fin, fout) * gain


def mono_low_end(x: np.ndarray, below_hz: float) -> np.ndarray:
    sos = butter(4, below_hz, btype="lowpass", fs=audio.SR, output="sos")
    low = sosfiltfilt(sos, x, axis=-1)
    return (x - low + low.mean(axis=0, keepdims=True)).astype(np.float32)


def master(x: np.ndarray, target_lufs: float, ceiling_db: float, mono_below_hz: float | None):
    import pedalboard
    import pyloudnorm

    if mono_below_hz:
        x = mono_low_end(x, mono_below_hz)
    meter = pyloudnorm.Meter(audio.SR)
    loudness = meter.integrated_loudness(x.T.astype(np.float64))
    if np.isfinite(loudness):
        x = x * float(10 ** ((target_lufs - loudness) / 20))
    # JUCE's limiter (pedalboard.Limiter) adds make-up gain so its threshold lands at 0 dBFS;
    # scale back down so peaks sit at the ceiling instead.
    peak_cap = 10 ** (ceiling_db / 20)
    limiter = pedalboard.Limiter(threshold_db=ceiling_db, release_ms=80)
    x = limiter(x.astype(np.float32), audio.SR) * peak_cap
    x = np.clip(x, -peak_cap, peak_cap)
    final = meter.integrated_loudness(x.T.astype(np.float64))
    return x, {"input_lufs": round(float(loudness), 2), "output_lufs": round(float(final), 2)}


def render(
    plan: dict,
    sources: list[Source],
    out_path: Path,
    target_lufs: float = -8.0,
    ceiling_db: float = -1.0,
    mono_below_hz: float | None = 120.0,
) -> dict:
    by_ref = {s.ref: s for s in sources}
    bpm = float(plan.get("bpm") or plan["transport"]["bpm"])
    bar = bar_seconds(bpm)
    clips = plan["clips"]
    sec_end = max((s["start_bar"] + s["bars"] for s in plan.get("sections") or []), default=0)
    clip_end = max(c["start_bar"] + c["bars"] for c in clips)
    total_bars = max(sec_end, clip_end)
    n = int((total_bars * bar + TAIL_SEC) * audio.SR)
    mix = np.zeros((2, n), dtype=np.float32)
    transpose = plan.get("transpose") or {}
    cache: dict[Path, np.ndarray] = {}
    for c in clips:
        src = by_ref[c["source"]]
        path = src.stems[c["stem"]]
        if path not in cache:
            cache[path] = audio.load(path)
        seg = render_clip(cache[path], src, c, bpm, int(transpose.get(src.ref, 0)))
        start = round(c["start_bar"] * bar * audio.SR)
        stop = min(n, start + seg.shape[1])
        mix[:, start:stop] += seg[:, : stop - start]
    mix, loud = master(mix, target_lufs, ceiling_db, mono_below_hz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), mix.T, audio.SR, subtype="PCM_24")
    return {
        "bars": total_bars,
        "seconds": round(total_bars * bar, 2),
        "clips": len(clips),
        **loud,
    }
