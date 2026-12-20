"""Beat grid, key, per-bar features, sections and lyrics for one track.

Beat backends:
- ``beat_this``: Beat This (CPJKU) beats and downbeats. Default on the target machine.
- ``librosa``: librosa beat tracker plus a low-frequency phase pick for downbeats.
  No model download; less reliable, mainly for smoke tests.

Everything downstream is indexed by bar. Bar ``i`` starts at ``downbeats[i]``; the warp map
is the list of ``{bar, source_sec}`` points the renderer and viewer use to put source audio
on a common grid.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np

from . import audio

log = logging.getLogger(__name__)

PIPELINE_VERSION = "p1"
FEATURE_SR = 22050
HOP = 512
SILENCE_DB = -50.0
ACTIVE_DB_BELOW_PEAK = 30.0

PITCHES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
# Krumhansl-Kessler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


# --- beat grid ----------------------------------------------------------------------


@dataclass
class Grid:
    beats: list[float]
    downbeats: list[float]
    beats_per_bar: int
    backend: str

    @property
    def bar_starts(self) -> np.ndarray:
        return np.asarray(self.downbeats, dtype=float)

    def bar_bounds(self, duration_sec: float) -> np.ndarray:
        """Start of every bar plus the end of the last bar, in seconds."""
        starts = self.bar_starts
        if len(starts) < 2:
            return np.array([0.0, duration_sec])
        last_len = float(np.median(np.diff(starts)))
        end = min(starts[-1] + last_len, duration_sec)
        if end <= starts[-1]:
            return starts
        return np.append(starts, end)

    @property
    def bpm(self) -> float:
        starts = self.bar_starts
        if len(starts) < 2:
            return 0.0
        return 60.0 * self.beats_per_bar / float(np.median(np.diff(starts)))

    def tempo_curve(self) -> list[list[float]]:
        starts = self.bar_starts
        return [
            [round(float(t), 3), round(60.0 * self.beats_per_bar / float(d), 2)]
            for t, d in zip(starts[:-1], np.diff(starts), strict=True)
        ]

    def stability(self) -> float:
        """Relative spread of bar lengths: 0 for a perfectly steady grid."""
        starts = self.bar_starts
        if len(starts) < 3:
            return 1.0
        d = np.diff(starts)
        return float(np.std(d) / np.median(d))

    def warp_points(self, duration_sec: float) -> list[dict]:
        return [
            {"bar": i, "source_sec": round(float(t), 4)}
            for i, t in enumerate(self.bar_bounds(duration_sec))
        ]


def _beats_per_bar(beats: np.ndarray, downbeats: np.ndarray) -> int:
    if len(downbeats) < 2:
        return 4
    counts = [np.sum((beats >= a) & (beats < b)) for a, b in itertools.pairwise(downbeats)]
    n = round(float(np.median(counts)))
    return n if 2 <= n <= 7 else 4


def grid_beat_this(mono44: np.ndarray) -> Grid:
    from beat_this.inference import Audio2Beats

    tracker = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    beats, downbeats = tracker(mono44.astype(np.float64), audio.SR)
    beats, downbeats = np.asarray(beats, float), np.asarray(downbeats, float)
    return Grid(
        beats=beats.round(4).tolist(),
        downbeats=downbeats.round(4).tolist(),
        beats_per_bar=_beats_per_bar(beats, downbeats),
        backend="beat_this:final0",
    )


def grid_librosa(mono44: np.ndarray, low44: np.ndarray | None, bpm_hint: float | None) -> Grid:
    import librosa

    y = librosa.resample(mono44, orig_sr=audio.SR, target_sr=FEATURE_SR)
    env = librosa.onset.onset_strength(y=y, sr=FEATURE_SR, hop_length=HOP)
    kwargs = {"start_bpm": bpm_hint} if bpm_hint else {}
    _, frames = librosa.beat.beat_track(
        onset_envelope=env, sr=FEATURE_SR, hop_length=HOP, tightness=200, **kwargs
    )
    beats = librosa.frames_to_time(frames, sr=FEATURE_SR, hop_length=HOP)
    # Downbeat phase: the beat position (of 4) with the most low-frequency onset energy.
    src = low44 if low44 is not None else mono44
    yl = librosa.resample(src, orig_sr=audio.SR, target_sr=FEATURE_SR)
    low_env = librosa.onset.onset_strength(y=yl, sr=FEATURE_SR, hop_length=HOP, fmax=200, n_mels=16)
    idx = np.clip(frames, 0, len(low_env) - 1)
    scores = [float(low_env[idx[p::4]].mean()) if len(idx[p::4]) else 0.0 for p in range(4)]
    phase = int(np.argmax(scores))
    downbeats = beats[phase::4]
    return Grid(
        beats=beats.round(4).tolist(),
        downbeats=downbeats.round(4).tolist(),
        beats_per_bar=4,
        backend="librosa",
    )


# --- key ----------------------------------------------------------------------------


def camelot(tonic: int, mode: str) -> str:
    if mode == "minor":
        return f"{((tonic * 7 - 63) % 12 + 7) % 12 + 1}A"
    return f"{((tonic * 7) % 12 + 7) % 12 + 1}B"


def camelot_distance(a: str, b: str) -> int:
    """Steps on the Camelot wheel: 0 same key, 1 neighbour or relative, up to 7."""
    na, la = int(a[:-1]), a[-1]
    nb, lb = int(b[:-1]), b[-1]
    d = abs(na - nb) % 12
    d = min(d, 12 - d)
    return d + (0 if la == lb else 1)


def transpose_camelot(code: str, semitones: int) -> str:
    n, letter = int(code[:-1]), code[-1]
    # one semitone up moves 7 steps on the wheel
    return f"{(n - 1 + 7 * semitones) % 12 + 1}{letter}"


def key_chroma(mono44: np.ndarray) -> np.ndarray:
    """Mean CQT chroma, which resolves low notes far better than STFT chroma."""
    import librosa

    y = librosa.resample(mono44, orig_sr=audio.SR, target_sr=FEATURE_SR)
    chroma = librosa.feature.chroma_cqt(y=y, sr=FEATURE_SR, hop_length=2048, fmin=32.7)
    return chroma.mean(axis=1)


def detect_key(chroma_mean: np.ndarray) -> tuple[str, str, float]:
    """Return (name, camelot, confidence) from a 12-bin mean chroma."""
    scores = []
    c = chroma_mean - chroma_mean.mean()
    for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
        p = profile - profile.mean()
        for tonic in range(12):
            r = np.roll(p, tonic)
            denom = np.linalg.norm(c) * np.linalg.norm(r) or 1.0
            scores.append((float(c @ r / denom), tonic, mode))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    _, tonic, mode = best
    return f"{PITCHES[tonic]} {mode}", camelot(tonic, mode), round(best[0] - second[0], 4)


# --- per-bar features ---------------------------------------------------------------


@dataclass
class BarTable:
    """Features for one signal (mix or stem), one row per bar."""

    rms_db: np.ndarray
    active: np.ndarray  # fraction of frames within 30 dB of the signal's peak and above silence
    onsets_per_beat: np.ndarray
    centroid_hz: np.ndarray
    chroma: np.ndarray  # (bars, 12)
    mfcc: np.ndarray  # (bars, 13)
    mel: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 24)))


def bar_table(mono44: np.ndarray, bounds: np.ndarray, beats_per_bar: int) -> BarTable:
    import librosa

    y = librosa.resample(mono44, orig_sr=audio.SR, target_sr=FEATURE_SR)
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    rms_db = 20 * np.log10(np.maximum(rms, 1e-6))
    peak = float(np.percentile(rms_db, 99)) if len(rms_db) else 0.0
    is_active = (rms_db > max(SILENCE_DB, peak - ACTIVE_DB_BELOW_PEAK)).astype(float)
    centroid = librosa.feature.spectral_centroid(y=y, sr=FEATURE_SR, hop_length=HOP)[0]
    chroma = librosa.feature.chroma_stft(y=y, sr=FEATURE_SR, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=y, sr=FEATURE_SR, hop_length=HOP, n_mfcc=13)
    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=FEATURE_SR, hop_length=HOP, n_mels=24)
    )
    onset_frames = librosa.onset.onset_detect(y=y, sr=FEATURE_SR, hop_length=HOP)
    onset_times = librosa.frames_to_time(onset_frames, sr=FEATURE_SR, hop_length=HOP)

    frames = librosa.time_to_frames(bounds, sr=FEATURE_SR, hop_length=HOP)
    n_bars = len(bounds) - 1
    out = {k: np.zeros(n_bars) for k in ("rms_db", "active", "onsets_per_beat", "centroid_hz")}
    chroma_b = np.zeros((n_bars, 12))
    mfcc_b = np.zeros((n_bars, 13))
    mel_b = np.zeros((n_bars, 24))
    for i in range(n_bars):
        a, b = int(frames[i]), max(int(frames[i + 1]), int(frames[i]) + 1)
        seg = slice(a, min(b, len(rms)))
        if seg.start >= len(rms):
            out["rms_db"][i] = SILENCE_DB - 30
            continue
        out["rms_db"][i] = 20 * np.log10(max(float(np.sqrt(np.mean(rms[seg] ** 2))), 1e-6))
        out["active"][i] = float(is_active[seg].mean())
        out["centroid_hz"][i] = float(centroid[seg].mean())
        n_on = np.sum((onset_times >= bounds[i]) & (onset_times < bounds[i + 1]))
        out["onsets_per_beat"][i] = n_on / beats_per_bar
        chroma_b[i] = chroma[:, seg].mean(axis=1)
        mfcc_b[i] = mfcc[:, seg].mean(axis=1)
        mel_b[i] = mel[:, seg].mean(axis=1)
    return BarTable(
        rms_db=out["rms_db"],
        active=out["active"],
        onsets_per_beat=out["onsets_per_beat"],
        centroid_hz=out["centroid_hz"],
        chroma=chroma_b,
        mfcc=mfcc_b,
        mel=mel_b,
    )


# --- sections -----------------------------------------------------------------------


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - x.mean(axis=0)) / sd


def segment(
    mix: BarTable, vocals: BarTable | None, phrase: int = 4, min_len: int = 8
) -> list[dict]:
    """Split into phrase-aligned sections by novelty, then label by energy and vocals."""
    n = len(mix.rms_db)
    if n == 0:
        return []
    feats = _z(np.column_stack([mix.chroma, mix.mfcc, mix.rms_db, mix.onsets_per_beat]))
    w = phrase
    cand, nov = [], []
    for b in range(phrase, n - phrase + 1, phrase):
        left = feats[max(0, b - w) : b].mean(axis=0)
        right = feats[b : min(n, b + w)].mean(axis=0)
        cand.append(b)
        nov.append(float(np.linalg.norm(left - right)))
    bounds = [0]
    if nov:
        nov_a = np.asarray(nov)
        thresh = nov_a.mean() + 0.5 * nov_a.std()
        order = np.argsort(-nov_a)
        chosen: list[int] = []
        for i in order:
            if nov_a[i] < thresh:
                break
            b = cand[i]
            if all(abs(b - c) >= min_len for c in chosen) and b >= min_len and n - b >= min_len:
                chosen.append(b)
        bounds += sorted(chosen)
    bounds.append(n)

    energy = mix.rms_db
    e_mean, e_sd = float(energy.mean()), float(energy.std() or 1.0)
    sections = []
    for i, (a, b) in enumerate(itertools.pairwise(bounds)):
        e = float((energy[a:b].mean() - e_mean) / e_sd)
        voc = float(vocals.active[a:b].mean()) if vocals is not None else 0.0
        if i == 0 and e < 0:
            label = "intro"
        elif i == len(bounds) - 2 and e < 0:
            label = "outro"
        elif e < -0.5:
            label = "break"
        elif voc > 0.4:
            label = "hook" if e > 0.5 else "verse"
        else:
            label = "drop" if e > 0.5 else "instrumental"
        sections.append(
            {
                "label": label,
                "start_bar": int(a),
                "end_bar": int(b),
                "energy": round(e, 3),
                "vocal": round(voc, 3),
                "chroma": mix.chroma[a:b].mean(axis=0),
            }
        )
    # Group repeated sections (A, B, C...) by chroma similarity.
    groups: list[np.ndarray] = []
    for s in sections:
        c = s.pop("chroma")
        c = c / (np.linalg.norm(c) or 1.0)
        for gi, g in enumerate(groups):
            if float(c @ g) > 0.97:
                s["group"] = chr(ord("A") + gi)
                break
        else:
            groups.append(c)
            s["group"] = chr(ord("A") + min(len(groups) - 1, 25))
    return sections


# --- lyrics -------------------------------------------------------------------------


def transcribe(vocals_mono44: np.ndarray, model_name: str) -> list[dict]:
    import librosa
    from faster_whisper import WhisperModel

    y = librosa.resample(vocals_mono44, orig_sr=audio.SR, target_sr=16000)
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(y, vad_filter=True, word_timestamps=False)
    return [
        {"start_sec": round(s.start, 2), "end_sec": round(s.end, 2), "text": s.text.strip()}
        for s in segments
    ]


def lyrics_by_bar(lyrics: list[dict], bounds: np.ndarray) -> list[str]:
    out = [""] * (len(bounds) - 1)
    for seg in lyrics:
        mid = (seg["start_sec"] + seg["end_sec"]) / 2
        i = int(np.searchsorted(bounds, mid, side="right")) - 1
        if 0 <= i < len(out):
            out[i] = (out[i] + " " + seg["text"]).strip()
    return out


# --- gate ---------------------------------------------------------------------------


def gate(grid: Grid, n_bars: int, kind: str, key_conf: float) -> dict:
    warnings = []
    if n_bars < 8:
        warnings.append(f"only {n_bars} bars found")
    stab = grid.stability()
    if stab > 0.03:
        warnings.append(f"tempo drifts ({stab:.1%} bar-length spread); check the grid")
    if not 60 <= grid.bpm <= 200:
        warnings.append(f"unusual tempo {grid.bpm:.1f} BPM; may be half or double time")
    if kind == "acapella" and grid.backend == "librosa":
        warnings.append("beats tracked on an acapella with librosa are unreliable; pass --bpm")
    if key_conf < 0.05:
        warnings.append("key is ambiguous")
    return {"ok": n_bars >= 8 and stab <= 0.08, "stability": round(stab, 4), "warnings": warnings}
