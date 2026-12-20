"""Run separation and analysis for one track, then store the results.

``analyse_track`` is pure computation (used by ``mixlab bench`` without a database);
``save_result`` writes it to Postgres.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import analyse, audio, loops, separate

log = logging.getLogger(__name__)

HARMONIC_STEMS = ("other", "bass", "piano", "guitar", "vocals")
DERIVED_FROM = {"sub": "bass", "drums_low": "drums", "drums_high": "drums"}


@dataclass(frozen=True)
class Options:
    separator: str = "demucs"  # demucs | hpss
    separation_model: str = "htdemucs"
    beats: str = "beat_this"  # beat_this | librosa
    bpm_hint: float | None = None
    lyrics: bool = True
    whisper_model: str = "small"


@dataclass
class Result:
    stem_model: str
    stem_paths: dict[str, Path]
    grid: analyse.Grid
    duration_sec: float
    key: str
    camelot: str
    key_confidence: float
    sections: list[dict]
    bar_features: dict
    lyrics: list[dict]
    gate: dict
    loops: list[loops.Loop]
    bleed: dict[str, list[float]]
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def n_bars(self) -> int:
        return len(self.grid.bar_bounds(self.duration_sec)) - 1


class Timer:
    def __init__(self) -> None:
        self.t: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.t[name] = round(time.perf_counter() - start, 2)
            log.info("%s: %.1fs", name, self.t[name])


def analyse_track(work_path: Path, kind: str, stems_dir: Path, opts: Options) -> Result:
    timer = Timer()
    with timer("load"):
        work = audio.load(work_path)
        mono = audio.mono(work)
        duration = work.shape[1] / audio.SR

    with timer("separate"):
        stem_model, stem_paths = separate.run(
            work, kind, opts.separator, opts.separation_model, stems_dir
        )
        stems = {name: audio.mono(audio.load(p)) for name, p in stem_paths.items()}

    with timer("beats"):
        if opts.beats == "beat_this":
            grid = analyse.grid_beat_this(mono)
        elif opts.beats == "librosa":
            grid = analyse.grid_librosa(mono, stems.get("drums_low"), opts.bpm_hint)
        else:
            raise ValueError(f"unknown beat backend {opts.beats!r}")
        bounds = grid.bar_bounds(duration)

    with timer("features"):
        mix_t = analyse.bar_table(mono, bounds, grid.beats_per_bar)
        tables = {n: analyse.bar_table(y, bounds, grid.beats_per_bar) for n, y in stems.items()}

    with timer("key_sections"):
        harmonic = [n for n in HARMONIC_STEMS if n in stems and n != "vocals"]
        if not harmonic and "vocals" in stems:
            harmonic = ["vocals"]
        key_src = sum(stems[n] for n in harmonic) if harmonic else mono
        chroma_mean = analyse.key_chroma(np.asarray(key_src, dtype=np.float32))
        key, cam, key_conf = analyse.detect_key(np.asarray(chroma_mean))
        sections = analyse.segment(mix_t, tables.get("vocals"))

    lyrics: list[dict] = []
    gate = analyse.gate(grid, len(bounds) - 1, kind, key_conf)
    if opts.bpm_hint and abs(grid.bpm / opts.bpm_hint - 1) > 0.04:
        gate["warnings"].append(
            f"grid tempo {grid.bpm:.1f} BPM disagrees with the --bpm hint {opts.bpm_hint:g}"
        )
    if opts.lyrics and "vocals" in stems:
        with timer("lyrics"):
            try:
                lyrics = analyse.transcribe(stems["vocals"], opts.whisper_model)
            except Exception as e:  # noqa: BLE001 - lyrics are optional
                gate["warnings"].append(f"lyrics skipped: {e}")
    lyric_bars = analyse.lyrics_by_bar(lyrics, bounds) if lyrics else None

    with timer("loops"):
        primary = [n for n in tables if n not in DERIVED_FROM]
        bleed = {}
        all_loops: list[loops.Loop] = []
        for name, t in tables.items():
            if stem_model == "official":
                b = np.zeros(len(t.rms_db))
            else:
                own = DERIVED_FROM.get(name, name)
                others = [tables[o] for o in primary if o != own]
                b = loops.bleed_per_bar(t, others)
            bleed[name] = [round(float(x), 3) for x in b]
            all_loops += loops.build(name, t, sections, lyric_bars, b, tables.get("vocals"))

    bar_features = {
        "loudness_db": mix_t.rms_db.round(2).tolist(),
        "onsets_per_beat": mix_t.onsets_per_beat.round(3).tolist(),
        "centroid_hz": mix_t.centroid_hz.round(1).tolist(),
        "vocal_activity": tables["vocals"].active.round(3).tolist() if "vocals" in tables else None,
        "low_db": tables["sub"].rms_db.round(2).tolist() if "sub" in tables else None,
        "stems_db": {n: t.rms_db.round(2).tolist() for n, t in tables.items()},
    }
    gate["timings"] = timer.t
    gate["backends"] = {"stems": stem_model, "beats": grid.backend}
    return Result(
        stem_model=stem_model,
        stem_paths=stem_paths,
        grid=grid,
        duration_sec=duration,
        key=key,
        camelot=cam,
        key_confidence=key_conf,
        sections=sections,
        bar_features=bar_features,
        lyrics=lyrics,
        gate=gate,
        loops=all_loops,
        bleed=bleed,
        timings=timer.t,
    )
