"""Stem separation.

Backends:
- ``demucs``: htdemucs (or any Demucs model name) on CPU. Default on the target machine.
- ``hpss``: librosa harmonic/percussive split with filters. No model download, low quality;
  used for smoke tests and when the Demucs weights cannot be fetched.

An official acapella is stored as its own ``vocals`` stem (model ``official``) and is
never separated. After separation, ``sub``, ``drums_low`` and ``drums_high`` are derived
with filters, because the conscious-bass skill switches sub and kick independently.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import audio

log = logging.getLogger(__name__)

SUB_CUTOFF_HZ = 90.0
KICK_CUTOFF_HZ = 150.0
BASS_CUTOFF_HZ = 160.0

Stems = dict[str, np.ndarray]


def lowpass(x: np.ndarray, cutoff_hz: float, order: int = 4) -> np.ndarray:
    sos = butter(order, cutoff_hz, btype="lowpass", fs=audio.SR, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def separate_demucs(mix: np.ndarray, model: str, progress: bool = True) -> Stems:
    import torch
    from demucs.api import Separator

    sep = Separator(model=model, device="cpu", shifts=1, overlap=0.25, progress=progress)
    _, stems = sep.separate_tensor(torch.from_numpy(mix), audio.SR)
    return {name: t.detach().cpu().numpy().astype(np.float32) for name, t in stems.items()}


def separate_hpss(mix: np.ndarray) -> Stems:
    import librosa

    harm = np.empty_like(mix)
    perc = np.empty_like(mix)
    for ch in range(mix.shape[0]):
        h, p = librosa.effects.hpss(mix[ch], margin=2.0)
        harm[ch], perc[ch] = h, p
    bass = lowpass(harm, BASS_CUTOFF_HZ)
    return {"drums": perc, "bass": bass, "other": harm - bass}


def derive(stems: Stems) -> Stems:
    out = dict(stems)
    if "bass" in stems:
        out["sub"] = lowpass(stems["bass"], SUB_CUTOFF_HZ)
    if "drums" in stems:
        low = lowpass(stems["drums"], KICK_CUTOFF_HZ)
        out["drums_low"] = low
        out["drums_high"] = stems["drums"] - low
    return out


def run(
    work: np.ndarray,
    kind: str,
    backend: str,
    model: str,
    out_dir: Path,
    separator: Callable[[np.ndarray], Stems] | None = None,
) -> tuple[str, dict[str, Path]]:
    """Separate ``work`` and write FLAC stems. Returns (model label, {stem: path})."""
    if kind == "acapella":
        label = "official"
        stems: Stems = {"vocals": work}
    else:
        if separator is not None:
            label, raw = backend, separator(work)
        elif backend == "demucs":
            label, raw = model, separate_demucs(work, model)
        elif backend == "hpss":
            label, raw = "hpss", separate_hpss(work)
        else:
            raise ValueError(f"unknown separation backend {backend!r}")
        if kind == "instrumental":
            raw.pop("vocals", None)
        stems = derive(raw)

    paths: dict[str, Path] = {}
    for name, data in stems.items():
        path = out_dir / label / f"{name}.flac"
        audio.save(path, data)
        paths[name] = path
    log.info("stems %s: %s", label, ", ".join(sorted(paths)))
    return label, paths
