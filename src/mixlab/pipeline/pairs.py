"""Pair compatibility (v0 heuristic): tempo ratio and key, with ``a`` as the base track."""

from __future__ import annotations

import math

from .analyse import camelot_distance, transpose_camelot

TRANSPOSE_RANGE = range(-3, 4)


def tempo_ratio(bpm_a: float, bpm_b: float) -> float:
    """Stretch factor that puts b on a's grid, allowing half and double time."""
    options = [bpm_a / (bpm_b * f) for f in (0.5, 1.0, 2.0)]
    return min(options, key=lambda r: abs(math.log2(r)))


def best_transpose(cam_a: str, cam_b: str) -> tuple[int, int]:
    """Semitones to shift b, and the resulting Camelot distance. Small shifts win ties."""
    best = min(
        TRANSPOSE_RANGE,
        key=lambda t: (camelot_distance(cam_a, transpose_camelot(cam_b, t)), abs(t)),
    )
    return best, camelot_distance(cam_a, transpose_camelot(cam_b, best))


def score(bpm_a: float, cam_a: str, bpm_b: float, cam_b: str) -> dict:
    ratio = tempo_ratio(bpm_a, bpm_b)
    shift, dist = best_transpose(cam_a, cam_b)
    stretch_pct = abs(ratio - 1.0) * 100
    tempo_fit = math.exp(-stretch_pct / 6.0)
    key_fit = max(0.0, 1.0 - dist / 3.0)
    shift_fit = 1.0 - abs(shift) / 4.0
    compat = 0.5 * tempo_fit + 0.35 * key_fit + 0.15 * shift_fit
    return {
        "tempo_ratio": round(ratio, 5),
        "key_distance": camelot_distance(cam_a, cam_b),
        "best_transpose": shift,
        "compatibility": round(compat, 4),
        "details": {
            "stretch_pct": round(stretch_pct, 2),
            "key_distance_after_transpose": dist,
            "half_double": abs(math.log2(bpm_a / bpm_b)) > 0.5,
        },
    }
