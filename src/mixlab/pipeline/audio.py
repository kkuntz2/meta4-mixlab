"""Audio I/O: content hashing, ffprobe metadata, ffmpeg decode, library paths.

Every source file is copied into the library under its sha256 and decoded once to a
44.1 kHz stereo working copy. Stems and analysis read the working copy, never the original.
Paths stored in the database are relative to MIXLAB_DATA_DIR and use forward slashes.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff", ".wma"}


@dataclass(frozen=True)
class Probe:
    duration_sec: float
    sample_rate: int
    channels: int
    title: str | None
    artist: str | None
    album: str | None
    year: int | None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def track_dir(data_dir: Path, content_hash: str) -> Path:
    return data_dir / "library" / content_hash[:2] / content_hash


def rel(data_dir: Path, path: Path) -> str:
    return path.relative_to(data_dir).as_posix()


def absolute(data_dir: Path, stored: str) -> Path:
    return data_dir / Path(stored)


def probe(path: Path) -> Probe:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-select_streams",
            "a:0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(out.stdout)
    stream = (info.get("streams") or [{}])[0]
    fmt = info.get("format") or {}
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    tags.update({k.lower(): v for k, v in (stream.get("tags") or {}).items()})
    year = None
    for key in ("date", "year"):
        if tags.get(key, "")[:4].isdigit():
            year = int(tags[key][:4])
            break
    return Probe(
        duration_sec=float(fmt.get("duration") or stream.get("duration") or 0.0),
        sample_rate=int(stream.get("sample_rate") or 0),
        channels=int(stream.get("channels") or 0),
        title=tags.get("title"),
        artist=tags.get("artist") or tags.get("album_artist"),
        album=tags.get("album"),
        year=year,
    )


def decode_to_work(src: Path, dst: Path) -> None:
    """Decode any input to 44.1 kHz stereo 24-bit FLAC."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-map",
            "0:a:0",
            "-ac",
            "2",
            "-ar",
            str(SR),
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            str(dst),
        ],
        check=True,
    )


def copy_original(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"original{src.suffix.lower()}"
    if not dst.exists():
        shutil.copy2(src, dst)
    return dst


def load(path: Path) -> np.ndarray:
    """Load as float32, shape (channels, samples)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path} is {sr} Hz, expected {SR}")
    return np.ascontiguousarray(data.T)


def save(path: Path, audio: np.ndarray) -> None:
    """Save (channels, samples) float audio as 24-bit FLAC."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32).T, SR, subtype="PCM_24")


def mono(audio: np.ndarray) -> np.ndarray:
    return audio.mean(axis=0) if audio.ndim == 2 else audio
