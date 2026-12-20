"""Audio I/O: content hashing, ffprobe metadata, ffmpeg decode, library paths.

Every source file is copied into its track folder (see ``mixlab.layout``), identified by
its sha256, and decoded once to a 44.1 kHz stereo working copy. Stems and analysis read
the working copy, never the original. Paths stored in the database are relative to the
processing root (MIXLAB_ROOT) and use forward slashes.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff", ".wma"}


class ToolMissing(RuntimeError):
    """ffmpeg or ffprobe could not be found."""


def _winget_candidates(name: str) -> list[Path]:
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        return []
    base = Path(local) / "Microsoft" / "WinGet"
    found = [base / "Links" / f"{name}.exe"]
    found += sorted((base / "Packages").glob(f"Gyan.FFmpeg*/*/bin/{name}.exe"), reverse=True)
    return found


def tool(name: str) -> str:
    """Locate ffmpeg or ffprobe: MIXLAB_FFMPEG_DIR, then PATH, then winget's install folders.

    A terminal opened before ``winget install Gyan.FFmpeg`` has a stale PATH, so the winget
    folders are checked too.
    """
    custom = os.environ.get("MIXLAB_FFMPEG_DIR")
    if custom:
        for cand in (Path(custom) / f"{name}.exe", Path(custom) / name):
            if cand.is_file():
                return str(cand)
    exe = shutil.which(name)
    if exe:
        return exe
    for cand in _winget_candidates(name):
        if cand.is_file():
            return str(cand)
    raise ToolMissing(
        f"{name} was not found. Install FFmpeg with `winget install Gyan.FFmpeg`, then open a "
        f"new PowerShell window (or set MIXLAB_FFMPEG_DIR in .env to the folder holding "
        f"{name}.exe) and run `uv run mixlab doctor`."
    )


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


def rel(data_dir: Path, path: Path) -> str:
    return path.relative_to(data_dir).as_posix()


def absolute(data_dir: Path, stored: str) -> Path:
    return data_dir / Path(stored)


def probe(path: Path) -> Probe:
    out = subprocess.run(
        [
            tool("ffprobe"),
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
            tool("ffmpeg"),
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
    dst = dst_dir / f"source{src.suffix.lower()}"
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
