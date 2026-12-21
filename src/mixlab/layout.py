"""On-disk layout of the processing root (``MIXLAB_ROOT``, ``C:\\mixlabdb`` on Windows).

Every processed track gets its own readable folder, mapped to its database row by
``tracks.folder`` and by the ``track.json`` written inside it::

    C:\\mixlabdb\\
      tracks\\
        0001 Skrillex - Mumbai Power\\
          track.json        database id, content hash, where the file came from
          source.flac       untouched copy of the original file
          work.flac         44.1 kHz stereo working copy every stage reads
          stems\\htdemucs\\   vocals, drums, bass, other + derived sub, drums_low, drums_high
          analysis.json     grid, key, sections, lyrics, gate (mirror of the current analysis)
          loops.csv         every bar-aligned loop (offsets into the stems, no audio copies)

The database is the index; the folder is the components. Paths stored in the database
are relative to the root and use forward slashes, so the root can be moved.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

TRACKS = "tracks"
MANIFEST = "track.json"
ANALYSIS = "analysis.json"
LOOPS = "loops.csv"

_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10))}
_RESERVED |= {f"LPT{i}" for i in range(1, 10)}
MAX_NAME = 80


def safe_name(text: str) -> str:
    """Make ``text`` safe as a Windows folder name."""
    s = _BAD.sub(" ", text)
    s = re.sub(r"\s+", " ", s).strip().rstrip(". ")
    if s.upper() in _RESERVED:
        s = f"_{s}"
    return s[:MAX_NAME].rstrip(". ") or "untitled"


def folder_name(track_id: int, artist: str | None, title: str) -> str:
    label = f"{artist} - {title}" if artist else title
    return f"{track_id:04d} {safe_name(label)}"


def track_folder(root: Path, name: str) -> Path:
    return root / TRACKS / name


def rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def absolute(root: Path, stored: str) -> Path:
    return root / Path(stored)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def write_loops_csv(path: Path, rows: list[dict]) -> None:
    cols = [
        "stem",
        "start_bar",
        "length_bars",
        "start_sec",
        "end_sec",
        "section_label",
        "energy",
        "vocal_activity",
        "onset_density",
        "brightness",
        "hook_score",
        "repetition",
        "bleed",
        "lyric_text",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
