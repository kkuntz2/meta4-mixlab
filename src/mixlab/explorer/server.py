"""Tiny local HTTP server for the source explorer (standard library only).

Routes::

    GET /                         the single-page explorer (static/index.html)
    GET /api/tracks               one summary per track folder
    GET /api/tracks/<folder>      manifest, analysis, loops and the playable audio files
    GET /audio/<folder>/<path>    an audio file inside a track folder (HTTP Range supported)
    GET /api/mixes                one summary per mix folder (``<root>/mixes``)
    GET /api/mixes/<folder>       arrangement.json, report.json and the prompts of one mix
    GET /mixaudio/<folder>/<path> an audio file inside a mix folder (the rendered mix.wav)

Audio is only served from inside ``<root>/tracks/<folder>`` or ``<root>/mixes/<folder>``
and only with an audio extension, so the server cannot be used to read anything else on
the machine. Everything the mix view shows comes from that mix's ``arrangement.json``
(plus the rendered ``mix.wav`` and the run's report and prompts).
"""

from __future__ import annotations

import csv
import json
import mimetypes
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .. import layout

STATIC = Path(__file__).with_name("static")
AUDIO_EXTS = {".flac", ".wav", ".mp3", ".ogg", ".m4a", ".aac", ".aif", ".aiff", ".opus"}
MIME = {
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
}
# Lane order in the UI: full mix first, then the separated stems, then derived ones.
STEM_ORDER = [
    "vocals",
    "drums",
    "bass",
    "other",
    "piano",
    "guitar",
    "sub",
    "drums_low",
    "drums_high",
]
MIXES = "mixes"  # same folder name as mixlab.mix.MIXES (not imported: that pulls in the DB)
MIX_TEXT_FILES = {"prompt": "prompt.md", "system_prompt": "system_prompt.md"}
CHUNK = 256 * 1024
_RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _folders(root: Path, sub: str = layout.TRACKS) -> list[Path]:
    base = root / sub
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith("."))


def _label_from_folder(name: str) -> tuple[int | None, str | None, str]:
    m = re.match(r"(\d+)\s+(.*)$", name)
    tid, rest = (int(m.group(1)), m.group(2)) if m else (None, name)
    artist, _, title = rest.partition(" - ")
    return (tid, artist, title) if title else (tid, None, rest)


def _stem_rank(name: str) -> tuple[int, str]:
    return (STEM_ORDER.index(name) if name in STEM_ORDER else len(STEM_ORDER), name)


def _audio_files(folder: Path) -> dict[str, Any]:
    """Playable files: the full mix and every stem model's stems."""
    mix = None
    for name in ("work.flac", "work.wav"):
        if (folder / name).is_file():
            mix = name
            break
    if mix is None:
        src = sorted(
            p for p in folder.glob("source.*") if p.suffix.lower() in AUDIO_EXTS and p.is_file()
        )
        mix = src[0].name if src else None
    models: dict[str, list[dict[str, str]]] = {}
    stems_dir = folder / "stems"
    if stems_dir.is_dir():
        for mdir in sorted(p for p in stems_dir.iterdir() if p.is_dir()):
            files = [p for p in mdir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS]
            if files:
                files.sort(key=lambda p: _stem_rank(p.stem))
                models[mdir.name] = [
                    {"stem": p.stem, "file": f"stems/{mdir.name}/{p.name}"} for p in files
                ]
    return {"mix": mix, "models": models}


def _summary(folder: Path) -> dict[str, Any]:
    manifest = _read_json(folder / layout.MANIFEST) or {}
    analysis = _read_json(folder / layout.ANALYSIS) or {}
    tid, artist, title = _label_from_folder(folder.name)
    files = _audio_files(folder)
    return {
        "folder": folder.name,
        "track_id": manifest.get("track_id", tid),
        "artist": manifest.get("artist") or artist,
        "title": manifest.get("title") or title,
        "kind": manifest.get("kind"),
        "tags": manifest.get("tags") or [],
        "duration_sec": manifest.get("duration_sec"),
        "bpm": analysis.get("bpm"),
        "key": analysis.get("key"),
        "camelot": analysis.get("camelot"),
        "n_bars": analysis.get("n_bars"),
        "analysed": bool(analysis),
        "stem_models": sorted(files["models"]),
        "n_loops": manifest.get("n_loops"),
        "warnings": (analysis.get("gate") or {}).get("warnings", []),
    }


def track_summaries(root: Path) -> list[dict[str, Any]]:
    return [_summary(f) for f in _folders(root)]


def _loops(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            item: dict[str, Any] = {}
            for k, v in row.items():
                if k in ("stem", "section_label", "lyric_text"):
                    item[k] = v or None
                elif k in ("start_bar", "length_bars"):
                    item[k] = int(float(v)) if v else None
                else:
                    try:
                        item[k] = float(v) if v not in ("", None) else None
                    except ValueError:
                        item[k] = v
            out.append(item)
    return out


def track_detail(root: Path, folder_name: str) -> dict[str, Any] | None:
    folder = _track_folder(root, folder_name)
    if folder is None:
        return None
    analysis = _read_json(folder / layout.ANALYSIS)
    return {
        "summary": _summary(folder),
        "manifest": _read_json(folder / layout.MANIFEST),
        "analysis": analysis,
        "loops": _loops(folder / layout.LOOPS),
        "audio": _audio_files(folder),
    }


def _child_folder(root: Path, sub: str, name: str) -> Path | None:
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        return None
    base = (root / sub).resolve()
    folder = (base / name).resolve()
    if folder.parent != base or not folder.is_dir():
        return None
    return folder


def _track_folder(root: Path, name: str) -> Path | None:
    return _child_folder(root, layout.TRACKS, name)


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _mix_summary(folder: Path) -> dict[str, Any]:
    doc = _read_json(folder / "arrangement.json") or {}
    report = _read_json(folder / "report.json") or {}
    run_id, _, title = _label_from_folder(folder.name)
    clips = doc.get("clips") or []
    sections = doc.get("sections") or []
    n_bars = max(
        [c.get("start_bar", 0) + c.get("bars", 0) for c in clips]
        + [s.get("start_bar", 0) + s.get("bars", 0) for s in sections]
        + [0]
    )
    validation = doc.get("validation") or {}
    return {
        "folder": folder.name,
        "run_id": report.get("run_id", run_id),
        "title": doc.get("title") or title,
        "created_at": doc.get("created_at"),
        "prompt": doc.get("prompt"),
        "skill": doc.get("skill"),
        "arranger": doc.get("arranger"),
        "model": doc.get("model"),
        "bpm": (doc.get("transport") or {}).get("bpm"),
        "sources": [s.get("title") for s in doc.get("sources") or []],
        "n_clips": len(clips),
        "n_bars": n_bars or None,
        "has_arrangement": bool(doc),
        "has_audio": (folder / "mix.wav").is_file(),
        "n_errors": len(validation.get("errors") or []),
        "n_warnings": len(report.get("warnings") or validation.get("warnings") or []),
    }


def mix_summaries(root: Path) -> list[dict[str, Any]]:
    return [_mix_summary(f) for f in _folders(root, MIXES)]


def mix_detail(root: Path, folder_name: str) -> dict[str, Any] | None:
    folder = _child_folder(root, MIXES, folder_name)
    if folder is None:
        return None
    return {
        "summary": _mix_summary(folder),
        "arrangement": _read_json(folder / "arrangement.json"),
        "report": _read_json(folder / "report.json"),
        **{k: _read_text(folder / name) for k, name in MIX_TEXT_FILES.items()},
        "audio": {"mix": "mix.wav" if (folder / "mix.wav").is_file() else None},
    }


def resolve_audio(
    root: Path, folder_name: str, rel_path: str, sub: str = layout.TRACKS
) -> Path | None:
    """Map a URL path to an audio file inside one track (or mix) folder, or None."""
    folder = _child_folder(root, sub, folder_name)
    if folder is None or not rel_path:
        return None
    path = (folder / rel_path).resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        return None
    if path.suffix.lower() not in AUDIO_EXTS:
        return None
    return path


class Handler(BaseHTTPRequestHandler):
    root: Path = Path(".")
    server_version = "mixlab-explorer"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
        pass

    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _not_found(self) -> None:
        self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        parts = [unquote(p) for p in urlsplit(self.path).path.split("/")[1:]]
        try:
            if parts in ([""], ["index.html"]):
                body = (STATIC / "index.html").read_bytes()
                return self._send(200, body, "text/html; charset=utf-8")
            if parts[:2] == ["api", "tracks"] and len(parts) == 2:
                return self._json(track_summaries(self.root))
            if parts[:2] == ["api", "tracks"] and len(parts) == 3:
                detail = track_detail(self.root, parts[2])
                return self._json(detail) if detail else self._not_found()
            if parts[0] == "audio" and len(parts) >= 3:
                path = resolve_audio(self.root, parts[1], "/".join(parts[2:]))
                return self._file(path) if path else self._not_found()
            if parts[:2] == ["api", "mixes"] and len(parts) == 2:
                return self._json(mix_summaries(self.root))
            if parts[:2] == ["api", "mixes"] and len(parts) == 3:
                detail = mix_detail(self.root, parts[2])
                return self._json(detail) if detail else self._not_found()
            if parts[0] == "mixaudio" and len(parts) >= 3:
                path = resolve_audio(self.root, parts[1], "/".join(parts[2:]), MIXES)
                return self._file(path) if path else self._not_found()
            return self._not_found()
        except (BrokenPipeError, ConnectionResetError):
            return None

    def _file(self, path: Path) -> None:
        size = path.stat().st_size
        ctype = MIME.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0]
        start, end, status = 0, size - 1, HTTPStatus.OK
        m = _RANGE.match(self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:  # suffix range: last N bytes
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(CHUNK, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)


def make_server(root: Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"root": root})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve(root: Path, port: int = 8765, open_browser: bool = True) -> None:
    server = make_server(root, port=port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    n, m = len(_folders(root)), len(_folders(root, MIXES))
    print(f"mixlab explorer: {n} track folder(s) and {m} mix(es) under {root}")
    print(f"Open {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
