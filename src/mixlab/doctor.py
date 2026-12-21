"""Environment check: tools, Python packages, database, disk, memory."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import load_settings

OK, WARN, FAIL = "OK", "WARN", "FAIL"

REQUIRED_TOOLS = {
    "ffmpeg": "winget install Gyan.FFmpeg",
    "ffprobe": "comes with ffmpeg",
    "git": "winget install Git.Git",
}
OPTIONAL_TOOLS = {
    "claude": "irm https://claude.ai/install.ps1 | iex  (then run `claude` once to sign in)",
    "node": "winget install OpenJS.NodeJS.LTS (needed later for the viewer)",
    "psql": "comes with PostgreSQL; add its bin folder to PATH",
}
# module -> (extra that installs it, what it is for)
PACKAGES = {
    "torch": ("separation", "runs the separation models on CPU"),
    "audio_separator": ("separation", "RoFormer and MDX stem separation"),
    "demucs": ("separation", "htdemucs stem separation"),
    "librosa": ("analysis", "features, chroma, key"),
    "beat_this": ("analysis", "beats and downbeats"),
    "faster_whisper": ("analysis", "lyrics from the vocal stem"),
    "pedalboard": ("render", "time-stretch, pitch-shift, effects"),
    "pyloudnorm": ("render", "loudness"),
    "laion_clap": ("embeddings", "loop similarity search"),
}


@dataclass
class Check:
    status: str
    name: str
    detail: str


def _total_ram_gb() -> float | None:
    try:
        if sys.platform == "win32":

            class MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MemStatus()
            stat.dwLength = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return stat.ullTotalPhys / 1024**3
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024**2
    except Exception:  # noqa: BLE001
        return None
    return None


def _tool_version(exe: str) -> str:
    try:
        out = subprocess.run(
            [exe, "-version" if Path(exe).stem in ("ffmpeg", "ffprobe") else "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        first = (out.stdout or out.stderr).strip().splitlines()
        return first[0][:80] if first else "found"
    except Exception as exc:  # noqa: BLE001
        return f"found, but version check failed: {exc}"


def check_system() -> list[Check]:
    checks = [Check(OK, "os", f"{platform.system()} {platform.release()} ({platform.version()})")]
    py = sys.version_info
    status = OK if (3, 11) <= (py.major, py.minor) < (3, 13) else WARN
    checks.append(Check(status, "python", f"{platform.python_version()} (3.11 or 3.12 expected)"))
    cpus = os.cpu_count() or 0
    checks.append(Check(OK if cpus >= 8 else WARN, "cpu", f"{cpus} logical cores"))
    ram = _total_ram_gb()
    if ram is None:
        checks.append(Check(WARN, "ram", "could not read"))
    else:
        checks.append(Check(OK if ram >= 16 else WARN, "ram", f"{ram:.0f} GB"))
    return checks


def check_tools() -> list[Check]:
    checks = []
    from .pipeline.audio import ToolMissing, tool

    for exe, hint in REQUIRED_TOOLS.items():
        if exe in ("ffmpeg", "ffprobe"):
            try:
                path = tool(exe)
            except ToolMissing:
                checks.append(Check(FAIL, exe, f"missing: {hint}, then open a new terminal"))
                continue
            note = "" if shutil.which(exe) else f" ({path}, not on this terminal's PATH)"
            checks.append(Check(OK, exe, _tool_version(path) + note))
            continue
        path = shutil.which(exe)
        checks.append(
            Check(OK, exe, _tool_version(exe)) if path else Check(FAIL, exe, f"missing: {hint}")
        )
    for exe, hint in OPTIONAL_TOOLS.items():
        path = shutil.which(exe)
        checks.append(
            Check(OK, exe, _tool_version(exe)) if path else Check(WARN, exe, f"missing: {hint}")
        )
    return checks


def check_packages() -> list[Check]:
    checks = []
    for module, (extra, purpose) in PACKAGES.items():
        if importlib.util.find_spec(module) is None:
            checks.append(
                Check(WARN, module, f"not installed ({purpose}); uv sync --extra {extra}")
            )
        else:
            checks.append(Check(OK, module, purpose))
    if importlib.util.find_spec("pedalboard") is not None:
        import pedalboard

        has_stretch = hasattr(pedalboard, "time_stretch")
        checks.append(
            Check(
                OK if has_stretch else WARN,
                "pedalboard.time_stretch",
                "available" if has_stretch else "missing; upgrade pedalboard",
            )
        )
    if importlib.util.find_spec("torch") is not None:
        import torch

        detail = f"torch {torch.__version__}, threads {torch.get_num_threads()}, CUDA {torch.cuda.is_available()}"
        checks.append(Check(OK, "torch runtime", detail + " (CPU is expected on a Radeon RX 580)"))
    return checks


def check_database() -> list[Check]:
    settings = load_settings()
    if not settings.database_url:
        return [Check(FAIL, "database", "DATABASE_URL not set; run scripts\\windows\\setup-db.ps1")]
    try:
        import psycopg

        with psycopg.connect(settings.database_url, connect_timeout=5) as conn:
            server = conn.execute("SHOW server_version").fetchone()[0]
            version = conn.execute("SELECT max(version) FROM schema_version").fetchone()[0]
            tracks = conn.execute("SELECT count(*) FROM tracks").fetchone()[0]
        return [Check(OK, "database", f"PostgreSQL {server}, schema v{version}, {tracks} tracks")]
    except Exception as exc:  # noqa: BLE001
        return [Check(FAIL, "database", f"cannot connect or schema missing: {exc}")]


def check_storage() -> list[Check]:
    settings = load_settings()
    root = settings.root
    target = root if root.exists() else Path(root.anchor or ".")
    usage = shutil.disk_usage(target)
    free_gb = usage.free / 1024**3
    status = OK if free_gb >= 200 else WARN
    exists = "" if root.exists() else " (created on first add)"
    checks = [
        Check(
            status,
            "processing root",
            f"{root}{exists}: {free_gb:.0f} GB free (about 200 MB per track folder)",
        )
    ]
    if os.environ.get("MIXLAB_DATA_DIR") and not os.environ.get("MIXLAB_ROOT"):
        checks.append(
            Check(
                WARN,
                "MIXLAB_DATA_DIR",
                "is no longer used; set MIXLAB_ROOT in .env (default C:\\mixlabdb on Windows)",
            )
        )
    return checks


def run() -> int:
    sections = [
        ("System", check_system),
        ("Tools", check_tools),
        ("Python packages", check_packages),
        ("Database", check_database),
        ("Storage", check_storage),
    ]
    failed = False
    for title, fn in sections:
        print(f"\n{title}")
        for c in fn():
            failed |= c.status == FAIL
            print(f"  [{c.status:<4}] {c.name:<24} {c.detail}")
    print(
        "\nResult:",
        "problems found (see FAIL lines)" if failed else "ready (WARN lines are optional)",
    )
    return 1 if failed else 0
