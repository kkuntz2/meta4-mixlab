"""Source explorer: folder scanning, JSON API, audio serving with ranges, path safety."""

from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import soundfile as sf
import synth

from mixlab import layout, library
from mixlab.explorer import server
from mixlab.pipeline.process import Options, analyse_track

OFFLINE = Options(separator="hpss", beats="librosa", lyrics=False)
FOLDER = "0001 Test Artist - Test Song"
MIX = "0001 Test Song x Test Song"
MIX_DOC = {
    "schema": "mixlab.arrangement/1",
    "title": "Heavy test",
    "prompt": "make it heavy",
    "skill": "conscious-bass",
    "arranger": "rules",
    "transport": {"bpm": 120, "beats_per_bar": 4},
    "sources": [{"ref": "A", "track_id": 1, "title": "Test Song", "stems": {}, "warp": []}],
    "sections": [{"name": "intro", "start_bar": 0, "bars": 4}],
    "clips": [
        {"id": "c001", "source": "A", "stem": "drums", "src_bar": 0, "bars": 4, "start_bar": 0},
        {"id": "c002", "source": "A", "stem": "vocals", "src_bar": 4, "bars": 2, "start_bar": 6},
    ],
    "validation": {"errors": [], "warnings": []},
}


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    """A processing root with one fully processed track and one bare folder."""
    root = tmp_path_factory.mktemp("mixlabdb")
    folder = root / layout.TRACKS / FOLDER
    folder.mkdir(parents=True)
    sf.write(folder / "work.flac", synth.song(bpm=120, bars=16).T, synth.SR)
    r = analyse_track(folder / "work.flac", "full", folder / "stems", OFFLINE)
    library.write_analysis_files(folder, 1, r)
    layout.write_json(
        folder / layout.MANIFEST,
        {"track_id": 1, "artist": "Test Artist", "title": "Test Song", "kind": "full"},
    )
    bare = root / layout.TRACKS / "0002 Only A Title"
    bare.mkdir()
    shutil.copy(folder / "work.flac", bare / "source.flac")
    mix = root / server.MIXES / "0001 Test Song x Test Song"
    mix.mkdir(parents=True)
    layout.write_json(mix / "arrangement.json", MIX_DOC)
    layout.write_json(mix / "report.json", {"run_id": 1, "warnings": ["w1"]})
    (mix / "prompt.md").write_text("make it heavy", encoding="utf-8")
    sf.write(mix / "mix.wav", synth.song(bpm=120, bars=4).T, synth.SR)
    (root / server.MIXES / "0002 Dry Run").mkdir()
    (root / "secret.flac").write_bytes(b"not for you")
    (folder / "notes.txt").write_text("not audio")
    return root


@pytest.fixture(scope="module")
def base_url(root):
    srv = server.make_server(root, port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _get(url: str, headers: dict | None = None):
    req = urllib.request.Request(url, headers=headers or {})
    return urllib.request.urlopen(req, timeout=10)


def test_summaries_read_folders_without_database(root) -> None:
    rows = {r["folder"]: r for r in server.track_summaries(root)}
    full = rows[FOLDER]
    assert full["analysed"] and full["bpm"] and full["n_bars"] >= 8
    assert full["stem_models"] == ["hpss"]
    bare = rows["0002 Only A Title"]
    assert bare == bare | {
        "track_id": 2,
        "artist": None,
        "title": "Only A Title",
        "analysed": False,
    }


def test_detail_lists_mix_stems_and_loops(root) -> None:
    d = server.track_detail(root, FOLDER)
    assert d["audio"]["mix"] == "work.flac"
    stems = [s["stem"] for s in d["audio"]["models"]["hpss"]]
    assert stems[0] in server.STEM_ORDER and "sub" in stems
    assert d["loops"] and isinstance(d["loops"][0]["start_bar"], int)
    assert d["analysis"]["bars_sec"]
    assert server.track_detail(root, "0002 Only A Title")["audio"]["mix"] == "source.flac"


@pytest.mark.parametrize(
    "folder,path",
    [
        ("..", "secret.flac"),
        (FOLDER, "../../secret.flac"),
        (FOLDER, "notes.txt"),
        (FOLDER, "missing.flac"),
        ("nope", "work.flac"),
    ],
)
def test_resolve_audio_refuses_escapes(root, folder, path) -> None:
    assert server.resolve_audio(root, folder, path) is None


def test_http_api_and_page(base_url) -> None:
    page = _get(base_url + "/").read().decode()
    assert "mixlab explorer" in page
    tracks = json.loads(_get(base_url + "/api/tracks").read())
    assert {t["folder"] for t in tracks} == {FOLDER, "0002 Only A Title"}
    quoted = urllib.request.quote(FOLDER)
    detail = json.loads(_get(f"{base_url}/api/tracks/{quoted}").read())
    assert detail["summary"]["title"] == "Test Song"


def test_http_audio_supports_ranges(base_url, root) -> None:
    quoted = urllib.request.quote(FOLDER)
    full = (root / layout.TRACKS / FOLDER / "work.flac").read_bytes()
    r = _get(f"{base_url}/audio/{quoted}/work.flac")
    assert r.headers["Content-Type"] == "audio/flac" and r.read() == full
    r = _get(f"{base_url}/audio/{quoted}/work.flac", {"Range": "bytes=10-19"})
    assert r.status == 206 and r.read() == full[10:20]
    assert r.headers["Content-Range"] == f"bytes 10-19/{len(full)}"
    r = _get(f"{base_url}/audio/{quoted}/stems/hpss/drums.flac")
    assert r.status == 200


def test_http_refuses_traversal(base_url) -> None:
    for url in ("/audio/%2E%2E/secret.flac", f"/audio/{FOLDER}/..%2F..%2Fsecret.flac"):
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(base_url + urllib.request.quote(url, safe="/%"))
        assert e.value.code == 404


def test_mix_summaries_and_detail_come_from_the_mix_folder(root) -> None:
    rows = {r["folder"]: r for r in server.mix_summaries(root)}
    m = rows[MIX]
    assert m == m | {
        "run_id": 1,
        "title": "Heavy test",
        "bpm": 120,
        "n_clips": 2,
        "n_bars": 8,
        "has_audio": True,
        "n_warnings": 1,
    }
    dry = rows["0002 Dry Run"]
    assert dry["has_arrangement"] is False and dry["has_audio"] is False
    d = server.mix_detail(root, MIX)
    assert d["arrangement"]["clips"][0]["id"] == "c001"
    assert d["prompt"] == "make it heavy" and d["system_prompt"] is None
    assert d["audio"]["mix"] == "mix.wav"
    assert server.mix_detail(root, "..") is None


def test_http_mix_routes(base_url, root) -> None:
    mixes = json.loads(_get(base_url + "/api/mixes").read())
    assert {m["folder"] for m in mixes} == {MIX, "0002 Dry Run"}
    quoted = urllib.request.quote(MIX)
    detail = json.loads(_get(f"{base_url}/api/mixes/{quoted}").read())
    assert detail["summary"]["n_clips"] == 2
    r = _get(f"{base_url}/mixaudio/{quoted}/mix.wav", {"Range": "bytes=0-3"})
    assert r.status == 206 and r.read() == b"RIFF"
    for url in (f"/mixaudio/{quoted}/arrangement.json", "/mixaudio/%2E%2E/secret.flac"):
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(base_url + url)
        assert e.value.code == 404
