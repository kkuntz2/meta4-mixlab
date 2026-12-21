"""Pipeline tests on synthetic songs with the offline backends (no model downloads)."""

from __future__ import annotations

import itertools
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("librosa")

import soundfile as sf
import synth

from mixlab.pipeline import analyse, loops, pairs
from mixlab.pipeline.process import Options, analyse_track

OFFLINE = Options(separator="hpss", beats="librosa", lyrics=False)


@pytest.fixture(scope="module")
def song_file(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("audio") / "song.wav"
    sf.write(path, synth.song(bpm=120, bars=16).T, synth.SR)
    return path


@pytest.fixture(scope="module")
def result(song_file, tmp_path_factory):
    return analyse_track(song_file, "full", tmp_path_factory.mktemp("stems"), OFFLINE)


def test_grid_tempo_and_bars(result) -> None:
    assert result.grid.bpm == pytest.approx(120, rel=0.02)
    assert result.n_bars >= 12
    pts = result.grid.warp_points(result.duration_sec)
    secs = [p["source_sec"] for p in pts]
    assert secs == sorted(secs)
    assert [p["bar"] for p in pts] == list(range(len(pts)))


def test_stems_written_and_derived(result) -> None:
    assert result.stem_model == "hpss"
    for name in ("drums", "bass", "other", "sub", "drums_low", "drums_high"):
        assert result.stem_paths[name].exists()


def test_loops_are_aligned_and_in_range(result) -> None:
    assert result.loops
    for lp in result.loops:
        assert lp.length_bars in loops.LENGTHS
        assert lp.start_bar % min(lp.length_bars, 4) == 0
        assert lp.start_bar + lp.length_bars <= result.n_bars
        assert len(lp.chroma) == 12
        assert 0.0 <= lp.bleed <= 1.0


def test_sections_cover_all_bars(result) -> None:
    s = result.sections
    assert s[0]["start_bar"] == 0
    assert s[-1]["end_bar"] == result.n_bars
    for a, b in itertools.pairwise(s):
        assert a["end_bar"] == b["start_bar"]


def test_acapella_is_not_separated(tmp_path) -> None:
    path = tmp_path / "acap.wav"
    sf.write(path, synth.song(bpm=95, bars=12, drums=False).T, synth.SR)
    r = analyse_track(path, "acapella", tmp_path / "stems", OFFLINE)
    assert r.stem_model == "official"
    assert set(r.stem_paths) == {"vocals"}
    assert all(lp.bleed == 0 for lp in r.loops)


def test_analysis_files_mirror_result(result, tmp_path) -> None:
    import csv

    from mixlab import library

    library.write_analysis_files(tmp_path, 7, result)
    data = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    assert data["track_id"] == 7 and data["n_bars"] == result.n_bars
    assert len(data["bars_sec"]) == result.n_bars + 1
    with (tmp_path / "loops.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(result.loops)
    assert all(float(r["end_sec"]) > float(r["start_sec"]) for r in rows)


def test_detect_key_from_profile() -> None:
    a_minor = np.roll(analyse.MINOR_PROFILE, 9)
    name, cam, conf = analyse.detect_key(a_minor)
    assert (name, cam) == ("A minor", "8A")
    assert conf > 0
    c_major = analyse.MAJOR_PROFILE
    assert analyse.detect_key(c_major)[:2] == ("C major", "8B")


def test_camelot_helpers() -> None:
    assert analyse.camelot(9, "minor") == "8A"
    assert analyse.camelot(7, "major") == "9B"
    assert analyse.camelot_distance("8A", "8B") == 1
    assert analyse.camelot_distance("8A", "9A") == 1
    assert analyse.camelot_distance("1A", "12A") == 1
    assert analyse.transpose_camelot("8A", 1) == "3A"  # A minor up a semitone is Bb minor


def test_pair_score_prefers_half_time_and_small_shifts() -> None:
    assert pairs.tempo_ratio(140, 70) == pytest.approx(1.0)
    s = pairs.score(90, "8A", 90, "8A")
    assert s["best_transpose"] == 0 and s["compatibility"] > 0.95
    far = pairs.score(90, "8A", 120, "2B")
    assert far["compatibility"] < s["compatibility"]


URL = os.environ.get("TEST_DATABASE_URL")


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_library_add_process_and_pairs(song_file, tmp_path) -> None:
    import psycopg

    from mixlab import db, library
    from mixlab.config import REPO_ROOT

    db.apply_schema(URL, REPO_ROOT / "db" / "schema.sql")
    acap = tmp_path / "acap.wav"
    sf.write(acap, synth.song(bpm=120, bars=12, drums=False, seed=3).T, synth.SR)
    with psycopg.connect(URL) as conn:
        a = library.add_file(conn, tmp_path, song_file, "full", ["test"])
        b = library.add_file(conn, tmp_path, acap, "acapella")
        again = library.add_file(conn, tmp_path, song_file)
        assert again.is_new is False and again.folder == a.folder
        assert a.folder.parent == tmp_path / "tracks"
        assert a.folder.name.startswith(f"{a.track_id:04d} ")
        assert (a.folder / "source.wav").exists() and (a.folder / "work.flac").exists()
        for added in (a, b):
            library.process(conn, tmp_path, added.track_id, OFFLINE)
        manifest = json.loads((a.folder / "track.json").read_text(encoding="utf-8"))
        assert manifest["track_id"] == a.track_id
        assert manifest["analysis"] and manifest["n_loops"] > 0
        assert all((tmp_path / s["file"]).exists() for s in manifest["stems"])
        assert all(s["file"].startswith(manifest["folder"] + "/stems/") for s in manifest["stems"])
        assert (a.folder / "analysis.json").exists() and (a.folder / "loops.csv").exists()
        n_loops = conn.execute(
            "SELECT count(*) FROM loops WHERE track_id = %s", (a.track_id,)
        ).fetchone()[0]
        assert n_loops > 0
        pair = conn.execute(
            "SELECT compatibility FROM pair_scores WHERE track_a = %s AND track_b = %s",
            (a.track_id, b.track_id),
        ).fetchone()
        assert pair is not None
        # Re-processing keeps one current analysis.
        library.process(conn, tmp_path, a.track_id, OFFLINE)
        current = conn.execute(
            "SELECT count(*) FROM analyses WHERE track_id = %s AND is_current", (a.track_id,)
        ).fetchone()[0]
        assert current == 1
        conn.execute("DELETE FROM tracks WHERE id IN (%s, %s)", (a.track_id, b.track_id))
        conn.commit()
