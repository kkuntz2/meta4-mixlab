"""Learning from DJ mixes: known mixes in, measured habits and recovered layers out."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("librosa")
pytest.importorskip("pedalboard")

import soundfile as sf
import synth_mix as sm
import yaml

from mixlab.learn import align, distil, features, study
from mixlab.learn.critique import critique
from mixlab.mix import arrange, render

URL = os.environ.get("TEST_DATABASE_URL")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
BPM = 127.0
BARS = 56


@pytest.fixture(scope="module")
def known_mix(tmp_path_factory):
    """Song 1, handing over to song 2 at bars 24-32, with song 3's vocal on top. 4 is a decoy."""
    d = tmp_path_factory.mktemp("mix")
    songs = [
        sm.source(d, 1, 1, 124, 48, 45),
        sm.source(d, 2, 2, 130, 48, 43),
        sm.source(d, 3, 3, 64, 24, 45),
        sm.source(d, 4, 9, 126, 40, 45),
    ]
    clips = [
        sm.clip(1, "drums", 0, 24, 0),
        sm.clip(1, "bass", 0, 24, 0),
        sm.clip(1, "other", 0, 32, 0),
        sm.clip(2, "drums", 8, 32, 24),
        sm.clip(2, "bass", 16, 24, 32),
        sm.clip(2, "other", 16, 24, 32),
        sm.clip(3, "vocals", 4, 8, 8, src_bars_per_bar=0.5),
        sm.clip(3, "vocals", 10, 8, 40, src_bars_per_bar=0.5),
    ]
    plan = {"bpm": BPM, "clips": clips, "transpose": {"t2": 2}}
    wav = d / "mix.wav"
    render.render(plan, songs, wav)
    return wav, songs, clips


@pytest.fixture(scope="module")
def recovered(known_mix):
    wav, songs, _ = known_mix
    bounds = np.arange(BARS + 1) * 240 / BPM
    y = features.load_mono(wav)
    power = features.slot_power(y, bounds)
    data = study.measure(power, features.bar_rms_db(y, bounds), bounds)
    data["aligned"] = align.align(power, 240 / np.diff(bounds), [align.load_song(s) for s in songs])
    data["transitions"] = study.transitions(data["aligned"], BARS)
    data["title"] = "known mix"
    return data


@needs_ffmpeg
def test_align_recovers_songs_and_layers(known_mix, recovered) -> None:
    _, _, clips = known_mix
    aligned = recovered["aligned"]
    by_ref = {s["ref"]: s for s in aligned["sources"]}
    assert set(by_ref) == {"t1", "t2", "t3"}
    assert [n["track_id"] for n in aligned["not_found"] + aligned["uncertain"]] == [4]
    assert by_ref["t2"]["transpose"] == 2 and by_ref["t1"]["transpose"] == 0
    assert by_ref["t3"]["src_bars_per_bar"] == 0.5
    for want in clips:
        heard = 0
        for got in aligned["clips"]:
            if (got["source"], got["stem"]) != (want["source"], want["stem"]):
                continue
            rate = want.get("src_bars_per_bar", 1)
            expected = want["src_bar"] + (got["start_bar"] - want["start_bar"]) * rate
            shared = min(got["start_bar"] + got["bars"], want["start_bar"] + want["bars"]) - max(
                got["start_bar"], want["start_bar"]
            )
            if shared > 0 and got["src_bar"] == pytest.approx(expected, abs=0.01):
                heard += shared
        assert heard >= 0.85 * want["bars"], want


@needs_ffmpeg
def test_transitions_find_the_bass_hand_over(recovered) -> None:
    t = recovered["transitions"]
    assert t["songs"] == 3
    assert t["bass_from_two_songs"] == 0
    assert any(s["layers"].count("/") == 1 for s in t["stacks"])


@needs_ffmpeg
def test_measure_finds_the_drop_and_the_held_low_end(recovered) -> None:
    # Bass leaves at 24 but song 2's kick stays, so the held-back part is measured on its own.
    n = 64
    rng = np.random.default_rng(0)
    power = np.full((n, features.SLOTS, features.N_BANDS), 1e-3) * rng.uniform(
        0.8, 1.2, (n, features.SLOTS, features.N_BANDS)
    )
    power[:, ::4, :36] = 1.0
    power[24:32, :, :36] = 1e-4  # eight bars without low end
    power[31, 12:, :] = 1e-9  # one beat of silence before the hit
    power[24:32, :, 72:] *= np.linspace(1, 8, 8)[:, None, None]
    rms = 10 * np.log10(power.sum(axis=2).mean(axis=1))
    data = study.measure(power, rms, np.arange(n + 1) * 2.0)
    assert [d["bar"] for d in data["drops"]] == [32]
    drop = data["drops"][0]
    assert drop["low_end_out_bars"] == 8
    assert drop["silence_beats"] == 1.0
    assert drop["energy_lift"] > 0
    assert {24, 32} <= {s["start_bar"] for s in data["sections"]}
    marks = [study.parse_mark("1:06 bass comes back alone", "love")]
    example = study.examples(data, marks)[0]
    assert example["bar"] == 32 and example["note"] == "bass comes back alone"
    assert next(s for s in example["steps"] if s["from_bar"] == -8)["low_end_bars"] == 0


def test_regularise_fills_missed_bars_and_drops_doubles() -> None:
    d = np.arange(40) * 2.0
    broken = np.sort(np.append(np.delete(d, [20, 21]), 10.4))
    assert features.regularise(broken) == pytest.approx(d)


def test_parse_mark() -> None:
    m = study.parse_mark("1:02:30 - vocal lands", "love")
    assert m == {"feeling": "love", "sec": 3750, "note": "vocal lands"}
    with pytest.raises(ValueError, match="must start with a time"):
        study.parse_mark("the drop", "love")


@needs_ffmpeg
def test_skill_is_loadable_and_carries_notes(tmp_path, recovered) -> None:
    recovered["examples"] = study.examples(recovered, [study.parse_mark("0:50 so good", "love")])
    learned = distil.write_skill(tmp_path / "my-style", [recovered], "conscious-bass", "Heavier")
    text, rules = arrange.load_skill("my-style", tmp_path)
    assert "Heavier" in text and "so good" in text and "known mix" in text
    assert "The vocal is the hero" in text  # from the base skill
    assert rules["name"] == "my-style" and rules["roles"]["hero"] == ["vocals"]
    assert rules["learned"]["overlap_bars"] == learned["overlap_bars"]
    assert yaml.safe_load((tmp_path / "my-style" / "rules.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="lowercase"):
        distil.write_skill(tmp_path / "Not Ok", [recovered])


LEARNED = {
    "bars_between_changes": {"p25": 4, "median": 8, "p75": 8},
    "low_end_out_before_drop": {"p25": 4, "median": 8, "p75": 8},
    "low_end_share": 0.7,
}


def _plan(gap: bool) -> dict:
    clips = [sm.clip(1, "drums", b, 8, b) for b in range(0, 32, 8)]
    clips += [sm.clip(1, "bass", b, 8, b) for b in ((0, 16, 24) if gap else (0, 8, 16, 24))]
    if gap:
        clips.append(sm.clip(2, "vocals", 0, 8, 24))
    sections = [
        {"name": "verse", "start_bar": 0, "bars": 16, "energy": 0.4},
        {"name": "drop", "start_bar": 16, "bars": 16, "energy": 1.0},
    ]
    return {"title": "x", "bpm": 120, "sections": sections, "clips": clips}


def test_critique_flags_static_mixes_only() -> None:
    static = critique(_plan(gap=False), LEARNED)
    assert any("same layers for 32 bars" in n for n in static)
    assert any("low end out for 0 bars" in n for n in static)
    assert critique(_plan(gap=True), LEARNED) == []
    assert critique(_plan(gap=False), None) == []


def test_arranger_revises_towards_the_learned_style(monkeypatch) -> None:
    from mixlab.mix.context import Source

    def fake_source(ref: str) -> Source:
        return Source(1, ref, ref, None, "full", 120, 4, "A minor", "8A", 64, [],
                      {s: Path(s) for s in ("drums", "bass", "vocals")}, "test", [])  # fmt: skip

    replies = [_plan(gap=False), _plan(gap=True)]
    asked = []

    def fake(system, user, model, timeout, schema=None):
        asked.append(user)
        return replies[len(asked) - 1], "{}"

    monkeypatch.setattr(arrange, "call_claude", fake)
    sources = [fake_source("t1"), fake_source("t2")]
    plan = arrange.arrange_claude(sources, "s", "u", {"learned": LEARNED})
    assert plan.attempts == 2 and plan.style_notes == []
    assert plan.data == replies[1]
    assert "same layers for 32 bars" in asked[1]


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
@needs_ffmpeg
def test_study_learn_mix_and_rate_commands(known_mix, tmp_path, monkeypatch, capsys) -> None:
    import psycopg
    import synth

    from mixlab import cli, db, library, mix
    from mixlab.config import REPO_ROOT
    from mixlab.pipeline.process import Options

    db.apply_schema(URL, REPO_ROOT / "db" / "schema.sql")
    monkeypatch.setenv("DATABASE_URL", URL)
    wav, _, _ = known_mix
    root = ["--root", str(tmp_path)]
    offline = Options(separator="hpss", beats="librosa", lyrics=False)
    ids = []
    try:
        with psycopg.connect(URL) as conn:
            for i, bpm in enumerate((120, 122)):
                f = tmp_path / f"s{i}.wav"
                sf.write(f, synth.song(bpm=bpm, bars=12, seed=40 + i).T, synth.SR)
                added = library.add_file(conn, tmp_path, f)
                ids.append(added.track_id)
                library.process(conn, tmp_path, added.track_id, offline)
        songs = [str(i) for i in ids]
        args = ["study", str(wav), "--beats", "librosa", "--songs", *songs]
        assert cli.main([*root, *args, "--love", "0:45 the switch"]) == 0
        with psycopg.connect(URL) as conn:
            mix_id = conn.execute("SELECT max(id) FROM tracks WHERE kind = 'mix'").fetchone()[0]
            ids.append(mix_id)
        # Studying again keeps the earlier mark and songs, and reuses the measured audio.
        assert cli.main([*root, "study", str(mix_id), "--beats", "librosa"]) == 0
        with psycopg.connect(URL) as conn:
            kept, sources = conn.execute(
                "SELECT study -> 'marks', source_ids FROM golden_mixes WHERE track_id = %s",
                (mix_id,),
            ).fetchone()
        assert kept[0]["note"] == "the switch" and sources == ids[:2]

        learn = ["learn", "test-style", "--mixes", str(mix_id), "--base", "conscious-bass"]
        assert cli.main([*root, *learn]) == 0
        capsys.readouterr()
        run = ["mix", "--skill", "test-style", "--prompt", "go", "--arranger", "rules"]
        assert cli.main([*root, *run]) == 0  # no ids: tracks are picked from the library
        assert "Picked tracks" in capsys.readouterr().out
        folder = next((tmp_path / "mixes").iterdir())
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        assert "style_notes" in report
        run_id = str(report["run_id"])
        assert cli.main([*root, "rate", run_id, "2", "--section", "nope"]) == 1
        assert cli.main([*root, "rate", run_id, "2", "--notes", "too busy"]) == 0
        with psycopg.connect(URL) as conn:
            assert "too busy" in mix.recent_feedback(conn)[0]
    finally:
        with psycopg.connect(URL) as conn:
            conn.execute("DELETE FROM tracks WHERE id = ANY(%s)", (ids,))
            conn.execute("DELETE FROM runs WHERE skill = 'test-style'")
