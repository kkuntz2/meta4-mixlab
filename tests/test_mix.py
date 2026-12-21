"""Mix command: validation, prompts, the claude runner contract and the renderer (no DB)."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pedalboard")
pytest.importorskip("pyloudnorm")

import soundfile as sf
import synth

from mixlab.mix import arrange, render
from mixlab.mix.context import Source


def make_source(tmp: Path, ref: str = "t1", bpm: float = 120.0, bars: int = 8) -> Source:
    y = synth.song(bpm=bpm, bars=bars)
    stems = {}
    for name in ("drums", "bass", "vocals"):
        p = tmp / f"{ref}_{name}.flac"
        sf.write(p, y.T, synth.SR, subtype="PCM_24")
        stems[name] = p
    bar = 4 * 60 / bpm
    return Source(
        track_id=int(ref[1:]),
        ref=ref,
        title=f"song {ref}",
        artist=None,
        kind="full",
        bpm=bpm,
        beats_per_bar=4,
        key="A minor",
        camelot="8A",
        n_bars=bars,
        warp=[{"bar": i, "source_sec": i * bar} for i in range(bars + 1)],
        stems=stems,
        stem_model="test",
        sections=[{"label": "verse", "start_bar": 0, "end_bar": bars}],
    )


def test_validate_reports_bad_clips(tmp_path) -> None:
    src = make_source(tmp_path)
    plan = {
        "bpm": 120,
        "clips": [
            {"source": "t1", "stem": "drums", "src_bar": 0, "bars": 4, "start_bar": 0},
            {"source": "t1", "stem": "piano", "src_bar": 0, "bars": 4, "start_bar": 0},
            {"source": "t9", "stem": "drums", "src_bar": 0, "bars": 4, "start_bar": 0},
            {"source": "t1", "stem": "bass", "src_bar": 6, "bars": 4, "start_bar": 4},
        ],
    }
    errors, _ = arrange.validate(plan, [src])
    assert len(errors) == 3
    assert any("stem not available" in e for e in errors)
    assert any("unknown source" in e for e in errors)
    assert any("run past the end" in e for e in errors)


def test_validate_warns_on_stretch_and_low_end_clash(tmp_path) -> None:
    a = make_source(tmp_path, "t1", 120)
    b = make_source(tmp_path, "t2", 100)
    plan = {
        "bpm": 120,
        "clips": [
            {"source": "t1", "stem": "bass", "src_bar": 0, "bars": 4, "start_bar": 0},
            {"source": "t2", "stem": "bass", "src_bar": 0, "bars": 4, "start_bar": 2},
        ],
    }
    rules = {"roles": {"weight": ["bass"]}, "tempo": {"max_stretch_pct": {"weight": 8}}}
    errors, warnings = arrange.validate(plan, [a, b], rules)
    assert not errors
    assert any("skill cap" in w for w in warnings)
    assert any("sub/bass from t1 and t2 overlap" in w for w in warnings)


def test_half_time_rate_needs_no_stretch(tmp_path) -> None:
    fast = make_source(tmp_path, "t1", 174, bars=8)
    assert arrange.stretch_pct(fast, 87, 2) == pytest.approx(0)
    errors, _ = arrange.validate(
        {
            "bpm": 87,
            "clips": [
                {
                    "source": "t1",
                    "stem": "drums",
                    "src_bar": 0,
                    "bars": 4,
                    "start_bar": 0,
                    "src_bars_per_bar": 2,
                }
            ],
        },
        [fast],
    )
    assert not errors


def test_system_prompt_override_keeps_contract() -> None:
    s = arrange.system_prompt(None, "You are a minimal techno DJ.")
    assert s.startswith("You are a minimal techno DJ.")
    assert "Output contract" in s
    skill_text, rules = arrange.load_skill("conscious-bass")
    s2 = arrange.system_prompt(skill_text, None)
    assert "conscious-bass" in s2 and "Output contract" in s2
    assert rules["name"] == "conscious-bass"


def test_parse_json_text_handles_fences() -> None:
    assert arrange.parse_json_text('Here:\n```json\n{"bpm": 90}\n```') == {"bpm": 90}


def test_render_lands_on_grid(tmp_path) -> None:
    src = make_source(tmp_path, "t1", 100, bars=8)
    plan = {
        "bpm": 120,
        "sections": [{"name": "a", "start_bar": 0, "bars": 8}],
        "clips": [
            {"source": "t1", "stem": "drums", "src_bar": 0, "bars": 4, "start_bar": 0},
            {
                "source": "t1",
                "stem": "vocals",
                "src_bar": 4,
                "bars": 4,
                "start_bar": 4,
                "lpf_hz": 2000,
                "fade_in_beats": 1,
            },
        ],
        "transpose": {"t1": 1},
    }
    out = tmp_path / "mix.wav"
    stats = render.render(plan, [src], out, target_lufs=-10)
    y, sr = sf.read(out)
    assert sr == 44100
    assert y.shape[0] == pytest.approx((8 * 2.0 + render.TAIL_SEC) * sr, abs=2)
    assert stats["output_lufs"] == pytest.approx(-10, abs=1.5)
    assert np.abs(y).max() <= 10 ** (-1 / 20) + 1e-6


def test_rules_arranger_produces_valid_plan(tmp_path) -> None:
    a = make_source(tmp_path, "t1", 120, bars=16)
    b = make_source(tmp_path, "t2", 118, bars=16)
    b.kind = "acapella"
    plan = arrange.arrange_rules([a, b], "test", None)
    assert not plan.errors
    assert plan.data["clips"]


@pytest.mark.skipif(sys.platform == "win32", reason="fake claude is a shell script")
def test_claude_runner_contract(tmp_path, monkeypatch) -> None:
    """A fake `claude` that checks its flags and returns structured output."""
    src = make_source(tmp_path)
    reply = {"title": "x", "bpm": 120, "sections": [{"name": "a", "start_bar": 0, "bars": 4}],
             "clips": [{"source": "t1", "stem": "drums", "src_bar": 0, "bars": 4,
                        "start_bar": 0}]}  # fmt: skip
    envelope = {"type": "result", "is_error": False, "result": "", "structured_output": reply}
    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir()
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, json\n"
        "args = sys.argv[1:]\n"
        "assert '-p' in args and '--json-schema' in args and '--system-prompt-file' in args\n"
        "assert args[args.index('--tools') + 1] == ''\n"
        "assert 'Request from the owner' in sys.stdin.read()\n"
        f"print({json.dumps(json.dumps(envelope))})\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    user = arrange.user_prompt("make it heavy", [src], [], None)
    plan = arrange.arrange_claude([src], "system", user, None)
    assert plan.data == reply and not plan.errors and plan.attempts == 1
