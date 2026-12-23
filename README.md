# meta4-mixlab

An agentic DJ mashup system. Point it at two or more songs, add a short prompt and a
style skill, and it builds a fully arranged mashup from the real source audio. A
Detonator-style viewer then shows how the mix is built.

Status: **foundation.** This repo currently holds the project context, the Windows
setup scripts, the library database schema and an environment check. The ingest,
stems, analysis, arranger and viewer come next. See [docs/context.md](docs/context.md)
for goals and decisions.

## What runs where

Everything runs on your Windows PC. No Docker, no GPU and no extra AI subscription are
needed.

| Piece | Runs on | Notes |
|---|---|---|
| Stem separation (Demucs, RoFormer) | CPU | Each song is separated once and cached |
| Beats, key, sections, lyrics, loops | CPU | |
| Library database | Local PostgreSQL 17 | Tracks, stems, loops, runs, ratings, golden mixes |
| Arranger agent | Claude Code on your Claude plan | Runs headless with `claude -p` |
| Rendering | CPU | pedalboard for stretch, pitch, effects |

## Setup on Windows 10 or 11

Open **Windows PowerShell** in the repo folder, then:

```powershell
# 1. Allow the setup scripts to run in this window only
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 2. Install tools: Git, uv, FFmpeg, Node.js, PostgreSQL 17, Claude Code, Python 3.12 and packages
.\scripts\windows\install.ps1

# 3. Create the local database and write .env
.\scripts\windows\setup-db.ps1

# 4. Check everything
.\scripts\windows\doctor.ps1
```

Notes:

- `install.ps1` asks you to choose the PostgreSQL superuser password before installing
  PostgreSQL. **Remember it**: `setup-db.ps1` asks for it once.
- Don't know the superuser password (for example, PostgreSQL was installed without one)?
  Open PowerShell **as administrator** and run `.\scripts\windows\reset-pg-password.ps1`.
- The first install downloads PyTorch and the separation packages (a few GB). Add
  `-SkipSeparation` to skip them for now, or `-WithEmbeddings` to add loop similarity
  search.
- After installing Claude Code, open a new terminal, run `claude` once and sign in with
  your Claude account.
- If a command is "not recognized" after installing, open a new PowerShell window so
  the updated PATH loads.
- Processed tracks live under the processing root `MIXLAB_ROOT` (default `C:\mixlabdb`),
  one folder per track, never in git. Plan on about 200 MB per track.

## Everyday commands

```powershell
uv run mixlab doctor        # environment check
uv run mixlab db migrate    # apply schema changes after pulling
uv run pytest -q            # tests (database tests need TEST_DATABASE_URL)
```

## Building the library

Keep source audio wherever it is. `add` gives each song its own folder under the
processing root (`MIXLAB_ROOT`, default `C:\mixlabdb`; `--root` overrides it), copies the
file there, separates stems, finds the beat grid, key, sections and lyrics, and cuts 1 to
16 bar loops into Postgres. Adding the same audio twice is a no-op (content hash).

```
C:\mixlabdb\tracks\0001 Skrillex - Mumbai Power\
  track.json      database id, content hash, source path, stem ids  (folder <-> DB link)
  source.flac     untouched copy of the original
  work.flac       44.1 kHz stereo working copy
  stems\htdemucs\ vocals, drums, bass, other, plus sub, drums_low, drums_high
  analysis.json   BPM, key, beats, bars, sections, lyrics, warnings
  loops.csv       every 1-16 bar loop with start/end seconds and scores
```

`tracks.folder` in the database holds `tracks/0001 Skrillex - Mumbai Power`; every stored
path is relative to the root, so the root can move.

```powershell
# time the pipeline on a 60 s excerpt first (no database, nothing stored)
uv run mixlab bench "D:\music\some song.flac"

# add songs; official acapellas are not separated, so mark them
uv run mixlab add "D:\music\beats" --tags bass-heavy
uv run mixlab add "D:\music\acapellas\verse.wav" --kind acapella --bpm 92 --tags conscious

uv run mixlab tracks        # library overview: BPM, key, loops, warnings
uv run mixlab show 3        # sections, top loops per stem, best partners
uv run mixlab process       # (re)process anything pending; --force to redo
```

The first run downloads the Demucs (htdemucs), Beat This and Whisper weights. Stems take
roughly 1 to 2 times the song length on an i9 CPU. Pass `--no-lyrics` to skip Whisper,
`--model htdemucs_ft` for cleaner (4x slower) stems. `--offline` uses crude filter-based
stems and librosa beats with no downloads; it is only for smoke tests.

## Listening to the components (source explorer)

```powershell
uv run mixlab explore       # opens http://127.0.0.1:8765 in your browser
```

One page instead of a media player per stem. Pick a track on the left and every stem
(plus the full mix) loads as a lane that plays in sync, with mute, solo and volume per
lane. The derived lanes (`sub`, `drums_low`, `drums_high`) and the full mix start muted
so the stems sum back to the song. Sections and bar numbers come from `analysis.json`;
click a section to loop it, drag across the timeline to loop whole bars, and turn on
**Click** to hear the detected beat grid over the audio. The loops table (from
`loops.csv`) filters by stem and length and sorts by hook, energy or bleed; clicking a
row loops those bars with that stem soloed. Keys: Space play, 1-9 solo lane, Shift+1-9
mute, 0 unsolo, L loop, Esc clear, arrows jump a bar, C click, Ctrl+wheel zoom.

It reads the track folders directly (no database needed), serves only on 127.0.0.1, and
uses `--root` / `MIXLAB_ROOT` like every other command. `--port` and `--no-browser` are
available. Use Chrome or Edge: they decode the FLAC stems.

## Teaching it from DJ mixes

Give it long mixes you love. It measures how they are built and writes a style skill, so
`mixlab mix` can arrange something new without you placing tracks on a timeline.

```powershell
# 1. measure one or more mixes (any length)
uv run mixlab study "D:\music\mixes\favourite set.mp3"

# 2. better: process the songs you own from that mix first, then look for them in it
uv run mixlab add "D:\music\songs from that set"
uv run mixlab study 12 --songs all

# 3. say what you feel; times are from the mix
uv run mixlab study 12 --love "14:20 vocal alone, then the sub lands" --hate "31:05 too busy"

# 4. turn every studied mix into a skill, on top of a built-in one if you like
uv run mixlab learn my-automix --base conscious-bass --notes "vocal message first, heavy sub"

# 5. generate: no track ids needed, it picks from the library
uv run mixlab mix --skill my-automix --prompt "dark and patient, one huge drop"

# 6. rate it; later mixes see your ratings
uv run mixlab rate 7 2 --notes "drop came too early, two vocals fought"
```

From the mix alone it measures tempo, energy, where the low end drops out and returns, silence
before drops and how often something changes. With the original songs it also recovers which
stem of which song plays in every bar: overlaps, bass hand-overs, vocal lengths and stacks.
Songs that only match on drums are listed but not counted, because drum patterns are generic.

Results are in `study.json` in the mix's track folder, and the skill is in
`<root>\skills\my-automix\` (`SKILL.md` and `rules.yaml`, both readable and editable; running
`learn` again replaces them). After Claude writes an arrangement, it is compared with the
measured ranges and gets one chance to revise. Anything still different prints as `STYLE`.

It does not hear the music. Vocals can only be located when the original song is in the
library, and effects such as echo or risers are not detected.

## Making a mix

Mixing is separate from processing and only reads tracks that are already processed.
It needs a style (a skill, or your own system prompt in its place) and a prompt.

```powershell
uv run mixlab tracks                       # find the ids
uv run mixlab mix 1 2 --skill conscious-bass --prompt "verse from 2 over the drop of 1, long build, end on the hook"
uv run mixlab mix 1 2 --system-file my-style.md --prompt-file brief.md --bars 96
```

The arranger is Claude Code running headless on your Claude plan (`claude` must be on
PATH and signed in; no API key). Each run gets a folder under `<root>\mixes\`:
`arrangement.json` (every clip with a one-line why), `mix.wav`, the exact prompts, and
`report.json` with warnings and loudness. Edit `arrangement.json` and re-render with
`uv run mixlab render "<root>\mixes\0001 ..."`.

Useful flags: `--model opus|sonnet`, `--lufs -9`, `--dry-run` (write the prompts only,
no Claude call), `--arranger rules` (a fixed, non-AI layout to test rendering).

### Seeing a mix's arrangement

`uv run mixlab explore`, then the **Mixes** tab. Each mix under `<root>\mixes\` opens with
its rendered `mix.wav` as a playable lane and, below it, one row per source stem with every
clip from `arrangement.json` drawn on the bar grid (fades as wedges, filters and source bars
on the block, clips that could not be rendered dashed in red). Click a clip, in the timeline
or the clips table, to loop it in the mix and read its `why`; **Source material** plays the
original, unstretched bars that clip was cut from. The **Prompt** tab shows your prompt,
the style's system prompt and the full request the arranger saw. After editing
`arrangement.json` and running `mixlab render`, press &#x21bb; to reload.

## Repo layout

```
db/schema.sql               library schema (idempotent)
docs/context.md             goals, decisions, hardware, licences
scripts/windows/            install, database setup, doctor
skills/conscious-bass/      first style skill: SKILL.md + rules.yaml
src/mixlab/                 Python package (CLI: `mixlab`)
src/mixlab/pipeline/        audio I/O, separation, analysis, loops, pair scores
src/mixlab/explorer/        `mixlab explore`: local server, stem player and mix arrangement view
src/mixlab/learn/           study DJ mixes, align them to songs, write and check style skills
src/mixlab/mix/             arranger (claude -p / rules), validation, renderer
tests/
```

## Licences and source audio

All tools used are free. Some are GPL or AGPL and some model weights are non-commercial,
which is fine for personal use. Source songs are copyrighted: keep the library private
and don't publish mashups without clearance.
