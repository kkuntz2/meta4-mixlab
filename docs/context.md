# Project context and decisions

Source documents (Claude Docs, private to Kurtis):

- Feasibility research: https://claude.ai/artifact/FuMngCeve7qAqgsNajpYTY
- Implementation plan: https://claude.ai/artifact/CPk5tvSofT3SZrJmyRkQr2
- Stack and setup: https://claude.ai/artifact/5V5yLbqFPbGv2vjGanWZp6

## Goal

Point the system at 2 or more songs, give it a short prompt and a style skill, and get
back a fully arranged mashup: master audio, an `arrangement.json`, per-track stems, and a
report. A Detonator-style viewer plays it and shows how it is built (read-only first;
editing later). The acceptance criterion is the audio.

## Decisions so far

| Date | Decision |
|---|---|
| 2026-12-14 | Our own `arrangement.json` is the source of truth. DAWproject is an optional export (Bitwig, Studio One, Cubase). No Ableton target. |
| 2026-12-14 | Warping is non-destructive: per-track warp maps from detected downbeats. Renderer applies them; a browser engine can later. |
| 2026-12-14 | The agent edits arrangements through the same typed operations the editor will use, so agent and human share one history. |
| 2026-12-14 | Build phases are ordered by dependency, not calendar. Phase 1 viewer is read-only. |
| 2026-12-14 | Source audio only for now. Generated parts are an extension point, off by default. |
| 2026-12-20 | Style focus: conscious hip hop vocals with weighty bass, Bassnectar-inspired. First skill: `skills/conscious-bass`. |
| 2026-12-20 | One Postgres library of tracks, stems, bar-aligned loops (1-16 bars) and features. A golden set of great mixes is reverse-engineered into arrangements and used for examples, rule priors, judge calibration and held-out evaluation. |
| 2026-12-20 | Runs natively on Windows 10 (no Docker). CPU stem separation (Radeon RX 580 has no CUDA). Postgres-backed job queue instead of Redis/Valkey. librosa for key (essentia has no Windows Python wheels). pedalboard for time-stretch (bundles Rubber Band). |
| 2026-12-20 | AI runs on Kurtis's Claude Pro plan: arranger tools exposed as a local MCP server, driven by Claude Code headless (`claude -p`) signed in with the plan. Personal use only; never offer claude.ai login to others. An optional API runner can come later. |
| 2026-12-20 | Build order: ingest/analysis CLI, then arranger + renderer for a first test mashup, then the API and one app with two separate UXs (processing/library workspace, and a read-only player for finished mixes). |
| 2026-12-20 | Analysis pipeline p1: Demucs htdemucs stems (+ filter-derived `sub`, `drums_low`, `drums_high`), Beat This grid, CQT chroma + Krumhansl key, phrase-aligned novelty sections, Whisper lyrics, loops as offsets into stems. Offline fallbacks (HPSS, librosa beats) exist for tests only. |
| 2026-12-20 | Processing root `C:\mixlabdb` (`MIXLAB_ROOT`): one readable folder per processed track (`tracks/0001 Artist - Title`) holding source, stems and analysis files, linked to Postgres by `tracks.folder` and `track.json`. Processing (analyse and break down) is its own step before arranging. |
| 2026-12-23 | Kurtis wants a generative system, taught by longform DJ mixes, not hand-placed track stacks. `mixlab study` measures a mix (energy, drops, low-end gaps, rate of change) and, given the original songs, recovers which stem of which song plays in each bar. `mixlab learn` turns studies into a skill in `<root>/skills`; the arranger gets one revision pass against the measured ranges. Taste comes from marked moments and `mixlab rate`. |

## Hardware (Kurtis's machine)

Windows 10, Intel i9-9900K (8 cores, 16 threads), 64 GB RAM, Radeon RX 580 8 GB.
Expect roughly 6 minutes per song for htdemucs on CPU and about 4 times that for
htdemucs_ft; measure before planning large imports. Optional: rent a cloud NVIDIA GPU
by the hour for bulk RoFormer separation.

## Licences to keep in mind

Fine for personal use. They matter only if the software is distributed or hosted:
madmom models (non-commercial, used by allin1 if added), Rubber Band and pedalboard
(GPL), essentia (AGPL). Source songs are copyrighted; mashups are not cleared for publishing.
