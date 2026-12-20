# meta4-mixlab: notes for Claude

Read `docs/context.md` first: it holds the goal, decisions and constraints.

## Constraints that shape every change

- Target machine is **Windows 10, CPU only** (Radeon RX 580, no CUDA). Code must run
  natively on Windows with Python 3.12 via uv. No Docker requirement, no Linux-only
  packages (essentia has no Windows wheels; use librosa).
- `arrangement.json` is the source of truth for audio and viewer. Never render or
  display anything that does not come from it.
- Source audio only unless a skill sets `generated_parts: true`.
- The arranger runs on the owner's Claude plan through Claude Code headless and a local
  MCP server. Do not add code that offers claude.ai login to anyone else.
- Never commit audio, `.env` or anything under the data directory.

## Conventions

- Package `src/mixlab`, CLI entry `mixlab` (`uv run mixlab ...`).
- Schema changes go in `db/schema.sql` and must stay idempotent; bump `schema_version`.
- Lint and format with ruff (`uv run ruff check . && uv run ruff format .`), test with
  `uv run pytest -q`. Schema tests run when `TEST_DATABASE_URL` is set.
- PowerShell scripts must run on Windows PowerShell 5.1: no `&&`, no `??`, don't assign
  to `$args`.
