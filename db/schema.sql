-- Mashup agent library schema (PostgreSQL 15+).
-- Idempotent: safe to run more than once.
-- Audio lives on disk under the processing root (MIXLAB_ROOT, C:\mixlabdb on Windows),
-- one folder per track (tracks.folder); content_hash deduplicates.
-- These tables hold metadata, features and pointers.

CREATE TABLE IF NOT EXISTS schema_version (
    version     integer PRIMARY KEY,
    applied_at  timestamptz NOT NULL DEFAULT now()
);

-- Songs and other source files ---------------------------------------------

CREATE TABLE IF NOT EXISTS tracks (
    id            bigserial PRIMARY KEY,
    content_hash  text NOT NULL UNIQUE,          -- sha256 of the original file bytes
    file_path     text NOT NULL,                 -- copy of the original, relative to the root
    original_name text NOT NULL,
    title         text,
    artist        text,
    album         text,
    year          integer,
    kind          text NOT NULL DEFAULT 'full'
                  CHECK (kind IN ('full', 'acapella', 'instrumental', 'stem', 'mix')),
    duration_sec  double precision,
    sample_rate   integer,
    channels      integer,
    tags          text[] NOT NULL DEFAULT '{}',  -- e.g. conscious, boom-bap, bass-heavy
    rights_note   text,                          -- e.g. purchased on Bandcamp
    added_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS tracks_tags_idx ON tracks USING gin (tags);
-- v2: per-track folder under the processing root, and where the file was added from.
ALTER TABLE tracks ADD COLUMN IF NOT EXISTS folder text;       -- e.g. tracks/0001 Artist - Title
ALTER TABLE tracks ADD COLUMN IF NOT EXISTS source_path text;  -- absolute path it was added from
CREATE UNIQUE INDEX IF NOT EXISTS tracks_folder_idx ON tracks (folder);

-- One row per analysis run, so better models can re-analyse without losing history.
CREATE TABLE IF NOT EXISTS analyses (
    id               bigserial PRIMARY KEY,
    track_id         bigint NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    pipeline_version text NOT NULL,
    bpm              double precision,
    tempo_curve      jsonb,          -- [[sec, bpm], ...]
    beats            jsonb,          -- beat times in seconds
    downbeats        jsonb,          -- downbeat times in seconds
    time_signature   integer[],      -- e.g. {4,4}
    key              text,           -- e.g. 'A minor'
    key_confidence   double precision,
    camelot          text,           -- e.g. '8A'
    sections         jsonb,          -- [{label, start_bar, end_bar}]
    bar_features     jsonb,          -- per bar: loudness, vocal activity, onset density, centroid
    lyrics           jsonb,          -- [{start_sec, end_sec, text}]
    gate             jsonb,          -- quality gate result and warnings
    is_current       boolean NOT NULL DEFAULT true,
    created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS analyses_track_idx ON analyses (track_id) WHERE is_current;

-- Downbeat-to-bar map at the track's native tempo; places loops on any grid.
CREATE TABLE IF NOT EXISTS warp_maps (
    track_id     bigint NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    analysis_id  bigint NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    points       jsonb NOT NULL,      -- [{bar, source_sec}]
    PRIMARY KEY (track_id, analysis_id)
);

CREATE TABLE IF NOT EXISTS stems (
    id            bigserial PRIMARY KEY,
    track_id      bigint NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    stem          text NOT NULL CHECK (stem IN (
                    'vocals', 'drums', 'drums_low', 'drums_high', 'bass', 'sub',
                    'other', 'guitar', 'piano', 'instrumental')),
    model         text NOT NULL,      -- e.g. htdemucs, bs_roformer, official
    file_path     text NOT NULL,
    bleed_per_bar jsonb,              -- 0..1 per bar, higher means more leakage
    created_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (track_id, stem, model)
);

-- Bar-aligned slices of a stem. Stored as offsets, not separate audio files.
CREATE TABLE IF NOT EXISTS loops (
    id              bigserial PRIMARY KEY,
    stem_id         bigint NOT NULL REFERENCES stems(id) ON DELETE CASCADE,
    track_id        bigint NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    start_bar       integer NOT NULL,
    length_bars     integer NOT NULL CHECK (length_bars IN (1, 2, 4, 8, 16)),
    section_label   text,
    energy          double precision,
    vocal_activity  double precision,
    onset_density   double precision,
    brightness      double precision,
    chroma          real[],           -- 12 values
    lyric_text      text,
    hook_score      double precision,
    repetition      integer,
    bleed           double precision,
    embedding       real[],           -- CLAP embedding; pgvector column added later if installed
    UNIQUE (stem_id, start_bar, length_bars)
);
CREATE INDEX IF NOT EXISTS loops_track_idx ON loops (track_id);
CREATE INDEX IF NOT EXISTS loops_search_idx ON loops (length_bars, energy, hook_score);

CREATE TABLE IF NOT EXISTS pair_scores (
    track_a        bigint NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    track_b        bigint NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    tempo_ratio    double precision,
    key_distance   integer,          -- semitones on the circle, 0..6
    best_transpose integer,          -- semitones to apply to track_b
    compatibility  double precision, -- a as base, b on top; not symmetric
    details        jsonb,
    computed_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (track_a, track_b)
);

-- Runs, arrangements, ratings -------------------------------------------------

CREATE TABLE IF NOT EXISTS runs (
    id            bigserial PRIMARY KEY,
    prompt        text NOT NULL,
    skill         text NOT NULL,     -- e.g. conscious-bass@0
    runner        text NOT NULL,     -- claude-code-headless, interactive, api
    model         text,
    status        text NOT NULL DEFAULT 'queued'
                  CHECK (status IN ('queued', 'running', 'paused', 'done', 'failed')),
    track_ids     bigint[] NOT NULL,
    stats         jsonb,             -- timings, tool calls, tokens or cost where known
    error         text,
    created_at    timestamptz NOT NULL DEFAULT now(),
    finished_at   timestamptz
);

CREATE TABLE IF NOT EXISTS arrangements (
    id            bigserial PRIMARY KEY,
    run_id        bigint REFERENCES runs(id) ON DELETE CASCADE,
    candidate     integer NOT NULL DEFAULT 0,
    revision      integer NOT NULL DEFAULT 1,
    parent_id     bigint REFERENCES arrangements(id),
    doc           jsonb NOT NULL,    -- arrangement.json
    scores        jsonb,
    is_selected   boolean NOT NULL DEFAULT false,
    render_dir    text,
    created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ratings (
    id              bigserial PRIMARY KEY,
    arrangement_id  bigint NOT NULL REFERENCES arrangements(id) ON DELETE CASCADE,
    section_id      text,            -- null rates the whole mix
    score           integer NOT NULL CHECK (score BETWEEN 1 AND 5),
    notes           text,
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- Golden set: great mixes turned back into arrangements --------------------------

CREATE TABLE IF NOT EXISTS golden_mixes (
    id            bigserial PRIMARY KEY,
    track_id      bigint NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,  -- the mix audio, kind = 'mix'
    style_tags    text[] NOT NULL DEFAULT '{}',
    why_great     text,
    source_ids    bigint[] NOT NULL DEFAULT '{}',   -- tracks identified as sources
    recovered     jsonb,             -- recovered arrangement.json
    status        text NOT NULL DEFAULT 'new'
                  CHECK (status IN ('new', 'aligned', 'confirmed', 'held_out')),
    added_at      timestamptz NOT NULL DEFAULT now()
);

-- v3: measurements from `mixlab study` (features, drops, transitions, marked moments).
ALTER TABLE golden_mixes ADD COLUMN IF NOT EXISTS study jsonb;
CREATE UNIQUE INDEX IF NOT EXISTS golden_mixes_track_idx ON golden_mixes (track_id);

-- Job queue (Postgres-backed; no Redis/Valkey needed on Windows) --------------

CREATE TABLE IF NOT EXISTS jobs (
    id           bigserial PRIMARY KEY,
    kind         text NOT NULL,      -- ingest, separate, analyse, slice, arrange, render
    payload      jsonb NOT NULL,
    status       text NOT NULL DEFAULT 'queued'
                 CHECK (status IN ('queued', 'running', 'done', 'failed')),
    attempts     integer NOT NULL DEFAULT 0,
    last_error   text,
    run_after    timestamptz NOT NULL DEFAULT now(),
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS jobs_pick_idx ON jobs (status, run_after) WHERE status = 'queued';

INSERT INTO schema_version (version) VALUES (1) ON CONFLICT DO NOTHING;
INSERT INTO schema_version (version) VALUES (2) ON CONFLICT DO NOTHING;
INSERT INTO schema_version (version) VALUES (3) ON CONFLICT DO NOTHING;
