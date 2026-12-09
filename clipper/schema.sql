PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS sources (
  id         INTEGER PRIMARY KEY,
  key        TEXT NOT NULL UNIQUE,          -- extractor:video_id, never the raw URL
  url        TEXT NOT NULL,
  title      TEXT,
  kind       TEXT NOT NULL CHECK (kind IN ('vod','live')),
  duration   REAL,
  added_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS clips (
  id          INTEGER PRIMARY KEY,
  source_id   INTEGER NOT NULL REFERENCES sources(id),
  start_s     REAL NOT NULL,
  end_s       REAL NOT NULL CHECK (end_s > start_s),
  title       TEXT NOT NULL,
  hook        TEXT,
  reason      TEXT,
  status      TEXT NOT NULL DEFAULT 'picked' CHECK (status IN
              ('picked','fetched','rendered','approved','rejected',
               'uploading','uploaded','failed')),
  raw_path    TEXT,
  out_path    TEXT,
  sha256      TEXT UNIQUE,
  publish_at  TEXT,
  youtube_id  TEXT UNIQUE,
  mode        TEXT,
  aspect_ratio TEXT DEFAULT '9:16',
  features_json TEXT,
  scorer_version TEXT,
  reject_reason TEXT,
  error       TEXT,
  updated_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE (source_id, start_s, end_s)
);
CREATE INDEX IF NOT EXISTS clips_status ON clips(status);
