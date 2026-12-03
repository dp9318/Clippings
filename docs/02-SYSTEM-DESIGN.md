# 02 -- Detailed System Design

## 1. Directory & Artifact Layout
```text
workspace/
|-- GEMINI.md                  # Root agent instructions for Antigravity IDE/CLI
|-- .recall/                   # RECALL v3.1.4 persistent memory & session logs
|   |-- MEMORY.md              # Durable channel preferences, hardware constraints, rules
|   |-- DECISIONS.md           # Architectural & operational decisions log
|   |-- REJECTED_PATTERNS.md   # Lessons learned from rejected clips (synced with style.md)
|   +-- SESSION_LOG.md         # Chronological handoff notes between Antigravity sessions
|-- docs/                      # Complete engineering & operational documentation
|-- scripts/                   # PowerShell convenience wrappers for Windows
+-- clipper/                   # Core Python execution package
    |-- AGENTS.md              # Strict safety & execution rules for coding/picking agents
    |-- README.md              # Quick-start CLI reference
    |-- clipper.py             # Single-file stdlib CLI & media orchestrator
    |-- upload.py              # YouTube Data API v3 resumable uploader
    |-- config.json            # Runtime tuning parameters
    |-- schema.sql             # SQLite WAL database schema
    |-- style.md               # Editorial style guide injected into LLM prompts
    |-- test_clipper.py        # Offline integration & FFmpeg self-test
    |-- clips.db               # SQLite state database (created on first run)
    |-- heavy.lock             # OS-level exclusive lock file for CPU-heavy tasks
    |-- client_secret.json     # Google OAuth Desktop credentials (gitignored/never read by AI)
    |-- token.json             # Cached OAuth refresh token (gitignored/never read by AI)
    +-- work/
        +-- src<id>/
            |-- transcript.json        # Normalized [[start_s, end_s, text], ...]
            |-- prompt<N>.txt          # Chunked LLM prompts (when running without --api)
            |-- picks<N>.json          # Agent-generated pick JSON arrays
            |-- raw<clip_id>.mp4       # Downloaded source slice (with pad_s buffer)
            |-- cap<clip_id>.ass       # Generated SubStation Alpha v4+ subtitle file
            |-- clip<clip_id>.mp4      # Final 720x1280 rendered vertical short
            +-- live/                  # Live stream .ts segments & segments<run>.csv
```

## 2. Database Schema & Clip State Machine (`clips.db`)
SQLite runs in `WAL` mode (`PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`).

### Tables
- **`sources`**: Tracks ingested VODs, live streams, and registered `.ts` segment files.
  - Deduplication key: `extractor_key:video_id` for URLs, `file:<sha256>` for local files.
- **`clips`**: Tracks every candidate, rendered, approved, rejected, and uploaded short.
  - Integrity constraints: `CHECK (end_s > start_s)`, `UNIQUE (source_id, start_s, end_s)`, `UNIQUE(sha256)`, `UNIQUE(youtube_id)`.

### Clip Lifecycle State Machine
```text
  [picked] --(fetch section)--> [fetched] --(ffmpeg render)--> [rendered]
     |                             |                              |
     +----------(error)------------+----------(error)-------------+--> [failed]
                                                                          |
  [rendered] <--(OpenShot: clipper.py replace <id> <file>)----------------+
     |
     +--(human: clipper.py reject <id>)------------------------------> [rejected]
     |
     +--(human: clipper.py approve <id> [--at UTC])------------------> [approved]
                                                                          |
                                                    (upload.py: claim())  v
  [uploaded] <--(YouTube API returns video ID)----------------------- [uploading]
                                                                          |
                                         (network crash / unknown state)  v
                                                                 [stuck: uploading]
                                                                   |-- resolve --youtube-id ID --> [uploaded]
                                                                   +-- resolve --retry ----------> [approved]
```

## 3. Media Processing Pipeline Design

### A. Transcript Ingestion (`subs` vs. `transcribe`)
1. **VOD Subtitles (`cmd_subs`):** Runs `yt-dlp --skip-download --write-subs --write-auto-subs --sub-format json3`. `parse_json3()` extracts word-level `tStartMs + tOffsetMs` timestamps, caps maximum word duration at `1.2s`, clamps overlapping auto-caption boundaries, and `group()` merges words into readable captions (`max_words=4`, `max_gap=0.8s`, `max_dur=2.5s`).
2. **Local/Live Audio (`cmd_transcribe`):** Extracts mono 16 kHz WAV via FFmpeg and runs `whisper.cpp` (`-ml 28 -sow -osrt`) to produce `transcript.json`, deleting temporary `.wav` immediately afterward to save disk space.

### B. Chunked Highlight Picking (`cmd_pick`)
- Splits transcripts into **30-minute windows (`span=1800s`) with 1-minute overlap (`over=60s`)** so long streams never exceed context limits.
- Injects existing `start_s-end_s` ranges and `style.md` rules into the prompt, treating `<transcript>` strictly as untrusted data.
- Supports two execution modes:
  - **Agentic Mode (Default / Zero API Cost):** Writes `work/src<id>/prompt<N>.txt` so Antigravity IDE/CLI (using your Gemini Pro subscription) can generate `picks<N>.json` and load it via `--load`.
  - **Direct API Mode (`--api`):** Calls Gemini REST API (`gemini_model` in `config.json`) with `responseMimeType: application/json`.

### C. Targeted Section Download & Vertical Render (`cmd_render`)
1. **Targeted Fetch (`fetch`):** Downloads `[start_s - pad_s, end_s + pad_s]` (`pad_s = 2.0s`) at `<= 720p` using `yt-dlp --download-sections --force-keyframes-at-cuts`.
2. **ASS Subtitle Generation (`write_ass`):**
   - `Hook` style: Top-center (`Alignment=8`, `MarginV=H//10`), yellow (`&H0000FFFF`), shown for `0.0s` to `min(3.0s, duration)`.
   - `Cap` style: Bottom-third (`Alignment=2`, `MarginV=H//4`), bold white (`&H00FFFFFF`) with 4px black outline.
   - Sanitizes `\`, `{`, `}` characters to prevent ASS override-tag injection.
3. **FFmpeg Filtergraph (`video_filter`):**
   - **`crop` mode (Default -- fastest on i3-9100F):** Scales height to `1280`, horizontally crops to `720` using `crop_x` (`0.0` left, `0.5` center, `1.0` right), sets SAR 1:1, and burns in `.ass`.
   - **`blur` mode (Full-frame preservation):** Splits stream, downscales background to `180x320` (`W//4:H//4`) before `boxblur=6` and upscaling to `720x1280` (keeping blur fast on 4 CPU cores), overlays centered `720px`-wide foreground, and burns in `.ass`.
4. **Audio & Container Standards:**
   - Loudness normalization: `loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000`
   - Video/Audio codecs: `libx264 -preset veryfast -crf 21 -pix_fmt yuv420p -threads 3`, `aac -b:a 128k`, `-movflags +faststart`.