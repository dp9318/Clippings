## 2026-12-03 — Windows Workspace Setup & Verification

### Verification Results
- **Hardware target:** Intel Core i3-9100F, 8 GB RAM, NVIDIA GeForce GT 710 (bypassed; CPU encoding).
- **Toolchain on PATH:**
  - `python`: Python 3.12.0 (`C:\Users\Kartik Singh\AppData\Local\Programs\Python\Python312\python.exe`) — already installed.
  - `yt-dlp`: 2026.11.23 (`yt-dlp.yt-dlp`) — installed via `winget`.
  - `deno`: 2.9.8 (`DenoLand.Deno`) — installed via `winget`.
  - `ffmpeg`: 9.1-full_build (`Gyan.FFmpeg`) — installed via `winget`.
  - FFmpeg capabilities verified: `ass` (`libass`) filter and `libx264` encoder both present.
  - Note: `scripts\bootstrap_windows.ps1` was not present in the repository; packages were installed directly with `winget`.
- **Config & Schema (`clipper/config.json`, `clipper/schema.sql`):**
  - Confirmed low-RAM single-job defaults: `preset: "veryfast"`, `threads: 3`, `frame_mode: "crop"`, `min_free_gb: 10`, `whisper_exe: ""`, `whisper_model: ""` (no Docker Desktop or local LLMs).
  - Confirmed SQLite WAL mode (`PRAGMA journal_mode=WAL;`) and `sources`/`clips` schema.
- **Offline Self-Test (`python test_clipper.py` from `clipper/`):**
  - Exited 0 with `ALL CHECKS PASSED`.
- **Secrets Check:**
  - `clipper/client_secret.json`: Not present (`False`).
  - `clipper/token.json`: Not present (`False`).

### Pending Manual Input & Next Steps
1. Restart your terminal/IDE if an existing shell doesn't yet see `yt-dlp`, `deno`, and `ffmpeg` on `PATH`.
2. For `upload.py` (optional until ready to upload): install `google-api-python-client` and `google-auth-oauthlib`, and save OAuth Desktop credentials to `clipper\client_secret.json`.
3. Only if recording live streams (`record` + `add-file`): configure `whisper_exe` and `whisper_model` in `clipper\config.json` (VODs use YouTube captions via `subs` and do not need Whisper).
4. First VOD command to run next (from `clipper/`): `python clipper.py add "<VOD_URL>"` followed by `python clipper.py subs 1`.
