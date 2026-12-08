# RECALL Persistent Memory

## Hardware & Runtime Baseline
- **OS:** Windows 10/11 (native execution; no Docker Desktop or WSL2 containers).
- **CPU:** Intel Core i5-10300H @ 2.50 GHz (4C/8T, Intel UHD 630 Quick Sync).
- **RAM:** 16 GB DDR4-2666 Dual Channel (single-heavy-job execution, `heavy.lock`, `BELOW_NORMAL_PRIORITY_CLASS`, `threads: 6`).
- **Storage:** 512 GB Gen 3 NVMe SSD (`min_free_gb: 10`).
- **GPU:** NVIDIA GeForce GTX 1650 4 GB GDDR6 Mobile (50W, `h264_nvenc -preset p4 -rc vbr -cq 21` via `encoder: "auto"`, `libx264` fallback).

## Operational Rules
- State lives in `clipper/clips.db` (SQLite WAL). Change it only via `clipper.py` / `upload.py`.
- Human approval gate: never run `approve` or `upload.py` autonomously.
- Default framing: `frame_mode: "crop"`, `crop_x: 0.5`, `720x1280` (`9:16`), `-14 LUFS`.
- YouTube scheduling: `approve <id> --at <UTC>` (e.g. `12:30:00Z` = `18:00 IST`).
- Secret protection: never read, print, log, or commit `client_secret.json`, `token.json`, `cookies.txt`, or `GEMINI_API_KEY`.
