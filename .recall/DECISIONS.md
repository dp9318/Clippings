# Architectural & Operational Decisions

## 2026-12-03 — Baseline Hardware & Toolchain Decisions
- **CPU encoding over GT 710 NVENC:** GT 710 (Kepler) lacks modern NVENC H.264 quality/support; use `libx264 -preset veryfast -crf 21 -threads 3` at `BELOW_NORMAL_PRIORITY_CLASS`.
- **Single-file stdlib `clipper.py`:** Zero third-party pip dependencies for core clipping/rendering to keep footprint low on 8 GB RAM.
- **SQLite WAL + `heavy.lock`:** Prevents concurrent FFmpeg/Whisper runs and ensures atomic clip state transitions.
- **`crop` default over `blur`:** `crop` is fastest on i3-9100F; `blur` downscales background to quarter resolution (`W//4:H//4`) before `boxblur=6` when full-frame preservation is needed.

## 2026-12-08 — Audit & Hardening Fixes
- **`yt_dlp_cmd` cookie resolution:** Resolve `cookies_file` relative to `clipper/` root and pass `--cookies` only when the file exists.
- **`subs_cmd` `sub_lang: "auto"` handling:** Omit `--sub-langs` when `sub_lang` is `"auto"` so `yt-dlp` uses its default subtitle selection instead of searching for a literal `"auto"` language code.
- **Input & prompt hardening:** Pass `--` before URLs in `yt-dlp` calls, strip `\r` in ASS text, neutralize `</transcript` inside `<transcript>` prompt blocks, validate `--at` ISO-8601 UTC timestamps on `approve`, and guard `upload.py` against missing output files.

## 2026-12-08 — Content-Aware Framing & Multi-Mode Architecture (`framing.py`)
- **Stdlib isolation preserved:** `clipper/clipper.py` remains strictly stdlib-only and delegates composition planning to `clipper/framing.py` via subprocess.
- **Zero new heavyweight packages:** `framing.py` uses already-installed `opencv-python` (`5.0.0`, `cv2.FaceDetectorYN` with 228 KB YuNet ONNX model) + `numpy` (`2.4.6`).
- **Shared tracking + three strategies:** `standard` (dynamic face-aware crop), `podcast` (stacked 2-speaker with spatial track merging, split-seam clamping, and single-speaker fallback), and `gaming` (gameplay + face-aware PiP for embedded or separate webcams with audio-envelope sync estimation).
