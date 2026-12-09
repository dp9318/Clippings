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

## 2026-12-09 — Phase 1: Schema Migration, Caching, Rule 1 & Rule 2
- **DB migration (`clipper/schema.sql`, `clipper/clipper.py`):** Added `mode`, `aspect_ratio`, `features_json`, `scorer_version`, `reject_reason` to `clips` with idempotent `migrate_db()` `ALTER TABLE` on `db()` init; `add_pick()` persists `mode` & `aspect_ratio`.
- **Raw clip caching:** `cmd_render()` skips `fetch()` when `raw<id>.mp4` exists and is non-empty unless `--force-fetch` is passed.
- **Rule 1 (Podcast Dynamic Framing):** `sample_video_analysis()` detects HSV/gray scene cuts; `segment_podcast_scenes()` counts non-logo faces per scene with `min_scene_s` (`1.0s`) hysteresis; `plan_podcast()` emits synchronized single-timeline `overlay=0:0:enable='between(t,...)'` switching when mixed `split` and `single` scenes occur.
- **Rule 2 (Gaming `split_1_3` + Dynamic Ratio):** `plan_gaming()` defaults to `split_1_3` (top 1/3 facecam, bottom 2/3 gameplay), supports manual `gaming.webcam_box` override, and supports `9:16` (`1080x1920`), `4:5` (`1080x1350`), `1:1` (`1080x1080`) via `resolve_output_dims()` + `--aspect-ratio`.
- **Dynamic ASS safe zones:** `write_ass()` places captions at the `podcast_split` (`0.47*H`) and `gaming_split_1_3` (`0.64*H`) seams so faces and gameplay center stay unobstructed.

## 2026-12-09 — Phase 2: Signal Scanner, Rule 3 (Gaming Hooks) & Rule 4 (Podcast Shocked-Host)
- **Lightweight audio scanner (`clipper/signals.py`):** Uses FFmpeg 16 kHz mono PCM pipe + `numpy`/`scipy.ndimage` to detect `loud_spike` (`>= audio_spike_db` above 2s moving baseline) and `shock_burst` (rapid silence/low-energy-to-burst / high-ZCR onset jumps) while keeping `clipper.py` strictly stdlib-only.
- **Rules 3 & 4 prompt enrichment (`clipper/clipper.py`, `clipper/style.md`):** `build_prompt()` injects `[AUDIO_PEAK +XdB]` and `[SHOCK_BURST +XdB]` inline into transcript lines and applies Gaming hook-first (2-3s) or Podcast Shocked-Host rubrics.
- **Visual surprise scoring (`clipper/framing.py`):** `compute_visual_surprise_score()` combines YuNet 5-point landmark head-jerk velocity and lower-face pixel-diff spikes into a `0-10` scalar returned in `plan_composition()`.

## 2026-12-09 — Phase 3: Rule 5 Self-Improving Learning Loop
- **Structured rejection & feature telemetry (`clipper/clipper.py`):** `reject` accepts `--reason` and `--tag` (`bad_hook|bad_crop|boring|wrong_ratio|other`) saved to `clips.reject_reason`. `cmd_render()` persists `features_json` (`mode`, `aspect_ratio`, `audio_peak_db`, `max_delta_db`, `scene_cut_count`, `single_ratio`, `visual_surprise_score`, `duration_s`) and `scorer_version` into `clips.db`.
- **Adaptive `learn` subcommand (`cmd_learn`):** Compares `approved`/`uploaded` winners vs. `rejected` clips (`>= 3` reviewed clips required), nudges bounded parameters (`signals.audio_spike_db`, `signals.shock_weight`, `framing.min_scene_s`), bumps `scorer_version`, updates `learned_rules` in `config.json` (auto-injected into `build_prompt()`), and syncs `.recall/REJECTED_PATTERNS.md`.

## 2026-12-09 — Phase E1: EDL Timeline, Dead-Air Jump-Cuts & Viral Word Captions
- **EDL & `TimelineMapper` (`clipper/editor.py`):** Implemented `keep_segments_from_pcm()` / `build_keep_segments()`, `TimelineMapper` (`map_time`, `remap_intervals`, `remap_trajectory`, `remap_events`), and `build_concat_prefix()` (`trim`+`atrim`+`concat=n=K`) with single-slice fast-path preservation and complex-filter `loudnorm` integration in `clipper/clipper.py`.
- **Word-level persistence & alignment (`clipper/clipper.py`, `clipper/align.py`):** `save_transcript()` preserves `{"lines": ..., "words": ...}` backwards-compatibly; `align.py` provides isolated `faster-whisper` CPU `int8` alignment fallback inside `heavy_lock()`.
- **Viral ASS captions (`write_ass`):** Active-word accent highlight + `\t(0,80,\fscx112\fscy112)\t(80,160,\fscx100\fscy100)` pop animation and per-line dynamic `MarginV` (`Cap` vs `CapSeam`) across `scene_timeline`.


## 2026-12-09 — Phase E2: Zero-Lag Dynamic Camera FX & Multi-Track Audio Design
- **Named FFmpeg `sendcmd` crop targets (`clipper/framing.py`):** Pinned crop filters to unique instance names (`crop@std`, `crop@p1`, `crop@p2`, `crop@ps`, `crop@pip`) so dynamic `crop w/h/x/y` commands never collide with secondary `crop` filters (such as blurred `[gbg]` background crops) in complex graphs.
- **Signal-driven camera FX (`apply_camera_fx`):** Injects eased smoothstep punch-in zooms (`1.12x` Podcast `SHOCK_BURST`, `1.08x` Gaming) and damped micro-shake (`+/-6px`) directly into `sendcmd` trajectories clamped to crop bounds (zero CPU `zoompan` overhead).
- **Assets & audio post-processing (`clipper/assets/`, `clipper/editor.py`, `clipper/clipper.py`):** Added procedural starter SFX (`pop.wav`, `whoosh.wav`, `boom.wav` via `ensure_starter_sfx()`) and `build_audio_post_filter()` handling separate-webcam mic + gameplay mixing, `adelay` event SFX, `sidechaincompress` BGM ducking, and in-graph `loudnorm`.


## 2026-12-09 — Phase E3: Visual Finishing, Pillow Overlays & NLE FCPXML Export
- **Pillow RGBA overlay engine (`clipper/overlays.py`):** Generates transparent RGBA PNG overlays (`ovl_<id>_hook.png` 3s top Hook Card pill and `ovl_<id>_badge_*.png` synced reaction badges) returning `overlay_tracks` `{kind, path, start_s, end_s, x, y, is_video}`. Suppresses duplicate ASS `Hook` lines when a Hook Card overlay is active while preserving ASS fallback when `overlay_engine == "none"`.
- **Visual finishing (`clipper/clipper.py`, `clipper/config.json`):** Splices `eq=contrast=1.05:saturation=1.08` pre-caption color polish, composites `overlay_tracks` with `enable='between(t,s,e)'` (coordinating FFmpeg stream indices `1 + len(framing_inputs)` before `audio_post` inputs), and adds animated bottom `drawbox` progress bar (`w='iw*min(1,t/dur)'`).
- **FCPXML v1.9 escape hatch (`clipper/editor.py`, `--export-fcpxml`):** Pure `xml.etree.ElementTree` `export_fcpxml()` emits `<asset-clip>` segments from `keep_segments` and `<marker>` annotations from `[AUDIO_PEAK]` / `[SHOCK_BURST]` events.


## 2026-12-09 — Phase E4: Hybrid Remotion Motion-Graphics Bridge
- **Self-contained Remotion scaffold (`remotion/`):** Added minimal TypeScript + React workspace (`package.json`, `tsconfig.json`, `src/index.ts`, `src/Root.tsx`, and alpha-transparent compositions `HookCard.tsx`, `ReactionBadge.tsx`, `ProgressBar.tsx`) driven by `edit_plan.json` `inputProps`, plus opt-in installer `scripts/setup_remotion.ps1` (Chromium/npm dependencies isolated from core pipeline).
- **Python bridge & strict fallback (`clipper/remotion_bridge.py`, `clipper/overlays.py`, `clipper/clipper.py`):** `build_remotion_overlays()` renders only short alpha-transparent `.webm` (`--codec=vp9 --pixel-format=yuva420p`) clips when `remotion/node_modules` and `npx` are present, returning the shared `overlay_tracks` contract for FFmpeg `overlay=enable='between(t,s,e)'`; when Remotion is uninstalled or fails, automatically falls back to `pillow` overlays with zero render crashes.


## 2026-12-09 — VP9 Alpha Decoding & Timing Fix (`clipper/clipper.py`, `clipper/remotion_bridge.py`)
- **Explicit `libvpx-vp9` input decoding (`build_overlay_inputs_and_filters`):** Emits `-c:v libvpx-vp9` immediately before any `.webm` overlay `-i` argument (and never before `.png` Pillow overlays) so FFmpeg preserves `yuva420p` alpha instead of falling back to the native `vp9` decoder (which strips alpha).
- **Mid-clip `.webm` timestamp alignment:** Emits `[{idx}:v]format=yuva420p,setpts=PTS-STARTPTS+{start_s}/TB[ov{i}]` paired with `overlay=x={x}:y={y}:enable='between(t,{start_s},{end_s})':eof_action=pass:shortest=0` while leaving static `.png` fast paths unchanged.
- **Remotion CLI capture args (`remotion_bridge.py`):** Passes `--image-format=png` alongside `--codec=vp9 --pixel-format=yuva420p` in `build_remotion_render_cmd()` so Chromium captures alpha frames cleanly.


## 2026-12-09 — Podcast Background Prop Rejection & Alternating Cut Snapping (`clipper/framing.py`)
- Updated `_is_static_corner_avatar()` to filter out tiny low-confidence background faces/statues (`median_area < 0.14 * max_area and mean_score < 0.80`) so solo-camera podcast shots never split onto studio props.
- Added `cut_times` snap support to `compute_crop_trajectory()` and alternating single-speaker shot selection in `plan_podcast()` so alternating host/guest close-ups snap cleanly on camera cuts without slow panning.


## 2026-12-09 — Podcast Framing Overhaul & Self-Learning Sentence-End Snapping
- **Temporal Liveness + Size Filter (`clipper/framing.py`, `clipper/config.json`):** Added `mean_activity`, `landmark_jitter`, and `is_live_speaker_track()` combining YuNet landmark micro-jitter, expanded eye/mouth internal MAD (`0.22..0.92` face height), and `podcast.min_face_area_ratio` (`0.008`) to reject static PiP photos, thumbnails, and posters while lowering `podcast.yunet_score_threshold` (`0.55`) and carrying anchors across temporary side-profile dropouts within continuous camera shots.
- **Locked Wider Podcast Framing (`podcast.lock_frame: true`, `podcast.wide_frame_scale: 1.35`):** Replaced continuous face-following `sendcmd` panning in `plan_podcast()` with `compute_locked_scene_crop()` producing one locked wide crop window per speaker per scene segment (cut-only updates), keeping `lock_frame: false` as opt-in legacy smooth tracking.
- **Sentence-Complete Endings & Rule 5 (`clipper/editor.py`, `clipper/clipper.py`):** Added `snap_clip_end()` / `analyze_clip_ending()` snapping within `[-0.5s, +end_snap_max_s]` to terminal punctuation (`.`, `?`, `!`, `।`) or `>= end_pause_s` pauses + `end_pad_s`, extended `fetch()` tail padding, logged `ends_with_punctuation` & `end_pause_gap_s` in `features_json`, added `bad_ending` rejection tag, and updated `cmd_learn()` to nudge bounded `end_snap_max_s` / `end_pad_s` and emit a complete-sentence directive.


## 2026-12-09 — Adaptive Black-Bar Letterbox Framing (`5:4`, `4:3`, `2:1`)
- **Config & CLI (`clipper/config.json`, `clipper/clipper.py`):** Added `podcast.letterbox_enabled` (`true`), `letterbox_ratios` (`["5:4", "4:3", "2:1"]`), `letterbox_color` (`"black"`), `letterbox_single_trigger_width_ratio` (`0.42`), and `content_ratio` (`"auto"`), plus `--content-ratio` (`auto|full|5:4|4:3|2:1`) on `clipper.py render`.
- **Scene Classifier & Locked Crop (`clipper/framing.py`):** Added `choose_letterbox_ratio()` and `compute_letterbox_crop()` triggering `5:4`/`4:3`/`2:1` solid black-bar letterboxing for 3+ speakers, horizontally overlapping 2-speaker shots, or wide single-person shots (or when explicitly forced). Emits fast single-branch `crop,scale,pad=...:color=black` for uniform clips and `overlay=0:0:enable='between(t,...)'` for mixed-scene clips (`letterbox:*` <-> `split` <-> `single`).
- **Smart Black-Bar Captions & Telemetry (`clipper/clipper.py`):** Added `CapLetterbox` ASS style positioned inside the bottom black bar `(H - content_h) // 2` so captions stay off speakers, and logged `content_ratio` and `letterbox_ratios_used` into `features_json`.