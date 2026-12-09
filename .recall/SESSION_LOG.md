

### VP9 Alpha Decoding & Timing Fix Verified (2026-12-09)
- Verified `libvpx-vp9` decoder present in FFmpeg (`ffmpeg -hide_banner -decoders`).
- Extracted `build_overlay_inputs_and_filters()` in `clipper/clipper.py` (`-c:v libvpx-vp9` before `.webm` inputs only; `format=yuva420p,setpts=PTS-STARTPTS+{st}/TB` and `eof_action=pass:shortest=0`), updated `clipper/remotion_bridge.py` (`--image-format=png`), and added `test_vp9_alpha_overlay_composite()` in `clipper/test_editor.py`.
- Verified sequentially: `test_editor.py` (`ALL EDITOR TESTS PASSED`, incl. pixel-verified 0.5s `yuva420p` `.webm` over green video at `t=0.5s`) and `test_clipper.py` (`ALL CHECKS PASSED`).



### VOD Pipeline Run — Source 3 (`MNCHAAupzBo`, GOD KA PROOF) (2026-12-09)
- Registered `source 3` (`GOD KA PROOF - Quantum Science Explained In Hindi | Time Travel, AI & Reality | Sufiyan A On TRS`).
- Downloaded `subs.hi-orig.json3` (`hi-orig`; `en` auto-subs returned HTTP 429) and normalized `work/src3/transcript.json` (4505 caption lines + word spans).
- Generated `prompt1.txt`..`prompt3.txt`, loaded 13 podcast picks (`clip 13`..`clip 25`), visually inspected `clip13` / `clip19` frames, patched background prop filtering + cut snapping in `clipper/framing.py` (verified via `test_modes.py`), and rendered all 13 clips with `h264_nvenc`.
- Saved copies of all 13 rendered MP4s into `clipper/work/GOD KA PROOF/`. Awaiting human review before `approve` / `upload.py`.


### Podcast Framing Overhaul & Sentence-End Snapping Verified (2026-12-09)
- Implemented temporal liveness filtering + size filtering + side-profile carry-over + locked wide podcast framing (`podcast.lock_frame=true`, `wide_frame_scale=1.35`) in `clipper/framing.py` & `clipper/config.json`.
- Implemented `snap_clip_end()` / `analyze_clip_ending()` in `clipper/editor.py`, wired `plan_edit()` / `render()` / `fetch()` tail padding / `features_json` (`ends_with_punctuation`, `end_pause_gap_s`) / `reject --tag bad_ending` / `cmd_learn()` in `clipper/clipper.py`.
- Added unit tests in `clipper/test_modes.py`, `clipper/test_editor.py`, and `clipper/test_clipper.py`.
- Verified sequentially (100% pass): `test_modes.py` (`ALL MODE TESTS PASSED`), `test_editor.py` (`ALL EDITOR TESTS PASSED`), `test_clipper.py` (`ALL CHECKS PASSED`), `test_signals.py` (`ALL SIGNAL TESTS PASSED`).



### Adaptive Black-Bar Letterbox Framing Verified (2026-12-09)
- Added `choose_letterbox_ratio()` and `compute_letterbox_crop()` (`5:4`, `4:3`, `2:1` with `pad=...:color=black`) in `clipper/framing.py`, supporting uniform fast-path and mixed-scene `overlay=0:0:enable='between(t,...)'` switching in `plan_podcast()` / `plan_standard()`.
- Added `podcast` letterbox config keys (`clipper/config.json`), `--content-ratio` CLI flag, `CapLetterbox` ASS style in the bottom black bar, and `content_ratio` + `letterbox_ratios_used` telemetry in `clipper/clipper.py`.
- Added unit and pixel-level FFmpeg black-bar verification tests in `clipper/test_modes.py` (`test_adaptive_letterbox_and_black_bars`) and `clipper/test_editor.py` (`test_letterbox_ass_styles`).
- Verified sequentially (100% pass): `test_modes.py` (`ALL MODE TESTS PASSED`), `test_editor.py` (`ALL EDITOR TESTS PASSED`), `test_clipper.py` (`ALL CHECKS PASSED`), `test_signals.py` (`ALL SIGNAL TESTS PASSED`).