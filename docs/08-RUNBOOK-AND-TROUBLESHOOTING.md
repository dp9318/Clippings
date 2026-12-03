# 08 -- Operator Runbook & Troubleshooting

## 1. Common Failure Modes & Exact Fixes

| Symptom / Message | Root Cause | Resolution |
| :--- | :--- | :--- |
| `Another heavy job is running. Try again when it finishes.` | `heavy.lock` is held by an active `render` or `transcribe` process. | Wait for the current job to finish. Do not force-kill FFmpeg unless hung; Windows automatically releases `msvcrt.locking` if Python exits. |
| `No subtitles. Download audio and use 'transcribe' instead.` | The video has no manual or auto-generated YouTube captions in `sub_lang`. | Download audio (`yt-dlp -x --audio-format m4a -o work\src<id>\audio.m4a <URL>`), register with `add-file`, and run `transcribe`. |
| `Check YouTube Studio for clips [X]: an earlier upload ended without a result.` | Network dropped or script exited while `status='uploading'`. | Open **YouTube Studio -> Content**. If the video uploaded, run `python clipper.py resolve <X> --youtube-id <ID>`. If not, run `python clipper.py resolve <X> --retry`. |
| `clip <id>: file changed since render, skipped` | The `.mp4` file was modified after `render` computed its `sha256`. | Register the updated file explicitly via `python clipper.py replace <id> <path>`, then re-approve. |
| `Low disk space, stopping.` | Free space on the drive dropped below `min_free_gb` (`10 GB`). | Archive/delete old `work\src<id>\raw*.mp4` or finished live `.ts` segments after clips are uploaded. |
| `yt-dlp` fails to extract YouTube formats | Missing JS runtime or outdated `yt-dlp`. | Verify `deno --version` works and run `winget upgrade yt-dlp.yt-dlp`. |
| Windows feels sluggish during `render` | `frame_mode` set to `"blur"` or other heavy apps open alongside FFmpeg. | Keep `"frame_mode": "crop"` and `"threads": 3` in `clipper/config.json`, and close unused browser tabs during rendering. |

## 2. Safe Disk Cleanup Checklist
Once clips for a source have `status='uploaded'` in `python clipper.py status`:
1. Delete `clipper/work/src<id>/raw*.mp4` (temporary trimmed downloads).
2. Delete `clipper/work/src<id>/live/*.ts` (large live transport stream segments).
3. Keep `clips.db` and `.recall/` permanently so overlap deduplication and upload history stay intact.