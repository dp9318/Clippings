#!/usr/bin/env python3
"""Isolated faster-whisper CPU word-level timestamp aligner for short clip slices."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def align_clip_words(
    media_path: Path | str,
    offset_s: float,
    duration_s: float,
    clip_start_abs_s: float,
    out_dir: Path | str,
    lang: str = "auto",
    model_size: str = "tiny",
) -> list[list]:
    """Extract clip slice WAV, run faster-whisper CPU int8 word alignment, return [[s, e, word], ...]."""
    out_d = Path(out_dir)
    wav = out_d / "_align_slice.wav"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, offset_s):.3f}", "-i", str(media_path),
        "-t", f"{duration_s:.3f}", "-vn", "-ac", "1", "-ar", "16000", str(wav),
    ]
    subprocess.run(cmd, check=True)
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        kw = {"word_timestamps": True}
        if lang and lang != "auto":
            kw["language"] = lang.split("-")[0]
        segments, _ = model.transcribe(str(wav), **kw)
        words: list[list] = []
        for seg in segments:
            for w in (seg.words or []):
                txt = (w.word or "").strip()
                if txt:
                    words.append([
                        round(clip_start_abs_s + float(w.start), 3),
                        round(clip_start_abs_s + float(w.end), 3),
                        txt,
                    ])
        return words
    finally:
        wav.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--offset", type=float, required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--clip-start", type=float, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lang", default="auto")
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    words = align_clip_words(
        Path(a.input).resolve(), a.offset, a.duration, a.clip_start,
        Path(a.out_dir).resolve(), lang=a.lang, model_size=a.model,
    )
    Path(a.out).write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
