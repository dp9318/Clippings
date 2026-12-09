#!/usr/bin/env python3
"""Lightweight audio signal scanner (16 kHz mono PCM via FFmpeg + NumPy/SciPy)."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.ndimage import uniform_filter1d


def analyze_pcm(
    pcm: np.ndarray,
    sample_rate: int = 16000,
    config: Optional[dict] = None,
    offset_s: float = 0.0,
) -> dict:
    """Detect loud_spike and shock_burst events from a 1-D int16/float PCM array."""
    cfg = (config or {}).get("signals", config or {})
    spike_db = float(cfg.get("audio_spike_db", 10.0))
    shock_jump_db = float(cfg.get("shock_jump_db", 12.0))
    min_active_db = float(cfg.get("min_active_db", -45.0))
    cooldown_s = float(cfg.get("cooldown_s", 2.0))

    arr = np.asarray(pcm, dtype=np.float32)
    if arr.size == 0:
        return {"events": [], "summary": {"audio_peak_db": -96.0, "max_delta_db": 0.0, "loud_spike_count": 0, "shock_burst_count": 0}}
    if np.max(np.abs(arr)) > 1.5:
        arr = arr / 32768.0

    hop = max(160, int(round(sample_rate * 0.1)))  # 100ms windows (10 Hz)
    n_win = arr.size // hop
    if n_win < 3:
        peak_db = float(20.0 * np.log10(max(1e-6, float(np.sqrt(np.mean(arr ** 2))))))
        return {"events": [], "summary": {"audio_peak_db": round(peak_db, 2), "max_delta_db": 0.0, "loud_spike_count": 0, "shock_burst_count": 0}}

    frames = arr[: n_win * hop].reshape(n_win, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    # Zero-crossing rate per 100ms window
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    # 2.0s moving baseline (20 windows), shifted slightly so current peak doesn't mask itself
    base = uniform_filter1d(db, size=min(20, n_win), mode="nearest")
    # Pre-window baseline (up to 2s before)
    pre_base = np.empty_like(db)
    for i in range(n_win):
        lo = max(0, i - 20)
        hi = max(1, i - 1)
        pre_base[i] = float(np.median(db[lo:hi])) if hi > lo else float(base[i])

    raw_events: list[dict] = []
    for i in range(1, n_win):
        if db[i] < min_active_db:
            continue
        delta_db = float(db[i] - pre_base[i])
        short_pre = float(np.min(db[max(0, i - 5):i]))
        onset_jump = float(db[i] - short_pre)
        zcr_boost = float(zcr[i] - np.median(zcr[max(0, i - 10):i])) if i >= 2 else 0.0

        t_ev = round(offset_s + i * (hop / float(sample_rate)), 2)
        if delta_db >= spike_db:
            raw_events.append({
                "t": t_ev,
                "peak_db": round(float(db[i]), 2),
                "delta_db": round(delta_db, 2),
                "kind": "loud_spike",
            })
        elif onset_jump >= shock_jump_db or (delta_db >= spike_db * 0.75 and zcr_boost >= 0.05):
            raw_events.append({
                "t": t_ev,
                "peak_db": round(float(db[i]), 2),
                "delta_db": round(max(delta_db, onset_jump), 2),
                "kind": "shock_burst",
            })

    # Cooldown deduplication keeping strongest event per window
    events: list[dict] = []
    for ev in raw_events:
        if events and (ev["t"] - events[-1]["t"]) < cooldown_s and ev["kind"] == events[-1]["kind"]:
            if ev["delta_db"] > events[-1]["delta_db"]:
                events[-1] = ev
        else:
            events.append(ev)

    max_delta = max([e["delta_db"] for e in events], default=round(float(np.max(db - pre_base)), 2))
    return {
        "events": events,
        "summary": {
            "audio_peak_db": round(float(np.max(db)), 2),
            "max_delta_db": round(float(max_delta), 2),
            "loud_spike_count": sum(1 for e in events if e["kind"] == "loud_spike"),
            "shock_burst_count": sum(1 for e in events if e["kind"] == "shock_burst"),
        },
    }


def scan_audio_signals(
    media_path: Path | str,
    config: Optional[dict] = None,
    offset_s: float = 0.0,
    duration_s: Optional[float] = None,
) -> dict:
    """Decode media audio via FFmpeg 16 kHz mono PCM pipe and scan for spikes/bursts."""
    cmd = ["ffmpeg", "-v", "error"]
    if offset_s > 0:
        cmd += ["-ss", f"{offset_s:.3f}"]
    cmd += ["-i", str(media_path)]
    if duration_s is not None and duration_s > 0:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return {"events": [], "summary": {"audio_peak_db": -96.0, "max_delta_db": 0.0, "loud_spike_count": 0, "shock_burst_count": 0}}
    pcm = np.frombuffer(res.stdout, dtype=np.int16)
    return analyze_pcm(pcm, sample_rate=16000, config=config, offset_s=offset_s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--out", help="Optional output JSON file")
    a = ap.parse_args()
    res = scan_audio_signals(Path(a.input).resolve(), json.loads(a.config), a.offset, a.duration)
    txt = json.dumps(res, indent=2)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    else:
        print(txt)


if __name__ == "__main__":
    main()
