"""Unit tests for Phase 2 signal scanner, prompt marker injection, and visual surprise scoring."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import clipper as c
import framing as f
import signals as s


def test_pcm_loud_spike_and_shock_burst():
    sr = 16000
    t = np.linspace(0, 6.0, 6 * sr, endpoint=False, dtype=np.float32)
    # Quiet ambient baseline (~ -32 dB)
    rng = np.random.default_rng(42)
    pcm = 0.025 * np.sin(2 * np.pi * 220 * t) + 0.004 * rng.standard_normal(t.size)
    # Inject loud spike at t=2.5..2.9s (+18 dB jump)
    mask_loud = (t >= 2.5) & (t < 2.9)
    pcm[mask_loud] = 0.45 * np.sin(2 * np.pi * 440 * t[mask_loud])
    # Inject abrupt high-ZCR burst from near-silence at t=4.2..4.6s -> t=4.6..4.9s
    pcm[(t >= 4.0) & (t < 4.5)] *= 0.1
    mask_shock = (t >= 4.5) & (t < 4.8)
    pcm[mask_shock] = 0.18 * rng.standard_normal(np.sum(mask_shock))

    res = s.analyze_pcm((pcm * 32767).astype(np.int16), sample_rate=sr)
    kinds = {e["kind"] for e in res["events"]}
    assert "loud_spike" in kinds, f"expected loud_spike in {res}"
    assert "shock_burst" in kinds, f"expected shock_burst in {res}"
    assert res["summary"]["loud_spike_count"] >= 1
    assert res["summary"]["shock_burst_count"] >= 1

    # Silence check
    quiet = s.analyze_pcm(np.zeros(sr * 2, dtype=np.int16), sample_rate=sr)
    assert quiet["events"] == [] and quiet["summary"]["loud_spike_count"] == 0


def test_ffmpeg_scan_and_prompt_markers(tmp: Path):
    wav = tmp / "burst.wav"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", "aevalsrc='0.02*sin(2*PI*200*t)+if(between(t,2.0,2.4),0.5*sin(2*PI*880*t),0)':s=16000:d=4",
        str(wav),
    ], check=True)
    res = s.scan_audio_signals(wav)
    assert res["summary"]["loud_spike_count"] >= 1
    ev = res["events"]

    # Prompt injection for gaming and podcast modes
    orig_db = c.DB
    c.DB = tmp / "sig.db"
    try:
        with c.db() as con:
            con.execute("INSERT INTO sources(key,url,kind) VALUES('sig:1','x','vod')")
            lines = [[0.5, 1.5, "quiet setup"], [1.8, 2.8, "huge clutch scream!"]]
            p_game = c.build_prompt(
                con, 1, lines, mode="gaming",
                signal_events=[{"t": 2.1, "delta_db": 15.2, "kind": "loud_spike"}],
            )
            assert "[AUDIO_PEAK +15.2dB]" in p_game
            assert "first 2-3 seconds" in p_game

            p_pod = c.build_prompt(
                con, 1, lines, mode="podcast",
                signal_events=[{"t": 2.1, "delta_db": 13.0, "kind": "shock_burst"}],
            )
            assert "[SHOCK_BURST +13.0dB]" in p_pod
            assert "Shocked-Host Rubric" in p_pod
    finally:
        c.DB = orig_db


def test_visual_surprise_score():
    calm = [f.FaceTrack(1, [
        f.FaceObs(t=i * 0.25, x=400, y=150, w=120, h=160, score=0.9, activity=1.0)
        for i in range(8)
    ])]
    shocked = [f.FaceTrack(1, [
        f.FaceObs(
            t=i * 0.25, x=400 + (80 if i == 4 else 0), y=150 - (50 if i == 4 else 0),
            w=120, h=160, score=0.95, activity=(28.0 if i == 4 else 1.5),
        )
        for i in range(8)
    ])]
    s_calm = f.compute_visual_surprise_score(calm)
    s_shock = f.compute_visual_surprise_score(shocked)
    assert s_calm < 1.0 and s_shock > s_calm + 3.0


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        test_pcm_loud_spike_and_shock_burst()
        test_ffmpeg_scan_and_prompt_markers(tmp)
        test_visual_surprise_score()
        print("ALL SIGNAL TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
