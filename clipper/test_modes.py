"""End-to-end and unit validation for Standard, Podcast, and Gaming modes."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import clipper as c
import framing as f

CFG = json.loads((Path(__file__).resolve().parent / "config.json").read_text(encoding="utf-8"))


def probe(mp4: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height,sample_aspect_ratio:format=duration",
         "-of", "json", str(mp4)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def make_video(path: Path, dur: float = 4.0, w: int = 1280, h: int = 720, beep_at: float | None = None):
    if beep_at is not None:
        # Short 0.25s tone burst at beep_at seconds for audio sync testing
        afilter = f"aevalsrc='if(between(t,{beep_at},{beep_at+0.25}),sin(2*PI*880*t),0)':s=48000:d={dur}"
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r=30:d={dur}",
               "-f", "lavfi", "-i", afilter, "-c:v", "libx264", "-preset", "ultrafast",
               "-c:a", "aac", "-shortest", str(path)]
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r=30:d={dur}",
               "-f", "lavfi", "-i", f"sine=d={dur}", "-c:v", "libx264", "-preset", "ultrafast",
               "-c:a", "aac", "-shortest", str(path)]
    subprocess.run(cmd, check=True)


def check_output_mp4(mp4: Path, expected_dur: float):
    m = probe(mp4)
    v = next(s for s in m["streams"] if s["codec_type"] == "video")
    a = next(s for s in m["streams"] if s["codec_type"] == "audio")
    assert (v["width"], v["height"]) == (720, 1280), f"bad size: {v}"
    assert v.get("sample_aspect_ratio") in ("1:1", None), f"bad SAR: {v}"
    assert a["codec_type"] == "audio"
    dur = float(m["format"]["duration"])
    assert abs(dur - expected_dur) < 0.35, f"bad duration {dur} vs {expected_dur}"


def test_standard_trajectories_and_render(tmp: Path):
    fcfg = CFG["framing"]
    # 1. One face
    tr1 = f.FaceTrack(1, [f.FaceObs(t=i * 0.25, x=200, y=150, w=120, h=160, score=0.9) for i in range(16)])
    cw, ch, traj = f.compute_crop_trajectory(tr1, 4.0, 1280, 720, 720, 1280, fcfg)
    assert abs((cw / ch) - (720 / 1280)) < 0.01 and 500 <= ch <= 720
    assert all(0 <= x <= 1280 - cw and 0 <= y <= 720 - ch for _, x, y in traj)

    # 2. Moving face + smoothing (no sudden single-step jumps)
    tr_move = f.FaceTrack(2, [
        f.FaceObs(t=i * 0.25, x=150 + i * 50, y=160, w=120, h=160, score=0.9) for i in range(16)
    ])
    cw_m, ch_m, traj_m = f.compute_crop_trajectory(tr_move, 4.0, 1280, 720, 720, 1280, fcfg)
    assert traj_m[-1][1] > traj_m[0][1]
    max_step = max(abs(b[1] - a[1]) for a, b in zip(traj_m, traj_m[1:]))
    assert max_step <= 1280 * fcfg["max_pan_frac_per_s"] * 0.25 + 1.0

    # 3. Face near right/bottom frame boundary (must clamp cleanly, never out of bounds)
    tr_edge = f.FaceTrack(3, [f.FaceObs(t=i * 0.25, x=1140, y=540, w=120, h=160, score=0.9) for i in range(16)])
    cw_e, ch_e, traj_e = f.compute_crop_trajectory(tr_edge, 4.0, 1280, 720, 720, 1280, fcfg)
    assert all(0 <= x <= 1280 - cw_e and 0 <= y <= 720 - ch_e for _, x, y in traj_e)

    # 4. Temporary detection failure (gap from t=1.0 to t=2.25) -> interpolated smoothly
    obs_gap = [
        f.FaceObs(t=0.0, x=200, y=150, w=120, h=160, score=0.9),
        f.FaceObs(t=0.5, x=220, y=150, w=120, h=160, score=0.9),
        f.FaceObs(t=2.5, x=600, y=150, w=120, h=160, score=0.9),
        f.FaceObs(t=3.5, x=620, y=150, w=120, h=160, score=0.9),
    ]
    tracks = f.track_faces([[o] for o in obs_gap], 1280, 720, max_gap_s=2.5, min_hits=2)
    assert len(tracks) == 1
    _, _, traj_g = f.compute_crop_trajectory(tracks[0], 4.0, 1280, 720, 720, 1280, fcfg)
    assert len(traj_g) >= 10

    # Render actual Standard MP4 with subtitles
    vid = tmp / "std.mp4"
    make_video(vid, 4.0)
    plan = f.plan_standard(
        vid, 0.0, 4.0, tmp, 10, CFG, "cap10.ass",
        samples=(1280, 720, 30.0, [[o] for o in tr_move.obs]),
    )
    assert plan["mode_used"] == "standard"
    c.write_ass(tmp / "cap10.ass", [[0.2, 3.5, "Standard mode subtitle check"]], 0.0, 4.0, "Standard Hook")
    out = tmp / "out_std.mp4"
    c.run([
        "ffmpeg", "-y", "-v", "error", "-i", vid, "-t", "4.0",
        "-filter_complex", plan["filter_complex"], "-map", "[v]", "-map", "0:a:0?",
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000",
        *c.video_encode_args(), "-c:a", "aac", str(out),
    ], cwd=tmp)
    check_output_mp4(out, 4.0)


def test_podcast_modes_and_render(tmp: Path):
    vid = tmp / "pod.mp4"
    make_video(vid, 4.0)

    # 1. Two speakers moving + one temporarily disappearing
    samples_2 = []
    for i in range(16):
        t = i * 0.25
        frame_obs = [f.FaceObs(t=t, x=220 + i * 3, y=140, w=140, h=180, score=0.92, activity=2.5)]
        if not (4 <= i <= 7):  # Speaker 2 temporarily occluded for 1.0s
            frame_obs.append(f.FaceObs(t=t, x=880 - i * 3, y=150, w=140, h=180, score=0.91, activity=1.8))
        samples_2.append(frame_obs)

    plan_2 = f.plan_podcast(
        vid, 0.0, 4.0, tmp, 20, CFG, "cap20.ass", samples=(1280, 720, 30.0, samples_2)
    )
    assert plan_2["mode_used"] == "podcast_stacked"
    assert plan_2["split_heights"] == [640, 640]
    c.write_ass(tmp / "cap20.ass", [[0.2, 3.5, "Two speaker podcast test"]], 0.0, 4.0, "Podcast Hook")
    out_2 = tmp / "out_pod2.mp4"
    c.run([
        "ffmpeg", "-y", "-v", "error", "-i", vid, "-t", "4.0",
        "-filter_complex", plan_2["filter_complex"], "-map", "[v]", "-map", "0:a:0?",
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000",
        *c.video_encode_args(), "-c:a", "aac", str(out_2),
    ], cwd=tmp)
    check_output_mp4(out_2, 4.0)

    # 2. Single-speaker fallback -> full-frame standard composition
    samples_1 = [[f.FaceObs(t=i * 0.25, x=540, y=150, w=140, h=180, score=0.92)] for i in range(16)]
    plan_1 = f.plan_podcast(
        vid, 0.0, 4.0, tmp, 21, CFG, "cap21.ass", samples=(1280, 720, 30.0, samples_1)
    )
    assert plan_1["mode_used"] == "podcast_single_fallback"

    # 3. >2 co-occurring speakers -> active-speaker ranking + limitation note
    samples_3 = [
        [
            f.FaceObs(t=i * 0.25, x=140, y=150, w=110, h=140, score=0.9, activity=4.0),
            f.FaceObs(t=i * 0.25, x=560, y=150, w=110, h=140, score=0.9, activity=0.2),
            f.FaceObs(t=i * 0.25, x=980, y=150, w=110, h=140, score=0.9, activity=3.8),
        ]
        for i in range(16)
    ]
    plan_3 = f.plan_podcast(
        vid, 0.0, 4.0, tmp, 22, CFG, "cap22.ass", samples=(1280, 720, 30.0, samples_3)
    )
    assert plan_3["mode_used"] == "podcast_stacked"
    assert any("no multi-mic audio diarization" in n for n in plan_3["notes"])


def test_gaming_modes_sync_and_render(tmp: Path):
    gp = tmp / "gameplay.mp4"
    wb = tmp / "webcam.mp4"
    # Gameplay beep at t=1.2s, webcam beep at t=1.7s -> webcam lags gameplay by -0.5s (or +0.5s)
    make_video(gp, 4.0, beep_at=1.2)
    make_video(wb, 4.0, w=640, h=480, beep_at=1.7)

    lag = f.estimate_audio_sync_offset(gp, 0.0, wb, duration_s=3.5)
    assert abs(lag - (-0.5)) <= 0.15, f"unexpected estimated sync lag: {lag}"

    # Render separate webcam with custom PiP position/size + auto sync + rounded border + subtitles
    gcfg = json.loads(json.dumps(CFG))
    gcfg["content_mode"] = "gaming"
    gcfg["gaming"]["webcam_source"] = str(wb)
    gcfg["gaming"]["sync_offset_s"] = "auto"
    gcfg["gaming"]["pip_position"] = "bottom-left"
    gcfg["gaming"]["pip_size"] = 0.35

    plan = f.plan_gaming(gp, 0.0, 4.0, tmp, 30, gcfg, "cap30.ass")
    assert plan["mode_used"] == "gaming_separate_webcam"
    assert plan["pip_rect"][0] == 24  # bottom-left x = margin
    c.write_ass(tmp / "cap30.ass", [[0.2, 3.5, "Gaming PiP sync check"]], 0.0, 4.0, "Gaming Hook")
    extra = [arg for inp in plan["extra_inputs"] for arg in inp]
    out_g = tmp / "out_gaming.mp4"
    c.run([
        "ffmpeg", "-y", "-v", "error", "-i", gp, *extra, "-t", "4.0",
        "-filter_complex", plan["filter_complex"], "-map", "[v]", "-map", "0:a:0?",
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000",
        *c.video_encode_args(), "-c:a", "aac", str(out_g),
    ], cwd=tmp)
    check_output_mp4(out_g, 4.0)

    # Also validate CLI static fallback mode still works
    gcfg_emb = json.loads(json.dumps(CFG))
    gcfg_emb["content_mode"] = "gaming"
    gcfg_emb["gaming"]["pip_position"] = "top-left"
    gcfg_emb["gaming"]["pip_size"] = 0.25
    plan_emb = f.plan_gaming(gp, 0.0, 4.0, tmp, 31, gcfg_emb, "cap31.ass")
    assert plan_emb["mode_requested"] == "gaming"


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        test_standard_trajectories_and_render(tmp)
        test_podcast_modes_and_render(tmp)
        test_gaming_modes_sync_and_render(tmp)
        print("ALL MODE TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
