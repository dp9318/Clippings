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


def check_output_mp4(mp4: Path, expected_dur: float, expected_size: tuple[int, int] = (720, 1280)):
    m = probe(mp4)
    v = next(s for s in m["streams"] if s["codec_type"] == "video")
    a = next(s for s in m["streams"] if s["codec_type"] == "audio")
    assert (v["width"], v["height"]) == expected_size, f"bad size: {v} vs {expected_size}"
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

    # 3. >2 co-occurring speakers -> active-speaker ranking + limitation note (when letterbox disabled)
    samples_3 = [
        [
            f.FaceObs(t=i * 0.25, x=140, y=150, w=110, h=140, score=0.9, activity=4.0),
            f.FaceObs(t=i * 0.25, x=560, y=150, w=110, h=140, score=0.9, activity=0.2),
            f.FaceObs(t=i * 0.25, x=980, y=150, w=110, h=140, score=0.9, activity=3.8),
        ]
        for i in range(16)
    ]
    cfg_no_lb = json.loads(json.dumps(CFG))
    cfg_no_lb["podcast"]["letterbox_enabled"] = False
    plan_3 = f.plan_podcast(
        vid, 0.0, 4.0, tmp, 22, cfg_no_lb, "cap22.ass", samples=(1280, 720, 30.0, samples_3)
    )
    assert plan_3["mode_used"] == "podcast_stacked"
    assert any("no multi-mic audio diarization" in n for n in plan_3["notes"])

    # 4. Multi-scene dynamic switching (split -> single -> short 0.5s blip absorbed -> split)
    vid_dyn = tmp / "pod_dyn.mp4"
    make_video(vid_dyn, 6.0)
    samples_dyn = []
    for i in range(24):  # 6.0s at 4 fps
        t = i * 0.25
        if i < 8 or i >= 16:
            # 2 speakers, with a brief 0.5s single-frame detector dropout at i=18..19
            obs = [f.FaceObs(t=t, x=240, y=140, w=140, h=180, score=0.92)]
            if i not in (18, 19):
                obs.append(f.FaceObs(t=t, x=880, y=150, w=140, h=180, score=0.91))
            samples_dyn.append(obs)
        else:
            # Cut to 1 speaker for 2.0s (i=8..15)
            samples_dyn.append([f.FaceObs(t=t, x=560, y=150, w=150, h=190, score=0.93)])
    plan_dyn = f.plan_podcast(
        vid_dyn, 0.0, 6.0, tmp, 23, CFG, "cap23.ass", samples=(1280, 720, 30.0, samples_dyn, [8, 16])
    )
    assert plan_dyn["mode_used"] == "podcast_dynamic"
    assert len(plan_dyn["scenes"]) == 3  # split -> single -> split (hysteresis absorbed i=18..19)
    c.write_ass(tmp / "cap23.ass", [[0.2, 5.5, "Dynamic podcast scene switch"]], 0.0, 6.0, "Dynamic Pod")
    out_dyn = tmp / "out_pod_dyn.mp4"
    c.run([
        "ffmpeg", "-y", "-v", "error", "-i", vid_dyn, "-t", "6.0",
        "-filter_complex", plan_dyn["filter_complex"], "-map", "[v]", "-map", "0:a:0?",
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000",
        *c.video_encode_args(), "-c:a", "aac", str(out_dyn),
    ], cwd=tmp)
    check_output_mp4(out_dyn, 6.0)

    # 5. Liveness filter rejects static PiP photo (has landmarks, zero activity/jitter) while keeping live speaker
    samples_pip_photo = []
    for i in range(16):
        t = i * 0.25
        live_ob = f.FaceObs(
            t=t, x=280 + (i % 3) * 3, y=140, w=140, h=180, score=0.92,
            nose_x=350 + (i % 4) * 2.0, eye_mid_x=348 + (i % 3) * 1.5, eye_y=200 + (i % 2) * 1.5, mouth_y=275.0,
            activity=4.2,
        )
        photo_ob = f.FaceObs(
            t=t, x=900, y=160, w=120, h=150, score=0.90,
            nose_x=960.0, eye_mid_x=960.0, eye_y=210.0, mouth_y=270.0,
            activity=0.05,
        )
        samples_pip_photo.append([live_ob, photo_ob])
    plan_photo = f.plan_podcast(
        vid, 0.0, 4.0, tmp, 24, CFG, "cap24.ass", samples=(1280, 720, 30.0, samples_pip_photo)
    )
    assert plan_photo["mode_used"] == "podcast_single_fallback", f"static PiP should be rejected: {plan_photo}"
    assert plan_photo["faces_tracked"] == 1
    assert plan_photo["locked_frame"] is True

    # 6. podcast.lock_frame=true emits locked wider crop per scene with zero mid-scene sendcmd pan drift
    cmd_std_lines = [ln for ln in (tmp / "cmd_24_std.txt").read_text(encoding="ascii").splitlines() if ln.strip()]
    assert len(cmd_std_lines) == 1, f"expected 1 locked crop command (no pan drift), got {cmd_std_lines}"

    samples_pan = [
        [
            f.FaceObs(t=i * 0.25, x=100 + i * 14, y=140, w=95, h=120, score=0.92, activity=3.0),
            f.FaceObs(t=i * 0.25, x=900, y=150, w=95, h=120, score=0.91, activity=2.5),
        ]
        for i in range(16)
    ]
    w_cfg = json.loads(json.dumps(CFG))
    w_cfg["podcast"]["lock_frame"] = True
    w_cfg["podcast"]["wide_frame_scale"] = 1.4
    u_cfg = json.loads(json.dumps(CFG))
    u_cfg["podcast"]["lock_frame"] = False
    plan_locked = f.plan_podcast(
        vid, 0.0, 4.0, tmp, 25, w_cfg, "cap25.ass", samples=(1280, 720, 30.0, samples_pan)
    )
    plan_unlocked = f.plan_podcast(
        vid, 0.0, 4.0, tmp, 26, u_cfg, "cap26.ass", samples=(1280, 720, 30.0, samples_pan)
    )
    assert plan_locked["locked_frame"] is True and plan_unlocked["locked_frame"] is False
    cmd_p1_locked = [ln for ln in (tmp / "cmd_25_pod1.txt").read_text(encoding="ascii").splitlines() if ln.strip()]
    cmd_p1_unlocked = [ln for ln in (tmp / "cmd_26_pod1.txt").read_text(encoding="ascii").splitlines() if ln.strip()]
    assert len(cmd_p1_locked) == 1
    assert len(cmd_p1_unlocked) > 1
    w_locked = int(cmd_p1_locked[0].split(" w ")[1].split(",")[0])
    w_unlocked = int(cmd_p1_unlocked[0].split(" w ")[1].split(",")[0])
    assert w_locked > w_unlocked, f"expected wide_frame_scale crop {w_locked} > {w_unlocked}"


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
    gcfg["gaming"]["layout"] = "pip"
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

    # Test split_1_3 (1/3 facecam + 2/3 gameplay) across 9:16 (1080x1920), 4:5 (1080x1350), 1:1 (1080x1080)
    expected_splits = {
        "9:16": ((1080, 1920), [640, 1280]),
        "4:5": ((1080, 1350), [450, 900]),
        "1:1": ((1080, 1080), [360, 720]),
    }
    for idx, (ratio, (dims, splits)) in enumerate(expected_splits.items(), start=32):
        assert f.resolve_output_dims(CFG, ratio, explicit=True) == dims
        rcfg = json.loads(json.dumps(CFG))
        rcfg["content_mode"] = "gaming"
        rcfg["out_width"], rcfg["out_height"] = dims
        rcfg["aspect_ratio"] = ratio
        rcfg["gaming"]["layout"] = "split_1_3"
        rcfg["gaming"]["webcam_box"] = [960, 0, 320, 240]
        plan_r = f.plan_gaming(gp, 0.0, 4.0, tmp, idx, rcfg, f"cap{idx}.ass")
        assert plan_r["mode_used"] == "gaming_split_1_3_embedded"
        assert plan_r["split_heights"] == splits
        assert plan_r["ass_layout"] == "gaming_split_1_3"
        if ratio in ("4:5", "1:1"):
            c.write_ass(tmp / f"cap{idx}.ass", [[0.2, 3.5, f"Gaming {ratio} check"]], 0.0, 4.0, "Hook", *dims, "gaming_split_1_3")
            out_r = tmp / f"out_gaming_{idx}.mp4"
            c.run([
                "ffmpeg", "-y", "-v", "error", "-i", gp, "-t", "4.0",
                "-filter_complex", plan_r["filter_complex"], "-map", "[v]", "-map", "0:a:0?",
                "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000",
                *c.video_encode_args(), "-c:a", "aac", str(out_r),
            ], cwd=tmp)
            check_output_mp4(out_r, 4.0, expected_size=dims)

    # Also validate CLI static fallback mode still works
    gcfg_emb = json.loads(json.dumps(CFG))
    gcfg_emb["content_mode"] = "gaming"
    gcfg_emb["gaming"]["layout"] = "pip"
    gcfg_emb["gaming"]["pip_position"] = "top-left"
    gcfg_emb["gaming"]["pip_size"] = 0.25
    plan_emb = f.plan_gaming(gp, 0.0, 4.0, tmp, 31, gcfg_emb, "cap31.ass")
    assert plan_emb["mode_requested"] == "gaming"


def test_adaptive_letterbox_and_black_bars(tmp: Path):
    import cv2

    vid_lb = tmp / "pod_lb.mp4"
    make_video(vid_lb, 4.0)

    # 1. 3-person wide scene automatically selects 2:1 or 4:3 with pad=...:color=black and even dims
    samples_3 = [
        [
            f.FaceObs(t=i * 0.25, x=120, y=150, w=120, h=150, score=0.9, activity=3.5),
            f.FaceObs(t=i * 0.25, x=560, y=150, w=120, h=150, score=0.9, activity=2.0),
            f.FaceObs(t=i * 0.25, x=1000, y=150, w=120, h=150, score=0.9, activity=3.8),
        ]
        for i in range(16)
    ]
    plan_3_lb = f.plan_podcast(
        vid_lb, 0.0, 4.0, tmp, 40, CFG, "cap40.ass", samples=(1280, 720, 30.0, samples_3)
    )
    assert plan_3_lb["mode_used"] == "podcast_letterbox", f"got {plan_3_lb['mode_used']}"
    assert plan_3_lb["letterbox_ratios_used"][0] in ("2:1", "4:3")
    W, H = plan_3_lb["out_width"], plan_3_lb["out_height"]
    assert f"pad={W}:{H}:" in plan_3_lb["filter_complex"]
    assert ":color=black" in plan_3_lb["filter_complex"]
    lb_h = int(plan_3_lb["letterbox_content_h"])
    assert lb_h % 2 == 0 and lb_h < H

    # 2. Forced 5:4 on 1-person shot (and wide 1-person auto trigger)
    samples_1_wide = [
        [f.FaceObs(t=i * 0.25, x=480, y=120, w=320, h=360, score=0.92, activity=3.0)]
        for i in range(16)
    ]
    cfg_5_4 = json.loads(json.dumps(CFG))
    cfg_5_4["podcast"]["content_ratio"] = "5:4"
    plan_5_4 = f.plan_podcast(
        vid_lb, 0.0, 4.0, tmp, 41, cfg_5_4, "cap41.ass", samples=(1280, 720, 30.0, samples_1_wide)
    )
    assert plan_5_4["mode_used"] == "podcast_letterbox"
    assert plan_5_4["letterbox_ratios_used"] == ["5:4"]
    assert plan_5_4["letterbox_content_h"] == f.even(round(W / 1.25))

    plan_1_auto = f.plan_podcast(
        vid_lb, 0.0, 4.0, tmp, 42, CFG, "cap42.ass", samples=(1280, 720, 30.0, samples_1_wide)
    )
    assert plan_1_auto["mode_used"] == "podcast_letterbox"

    # 3. Mixed-scene clip (letterbox:2:1 -> single) uses overlay=0:0:enable='between(t,...)'
    samples_mix = []
    for i in range(16):
        t = i * 0.25
        if i < 8:
            samples_mix.append([
                f.FaceObs(t=t, x=120, y=150, w=120, h=150, score=0.9, activity=3.5),
                f.FaceObs(t=t, x=560, y=150, w=120, h=150, score=0.9, activity=2.0),
                f.FaceObs(t=t, x=1000, y=150, w=120, h=150, score=0.9, activity=3.8),
            ])
        else:
            samples_mix.append([
                f.FaceObs(t=t, x=560, y=150, w=140, h=180, score=0.92, activity=3.2),
            ])
    plan_mix = f.plan_podcast(
        vid_lb, 0.0, 4.0, tmp, 43, CFG, "cap43.ass", samples=(1280, 720, 30.0, samples_mix)
    )
    assert plan_mix["mode_used"] == "podcast_dynamic"
    assert "overlay=0:0:enable='between(t," in plan_mix["filter_complex"]
    layouts = [sc["layout"] for sc in plan_mix["scenes"]]
    assert any(l.startswith("letterbox:") for l in layouts) and "single" in layouts

    # 4. Real FFmpeg render of 2:1 letterbox: verify top/bottom border pixels are pure black (0,0,0)
    c.write_ass(
        tmp / "cap40.ass",
        [[0.2, 3.5, "Black bar letterbox check"]],
        0.0, 4.0, "",
        out_w=W, out_h=H,
        layout=plan_3_lb["ass_layout"],
        scene_timeline=plan_3_lb["scenes"],
        include_hook=False,
        letterbox_content_h=plan_3_lb["letterbox_content_h"],
    )
    out_lb = tmp / "out_letterbox.mp4"
    c.run([
        "ffmpeg", "-y", "-v", "error", "-i", vid_lb, "-t", "2.0",
        "-filter_complex", plan_3_lb["filter_complex"], "-map", "[v]", "-map", "0:a:0?",
        *c.video_encode_args(), "-c:a", "aac", str(out_lb),
    ], cwd=tmp)
    check_output_mp4(out_lb, 2.0)

    cap = cv2.VideoCapture(str(out_lb))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    # Top and bottom black bars must be pure black (<= 4 for yuv420p)
    top_px = frame[40, W // 2]
    bot_px = frame[H - 40, W // 2]
    mid_region = frame[H // 2 - 60:H // 2 + 60, W // 4:(3 * W) // 4]
    assert int(top_px.max()) <= 4, f"top letterbox bar not black: {top_px}"
    assert int(bot_px.max()) <= 4, f"bottom letterbox bar not black: {bot_px}"
    assert int(mid_region.max()) > 30, f"center content band appears empty/black: max={mid_region.max()}"


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        test_standard_trajectories_and_render(tmp)
        test_podcast_modes_and_render(tmp)
        test_gaming_modes_sync_and_render(tmp)
        test_adaptive_letterbox_and_black_bars(tmp)
        print("ALL MODE TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
