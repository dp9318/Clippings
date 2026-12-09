"""Unit and integration tests for Phase E1: EDL Timeline, Jump-Cuts, and Viral Word Captions."""
import json
import shutil
import subprocess
import tempfile
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import clipper as c
import editor as ed
import framing as fr
import overlays as ov
import remotion_bridge as rb


def test_timeline_mapper():
    # Keep [0, 3] and [5, 9] (drops 3..5 silence gap) -> output total = 7.0s
    m = ed.TimelineMapper([[0.0, 3.0], [5.0, 9.0]])
    assert abs(m.total_duration - 7.0) < 1e-6
    assert abs(m.map_time(1.5) - 1.5) < 1e-6
    assert m.map_time(4.0) is None
    assert abs(m.map_time(6.0) - 4.0) < 1e-6
    assert m.jump_cut_times() == [3.0]

    # Interval spanning jump-cut splits cleanly
    remapped = m.remap_intervals([[2.0, 6.0, "hello"], [3.2, 4.8, "silent"]])
    assert remapped == [[2.0, 3.0, "hello"], [3.0, 4.0, "hello"]]

    # Trajectory & event remapping
    traj = m.remap_trajectory([(0.0, 100.0, 0.0), (4.0, 300.0, 0.0), (8.0, 500.0, 0.0)])
    assert traj[0][0] == 0.0 and abs(traj[-1][0] - 7.0) < 1e-6
    evs = m.remap_events([{"t": 4.0, "kind": "loud_spike"}, {"t": 6.5, "kind": "shock_burst"}])
    assert len(evs) == 1 and abs(evs[0]["t"] - 4.5) < 1e-6


def test_keep_segments_from_pcm_and_concat_render(tmp: Path):
    sr = 16000
    t = np.linspace(0, 6.0, 6 * sr, endpoint=False, dtype=np.float32)
    pcm = 0.25 * np.sin(2 * np.pi * 300 * t)
    # Inject 2.0s silence at t=2.0..4.0s
    pcm[(t >= 2.0) & (t < 4.0)] = 0.0005
    cfg = {"content_mode": "podcast", "editing": {"jump_cuts": True, "silence_min_s": 0.65, "speech_pad_s": 0.08}}
    keeps = ed.keep_segments_from_pcm((pcm * 32767).astype(np.int16), sr, cfg, 6.0)
    assert len(keeps) == 2
    assert keeps[0][1] < 2.3 and keeps[1][0] > 3.7

    # Generate real video with 2.0s dead air in middle and render through clipper.render()
    vid = tmp / "gap_src.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=6",
        "-f", "lavfi", "-i", "aevalsrc='if(between(t,2.0,4.0),0.0001,0.3*sin(2*PI*330*t))':s=48000:d=6",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(vid),
    ], check=True)

    orig_db, orig_work, orig_min = c.DB, c.WORK, c.CFG["min_len"]
    c.DB, c.WORK = tmp / "ed.db", tmp / "work"
    c.CFG["min_len"] = 2
    try:
        with c.db() as con:
            con.execute("INSERT INTO sources(key,url,kind) VALUES('ed:1',?,'vod')", (str(vid),))
            c.add_pick(con, 1, {"start": 0.0, "end": 6.0, "title": "EDL Test", "hook": "No Dead Air", "mode": "standard"})
            clip = con.execute("SELECT * FROM clips WHERE id=1").fetchone()
        words = [[0.2, 0.7, "First"], [0.7, 1.3, "half"], [4.3, 4.9, "Second"], [4.9, 5.5, "half"]]
        c.save_transcript(1, [[0.2, 1.3, "First half"], [4.3, 5.5, "Second half"]], words=words)
        assert len(c.load_transcript(1)) == 2 and len(c.load_words(1)) == 4

        out = c.render(vid, 0.0, clip, c.load_transcript(1), mode="standard")
        info = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(out)],
            capture_output=True, text=True, check=True,
        ).stdout)
        dur = float(info["format"]["duration"])
        # 2.0s dead air trimmed -> edited duration ~4.2s (< 5.0s)
        assert 3.5 <= dur <= 4.9, f"expected jump-cut duration ~4.2s, got {dur}"
    finally:
        c.DB, c.WORK, c.CFG["min_len"] = orig_db, orig_work, orig_min


def test_word_captions_and_per_scene_margin(tmp: Path):
    ass = tmp / "viral.ass"
    words = [[0.1, 0.5, "Look"], [0.5, 0.9, "at"], [0.9, 1.4, "this"], [2.2, 2.8, "reveal"]]
    scenes = [
        {"start_s": 0.0, "end_s": 2.0, "layout": "split"},
        {"start_s": 2.0, "end_s": 4.0, "layout": "single"},
    ]
    c.write_ass(
        ass, [[0.1, 1.4, "Look at this"], [2.2, 2.8, "reveal"]], 0.0, 4.0, "Shocked",
        out_w=1080, out_h=1920, layout="podcast_split",
        word_spans=words, scene_timeline=scenes,
    )
    txt = ass.read_text(encoding="utf-8")
    assert r"\fscx112\fscy112" in txt
    assert ",CapSeam," in txt and ",Cap," in txt


def test_apply_camera_fx_bounds():
    # Split-screen left half bounds [0..640], cw=400, ch=720
    traj = [(float(i) * 0.5, 120.0, 0.0) for i in range(11)]
    events = [{"t": 2.0, "kind": "shock_burst", "peak_db": -6.0, "delta_db": 12.0}]
    cfg = {"editing": {"camera_fx": True, "punch_zoom": 1.15, "gaming_punch_zoom": 1.10, "shake_px": 6.0}}
    out = fr.apply_camera_fx(traj, 400, 720, 1280, 720, events, "podcast", cfg, bounds=(0.0, 0.0, 640.0, 720.0))
    assert len(out) > len(traj)  # Dense samples inserted around shock event
    min_w = min(w for _, _, _, w, _ in out)
    assert min_w < 400, f"expected punch-in zoom crop width < 400, got {min_w}"
    for _, x, y, w, h in out:
        assert w % 2 == 0 and h % 2 == 0
        assert 0.0 <= x and x + w <= 640.0
        assert 0.0 <= y and y + h <= 720.0

    # Gaming shake + zoom near right edge clamps safely
    g_traj = [(float(i) * 0.5, 875.0, 0.0) for i in range(9)]
    g_ev = [{"t": 1.5, "kind": "loud_spike", "peak_db": -3.0, "delta_db": 14.0}]
    g_out = fr.apply_camera_fx(g_traj, 400, 720, 1280, 720, g_ev, "gaming", cfg)
    for _, x, y, w, h in g_out:
        assert 0.0 <= x and x + w <= 1280.0
        assert 0.0 <= y and y + h <= 720.0


def test_ensure_starter_sfx_and_audio_post_filter(tmp: Path):
    sfx_dir = tmp / "sfx"
    sfx = ed.ensure_starter_sfx(sfx_dir)
    assert set(sfx.keys()) == {"pop", "whoosh", "boom"}
    for p in sfx.values():
        assert p.is_file()
        with wave.open(str(p), "rb") as wf:
            assert wf.getnchannels() == 1 and wf.getframerate() == 44100 and wf.getnframes() > 500

    bgm_p = tmp / "bgm.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    pcm = (0.2 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
    with wave.open(str(bgm_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    plan = {
        "has_audio": True,
        "audio_label": "[0:a]",
        "edited_duration_s": 5.0,
        "jump_cut_times": [2.2],
        "audio_events": [{"t": 3.5, "kind": "loud_spike", "peak_db": -5.0, "delta_db": 11.0}],
        "concat_prefix": "",
    }
    cfg = {"editing": {"sfx_enabled": True, "sfx_volume": 0.4, "bgm_path": str(bgm_p), "bgm_volume": 0.2}}
    res = ed.build_audio_post_filter(plan, cfg, audio_start_idx=2, webcam_audio_idx=1, has_hook=True, sfx_dir=sfx_dir)
    flt = res["audio_filter"]
    assert "[1:a]volume=1.0[amic]" in flt
    assert "adelay=50|50" in flt and "adelay=2080|2080" in flt and "adelay=3500|3500" in flt
    assert "sidechaincompress" in flt and "loudnorm=" in flt
    assert res["audio_label"] == "[a]"
    # 3 SFX + 1 BGM (-stream_loop -1)
    assert len(res["extra_inputs"]) == 4
    assert res["extra_inputs"][-1][:2] == ["-stream_loop", "-1"]


def test_render_gaming_separate_webcam_e2(tmp: Path):
    gp = tmp / "gameplay.mp4"
    wb = tmp / "webcam.mp4"
    bgm = tmp / "loop.wav"

    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=5",
        "-f", "lavfi", "-i", "aevalsrc='if(between(t,2.0,2.6),0.9*sin(2*PI*500*t),0.08*sin(2*PI*250*t))':s=48000:d=5",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(gp),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x480:r=30:d=5",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=5",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(wb),
    ], check=True)
    with wave.open(str(bgm), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes((0.15 * np.sin(2 * np.pi * 180 * np.linspace(0, 1.0, 16000, endpoint=False)) * 32767).astype(np.int16).tobytes())

    orig_db, orig_work, orig_min = c.DB, c.WORK, c.CFG["min_len"]
    orig_bgm, orig_jc = c.CFG["editing"].get("bgm_path", ""), c.CFG["editing"].get("jump_cuts", True)
    c.DB, c.WORK = tmp / "e2.db", tmp / "work_e2"
    c.CFG["min_len"] = 2
    c.CFG["editing"]["bgm_path"] = str(bgm)
    c.CFG["editing"]["jump_cuts"] = False
    try:
        with c.db() as con:
            con.execute("INSERT INTO sources(key,url,kind) VALUES('e2:1',?,'vod')", (str(gp),))
            c.add_pick(con, 1, {"start": 0.0, "end": 5.0, "title": "Clutch Peak", "hook": "Wait For It", "mode": "gaming"})
            clip = con.execute("SELECT * FROM clips WHERE id=1").fetchone()
        c.save_transcript(1, [[0.5, 2.0, "Here we go"], [2.2, 4.2, "Oh my god"]], words=[[0.5, 1.0, "Here"], [1.0, 1.5, "we"], [1.5, 2.0, "go"], [2.2, 3.0, "Oh"], [3.0, 4.2, "clutch"]])
        out = c.render(gp, 0.0, clip, c.load_transcript(1), mode="gaming", webcam=str(wb))
        info = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json", str(out)],
            capture_output=True, text=True, check=True,
        ).stdout)
        v_streams = [s for s in info["streams"] if s["codec_type"] == "video"]
        a_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
        assert len(v_streams) == 1
        assert v_streams[0]["width"] == c.CFG["out_width"]
        assert v_streams[0]["height"] == c.CFG["out_height"]
        assert len(a_streams) == 1
        dur = float(info["format"]["duration"])
        assert 4.6 <= dur <= 5.4, f"expected ~5.0s, got {dur}"
    finally:
        c.DB, c.WORK, c.CFG["min_len"] = orig_db, orig_work, orig_min
        c.CFG["editing"]["bgm_path"], c.CFG["editing"]["jump_cuts"] = orig_bgm, orig_jc


def test_pillow_overlays_alpha_and_tracks(tmp: Path):
    edit_plan = {
        "clip_id": 7,
        "edited_duration_s": 8.0,
        "audio_events": [
            {"t": 2.4, "kind": "shock_burst", "peak_db": -5.0, "delta_db": 13.0},
            {"t": 6.2, "kind": "loud_spike", "peak_db": -3.0, "delta_db": 11.0},
        ],
    }
    plan = {"out_width": 720, "out_height": 1280, "ass_layout": "full"}
    cfg = {"out_width": 720, "out_height": 1280, "editing": {"overlay_engine": "pillow", "progress_color": "#FFD700"}}
    res = ov.build_overlays(edit_plan, plan, "Unbelievable Host Reaction", tmp, 7, cfg)
    assert res["engine_used"] == "pillow"
    tracks = res["overlay_tracks"]
    assert len(tracks) == 3  # 1 hook card + 2 reaction badges
    for tr in tracks:
        p = Path(tr["path"])
        assert p.is_file()
        with Image.open(p) as im:
            assert im.mode == "RGBA"
            # Corner pixel around drop-shadow margin stays transparent or semi-transparent
            assert im.getpixel((0, 0))[3] == 0
    assert tracks[0]["kind"] == "hook_card" and tracks[0]["end_s"] == 3.0


def test_export_fcpxml_valid_xml(tmp: Path):
    ep = {
        "clip_id": 5,
        "raw_path": str(tmp / "src.mp4"),
        "offset_s": 10.0,
        "raw_duration_s": 9.0,
        "edited_duration_s": 7.0,
        "keep_segments": [[0.0, 3.0], [5.0, 9.0]],
        "audio_events": [{"t": 4.5, "kind": "shock_burst", "delta_db": 12.4}],
    }
    xml_out = tmp / "clip5.fcpxml"
    ed.export_fcpxml(ep, xml_out, width=720, height=1280, fps=30)
    assert xml_out.is_file()
    root = ET.fromstring(xml_out.read_text(encoding="utf-8"))
    assert root.tag == "fcpxml" and root.attrib["version"] == "1.9"
    clips = root.findall(".//spine/asset-clip")
    markers = root.findall(".//spine/asset-clip/marker")
    assert len(clips) == 2
    assert len(markers) == 1 and "SHOCK_BURST" in markers[0].attrib["value"]


def test_render_phase_e3_finishing_and_fcpxml(tmp: Path):
    src = tmp / "e3_src.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=5",
        "-f", "lavfi", "-i", "aevalsrc='if(between(t,2.0,2.6),0.9*sin(2*PI*480*t),0.08*sin(2*PI*220*t))':s=48000:d=5",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src),
    ], check=True)

    orig_db, orig_work, orig_min = c.DB, c.WORK, c.CFG["min_len"]
    c.DB, c.WORK = tmp / "e3.db", tmp / "work_e3"
    c.CFG["min_len"] = 2
    try:
        with c.db() as con:
            con.execute("INSERT INTO sources(key,url,kind) VALUES('e3:1',?,'vod')", (str(src),))
            c.add_pick(con, 1, {"start": 0.0, "end": 5.0, "title": "E3 Finish", "hook": "Watch The Progress Bar", "mode": "standard"})
            clip = con.execute("SELECT * FROM clips WHERE id=1").fetchone()
        c.save_transcript(1, [[0.3, 4.2, "Look at that finish"]], words=[[0.3, 1.4, "Look"], [1.4, 2.5, "at"], [2.5, 4.2, "finish"]])
        out = c.render(src, 0.0, clip, c.load_transcript(1), mode="standard", overlay_engine="pillow", export_fcpxml_flag=True)
        sd = c.WORK / "src1"
        assert (sd / "ovl_1_hook.png").is_file()
        assert (sd / "clip1.fcpxml").is_file()
        ET.fromstring((sd / "clip1.fcpxml").read_text(encoding="utf-8"))
        info = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json", str(out)],
            capture_output=True, text=True, check=True,
        ).stdout)
        v_s = [s for s in info["streams"] if s["codec_type"] == "video"]
        assert len(v_s) == 1 and v_s[0]["width"] == c.CFG["out_width"] and v_s[0]["height"] == c.CFG["out_height"]
        assert 4.5 <= float(info["format"]["duration"]) <= 5.4
    finally:
        c.DB, c.WORK, c.CFG["min_len"] = orig_db, orig_work, orig_min


def test_remotion_scaffold_and_props(tmp: Path):
    repo = c.ROOT.parent
    for rel in (
        "remotion/package.json",
        "remotion/tsconfig.json",
        "remotion/src/index.ts",
        "remotion/src/Root.tsx",
        "remotion/src/compositions/HookCard.tsx",
        "remotion/src/compositions/ReactionBadge.tsx",
        "remotion/src/compositions/ProgressBar.tsx",
        "scripts/setup_remotion.ps1",
    ):
        assert (repo / rel).is_file(), f"Missing scaffold file: {rel}"

    ep = {
        "clip_id": 9,
        "edited_duration_s": 10.0,
        "jump_cut_times": [3.5, 7.0],
        "audio_events": [{"t": 4.0, "kind": "shock_burst", "delta_db": 13.0}],
    }
    plan = {"out_width": 720, "out_height": 1280}
    cfg = {"out_width": 720, "out_height": 1280, "editing": {"progress_color": "#FFD700", "progress_height": 8}}
    bundle = rb.build_remotion_props(ep, plan, "Crazy Ending", cfg)
    assert bundle["hook_card"]["hook"] == "Crazy Ending"
    assert bundle["reaction_badges"][0]["props"]["kind"] == "shock_burst"
    assert bundle["progress_bar"]["ticks"] == [0.35, 0.7]

    cmd = rb.build_remotion_render_cmd("HookCard", tmp / "p.json", tmp / "hook.webm")
    assert "remotion" in cmd and "HookCard" in cmd
    assert "--codec=vp9" in cmd and "--pixel-format=yuva420p" in cmd


def test_remotion_bridge_mock_and_pillow_fallback(tmp: Path):
    ep = {
        "clip_id": 10,
        "edited_duration_s": 5.0,
        "jump_cut_times": [],
        "audio_events": [{"t": 2.2, "kind": "loud_spike", "delta_db": 11.5}],
    }
    plan = {"out_width": 720, "out_height": 1280, "ass_layout": "full"}
    cfg = {"out_width": 720, "out_height": 1280, "editing": {"overlay_engine": "remotion"}}

    # 1. Without remotion/node_modules, overlays.build_overlays automatically falls back to Pillow
    fb = ov.build_overlays(ep, plan, "Fallback Test", tmp / "fb", 10, cfg, engine_override="remotion")
    assert fb["engine_requested"] == "remotion"
    assert fb["engine_used"] == "pillow"
    assert any("fell back to Pillow" in n for n in fb["notes"])
    assert len(fb["overlay_tracks"]) >= 1 and Path(fb["overlay_tracks"][0]["path"]).is_file()

    # 2. With fake node_modules + injected runner, remotion_bridge renders video tracks cleanly
    fake_rdir = tmp / "fake_remotion"
    (fake_rdir / "node_modules").mkdir(parents=True)
    recorded_cmds = []

    def mock_runner(cmd, cwd):
        recorded_cmds.append((cmd, cwd))
        out_idx = cmd.index("render") + 3
        Path(cmd[out_idx]).write_bytes(b"WEBM_MOCK")

    if shutil.which("npx") is not None:
        ok_res = rb.build_remotion_overlays(ep, plan, "Motion Hook", tmp / "ok", 10, cfg, remotion_dir=fake_rdir, runner=mock_runner)
        assert ok_res["engine_used"] == "remotion"
        assert len(recorded_cmds) == 2
        assert all(tr["is_video"] and tr["path"].endswith(".webm") for tr in ok_res["overlay_tracks"])


def test_vp9_alpha_overlay_composite(tmp: Path):
    import cv2

    png_p = tmp / "card.png"
    webm_p = tmp / "badge.webm"
    Image.new("RGBA", (64, 32), (255, 255, 255, 255)).save(png_p)

    # 1. Verify input flag placement (-c:v libvpx-vp9 only directly before .webm) & filtergraph
    tracks = [
        {"path": str(png_p), "start_s": 0.0, "end_s": 0.4, "x": 10, "y": 10, "is_video": False},
        {"path": str(webm_p), "start_s": 0.5, "end_s": 1.0, "x": 0, "y": 0, "is_video": True},
    ]
    inps, parts = c.build_overlay_inputs_and_filters(
        tracks, out_dur=1.5, ov_start_idx=1, cfg={"editing": {"progress_bar": False}}, include_progress=False
    )
    assert inps[0] == ["-i", str(png_p)], f"unexpected .png input flags: {inps[0]}"
    assert inps[1] == ["-c:v", "libvpx-vp9", "-i", str(webm_p)], f"unexpected .webm input flags: {inps[1]}"
    joined = ";".join(parts)
    assert "[2:v]format=yuva420p,setpts=PTS-STARTPTS+0.500/TB[ov1]" in joined
    assert "overlay=x=0:y=0:enable='between(t,0.500,1.000)':eof_action=pass:shortest=0" in joined

    # 2. Generate real 1.5s green base and 0.5s yuva420p .webm (red center box, transparent border)
    base_mp4 = tmp / "green_base.mp4"
    src_rgba = tmp / "red_box.png"
    out_mp4 = tmp / "vp9_comp_out.mp4"
    im = Image.new("RGBA", (320, 240), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((120, 80, 200, 160), fill=(255, 0, 0, 255))
    im.save(src_rgba)

    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x00FF00:s=320x240:r=20:d=1.5",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(base_mp4),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", "0.5", "-r", "20", "-i", str(src_rgba),
        "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0", str(webm_p),
    ], check=True)

    wm_inps, wm_parts = c.build_overlay_inputs_and_filters(
        [{"path": str(webm_p), "start_s": 0.5, "end_s": 1.0, "x": 0, "y": 0, "is_video": True}],
        out_dur=1.5, ov_start_idx=1, cfg={"editing": {"progress_bar": False}}, include_progress=False,
    )
    flat_inps = [a for grp in wm_inps for a in grp]
    fc = "[0:v]null[v_base];" + ";".join(wm_parts)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(base_mp4), *flat_inps,
        "-filter_complex", fc, "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(out_mp4),
    ], check=True)

    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    frames = {}
    for idx in (4, 14, 24):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        assert ok and fr is not None
        frames[idx] = fr
    cap.release()

    # BGR order: t=0.2s (idx=4) green everywhere; t=0.7s (idx=14) green border + red box; t=1.2s (idx=24) green everywhere
    for idx in (4, 14, 24):
        b, g, r = [int(v) for v in frames[idx][10, 10]]
        assert g > 200 and r < 40 and b < 40, f"border turned opaque/non-green at frame {idx}: BGR=({b},{g},{r})"
    b14, g14, r14 = [int(v) for v in frames[14][120, 160]]
    assert r14 > 200 and g14 < 40 and b14 < 40, f"center box missing at t=0.7s: BGR=({b14},{g14},{r14})"
    for idx in (4, 24):
        b, g, r = [int(v) for v in frames[idx][120, 160]]
        assert g > 200 and r < 40 and b < 40, f"overlay leaked outside window at frame {idx}: BGR=({b},{g},{r})"


def test_snap_clip_end():
    cfg = {"editing": {"end_snap_max_s": 3.0, "end_pause_s": 0.35, "end_pad_s": 0.25}}
    # 1. Extends mid-sentence end_s=10.0 to terminal period word at 11.4 + 0.25 pad = 11.65
    words = [
        [9.0, 9.6, "Quantum"],
        [9.6, 10.2, "physics"],
        [10.2, 10.9, "changes"],
        [10.9, 11.4, "everything."],
        [12.0, 12.6, "Next"],
    ]
    snapped = ed.snap_clip_end(10.0, [[9.0, 11.4, "Quantum physics changes everything."]], words, cfg)
    assert abs(snapped - 11.65) < 1e-3, f"expected 11.65, got {snapped}"

    # 2. Fallback to speech pause >= 0.35s when no terminal punctuation appears
    words_pause = [
        [9.5, 10.1, "this"],
        [10.1, 10.8, "idea"],
        [11.4, 12.0, "later"],
    ]
    meta_pause = ed.analyze_clip_ending(10.0, [], words_pause, cfg)
    assert meta_pause["ends_with_punctuation"] is False
    assert abs(meta_pause["snapped_end_s"] - 11.05) < 1e-3

    # 3. Supports Hindi Devanagari Danda punctuation
    snapped_hi = ed.snap_clip_end(5.0, [[4.0, 6.2, "यह सच है।"]], None, cfg)
    assert abs(snapped_hi - 6.45) < 1e-3


def test_letterbox_ass_styles(tmp: Path):
    ass_path = tmp / "lb_test.ass"
    scenes = [
        {"start_s": 0.0, "end_s": 2.0, "layout": "letterbox:2:1"},
        {"start_s": 2.0, "end_s": 4.0, "layout": "single"},
    ]
    c.write_ass(
        ass_path,
        [[0.2, 1.5, "First line in black bar"], [2.2, 3.6, "Second line single"]],
        0.0, 4.0, "Hook",
        out_w=1080, out_h=1920,
        layout="podcast_dynamic",
        scene_timeline=scenes,
        letterbox_content_h=540,
    )
    txt = ass_path.read_text(encoding="utf-8")
    # (1920 - 540)//2 = 690 -> MarginV = int(690 * 0.55) = 379
    assert "Style: CapLetterbox," in txt
    assert ",379,1\n" in txt
    assert "Dialogue: 0,0:00:00.20,0:00:01.50,CapLetterbox," in txt
    assert "Dialogue: 0,0:00:02.20,0:00:03.60,Cap," in txt


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        test_timeline_mapper()
        test_keep_segments_from_pcm_and_concat_render(tmp)
        test_word_captions_and_per_scene_margin(tmp)
        test_apply_camera_fx_bounds()
        test_ensure_starter_sfx_and_audio_post_filter(tmp)
        test_render_gaming_separate_webcam_e2(tmp)
        test_pillow_overlays_alpha_and_tracks(tmp)
        test_export_fcpxml_valid_xml(tmp)
        test_render_phase_e3_finishing_and_fcpxml(tmp)
        test_remotion_scaffold_and_props(tmp)
        test_remotion_bridge_mock_and_pillow_fallback(tmp)
        test_vp9_alpha_overlay_composite(tmp)
        test_snap_clip_end()
        test_letterbox_ass_styles(tmp)
        print("ALL EDITOR TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
