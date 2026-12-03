"""Offline checks: python test_clipper.py  (needs ffmpeg with libass and libx264)."""
import json, shutil, subprocess, tempfile
from types import SimpleNamespace as NS
from pathlib import Path
import clipper as c

tmp = Path(tempfile.mkdtemp())
c.DB, c.WORK = tmp / "t.db", tmp / "work"
try:
    with c.db() as con:
        con.execute("INSERT INTO sources(key,url,kind) VALUES('test:1','x','vod')")
        assert c.add_pick(con, 1, {"start": 2, "end": 22, "title": "A", "hook": "Watch {this}"}).startswith("clip")
        assert "overlaps" in c.add_pick(con, 1, {"start": 5, "end": 25, "title": "B"})
        assert "bad length" in c.add_pick(con, 1, {"start": 30, "end": 33, "title": "C"})
    j = tmp / "s.json3"
    j.write_text(json.dumps({"events": [{"tStartMs": 3000, "dDurationMs": 4000, "segs": [
        {"utf8": "hello"}, {"utf8": " low", "tOffsetMs": 500}, {"utf8": " RAM", "tOffsetMs": 900}]}]}))
    lines = c.group(c.parse_json3(j))
    assert lines[0][2] == "hello low RAM"
    assert c.parse_srt("1\n00:00:01,500 --> 00:00:02,000\nhi\n")[0] == [1.5, 2.0, "hi"]
    c.save_transcript(1, lines)
    media = tmp / "in.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=25",
                    "-f", "lavfi", "-i", "sine=d=25", "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "aac", "-shortest", str(media)], check=True)
    for mode in ("crop", "blur"):
        c.CFG["frame_mode"] = mode
        with c.db() as con:
            clip = con.execute("SELECT * FROM clips WHERE id=1").fetchone()
        out = c.render(media, clip["start_s"], clip, lines)
        info = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                               "stream=codec_type,width,height:format=duration", "-of", "json", str(out)],
                              capture_output=True, text=True, check=True).stdout
        m = json.loads(info)
        v = next(s for s in m["streams"] if s["codec_type"] == "video")
        assert (v["width"], v["height"]) == (720, 1280)
        assert abs(float(m["format"]["duration"]) - 20) < 0.3
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "1.2", "-i", str(out), "-frames:v", "1",
                        str(Path(__file__).parent.parent / f"frame_{mode}.png")], check=True)
    c.CFG["min_free_gb"] = 0
    c.cmd_add_file(NS(path=str(media))); c.cmd_add_file(NS(path=str(media)))
    c.save_transcript(2, lines)
    with c.db() as con:
        assert con.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 2
        c.add_pick(con, 2, {"start": 1, "end": 20, "title": "F"})
        assert "malformed" in c.add_pick(con, 2, {"start": "x"})
    c.cmd_render(NS(clip=2))
    c.cmd_replace(NS(clip=2, path=str(media)))
    import upload
    upload.db = c.db
    with c.db() as con:
        con.execute("UPDATE clips SET status='approved' WHERE id=1")
    assert upload.claim(1) and not upload.claim(1)
    c.cmd_resolve(NS(clip=1, youtube_id=None))
    assert upload.claim(1)
    # Cookie flag builder checks
    orig_browser, orig_file = c.CFG.get("cookies_from_browser", ""), c.CFG.get("cookies_file", "")
    try:
        c.CFG["cookies_from_browser"], c.CFG["cookies_file"] = "", ""
        assert c.yt_dlp_cmd("--no-playlist", "URL") == ["yt-dlp", "--no-playlist", "URL"]
        c.CFG["cookies_from_browser"] = "edge"
        assert c.yt_dlp_cmd("--no-playlist", "URL") == ["yt-dlp", "--cookies-from-browser", "edge", "--no-playlist", "URL"]
        c.CFG["cookies_from_browser"], c.CFG["cookies_file"] = "", "cookies.txt"
        assert c.yt_dlp_cmd("--no-playlist", "URL") == ["yt-dlp", "--cookies", "cookies.txt", "--no-playlist", "URL"]
    finally:
        c.CFG["cookies_from_browser"], c.CFG["cookies_file"] = orig_browser, orig_file
    print("ALL CHECKS PASSED")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
