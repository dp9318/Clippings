#!/usr/bin/env python3
"""Edit Decision List (EDL), TimelineMapper, dead-air jump-cuts, and editing plan builder."""
from __future__ import annotations

import argparse
import json
import subprocess
import wave
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
TERMINAL_PUNCT = (".", "?", "!", "\u0964", "\u2026")


def _norm_spans(items: Optional[list]) -> list[tuple[float, float, str]]:
    out: list[tuple[float, float, str]] = []
    for row in (items or []):
        if len(row) < 3:
            continue
        s, e, t = float(row[0]), float(row[1]), str(row[2]).strip()
        if e > s and t:
            out.append((s, e, t))
    out.sort(key=lambda r: r[0])
    return out


def analyze_clip_ending(
    end_s: float,
    transcript_lines: Optional[list],
    words: Optional[list],
    cfg: dict,
) -> dict:
    """Find best sentence/pause boundary near end_s within [-0.5, +end_snap_max_s]."""
    ecfg = cfg.get("editing", {})
    max_ext = max(0.0, float(ecfg.get("end_snap_max_s", 3.0)))
    min_pause = max(0.05, float(ecfg.get("end_pause_s", 0.35)))
    end_pad = max(0.0, float(ecfg.get("end_pad_s", 0.25)))
    end_t = float(end_s)
    lo = max(0.0, end_t - 0.5)
    hi = end_t + max_ext

    spans = _norm_spans(words) or _norm_spans(transcript_lines)
    if not spans:
        return {
            "snapped_end_s": round(end_t, 3),
            "ends_with_punctuation": False,
            "end_pause_gap_s": 0.0,
            "snapped": False,
        }

    # Tuple sort key: (0 if terminal punct else 1, 0 if boundary >= end_t - 0.05 else 1, abs(we - end_t))
    best: Optional[tuple[tuple[int, int, float], float, bool, float]] = None
    for idx, (ws, we, txt) in enumerate(spans):
        next_s = spans[idx + 1][0] if idx + 1 < len(spans) else (we + max(min_pause, 1.0))
        gap = max(0.0, next_s - we)
        clean_t = txt.rstrip("\"'”’)]")
        has_punct = bool(clean_t) and clean_t[-1] in TERMINAL_PUNCT
        if lo <= we <= hi and (has_punct or gap >= min_pause):
            key = (0 if has_punct else 1, 0 if we >= end_t - 0.05 else 1, abs(we - end_t))
            if best is None or key < best[0]:
                best = (key, we, has_punct, gap)

    if best is not None:
        _, boundary_t, has_punct, gap = best
        return {
            "snapped_end_s": round(boundary_t + end_pad, 3),
            "ends_with_punctuation": bool(has_punct),
            "end_pause_gap_s": round(gap, 3),
            "snapped": True,
        }

    # Avoid slicing straight through an active final word/span
    for ws, we, txt in spans:
        if ws < end_t < we and we <= hi:
            clean_t = txt.rstrip("\"'”’)]")
            has_punct = bool(clean_t) and clean_t[-1] in TERMINAL_PUNCT
            return {
                "snapped_end_s": round(we + end_pad, 3),
                "ends_with_punctuation": bool(has_punct),
                "end_pause_gap_s": 0.0,
                "snapped": True,
            }

    return {
        "snapped_end_s": round(end_t, 3),
        "ends_with_punctuation": False,
        "end_pause_gap_s": 0.0,
        "snapped": False,
    }


def snap_clip_end(
    end_s: float,
    transcript_lines: Optional[list],
    words: Optional[list],
    cfg: dict,
) -> float:
    """Snap clip end timestamp to the nearest terminal punctuation or speech pause + tail pad."""
    return float(analyze_clip_ending(end_s, transcript_lines, words, cfg)["snapped_end_s"])


class TimelineMapper:
    """Piecewise linear mapper from source clip timestamps to jump-cut output timestamps."""

    def __init__(self, keep_segments: list[list[float]] | list[tuple[float, float]]):
        cleaned: list[tuple[float, float]] = []
        for s, e in sorted((float(a), float(b)) for a, b in keep_segments):
            if e <= s:
                continue
            if cleaned and s <= cleaned[-1][1] + 1e-4:
                cleaned[-1] = (cleaned[-1][0], max(cleaned[-1][1], e))
            else:
                cleaned.append((s, e))
        self.keep_segments = cleaned
        self.out_segments: list[tuple[float, float, float, float]] = []
        cur = 0.0
        for s, e in self.keep_segments:
            d = e - s
            self.out_segments.append((s, e, cur, cur + d))
            cur += d
        self.total_duration = round(cur, 4)

    def map_time(self, src_t: float) -> Optional[float]:
        """Map a source timestamp to output time, or None if inside a dropped gap."""
        for s, e, os_, oe_ in self.out_segments:
            if s - 1e-6 <= src_t <= e + 1e-6:
                return max(os_, min(oe_, os_ + (src_t - s)))
        return None

    def map_time_clamped(self, src_t: float) -> float:
        """Map a source timestamp to output time, clamping dropped gaps to cut boundary."""
        if not self.out_segments:
            return 0.0
        mapped = self.map_time(src_t)
        if mapped is not None:
            return mapped
        if src_t < self.out_segments[0][0]:
            return 0.0
        for (_, e_prev, _, oe_prev), (s_next, _, os_next, _) in zip(self.out_segments, self.out_segments[1:]):
            if e_prev < src_t < s_next:
                return oe_prev if (src_t - e_prev) <= (s_next - src_t) else os_next
        return self.total_duration

    def remap_intervals(self, intervals: Iterable[tuple | list], min_dur: float = 0.04) -> list[list]:
        """Split and remap [start, end, *rest] intervals onto the kept output timeline."""
        out: list[list] = []
        for item in intervals:
            a, b, *rest = item
            a, b = float(a), float(b)
            if b <= a:
                continue
            for s, e, os_, _ in self.out_segments:
                ia, ib = max(a, s), min(b, e)
                if ib - ia >= min_dur:
                    out.append([round(os_ + (ia - s), 3), round(os_ + (ib - s), 3), *rest])
        return out

    def remap_trajectory(self, traj: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
        """Remap (t, x, y) crop trajectory points onto the edited timeline."""
        if not self.out_segments or not traj:
            return traj
        pts = sorted(traj, key=lambda p: p[0])
        ts = [p[0] for p in pts]
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        out: list[tuple[float, float, float]] = []
        for s, e, os_, _ in self.out_segments:
            # Sample boundaries and interior points inside [s, e]
            seg_ts = [s] + [t for t in ts if s < t < e] + [e]
            for st in seg_ts:
                ix = float(np.interp(st, ts, xs))
                iy = float(np.interp(st, ts, ys))
                out.append((round(os_ + (st - s), 3), ix, iy))
        return out

    def remap_events(self, events: list[dict], edge_snap_s: float = 0.15) -> list[dict]:
        """Remap signal event dicts onto the edited timeline."""
        out: list[dict] = []
        for ev in events:
            t = float(ev["t"])
            mt = self.map_time(t)
            if mt is None:
                # Snap if just outside a cut edge
                for s, e, os_, oe_ in self.out_segments:
                    if abs(t - s) <= edge_snap_s:
                        mt = os_
                        break
                    if abs(t - e) <= edge_snap_s:
                        mt = oe_
                        break
            if mt is not None:
                copy_ev = dict(ev)
                copy_ev["t"] = round(mt, 3)
                out.append(copy_ev)
        return out

    def jump_cut_times(self) -> list[float]:
        """Return output timestamps where a jump-cut join occurs."""
        return [round(oe, 3) for _, _, _, oe in self.out_segments[:-1]]


def keep_segments_from_pcm(
    pcm: np.ndarray,
    sample_rate: int,
    cfg: dict,
    duration_s: float,
) -> list[list[float]]:
    """Compute keep_segments [[start, end], ...] by trimming dead-air silences."""
    ecfg = cfg.get("editing", {})
    mode = str(cfg.get("content_mode", "standard")).lower()
    if not ecfg.get("jump_cuts", True):
        return [[0.0, round(duration_s, 3)]]

    default_sil = 1.2 if mode == "gaming" else 0.65
    silence_min_s = float(ecfg.get("silence_min_s", default_sil))
    if silence_min_s <= 0:
        return [[0.0, round(duration_s, 3)]]
    pad_s = float(ecfg.get("speech_pad_s", 0.08))
    silence_db_floor = float(ecfg.get("silence_db", -42.0))

    arr = np.asarray(pcm, dtype=np.float32)
    if arr.size == 0 or duration_s <= 0.5:
        return [[0.0, round(max(0.1, duration_s), 3)]]
    if np.max(np.abs(arr)) > 1.5:
        arr = arr / 32768.0

    win = max(160, int(round(sample_rate * 0.05)))  # 50ms windows
    n_win = arr.size // win
    if n_win < 6:
        return [[0.0, round(duration_s, 3)]]
    frames = arr[: n_win * win].reshape(n_win, win)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    # Adaptive threshold: silence_db_floor or 20 dB below 80th percentile speech
    speech_ref = float(np.percentile(db, 80))
    thresh = max(silence_db_floor, speech_ref - 20.0) if speech_ref > silence_db_floor + 6.0 else silence_db_floor
    is_silent = db < thresh

    # Find contiguous silent runs >= silence_min_s
    min_wins = max(2, int(round(silence_min_s / 0.05)))
    drop_ranges: list[tuple[float, float]] = []
    run_start = None
    for i, sil in enumerate(is_silent):
        if sil and run_start is None:
            run_start = i
        elif not sil and run_start is not None:
            if i - run_start >= min_wins:
                ds = max(0.0, run_start * 0.05 + pad_s)
                de = min(duration_s, i * 0.05 - pad_s)
                if de - ds >= 0.25:
                    drop_ranges.append((ds, de))
            run_start = None
    if run_start is not None and (n_win - run_start) >= min_wins:
        ds = max(0.0, run_start * 0.05 + pad_s)
        de = min(duration_s, n_win * 0.05)
        if de - ds >= 0.25:
            drop_ranges.append((ds, de))

    if not drop_ranges:
        return [[0.0, round(duration_s, 3)]]

    keeps: list[list[float]] = []
    cur = 0.0
    for ds, de in drop_ranges:
        if ds - cur >= 0.20:
            keeps.append([round(cur, 3), round(ds, 3)])
        cur = max(cur, de)
    if duration_s - cur >= 0.20:
        keeps.append([round(cur, 3), round(duration_s, 3)])
    if not keeps:
        return [[0.0, round(duration_s, 3)]]

    # Merge segments separated by tiny gaps (< 0.12s)
    merged: list[list[float]] = [keeps[0]]
    for s, e in keeps[1:]:
        if s - merged[-1][1] < 0.12:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def build_keep_segments(
    media_path: Path | str,
    offset_s: float,
    duration_s: float,
    cfg: dict,
) -> list[list[float]]:
    """Extract 16 kHz PCM via FFmpeg and compute non-silent keep_segments."""
    ecfg = cfg.get("editing", {})
    if not ecfg.get("jump_cuts", True):
        return [[0.0, round(duration_s, 3)]]
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, offset_s):.3f}",
        "-i", str(media_path), "-t", f"{duration_s:.3f}",
        "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return [[0.0, round(duration_s, 3)]]
    pcm = np.frombuffer(res.stdout, dtype=np.int16)
    return keep_segments_from_pcm(pcm, 16000, cfg, duration_s)


def has_audio_stream(media_path: Path | str) -> bool:
    """Return True if media_path contains at least one audio stream."""
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(media_path)],
        capture_output=True, text=True,
    )
    return res.returncode == 0 and "audio" in res.stdout


def build_concat_prefix(
    keep_segments: list[list[float]],
    has_audio: bool = True,
    extra_video_streams: Optional[list[tuple[str, str]]] = None,
) -> tuple[str, str, Optional[str]]:
    """Build FFmpeg trim+atrim+concat filter prefix for multi-segment EDL cuts.

    Returns (filter_prefix, video_label, audio_label).
    If len(keep_segments) <= 1 and starts near 0, returns ("", "0:v", "0:a:0?" or None).
    """
    if len(keep_segments) <= 1:
        if keep_segments and keep_segments[0][0] > 0.05:
            s, e = keep_segments[0]
            parts = [f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v_cut]"]
            a_lbl = None
            if has_audio:
                parts.append(f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a_cut]")
                a_lbl = "[a_cut]"
            return ";".join(parts) + ";", "[v_cut]", a_lbl
        return "", "0:v", ("0:a:0?" if has_audio else None)

    n = len(keep_segments)
    v_splits = "".join(f"[vin{i}]" for i in range(n))
    parts = [f"[0:v]split={n}{v_splits}"]
    for i, (s, e) in enumerate(keep_segments):
        parts.append(f"[vin{i}]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[vt{i}]")

    if has_audio:
        a_splits = "".join(f"[ain{i}]" for i in range(n))
        parts.append(f"[0:a]asplit={n}{a_splits}")
        for i, (s, e) in enumerate(keep_segments):
            parts.append(f"[ain{i}]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[at{i}]")
        concat_in = "".join(f"[vt{i}][at{i}]" for i in range(n))
        parts.append(f"{concat_in}concat=n={n}:v=1:a=1[v_cut][a_cut]")
        a_lbl = "[a_cut]"
    else:
        concat_in = "".join(f"[vt{i}]" for i in range(n))
        parts.append(f"{concat_in}concat=n={n}:v=1:a=0[v_cut]")
        a_lbl = None

    # Optional secondary video streams (e.g. separate webcam) kept in lockstep
    for stream_spec, out_lbl in (extra_video_streams or []):
        tag = out_lbl.strip("[]")
        s_splits = "".join(f"[{tag}in{i}]" for i in range(n))
        parts.append(f"[{stream_spec}]split={n}{s_splits}")
        for i, (s, e) in enumerate(keep_segments):
            parts.append(f"[{tag}in{i}]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[{tag}t{i}]")
        c_in = "".join(f"[{tag}t{i}]" for i in range(n))
        parts.append(f"{c_in}concat=n={n}:v=1:a=0{out_lbl}")

    return ";".join(parts) + ";", "[v_cut]", a_lbl


def _write_wav(path: Path, samples: np.ndarray, sr: int = 44100) -> None:
    arr = np.clip(samples, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def ensure_starter_sfx(sfx_dir: Optional[Path] = None) -> dict[str, Path]:
    """Ensure starter procedural SFX WAVs (pop, whoosh, boom) exist in assets/sfx/."""
    d = sfx_dir or (ASSETS_DIR / "sfx")
    d.mkdir(parents=True, exist_ok=True)
    sr = 44100

    pop_p = d / "pop.wav"
    if not pop_p.is_file():
        t = np.linspace(0, 0.12, int(sr * 0.12), endpoint=False)
        freq = 320.0 + 520.0 * np.exp(-32.0 * t)
        env = np.exp(-28.0 * t) * np.minimum(1.0, t / 0.008)
        _write_wav(pop_p, 0.65 * env * np.sin(2 * np.pi * freq * t), sr)

    whoosh_p = d / "whoosh.wav"
    if not whoosh_p.is_file():
        rng = np.random.default_rng(7)
        t = np.linspace(0, 0.28, int(sr * 0.28), endpoint=False)
        noise = rng.standard_normal(t.size)
        b, a = butter(3, [400.0 / (sr / 2), 3200.0 / (sr / 2)], btype="band")
        shaped = filtfilt(b, a, noise)
        shaped /= max(1e-5, float(np.max(np.abs(shaped))))
        env = np.sin(np.pi * (t / 0.28)) ** 1.6
        _write_wav(whoosh_p, 0.55 * env * shaped, sr)

    boom_p = d / "boom.wav"
    if not boom_p.is_file():
        t = np.linspace(0, 0.45, int(sr * 0.45), endpoint=False)
        phase = 2 * np.pi * np.cumsum(48.0 + 115.0 * np.exp(-16.0 * t)) / sr
        env = np.exp(-7.5 * t) * np.minimum(1.0, t / 0.01)
        _write_wav(boom_p, 0.8 * env * np.sin(phase), sr)

    return {"pop": pop_p, "whoosh": whoosh_p, "boom": boom_p}


def build_audio_post_filter(
    edit_plan: dict,
    cfg: dict,
    audio_start_idx: int = 1,
    webcam_audio_idx: Optional[int] = None,
    has_hook: bool = False,
    sfx_dir: Optional[Path] = None,
) -> dict:
    """Build multi-track audio filtergraph (webcam mix, event SFX, BGM ducking, loudnorm)."""
    ecfg = cfg.get("editing", {})
    has_audio = bool(edit_plan.get("has_audio", True))
    base_lbl = edit_plan.get("audio_label") or ("0:a:0?" if has_audio else None)
    edited_dur = max(0.2, float(edit_plan.get("edited_duration_s", 1.0)))

    sfx_enabled = bool(ecfg.get("sfx_enabled", True))
    sfx_vol = float(ecfg.get("sfx_volume", 0.35))
    bgm_cfg = str(ecfg.get("bgm_path", "") or "").strip()
    bgm_path = None
    if bgm_cfg:
        cand = Path(bgm_cfg)
        if not cand.is_absolute():
            cand = ROOT / cand
        if cand.is_file():
            bgm_path = cand
    elif ecfg.get("bgm_auto", False):
        bgm_dir = ASSETS_DIR / "bgm"
        for ext in ("*.wav", "*.mp3", "*.m4a", "*.aac"):
            found = sorted(bgm_dir.glob(ext))
            if found:
                bgm_path = found[0]
                break

    # Collect triggered SFX events: (t_sec, wav_path)
    sfx_triggers: list[tuple[float, Path]] = []
    if sfx_enabled and (base_lbl or webcam_audio_idx is not None):
        sfx_map = ensure_starter_sfx(sfx_dir)
        if has_hook and "pop" in sfx_map:
            sfx_triggers.append((0.05, sfx_map["pop"]))
        last_w = -10.0
        for jt in (edit_plan.get("jump_cut_times") or []):
            if jt - last_w >= 1.5 and len(sfx_triggers) < 8 and "whoosh" in sfx_map:
                sfx_triggers.append((max(0.0, float(jt) - 0.12), sfx_map["whoosh"]))
                last_w = float(jt)
        last_b = -10.0
        for ev in (edit_plan.get("audio_events") or []):
            et = float(ev["t"])
            if et - last_b >= 2.0 and len(sfx_triggers) < 10 and "boom" in sfx_map:
                sfx_triggers.append((et, sfx_map["boom"]))
                last_b = et

    # Fast path when no complex audio graph is required
    is_cut = bool(edit_plan.get("concat_prefix"))
    if not is_cut and webcam_audio_idx is None and not sfx_triggers and bgm_path is None:
        return {"extra_inputs": [], "audio_filter": "", "audio_label": base_lbl}

    parts: list[str] = []
    extra_inputs: list[list[str]] = []
    cur_idx = int(audio_start_idx)

    # 1. Base dialogue (optionally mixing separate webcam mic + attenuated gameplay)
    if webcam_audio_idx is not None and has_audio:
        src0 = base_lbl if str(base_lbl).startswith("[") else "[0:a]"
        parts.append(f"{src0}volume=0.35[agp];[{webcam_audio_idx}:a]volume=1.0[amic];[amic][agp]amix=inputs=2:duration=first:normalize=0[avoice]")
        voice_lbl = "[avoice]"
    elif webcam_audio_idx is not None:
        parts.append(f"[{webcam_audio_idx}:a]volume=1.0[avoice]")
        voice_lbl = "[avoice]"
    elif base_lbl:
        voice_lbl = base_lbl if str(base_lbl).startswith("[") else "[0:a]"
    else:
        return {"extra_inputs": [], "audio_filter": "", "audio_label": None}

    # 2. Event-triggered SFX via adelay + amix
    if sfx_triggers:
        sfx_labels: list[str] = []
        for idx, (t_s, wav_p) in enumerate(sfx_triggers):
            extra_inputs.append(["-i", str(wav_p)])
            ms = max(0, int(round(t_s * 1000)))
            lbl = f"[sfx{idx}]"
            parts.append(f"[{cur_idx}:a]adelay={ms}|{ms},volume={sfx_vol:.2f}{lbl}")
            sfx_labels.append(lbl)
            cur_idx += 1
        mix_in = voice_lbl + "".join(sfx_labels)
        parts.append(f"{mix_in}amix=inputs={1 + len(sfx_labels)}:duration=first:normalize=0[awithsfx]")
        voice_lbl = "[awithsfx]"

    # 3. Optional BGM loop with sidechaincompress ducking under dialogue
    if bgm_path is not None:
        bgm_vol = float(ecfg.get("bgm_volume", 0.22))
        extra_inputs.append(["-stream_loop", "-1", "-i", str(bgm_path)])
        parts.append(f"{voice_lbl}asplit=2[aref][adry]")
        parts.append(f"[{cur_idx}:a]volume={bgm_vol:.2f},atrim=duration={edited_dur:.3f},asetpts=PTS-STARTPTS[bgmr]")
        parts.append("[bgmr][aref]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[bgmd]")
        parts.append("[adry][bgmd]amix=inputs=2:duration=first:normalize=0[amixed]")
        voice_lbl = "[amixed]"
        cur_idx += 1

    parts.append(f"{voice_lbl}loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[a]")
    return {"extra_inputs": extra_inputs, "audio_filter": ";".join(parts), "audio_label": "[a]"}


def build_edit_plan(
    raw_path: Path,
    offset_s: float,
    duration_s: float,
    clip_id: int,
    cfg: dict,
    word_spans: Optional[list[list]] = None,
    audio_events: Optional[list[dict]] = None,
    has_separate_webcam: bool = False,
) -> dict:
    """Create the edit_plan.json dictionary for a clip slice."""
    keeps = build_keep_segments(raw_path, offset_s, duration_s, cfg)
    mapper = TimelineMapper(keeps)
    remapped_words = mapper.remap_intervals(word_spans or [], min_dur=0.03)
    if audio_events is None:
        from signals import scan_audio_signals
        audio_events = scan_audio_signals(raw_path, cfg, offset_s=offset_s, duration_s=duration_s).get("events", [])
    remapped_events = mapper.remap_events(audio_events)
    has_aud = has_audio_stream(raw_path)
    extra_vid = [("1:v", "[w_cut]")] if has_separate_webcam else None
    prefix, v_lbl, a_lbl = build_concat_prefix(keeps, has_audio=has_aud, extra_video_streams=extra_vid)
    return {
        "clip_id": clip_id,
        "raw_path": str(raw_path),
        "offset_s": round(float(offset_s), 3),
        "mode": str(cfg.get("content_mode", "standard")).lower(),
        "raw_duration_s": round(duration_s, 3),
        "edited_duration_s": mapper.total_duration,
        "keep_segments": keeps,
        "jump_cut_times": mapper.jump_cut_times(),
        "concat_prefix": prefix,
        "video_label": v_lbl,
        "audio_label": a_lbl,
        "has_audio": has_aud,
        "word_spans": remapped_words,
        "audio_events": remapped_events,
        "overlay_tracks": [],
    }


def _fcpx_time(sec: float, fps: int = 30) -> str:
    frames = max(0, int(round(float(sec) * fps)))
    return f"{frames * 100}/{fps * 100}s"


def export_fcpxml(
    edit_plan: dict,
    output_path: Path,
    width: int = 720,
    height: int = 1280,
    fps: int = 30,
    clip_name: Optional[str] = None,
) -> Path:
    """Export an edit_plan dictionary to FCPXML v1.9 with cut segments and signal markers."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw_src = edit_plan.get("raw_path") or ""
    src_uri = Path(raw_src).resolve().as_uri() if raw_src else "file:///source.mp4"
    cid = edit_plan.get("clip_id", 1)
    title = clip_name or f"clip_{cid}"
    offset_s = float(edit_plan.get("offset_s", 0.0))
    total_dur = float(edit_plan.get("edited_duration_s", edit_plan.get("raw_duration_s", 1.0)))
    src_total = offset_s + float(edit_plan.get("raw_duration_s", total_dur))
    keeps = edit_plan.get("keep_segments") or [[0.0, total_dur]]
    frame_dur = f"100/{fps * 100}s"

    root = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources, "format", id="r1", name=f"FFVideoFormat{width}x{height}p{fps}",
        frameDuration=frame_dur, width=str(int(width)), height=str(int(height)),
    )
    ET.SubElement(
        resources, "asset", id="r2", name=Path(raw_src).name if raw_src else f"src_{cid}",
        start="0s", duration=_fcpx_time(src_total, fps), hasVideo="1", hasAudio="1",
        format="r1", src=src_uri,
    )

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name="Clippings Export")
    project = ET.SubElement(event, "project", name=title)
    sequence = ET.SubElement(project, "sequence", format="r1", duration=_fcpx_time(total_dur, fps))
    spine = ET.SubElement(sequence, "spine")

    events = edit_plan.get("audio_events") or []
    acc = 0.0
    for idx, (ks, ke) in enumerate(keeps):
        seg_dur = max(0.03, float(ke) - float(ks))
        seg_start = offset_s + float(ks)
        ac = ET.SubElement(
            spine, "asset-clip", ref="r2",
            offset=_fcpx_time(acc, fps),
            name=f"{title}_seg{idx + 1}",
            duration=_fcpx_time(seg_dur, fps),
            start=_fcpx_time(seg_start, fps),
            format="r1",
        )
        seg_end_out = acc + seg_dur
        for ev in events:
            et = float(ev.get("t", -1.0))
            if acc <= et <= seg_end_out + 1e-6:
                local_src_t = seg_start + (et - acc)
                kind = str(ev.get("kind", "AUDIO_PEAK")).upper()
                delta = ev.get("delta_db")
                note = f"{kind} (+{delta:.1f}dB)" if delta is not None else kind
                ET.SubElement(
                    ac, "marker", start=_fcpx_time(local_src_t, fps),
                    duration=frame_dur, value=note,
                )
        acc = seg_end_out

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(out_p, encoding="utf-8", xml_declaration=True)
    return out_p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input")
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--clip-id", type=int, default=0)
    ap.add_argument("--config", required=True)
    ap.add_argument("--words-json", default="[]")
    ap.add_argument("--events-json", default="null")
    ap.add_argument("--separate-webcam", action="store_true")
    ap.add_argument("--audio-plan", help="Existing edit_plan JSON to augment with audio post filter")
    ap.add_argument("--audio-start-idx", type=int, default=1)
    ap.add_argument("--webcam-path", help="Optional separate webcam path for audio stream check")
    ap.add_argument("--has-hook", action="store_true")
    ap.add_argument("--fcpxml-out", help="Write FCPXML v1.9 from an existing edit_plan JSON")
    ap.add_argument("--fcpxml-width", type=int, default=720)
    ap.add_argument("--fcpxml-height", type=int, default=1280)
    ap.add_argument("--clip-start", type=float, default=None)
    ap.add_argument("--clip-end", type=float, default=None)
    ap.add_argument("--lines-json", default="[]")
    ap.add_argument("--src-words-json", default="[]")
    ap.add_argument("--max-avail-dur", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.loads(a.config)
    if a.fcpxml_out:
        ep = json.loads(Path(a.fcpxml_out).read_text(encoding="utf-8"))
        export_fcpxml(ep, Path(a.out), width=a.fcpxml_width, height=a.fcpxml_height)
        return
    if a.audio_plan:
        ep = json.loads(Path(a.audio_plan).read_text(encoding="utf-8"))
        wb_idx = 1 if (a.webcam_path and has_audio_stream(a.webcam_path)) else None
        ap_res = build_audio_post_filter(
            ep, cfg, audio_start_idx=a.audio_start_idx, webcam_audio_idx=wb_idx, has_hook=a.has_hook
        )
        Path(a.out).write_text(json.dumps(ap_res, indent=2), encoding="utf-8")
        return

    words = json.loads(Path(a.words_json).read_text(encoding="utf-8")) if Path(a.words_json).is_file() else json.loads(a.words_json)
    events = json.loads(Path(a.events_json).read_text(encoding="utf-8")) if Path(a.events_json).is_file() else json.loads(a.events_json)
    lines = json.loads(Path(a.lines_json).read_text(encoding="utf-8")) if Path(a.lines_json).is_file() else json.loads(a.lines_json)
    src_words = json.loads(Path(a.src_words_json).read_text(encoding="utf-8")) if Path(a.src_words_json).is_file() else json.loads(a.src_words_json)

    eff_duration = a.duration
    snap_meta = {"snapped_end_s": a.clip_end, "ends_with_punctuation": False, "end_pause_gap_s": 0.0, "snapped": False}
    if a.clip_start is not None and a.clip_end is not None:
        snap_meta = analyze_clip_ending(a.clip_end, lines, src_words, cfg)
        snapped_end = float(snap_meta["snapped_end_s"])
        if a.max_avail_dur is not None:
            snapped_end = min(snapped_end, a.clip_start + max(0.5, float(a.max_avail_dur)))
        snapped_end = max(a.clip_start + 0.5, snapped_end)
        snap_meta["snapped_end_s"] = round(snapped_end, 3)
        eff_duration = snapped_end - a.clip_start
        # Expand relative word spans if snapping extended past original clip end
        if src_words:
            words = [
                [max(0.0, float(s) - a.clip_start), min(eff_duration, float(e) - a.clip_start), t]
                for s, e, t in src_words
                if float(e) > a.clip_start and float(s) < snapped_end
            ]

    plan = build_edit_plan(
        Path(a.input).resolve(), a.offset, eff_duration, a.clip_id, cfg,
        word_spans=words, audio_events=events, has_separate_webcam=a.separate_webcam,
    )
    plan["snapped_end_s"] = snap_meta["snapped_end_s"]
    plan["ends_with_punctuation"] = snap_meta["ends_with_punctuation"]
    plan["end_pause_gap_s"] = snap_meta["end_pause_gap_s"]
    Path(a.out).write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
