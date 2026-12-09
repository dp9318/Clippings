#!/usr/bin/env python3
"""Content-aware face detection, tracking, and multi-mode composition planner.

Uses OpenCV (FaceDetectorYN / YuNet) and NumPy (already installed in the
environment) while keeping clipper.py strictly Python standard-library only.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


ASPECT_DIMS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
}

LETTERBOX_RATIOS: dict[str, float] = {
    "5:4": 5.0 / 4.0,
    "4:3": 4.0 / 3.0,
    "2:1": 2.0 / 1.0,
}


def resolve_output_dims(
    cfg: dict,
    aspect_ratio: Optional[str] = None,
    explicit: bool = False,
) -> tuple[int, int]:
    """Resolve output (W, H) from explicit aspect_ratio or config defaults."""
    ratio = (aspect_ratio or cfg.get("aspect_ratio") or "").strip()
    if explicit and ratio in ASPECT_DIMS:
        return ASPECT_DIMS[ratio]
    if ratio in ("4:5", "1:1"):
        return ASPECT_DIMS[ratio]
    return int(cfg["out_width"]), int(cfg["out_height"])


def even(n: float | int) -> int:
    """Round to nearest even integer (minimum 2) for YUV420p compatibility."""
    return max(2, int(round(n / 2.0)) * 2)


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


@dataclass
class FaceObs:
    """Single sampled face observation in source pixel coordinates."""
    t: float
    x: float
    y: float
    w: float
    h: float
    score: float
    mouth_y: Optional[float] = None
    eye_y: Optional[float] = None
    eye_mid_x: Optional[float] = None
    nose_x: Optional[float] = None
    activity: float = 0.0

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)


@dataclass
class FaceTrack:
    """Persistent face track across sampled video timestamps."""
    track_id: int
    obs: list[FaceObs] = field(default_factory=list)

    @property
    def median_area(self) -> float:
        if not self.obs:
            return 0.0
        return float(np.median([o.area for o in self.obs]))

    @property
    def median_cx(self) -> float:
        return float(np.median([o.cx for o in self.obs]))

    @property
    def motion_std(self) -> float:
        if len(self.obs) < 2:
            return 0.0
        cxs = [o.cx for o in self.obs]
        cys = [o.cy for o in self.obs]
        return float(np.std(cxs) + np.std(cys))

    @property
    def mean_activity(self) -> float:
        if not self.obs:
            return 0.0
        return float(np.mean([o.activity for o in self.obs]))

    @property
    def has_landmarks(self) -> bool:
        return any(o.nose_x is not None and o.eye_y is not None for o in self.obs)

    @property
    def landmark_jitter(self) -> float:
        if len(self.obs) < 2:
            return 0.0
        if not self.has_landmarks:
            return self.motion_std * 0.5
        stds: list[float] = []
        for series in (
            [o.nose_x for o in self.obs if o.nose_x is not None],
            [o.eye_mid_x for o in self.obs if o.eye_mid_x is not None],
            [o.eye_y for o in self.obs if o.eye_y is not None],
            [o.mouth_y for o in self.obs if o.mouth_y is not None],
        ):
            if len(series) >= 2:
                stds.append(float(np.std(series)))
        return float(np.mean(stds)) if stds else 0.0

    @property
    def activity_score(self) -> float:
        if not self.obs:
            return 0.0
        return self.mean_activity + self.motion_std * 0.05


def ensure_model() -> Path:
    """Ensure the lightweight 228 KB YuNet ONNX model exists locally."""
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 100_000:
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


class YuNetDetector:
    """Lightweight OpenCV FaceDetectorYN wrapper running on downscaled frames."""

    def __init__(self, conf_thresh: float = 0.55, analysis_width: int = 640):
        self.model_path = ensure_model()
        self.conf_thresh = conf_thresh
        self.analysis_width = analysis_width
        self._det = None
        self._det_size = None

    def detect(self, frame_bgr: np.ndarray, t: float) -> list[FaceObs]:
        h_src, w_src = frame_bgr.shape[:2]
        scale = min(1.0, self.analysis_width / float(w_src))
        aw, ah = max(32, int(round(w_src * scale))), max(32, int(round(h_src * scale)))
        img = cv2.resize(frame_bgr, (aw, ah)) if scale < 1.0 else frame_bgr
        if self._det is None or self._det_size != (aw, ah):
            self._det = cv2.FaceDetectorYN.create(
                str(self.model_path), "", (aw, ah), self.conf_thresh, 0.3, 15
            )
            self._det_size = (aw, ah)
        _, raw = self._det.detect(img)
        if raw is None or len(raw) == 0:
            return []
        inv = 1.0 / scale
        out: list[FaceObs] = []
        for row in raw:
            fx, fy, fw, fh = [float(v) * inv for v in row[:4]]
            if fw <= 2 or fh <= 2:
                continue
            re_x, re_y, le_x, le_y, nx, ny, rm_x, rm_y, lm_x, lm_y = [
                float(v) * inv for v in row[4:14]
            ]
            score = float(row[14])
            out.append(
                FaceObs(
                    t=t,
                    x=clamp(fx, 0.0, w_src - 2.0),
                    y=clamp(fy, 0.0, h_src - 2.0),
                    w=min(fw, w_src - max(0.0, fx)),
                    h=min(fh, h_src - max(0.0, fy)),
                    score=score,
                    eye_y=(re_y + le_y) * 0.5,
                    eye_mid_x=(re_x + le_x) * 0.5,
                    nose_x=nx,
                    mouth_y=(rm_y + lm_y) * 0.5,
                )
            )
        return out


def _iou(a: FaceObs, b: FaceObs) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def sample_video_analysis(
    video_path: Path | str,
    offset_s: float,
    duration_s: float,
    sample_fps: float = 4.0,
    conf_thresh: float = 0.55,
    detector: Optional[object] = None,
    roi: Optional[tuple[int, int, int, int]] = None,
) -> tuple[int, int, float, list[list[FaceObs]], list[int]]:
    """Sample frames across [offset_s, offset_s + duration_s], detect faces and scene cuts.

    Returns (src_w, src_h, src_fps, samples, cut_indices).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        det = detector or YuNetDetector(conf_thresh=conf_thresh)
        step_s = 1.0 / max(0.5, sample_fps)
        t_rel = 0.0
        prev_gray = None
        prev_hist = None
        prev_thumb = None
        samples: list[list[FaceObs]] = []
        cut_indices: list[int] = []
        idx = 0
        while t_rel <= max(0.0, duration_s - 0.05):
            abs_ms = max(0.0, (offset_s + t_rel) * 1000.0)
            cap.set(cv2.CAP_PROP_POS_MSEC, abs_ms)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ox, oy = 0, 0
            work = frame
            if roi is not None:
                rx, ry, rw, rh = roi
                rx = int(clamp(rx, 0, src_w - 2))
                ry = int(clamp(ry, 0, src_h - 2))
                rw = int(clamp(rw, 2, src_w - rx))
                rh = int(clamp(rh, 2, src_h - ry))
                work = frame[ry:ry + rh, rx:rx + rw]
                ox, oy = rx, ry
            gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
            # Fast scene-cut check on 160x90 HSV histogram + gray diff
            small_bgr = cv2.resize(work, (160, 90))
            hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            thumb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
            if prev_hist is not None and prev_thumb is not None:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                mad = float(np.mean(cv2.absdiff(thumb, prev_thumb)))
                if corr < 0.72 or mad > 28.0:
                    if not cut_indices or idx - cut_indices[-1] >= 2:
                        cut_indices.append(idx)
            prev_hist, prev_thumb = hist, thumb

            obs_list = det.detect(work, t_rel)
            for ob in obs_list:
                if prev_gray is not None and prev_gray.shape == gray.shape:
                    mx0 = int(clamp(ob.x + ob.w * 0.2, 0, gray.shape[1] - 2))
                    mx1 = int(clamp(ob.x + ob.w * 0.8, mx0 + 1, gray.shape[1]))
                    my0 = int(clamp(ob.y + ob.h * 0.22, 0, gray.shape[0] - 2))
                    my1 = int(clamp(ob.y + ob.h * 0.92, my0 + 1, gray.shape[0]))
                    diff = cv2.absdiff(gray[my0:my1, mx0:mx1], prev_gray[my0:my1, mx0:mx1])
                    ob.activity = float(np.mean(diff))
                if ox or oy:
                    ob.x += ox
                    ob.y += oy
                    if ob.eye_mid_x is not None:
                        ob.eye_mid_x += ox
                    if ob.nose_x is not None:
                        ob.nose_x += ox
                    if ob.eye_y is not None:
                        ob.eye_y += oy
                    if ob.mouth_y is not None:
                        ob.mouth_y += oy
            prev_gray = gray
            samples.append(obs_list)
            t_rel += step_s
            idx += 1
        return src_w, src_h, src_fps, samples, cut_indices
    finally:
        cap.release()


def sample_video_faces(
    video_path: Path | str,
    offset_s: float,
    duration_s: float,
    sample_fps: float = 4.0,
    conf_thresh: float = 0.55,
    detector: Optional[object] = None,
    roi: Optional[tuple[int, int, int, int]] = None,
) -> tuple[int, int, float, list[list[FaceObs]]]:
    """Sample frames across [offset_s, offset_s + duration_s] and detect faces."""
    src_w, src_h, src_fps, samples, _ = sample_video_analysis(
        video_path, offset_s, duration_s, sample_fps, conf_thresh, detector, roi
    )
    return src_w, src_h, src_fps, samples


def track_faces(
    samples: list[list[FaceObs]],
    src_w: int,
    src_h: int,
    max_gap_s: float = 1.5,
    min_hits: int = 2,
) -> list[FaceTrack]:
    """Associate sampled detections into persistent FaceTracks."""
    tracks: list[FaceTrack] = []
    next_id = 1
    diag = math.hypot(src_w, src_h)
    for obs_list in samples:
        used_tracks: set[int] = set()
        # Greedily match largest faces first
        for ob in sorted(obs_list, key=lambda o: o.area, reverse=True):
            best_tr = None
            best_score = -1.0
            for tr in tracks:
                if tr.track_id in used_tracks:
                    continue
                last = tr.obs[-1]
                dt = ob.t - last.t
                if dt > max_gap_s:
                    continue
                iou = _iou(last, ob)
                dist = math.hypot(ob.cx - last.cx, ob.cy - last.cy) / max(1.0, diag)
                max_dist = 0.16 + 0.08 * min(1.5, max(0.0, dt))
                if iou >= 0.15 or dist <= max_dist:
                    score = iou * 2.0 + (1.0 - dist)
                    if score > best_score:
                        best_score = score
                        best_tr = tr
            if best_tr is not None:
                best_tr.obs.append(ob)
                used_tracks.add(best_tr.track_id)
            else:
                tr = FaceTrack(track_id=next_id, obs=[ob])
                next_id += 1
                tracks.append(tr)
                used_tracks.add(tr.track_id)
    valid = [tr for tr in tracks if len(tr.obs) >= min_hits]
    if not valid and tracks:
        valid = [max(tracks, key=lambda tr: len(tr.obs))]
    return valid


def _is_static_corner_avatar(tr: FaceTrack, all_tracks: list[FaceTrack], src_w: int, src_h: int) -> bool:
    """Reject small static overlay avatars or tiny background props/statues when a real speaker exists."""
    if len(all_tracks) <= 1:
        return False
    max_area = max(t.median_area for t in all_tracks)
    if tr.median_area >= 0.45 * max_area:
        return False
    cx = tr.median_cx
    cy = float(np.median([o.cy for o in tr.obs]))
    in_corner = (cx < src_w * 0.16 or cx > src_w * 0.84) and (cy < src_h * 0.22 or cy > src_h * 0.78)
    mean_score = float(np.mean([o.score for o in tr.obs])) if tr.obs else 0.0
    tiny_bg_prop = tr.median_area < 0.14 * max_area and mean_score < 0.80
    tiny_static_prop = tr.median_area < 0.20 * max_area and tr.motion_std < 3.5 and mean_score < 0.80
    return (in_corner and tr.motion_std < 3.5) or tiny_bg_prop or tiny_static_prop


def is_live_speaker_track(
    tr: FaceTrack,
    all_tracks: list[FaceTrack],
    src_w: int,
    src_h: int,
    pcfg: Optional[dict] = None,
) -> bool:
    """Return True if track passes area, background-prop, and temporal liveness checks."""
    if not tr.obs:
        return False
    cfg_p = pcfg or {}
    min_ratio = float(cfg_p.get("min_face_area_ratio", 0.008))
    if (tr.median_area / max(1.0, float(src_w * src_h))) < min_ratio:
        return False
    if _is_static_corner_avatar(tr, all_tracks, src_w, src_h):
        return False
    if tr.has_landmarks and len(tr.obs) >= 2:
        min_act = float(cfg_p.get("min_face_activity", 1.2))
        min_jit = float(cfg_p.get("min_landmark_jitter", 0.6))
        if tr.mean_activity < min_act and tr.landmark_jitter < min_jit:
            return False
    return True


def compute_locked_scene_crop(
    obs_list: list[FaceObs],
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    cfg: dict,
    wide_scale: float = 1.35,
    default_crop_x_frac: float = 0.5,
    max_width_cap: Optional[int] = None,
    bounds: Optional[tuple[float, float, float, float]] = None,
) -> tuple[float, float, int, int]:
    """Compute one locked, headroom-safe wider crop window from median scene face positions."""
    bx0, by0, bx1, by1 = bounds if bounds is not None else (0.0, 0.0, float(src_w), float(src_h))
    bw = max(4.0, bx1 - bx0)
    bh = max(4.0, by1 - by0)
    aspect = target_w / float(target_h)
    avail_w = min(bw, float(max_width_cap)) if max_width_cap is not None else bw
    max_cw = even(min(avail_w, bh * aspect))
    max_ch = even(max_cw / aspect)
    if max_ch > bh:
        max_ch = even(bh)
        max_cw = even(max_ch * aspect)

    if not obs_list:
        cw, ch = max_cw, max_ch
        x = clamp(bx0 + (bw - cw) * default_crop_x_frac, bx0, max(bx0, bx1 - cw))
        y = clamp(by0 + (bh - ch) * 0.5, by0, max(by0, by1 - ch))
        return x, y, cw, ch

    med_x = float(np.median([o.x for o in obs_list]))
    med_y = float(np.median([o.y for o in obs_list]))
    med_w = float(np.median([o.w for o in obs_list]))
    med_h = float(np.median([o.h for o in obs_list]))
    med_ob = FaceObs(t=0.0, x=med_x, y=med_y, w=med_w, h=med_h, score=1.0)
    _, _, base_cw, base_ch = compute_face_crop_box(med_ob, src_w, src_h, target_w, target_h, cfg, max_width_cap)
    scale = max(1.0, float(wide_scale))
    ch = even(clamp(base_ch * scale, base_ch, max_ch))
    cw = even(min(avail_w, ch * aspect))
    ch = even(cw / aspect)
    if ch > max_ch:
        ch = max_ch
        cw = even(ch * aspect)

    x = clamp(med_ob.cx - cw * 0.5, bx0, max(bx0, bx1 - cw))
    headroom = float(cfg.get("headroom_top_frac", 0.20))
    y = med_ob.y - headroom * ch
    if med_ob.y - med_ob.h * 0.55 < y:
        y = med_ob.y - med_ob.h * 0.55
    if med_ob.y + med_ob.h * 1.35 > y + ch:
        y = (med_ob.y + med_ob.h * 1.35) - ch
    y = clamp(y, by0, max(by0, by1 - ch))
    return x, y, cw, ch


def choose_letterbox_ratio(
    tracks: list[FaceTrack],
    src_w: int,
    src_h: int,
    cfg: dict,
    forced_ratio: str = "auto",
) -> Optional[str]:
    """Select 5:4, 4:3, or 2:1 black-bar letterbox ratio for group or wide shots, or None."""
    pcfg = cfg.get("podcast", {})
    fr = str(forced_ratio or pcfg.get("content_ratio", "auto") or "auto").strip().lower()
    if fr in LETTERBOX_RATIOS:
        return fr
    if fr == "full" or not pcfg.get("letterbox_enabled", True):
        return None
    if not tracks:
        return None

    wide_scale = max(1.0, float(pcfg.get("wide_frame_scale", 1.35)))
    sx0_list, sy0_list, sx1_list, sy1_list = [], [], [], []
    med_ws: list[float] = []
    for tr in tracks:
        if not tr.obs:
            continue
        mx = float(np.median([o.x for o in tr.obs]))
        my = float(np.median([o.y for o in tr.obs]))
        mw = float(np.median([o.w for o in tr.obs]))
        mh = float(np.median([o.h for o in tr.obs]))
        mcx = mx + mw * 0.5
        sx0_list.append(max(0.0, mcx - mw * 1.15 * wide_scale))
        sx1_list.append(min(float(src_w), mcx + mw * 1.15 * wide_scale))
        sy0_list.append(max(0.0, my - mh * 0.65))
        sy1_list.append(min(float(src_h), my + mh * 1.65))
        med_ws.append(mw)
    if not sx0_list:
        return None

    ux0, ux1 = min(sx0_list), max(sx1_list)
    uy0, uy1 = min(sy0_list), max(sy1_list)
    padded_w = max(4.0, ux1 - ux0)
    padded_h = max(4.0, uy1 - uy0)

    out_w, out_h = resolve_output_dims(cfg)
    vertical_crop_w = src_h * (out_w / float(out_h))
    single_trig = float(pcfg.get("letterbox_single_trigger_width_ratio", 0.42))

    trigger = False
    if len(tracks) >= 3:
        trigger = True
    elif len(tracks) == 2:
        cxs = sorted(t.median_cx for t in tracks)
        max_fw = max(med_ws) if med_ws else 80.0
        if abs(cxs[1] - cxs[0]) < max(max_fw * 1.6, src_w * 0.24):
            trigger = True
    elif len(tracks) == 1:
        if padded_w > max(src_w * single_trig, vertical_crop_w * 1.15):
            trigger = True

    if not trigger:
        return None

    needed_ar = padded_w / padded_h
    allowed = set(pcfg.get("letterbox_ratios") or ["5:4", "4:3", "2:1"])
    if needed_ar >= 1.65 and "2:1" in allowed:
        return "2:1"
    if needed_ar >= 1.28 and "4:3" in allowed:
        return "4:3"
    if "5:4" in allowed:
        return "5:4"
    return "4:3" if "4:3" in allowed else ("2:1" if "2:1" in allowed else None)


def compute_letterbox_crop(
    obs_list: list[FaceObs],
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    ratio_str: str,
    cfg: dict,
) -> dict:
    """Compute a locked union crop at ratio_str padded with solid black bars to out_w x out_h."""
    pcfg = cfg.get("podcast", {})
    ar = LETTERBOX_RATIOS.get(ratio_str, 4.0 / 3.0)
    wide_scale = max(1.0, float(pcfg.get("wide_frame_scale", 1.35)))
    lb_color = str(pcfg.get("letterbox_color", "black") or "black")

    content_w = even(out_w)
    content_h = even(min(out_h, round(content_w / ar)))
    pad_y = max(0, (out_h - content_h) // 2)

    if obs_list:
        ux0 = max(0.0, min(o.x - o.w * 0.8 * wide_scale for o in obs_list))
        ux1 = min(float(src_w), max(o.x + o.w * (1.0 + 0.8 * wide_scale) for o in obs_list))
        uy0 = max(0.0, min(o.y - o.h * 0.6 for o in obs_list))
        uy1 = min(float(src_h), max(o.y + o.h * 1.5 for o in obs_list))
        ucx = (ux0 + ux1) * 0.5
        ucy = (uy0 + uy1) * 0.5
        need_w = max(ux1 - ux0, src_w * 0.55)
        need_h = uy1 - uy0
    else:
        ucx, ucy = src_w * 0.5, src_h * 0.5
        need_w, need_h = float(src_w), float(src_h)

    cw = even(clamp(need_w, 64, src_w))
    ch = even(cw / ar)
    if ch < need_h and need_h <= src_h:
        ch = even(min(src_h, need_h))
        cw = even(min(src_w, ch * ar))
    if ch > src_h:
        ch = even(src_h)
        cw = even(min(src_w, ch * ar))
        ch = even(cw / ar)

    x0 = int(round(clamp(ucx - cw * 0.5, 0.0, max(0.0, float(src_w - cw)))))
    y0 = int(round(clamp(ucy - ch * 0.5, 0.0, max(0.0, float(src_h - ch)))))
    chain = (
        f"crop={cw}:{ch}:{x0}:{y0},"
        f"scale={content_w}:{content_h}:flags=lanczos,"
        f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:color={lb_color},setsar=1"
    )
    return {
        "x": x0, "y": y0, "cw": cw, "ch": ch,
        "content_w": content_w, "content_h": content_h, "pad_y": pad_y,
        "ratio": ratio_str, "chain": chain,
    }


def compute_visual_surprise_score(tracks: list[FaceTrack]) -> float:
    """Compute a 0-10 visual surprise score from landmark head-jerk + mouth-activity spikes."""
    if not tracks:
        return 0.0
    best = 0.0
    for tr in tracks:
        if not tr.obs:
            continue
        acts = [o.activity for o in tr.obs]
        p90_act = float(np.percentile(acts, 90)) if acts else 0.0
        peak_act = max(acts) if acts else 0.0
        jerks: list[float] = []
        for a, b in zip(tr.obs, tr.obs[1:]):
            dt = max(0.05, b.t - a.t)
            ax = a.eye_mid_x if a.eye_mid_x is not None else a.cx
            ay = a.eye_y if a.eye_y is not None else a.cy
            bx = b.eye_mid_x if b.eye_mid_x is not None else b.cx
            by = b.eye_y if b.eye_y is not None else b.cy
            disp = math.hypot(bx - ax, by - ay) / max(10.0, (a.h + b.h) * 0.5)
            jerks.append(disp / dt)
        peak_jerk = float(np.percentile(jerks, 95)) if jerks else 0.0
        score = min(10.0, p90_act * 0.18 + peak_act * 0.08 + peak_jerk * 2.2)
        if score > best:
            best = score
    return round(best, 3)


def select_primary_track(tracks: list[FaceTrack], src_w: int, src_h: int) -> Optional[FaceTrack]:
    """Select the primary speaker track, deprioritizing static corner avatars."""
    if not tracks:
        return None
    filtered = [t for t in tracks if not _is_static_corner_avatar(t, tracks, src_w, src_h)]
    pool = filtered or tracks
    return max(
        pool,
        key=lambda t: len(t.obs) * (t.median_area ** 0.5) * (1.0 + min(2.0, t.activity_score * 0.1)),
    )


def compute_face_crop_box(
    ob: FaceObs,
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    cfg: dict,
    max_width_cap: Optional[int] = None,
) -> tuple[float, float, int, int]:
    """Compute a headroom-safe, non-over-zoomed crop (x, y, cw, ch) around a face."""
    aspect = target_w / float(target_h)
    max_zoom = float(cfg.get("max_zoom", 1.4))
    headroom_frac = float(cfg.get("headroom_top_frac", 0.20))

    # Base crop fits full source height (or max_width_cap in split-screen podcasts)
    max_ch = src_h
    if max_width_cap is not None:
        max_ch = min(max_ch, int(max_width_cap / aspect))
    max_cw = even(min(src_w, max_ch * aspect))
    max_ch = even(max_cw / aspect)

    # Gentle zoom only when face is relatively small, bounded by max_zoom
    desired_ch = ob.h / 0.26
    min_ch = max_ch / max(1.0, max_zoom)
    ch = even(clamp(desired_ch, min_ch, max_ch))
    cw = even(min(src_w, ch * aspect))
    ch = even(cw / aspect)
    if cw > src_w:
        cw = even(src_w)
        ch = even(cw / aspect)
    if ch > src_h:
        ch = even(src_h)
        cw = even(ch * aspect)

    # Horizontal centering with gentle lead-room in gaze direction
    anchor_x = ob.cx
    if ob.nose_x is not None and ob.eye_mid_x is not None:
        gaze_shift = clamp(ob.nose_x - ob.eye_mid_x, -ob.w * 0.18, ob.w * 0.18)
        anchor_x += gaze_shift * 0.6
    crop_x = clamp(anchor_x - cw * 0.5, 0.0, max(0.0, float(src_w - cw)))

    # Vertical framing: preserve forehead headroom (~0.55*h above top) and chin
    top_target = ob.y - ob.h * 0.55
    desired_y = ob.y - headroom_frac * ch
    # Ensure forehead and chin stay inside crop when crop_h < src_h
    if top_target < desired_y:
        desired_y = top_target
    chin_bottom = ob.y + ob.h * 1.35
    if chin_bottom > desired_y + ch:
        desired_y = chin_bottom - ch
    crop_y = clamp(desired_y, 0.0, max(0.0, float(src_h - ch)))
    return crop_x, crop_y, cw, ch


def compute_crop_trajectory(
    track: Optional[FaceTrack],
    duration_s: float,
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    cfg: dict,
    default_crop_x_frac: float = 0.5,
    max_width_cap: Optional[int] = None,
    sample_fps: float = 4.0,
    cut_times: Optional[list[float]] = None,
) -> tuple[int, int, list[tuple[float, float, float]]]:
    """Generate a temporally smoothed, gap-interpolated (t, x, y) crop trajectory."""
    aspect = target_w / float(target_h)
    max_ch = src_h if max_width_cap is None else min(src_h, int(max_width_cap / aspect))
    fallback_cw = even(min(src_w, max_ch * aspect))
    fallback_ch = even(fallback_cw / aspect)
    fallback_x = clamp((src_w - fallback_cw) * default_crop_x_frac, 0.0, max(0.0, float(src_w - fallback_cw)))
    fallback_y = clamp((src_h - fallback_ch) * 0.5, 0.0, max(0.0, float(src_h - fallback_ch)))

    if track is None or not track.obs:
        return fallback_cw, fallback_ch, [(0.0, fallback_x, fallback_y)]

    # Fixed crop size using median face height so zoom never pumps frame-to-frame
    med_ob = FaceObs(
        t=0.0,
        x=float(np.median([o.x for o in track.obs])),
        y=float(np.median([o.y for o in track.obs])),
        w=float(np.median([o.w for o in track.obs])),
        h=float(np.median([o.h for o in track.obs])),
        score=1.0,
    )
    _, _, cw, ch = compute_face_crop_box(med_ob, src_w, src_h, target_w, target_h, cfg, max_width_cap)
    max_x = max(0.0, float(src_w - cw))
    max_y = max(0.0, float(src_h - ch))

    def target_xy(ob: FaceObs) -> tuple[float, float]:
        anchor_x = ob.cx
        if ob.nose_x is not None and ob.eye_mid_x is not None:
            anchor_x += clamp(ob.nose_x - ob.eye_mid_x, -ob.w * 0.18, ob.w * 0.18) * 0.6
        cx = clamp(anchor_x - cw * 0.5, 0.0, max_x)
        headroom = float(cfg.get("headroom_top_frac", 0.20))
        cy = ob.y - headroom * ch
        if ob.y - ob.h * 0.55 < cy:
            cy = ob.y - ob.h * 0.55
        if ob.y + ob.h * 1.35 > cy + ch:
            cy = (ob.y + ob.h * 1.35) - ch
        return cx, clamp(cy, 0.0, max_y)

    raw_pts = [(o.t, *target_xy(o)) for o in sorted(track.obs, key=lambda o: o.t)]
    ts = [p[0] for p in raw_pts]
    xs = [p[1] for p in raw_pts]
    ys = [p[2] for p in raw_pts]

    # Uniformly resample with linear interpolation across missing-detection gaps
    dt = 1.0 / max(1.0, sample_fps)
    grid_t = list(np.arange(0.0, max(dt, duration_s), dt))
    interp_x = np.interp(grid_t, ts, xs)
    interp_y = np.interp(grid_t, ts, ys)

    # Deadband + EMA + max velocity cap to prevent jitter and sudden snaps
    alpha = float(cfg.get("smooth_alpha", 0.22))
    dead_x = float(cfg.get("deadband_frac", 0.02)) * src_w
    dead_y = float(cfg.get("deadband_frac", 0.02)) * src_h
    max_step_x = float(cfg.get("max_pan_frac_per_s", 0.35)) * src_w * dt
    max_step_y = float(cfg.get("max_pan_frac_per_s", 0.35)) * src_h * dt

    cur_x, cur_y = float(interp_x[0]), float(interp_y[0])
    traj: list[tuple[float, float, float]] = [(0.0, cur_x, cur_y)]
    prev_t = 0.0
    cuts_sorted = sorted(float(ct) for ct in (cut_times or []))
    for t, tx, ty in zip(grid_t[1:], interp_x[1:], interp_y[1:]):
        if any(prev_t < ct <= float(t) + 1e-4 for ct in cuts_sorted):
            cur_x = clamp(float(tx), 0.0, max_x)
            cur_y = clamp(float(ty), 0.0, max_y)
        else:
            dx = 0.0 if abs(tx - cur_x) < dead_x else (tx - cur_x) * alpha
            dy = 0.0 if abs(ty - cur_y) < dead_y else (ty - cur_y) * alpha
            dx = clamp(dx, -max_step_x, max_step_x)
            dy = clamp(dy, -max_step_y, max_step_y)
            cur_x = clamp(cur_x + dx, 0.0, max_x)
            cur_y = clamp(cur_y + dy, 0.0, max_y)
        traj.append((float(t), cur_x, cur_y))
        prev_t = float(t)
    return cw, ch, traj


def write_sendcmd(path: Path, traj: list[tuple], target_filter: str = "crop") -> None:
    """Write FFmpeg sendcmd commands for (t, x, y) or (t, x, y, w, h) crop trajectories."""
    lines: list[str] = []
    last_vals = None
    for pt in traj:
        if len(pt) >= 5:
            t, x, y, w, h = pt[:5]
            vals = (int(round(x)), int(round(y)), even(w), even(h))
            if last_vals is None or any(abs(a - b) >= 1 for a, b in zip(vals, last_vals)):
                ix, iy, iw, ih = vals
                lines.append(
                    f"{t:.3f} {target_filter} w {iw}, {target_filter} h {ih}, "
                    f"{target_filter} x {ix}, {target_filter} y {iy};"
                )
                last_vals = vals
        else:
            t, x, y = pt[:3]
            vals = (int(round(x)), int(round(y)))
            if last_vals is None or abs(vals[0] - last_vals[0]) >= 1 or abs(vals[1] - last_vals[1]) >= 1:
                lines.append(f"{t:.3f} {target_filter} x {vals[0]}, {target_filter} y {vals[1]};")
                last_vals = vals
    if not lines:
        lines.append(f"0.000 {target_filter} x 0, {target_filter} y 0;")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def apply_camera_fx(
    traj: list[tuple[float, float, float]],
    cw: int,
    ch: int,
    src_w: int,
    src_h: int,
    events: list[dict],
    mode: str,
    cfg: dict,
    bounds: Optional[tuple[float, float, float, float]] = None,
) -> list[tuple[float, float, float, float, float]]:
    """Apply eased punch-in zooms and damped micro-shakes on remapped signal events."""
    if not traj:
        return []
    ecfg = cfg.get("editing", {})
    if not ecfg.get("camera_fx", True) or not events:
        return [(t, x, y, float(cw), float(ch)) for t, x, y in traj]

    bx0, by0, bx1, by1 = bounds if bounds is not None else (0.0, 0.0, float(src_w), float(src_h))
    bw = max(4.0, bx1 - bx0)
    bh = max(4.0, by1 - by0)
    cw_c = min(int(cw), even(bw))
    ch_c = min(int(ch), even(bh))

    punch_zoom = clamp(float(ecfg.get("punch_zoom", 1.12)), 1.0, 1.35)
    gaming_zoom = clamp(float(ecfg.get("gaming_punch_zoom", 1.08)), 1.0, 1.25)
    shake_px = clamp(float(ecfg.get("shake_px", 6.0)), 0.0, 20.0)

    pts = sorted(traj, key=lambda p: p[0])
    ts_in = [p[0] for p in pts]
    xs_in = [p[1] for p in pts]
    ys_in = [p[2] for p in pts]
    end_t = ts_in[-1]

    # Sample densely at 20 Hz only inside FX windows around events
    sample_times = set(ts_in)
    fx_windows: list[tuple[float, dict]] = []
    for ev in events:
        et = float(ev["t"])
        kind = ev.get("kind", "loud_spike")
        if (mode == "podcast" and kind == "shock_burst") or kind in ("shock_burst", "loud_spike"):
            fx_windows.append((et, ev))
            for dt in np.arange(-0.25, 1.16, 0.05):
                st = round(clamp(et + float(dt), 0.0, max(0.0, end_t)), 3)
                sample_times.add(st)

    out: list[tuple[float, float, float, float, float]] = []
    for t in sorted(sample_times):
        bx = float(np.interp(t, ts_in, xs_in))
        by = float(np.interp(t, ts_in, ys_in))
        cx = bx + cw_c * 0.5
        cy = by + ch_c * 0.5
        zoom = 1.0
        sx = 0.0
        sy = 0.0

        for et, ev in fx_windows:
            dt = t - et
            kind = ev.get("kind", "loud_spike")
            if -0.25 <= dt <= 1.15:
                # Smoothstep ease-in (-0.25..0.0), hold (0.0..0.45), ease-out (0.45..1.15)
                if dt < 0.0:
                    u = (dt + 0.25) / 0.25
                    env = u * u * (3.0 - 2.0 * u)
                elif dt <= 0.45:
                    env = 1.0
                else:
                    u = 1.0 - (dt - 0.45) / 0.70
                    env = max(0.0, u * u * (3.0 - 2.0 * u))
                target_z = gaming_zoom if mode == "gaming" else punch_zoom
                zoom = max(zoom, 1.0 + (target_z - 1.0) * env)
            if mode == "gaming" and kind == "loud_spike" and 0.0 <= dt <= 0.25:
                damp = math.exp(-7.0 * dt)
                sx += shake_px * damp * math.sin(2.0 * math.pi * 16.0 * dt)
                sy += shake_px * 0.5 * damp * math.cos(2.0 * math.pi * 12.0 * dt)

        zw = min(cw_c, even(cw_c / zoom))
        zh = min(ch_c, even(ch_c / zoom))
        zx = clamp(cx + sx - zw * 0.5, bx0, max(bx0, bx1 - zw))
        zy = clamp(cy + sy - zh * 0.5, by0, max(by0, by1 - zh))
        out.append((t, zx, zy, float(zw), float(zh)))
    return out


# ---------- Composition Strategies ----------

def plan_standard(
    video_path: Path,
    offset_s: float,
    duration_s: float,
    out_dir: Path,
    clip_id: int,
    cfg: dict,
    ass_name: str,
    samples: Optional[tuple[int, int, float, list[list[FaceObs]]]] = None,
) -> dict:
    """Standard mode: face-aware dynamic 9:16 crop with smoothing."""
    W, H = resolve_output_dims(cfg)
    fcfg = cfg.get("framing", {})
    sample_fps = float(fcfg.get("sample_fps", 4.0))
    cut_indices: list[int] = []
    if samples is None:
        src_w, src_h, _, obs_samples = sample_video_faces(
            video_path, offset_s, duration_s, sample_fps=sample_fps,
            conf_thresh=float(fcfg.get("min_confidence", 0.55)),
        )
    elif len(samples) == 5:
        src_w, src_h, _, obs_samples, cut_indices = samples
    else:
        src_w, src_h, _, obs_samples = samples

    tracks = track_faces(obs_samples, src_w, src_h, max_gap_s=float(fcfg.get("max_missing_s", 1.5)))
    pcfg = cfg.get("podcast", {})
    forced_ratio = str(pcfg.get("content_ratio", "auto") or "auto").lower()
    lb_ratio = choose_letterbox_ratio(tracks, src_w, src_h, cfg, forced_ratio=forced_ratio)
    if lb_ratio is not None and (forced_ratio in LETTERBOX_RATIOS or str(cfg.get("content_mode", "standard")).lower() in ("standard", "podcast")):
        if forced_ratio in LETTERBOX_RATIOS or lb_ratio is not None:
            all_obs = [o for obs in obs_samples for o in obs]
            lb = compute_letterbox_crop(all_obs, src_w, src_h, W, H, lb_ratio, cfg)
            filt = f"[0:v]{lb['chain']},ass={ass_name}[v]"
            return {
                "mode_requested": "standard",
                "mode_used": "standard_letterbox",
                "out_width": W,
                "out_height": H,
                "ass_layout": f"letterbox:{lb['ratio']}",
                "letterbox_content_h": lb["content_h"],
                "letterbox_ratios_used": [lb["ratio"]],
                "content_ratio": forced_ratio,
                "faces_tracked": len(tracks),
                "visual_surprise_score": compute_visual_surprise_score(tracks),
                "fallback_used": len(tracks) == 0,
                "extra_inputs": [],
                "filter_complex": filt,
                "notes": [f"Adaptive {lb['ratio']} letterbox applied ({lb['content_w']}x{lb['content_h']})."],
            }

    primary = select_primary_track(tracks, src_w, src_h)
    step_s = 1.0 / max(0.5, sample_fps)
    cut_ts = [i * step_s for i in cut_indices]
    cw, ch, traj = compute_crop_trajectory(
        primary, duration_s, src_w, src_h, W, H, fcfg,
        default_crop_x_frac=float(cfg.get("crop_x", 0.5)), sample_fps=sample_fps,
        cut_times=cut_ts,
    )
    keeps = cfg.get("_keep_segments")
    events = cfg.get("_audio_events") or []
    if keeps and len(keeps) > 1:
        from editor import TimelineMapper
        traj = TimelineMapper(keeps).remap_trajectory(traj)
    fx_traj = apply_camera_fx(traj, cw, ch, src_w, src_h, events, "standard", cfg)
    cmd_name = f"cmd_{clip_id}_std.txt"
    write_sendcmd(out_dir / cmd_name, fx_traj, target_filter="crop@std")
    x0, y0 = int(round(fx_traj[0][1])), int(round(fx_traj[0][2]))
    cw0, ch0 = even(fx_traj[0][3]), even(fx_traj[0][4])
    filt = (
        f"[0:v]sendcmd=f={cmd_name},crop@std={cw0}:{ch0}:{x0}:{y0},"
        f"scale={W}:{H}:flags=lanczos,setsar=1,ass={ass_name}[v]"
    )
    return {
        "mode_requested": "standard",
        "mode_used": "standard",
        "out_width": W,
        "out_height": H,
        "ass_layout": "full",
        "faces_tracked": len(tracks),
        "visual_surprise_score": compute_visual_surprise_score(tracks),
        "fallback_used": primary is None,
        "crop_size": [cw, ch],
        "trajectory_points": len(traj),
        "extra_inputs": [],
        "filter_complex": filt,
        "notes": [] if primary else ["No face detected; fell back to configured crop_x."],
    }


def _merge_spatial_tracks(tracks: list[FaceTrack], src_w: int) -> list[FaceTrack]:
    """Merge fragmented tracks of the same stationary speaker across cuts/occlusions."""
    if len(tracks) <= 1:
        return tracks
    ordered = sorted(tracks, key=lambda t: len(t.obs), reverse=True)
    merged: list[FaceTrack] = []
    for tr in ordered:
        tr_times = {round(o.t, 2) for o in tr.obs}
        placed = False
        for m in merged:
            m_times = {round(o.t, 2) for o in m.obs}
            co_occur = len(tr_times & m_times)
            # Only merge if they do not appear simultaneously in the same frames
            if co_occur == 0 and abs(tr.median_cx - m.median_cx) < src_w * 0.18:
                m.obs.extend(tr.obs)
                m.obs.sort(key=lambda o: o.t)
                placed = True
                break
        if not placed:
            merged.append(FaceTrack(track_id=tr.track_id, obs=list(tr.obs)))
    return merged


def _split_screen_bounds(tracks: list[FaceTrack], src_w: int) -> bool:
    """Return True if two speakers appear on opposite halves of a split-screen frame."""
    if len(tracks) < 2:
        return False
    cxs = sorted(t.median_cx for t in tracks[:2])
    return cxs[0] < src_w * 0.48 and cxs[1] > src_w * 0.52


def segment_podcast_scenes(
    obs_samples: list[list[FaceObs]],
    cut_indices: list[int],
    duration_s: float,
    sample_fps: float,
    src_w: int,
    src_h: int,
    min_scene_s: float = 1.0,
    max_missing_s: float = 1.5,
    pcfg: Optional[dict] = None,
    cfg: Optional[dict] = None,
) -> list[dict]:
    """Partition sampled podcast frames into hysteresis-smoothed split/single segments."""
    n = len(obs_samples)
    if n == 0:
        return [{"start_s": 0.0, "end_s": max(0.1, duration_s), "layout": "single", "i0": 0, "i1": 0}]

    cfg_p = pcfg or {}
    min_area_ratio = float(cfg_p.get("min_face_area_ratio", 0.008))
    frame_area = max(1.0, float(src_w * src_h))
    raw_tracks = track_faces(obs_samples, src_w, src_h, max_gap_s=max_missing_s)
    rejected = [t for t in raw_tracks if not is_live_speaker_track(t, raw_tracks, src_w, src_h, cfg_p)]
    rej_boxes = [
        (t.median_cx, float(np.median([o.cy for o in t.obs])))
        for t in rejected
    ]

    def count_live(obs_list: list[FaceObs]) -> int:
        cnt = 0
        for o in obs_list:
            if (o.area / frame_area) < min_area_ratio:
                continue
            if any(abs(o.cx - lx) < src_w * 0.06 and abs(o.cy - ly) < src_h * 0.08 for lx, ly in rej_boxes):
                continue
            cnt += 1
        return cnt

    counts = [count_live(obs) for obs in obs_samples]
    step_s = 1.0 / max(0.5, sample_fps)
    times = [obs[0].t if obs else i * step_s for i, obs in enumerate(obs_samples)]
    boundaries = sorted({0, n} | {i for i in cut_indices if 0 < i < n})

    # Carry speaker count across temporary side-profile dropouts inside each cut-bounded shot
    max_bridge = max(1, int(round(max_missing_s * sample_fps)))
    for b0, b1 in zip(boundaries, boundaries[1:]):
        shot_c = counts[b0:b1]
        for idx_s in range(len(shot_c)):
            if shot_c[idx_s] == 1:
                left_two = any(shot_c[j] >= 2 for j in range(max(0, idx_s - max_bridge), idx_s))
                right_two = any(shot_c[j] >= 2 for j in range(idx_s + 1, min(len(shot_c), idx_s + 1 + max_bridge)))
                if left_two and right_two:
                    counts[b0 + idx_s] = 2

    if len(boundaries) == 2 and n >= 4:
        states = ["split" if c >= 2 else "single" for c in counts]
        min_samples = max(2, int(round(max(min_scene_s + 0.5, max_missing_s + 0.25) * sample_fps)))
        cur = states[0]
        run_start = 0
        for i in range(1, n):
            if states[i] != cur:
                look = states[i:min(n, i + min_samples)]
                if len(look) >= min_samples and all(s == states[i] for s in look):
                    if i - run_start >= min_samples:
                        boundaries.append(i)
                        cur = states[i]
                        run_start = i
        boundaries = sorted(set(boundaries))

    segs: list[dict] = []
    full_cfg = cfg or {"podcast": cfg_p, "out_width": 720, "out_height": 1280}
    forced_ratio = str(cfg_p.get("content_ratio", "auto") or "auto").lower()
    for i0, i1 in zip(boundaries, boundaries[1:]):
        seg_counts = counts[i0:i1]
        med_c = float(np.median(seg_counts)) if seg_counts else 0.0
        seg_obs = obs_samples[i0:i1]
        seg_tracks = track_faces(seg_obs, src_w, src_h, max_gap_s=max_missing_s, min_hits=1) if seg_obs else []
        seg_live = [t for t in seg_tracks if is_live_speaker_track(t, seg_tracks, src_w, src_h, cfg_p)]
        lb_r = choose_letterbox_ratio(seg_live, src_w, src_h, full_cfg, forced_ratio=forced_ratio)
        if lb_r is not None:
            layout = f"letterbox:{lb_r}"
        else:
            layout = "split" if med_c >= 2.0 else "single"
        s_t = 0.0 if i0 == 0 else times[i0]
        e_t = duration_s if i1 >= n else times[i1]
        segs.append({"start_s": s_t, "end_s": e_t, "layout": layout, "i0": i0, "i1": i1})

    def merge_adjacent(items: list[dict]) -> list[dict]:
        out: list[dict] = []
        for s in items:
            if out and out[-1]["layout"] == s["layout"]:
                out[-1]["end_s"] = s["end_s"]
                out[-1]["i1"] = s["i1"]
            else:
                out.append(dict(s))
        return out

    segs = merge_adjacent(segs)
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for idx, seg in enumerate(segs):
            if (seg["end_s"] - seg["start_s"]) < min_scene_s:
                if idx == 0:
                    segs[1]["start_s"] = seg["start_s"]
                    segs[1]["i0"] = seg["i0"]
                elif idx == len(segs) - 1:
                    segs[-2]["end_s"] = seg["end_s"]
                    segs[-2]["i1"] = seg["i1"]
                else:
                    prev_d = segs[idx - 1]["end_s"] - segs[idx - 1]["start_s"]
                    next_d = segs[idx + 1]["end_s"] - segs[idx + 1]["start_s"]
                    if prev_d >= next_d:
                        segs[idx - 1]["end_s"] = seg["end_s"]
                        segs[idx - 1]["i1"] = seg["i1"]
                    else:
                        segs[idx + 1]["start_s"] = seg["start_s"]
                        segs[idx + 1]["i0"] = seg["i0"]
                segs.pop(idx)
                segs = merge_adjacent(segs)
                changed = True
                break
    return segs


def plan_podcast(
    video_path: Path,
    offset_s: float,
    duration_s: float,
    out_dir: Path,
    clip_id: int,
    cfg: dict,
    ass_name: str,
    samples: Optional[tuple] = None,
) -> dict:
    """Podcast mode: dynamic scene-aware split-grid <-> full-frame switching with liveness & locked framing."""
    W, H = resolve_output_dims(cfg)
    fcfg = cfg.get("framing", {})
    pcfg = cfg.get("podcast", {})
    sample_fps = float(fcfg.get("sample_fps", 4.0))
    pod_thresh = float(pcfg.get("yunet_score_threshold", fcfg.get("min_confidence", 0.55)))
    if samples is None:
        src_w, src_h, _, obs_samples, cut_indices = sample_video_analysis(
            video_path, offset_s, duration_s, sample_fps=sample_fps, conf_thresh=pod_thresh,
        )
    elif len(samples) == 5:
        src_w, src_h, _, obs_samples, cut_indices = samples
    else:
        src_w, src_h, _, obs_samples = samples
        cut_indices = []

    max_miss = float(fcfg.get("max_missing_s", 1.5))
    raw_tracks = track_faces(obs_samples, src_w, src_h, max_gap_s=max_miss)
    rejected = [t for t in raw_tracks if not is_live_speaker_track(t, raw_tracks, src_w, src_h, pcfg)]
    live_tracks = [t for t in raw_tracks if t not in rejected]
    tracks = _merge_spatial_tracks(live_tracks, src_w)

    min_ratio = float(pcfg.get("min_face_area_ratio", 0.008))
    frame_area = max(1.0, float(src_w * src_h))
    rej_boxes = [
        (t.median_cx, float(np.median([o.cy for o in t.obs])))
        for t in rejected
    ]
    clean_obs_samples = [
        [
            o for o in obs
            if (o.area / frame_area) >= min_ratio
            and not any(abs(o.cx - lx) < src_w * 0.06 and abs(o.cy - ly) < src_h * 0.08 for lx, ly in rej_boxes)
        ]
        for obs in obs_samples
    ]

    min_scene_s = float(fcfg.get("min_scene_s", 1.0))
    scenes = segment_podcast_scenes(
        clean_obs_samples, cut_indices, duration_s, sample_fps, src_w, src_h,
        min_scene_s=min_scene_s, max_missing_s=max_miss, pcfg=pcfg, cfg=cfg,
    )
    if not pcfg.get("single_speaker_fallback", True) and str(pcfg.get("content_ratio", "auto")).lower() == "auto":
        scenes = [{"start_s": 0.0, "end_s": duration_s, "layout": "split", "i0": 0, "i1": len(clean_obs_samples)}]

    single_dur = sum(s["end_s"] - s["start_s"] for s in scenes if s["layout"] == "single")
    single_ratio = round(single_dur / max(0.01, duration_s), 3)
    lock_frame = bool(pcfg.get("lock_frame", True))
    wide_scale = float(pcfg.get("wide_frame_scale", 1.35))
    content_ratio_cfg = str(pcfg.get("content_ratio", "auto") or "auto").lower()
    keeps = cfg.get("_keep_segments")
    events = cfg.get("_audio_events") or []
    notes: list[str] = []
    if rejected:
        notes.append(f"Filtered {len(rejected)} static/background non-speaker face track(s).")

    def _remap_box_traj(traj_in: list[tuple]) -> list[tuple]:
        if not (keeps and len(keeps) > 1):
            return traj_in
        from editor import TimelineMapper
        mapper = TimelineMapper(keeps)
        if len(traj_in[0]) >= 5:
            remapped_5: list[tuple] = []
            for ks, ke in keeps:
                pts = [p for p in traj_in if p[0] <= ke]
                anchor = max((p for p in traj_in if p[0] <= ks + 1e-4), default=traj_in[0], key=lambda p: p[0])
                t_out = mapper.map_time(ks) or 0.0
                remapped_5.append((t_out, anchor[1], anchor[2], anchor[3], anchor[4]))
                for p in pts:
                    if ks < p[0] < ke:
                        mp = mapper.map_time(p[0])
                        if mp is not None:
                            remapped_5.append((mp, p[1], p[2], p[3], p[4]))
            return remapped_5 or [(0.0, *traj_in[0][1:])]
        return mapper.remap_trajectory(traj_in)

    def _remap_scenes_list(sc_list: list[dict]) -> list[dict]:
        if not (keeps and len(keeps) > 1):
            return [dict(s) for s in sc_list]
        from editor import TimelineMapper
        mp = TimelineMapper(keeps)
        out_sc: list[dict] = []
        for s in sc_list:
            for rs, re_, lay in mp.remap_intervals([[s["start_s"], s["end_s"], s["layout"]]]):
                out_sc.append({"start_s": round(rs, 3), "end_s": round(re_, 3), "layout": lay})
        return out_sc or [dict(s) for s in sc_list]

    unique_layouts = {s["layout"] for s in scenes}
    lb_ratios_used = sorted({lay.split(":", 1)[1] for lay in unique_layouts if lay.startswith("letterbox:")})

    # Fast single-branch path when all scenes share one letterbox ratio
    if len(unique_layouts) == 1 and next(iter(unique_layouts)).startswith("letterbox:"):
        r_str = next(iter(unique_layouts)).split(":", 1)[1]
        scenes_meta = [{"start_s": round(s["start_s"], 2), "end_s": round(s["end_s"], 2), "layout": s["layout"]} for s in _remap_scenes_list(scenes)]
        lb_color = str(pcfg.get("letterbox_color", "black") or "black")
        if len(scenes) == 1:
            all_obs = [o for obs in clean_obs_samples for o in obs]
            lb = compute_letterbox_crop(all_obs, src_w, src_h, W, H, r_str, cfg)
            filt = f"[0:v]{lb['chain']},ass={ass_name}[v]"
        else:
            lb_traj = []
            lb0 = None
            for sc in scenes:
                sc_obs = [o for obs in clean_obs_samples[sc["i0"]:sc["i1"]] for o in obs]
                lb_s = compute_letterbox_crop(sc_obs, src_w, src_h, W, H, r_str, cfg)
                if lb0 is None:
                    lb0 = lb_s
                lb_traj.append((float(sc["start_s"]), float(lb_s["x"]), float(lb_s["y"]), float(lb_s["cw"]), float(lb_s["ch"])))
            lb_traj = _remap_box_traj(lb_traj)
            cmd_lb = f"cmd_{clip_id}_lb.txt"
            write_sendcmd(out_dir / cmd_lb, lb_traj, target_filter="crop@lb")
            lx0, ly0 = int(round(lb_traj[0][1])), int(round(lb_traj[0][2]))
            lcw0, lch0 = even(lb_traj[0][3]), even(lb_traj[0][4])
            lb = lb0
            filt = (
                f"[0:v]sendcmd=f={cmd_lb},crop@lb={lcw0}:{lch0}:{lx0}:{ly0},"
                f"scale={lb['content_w']}:{lb['content_h']}:flags=lanczos,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color={lb_color},setsar=1,ass={ass_name}[v]"
            )
        notes.append(f"Adaptive {r_str} letterbox framing ({lb['content_w']}x{lb['content_h']}, {lb_color} bars).")
        return {
            "mode_requested": "podcast",
            "mode_used": "podcast_letterbox",
            "out_width": W,
            "out_height": H,
            "ass_layout": f"letterbox:{r_str}",
            "letterbox_content_h": lb["content_h"],
            "letterbox_ratios_used": lb_ratios_used,
            "content_ratio": content_ratio_cfg,
            "faces_tracked": len(tracks),
            "visual_surprise_score": compute_visual_surprise_score(tracks),
            "scene_cut_count": len(cut_indices),
            "single_ratio": single_ratio,
            "locked_frame": lock_frame,
            "wide_frame_scale": wide_scale,
            "scenes": scenes_meta,
            "extra_inputs": [],
            "filter_complex": filt,
            "notes": notes,
        }

    if (len(tracks) <= 1 and not lb_ratios_used) or all(s["layout"] == "single" for s in scenes):
        if pcfg.get("single_speaker_fallback", True):
            if lock_frame:
                n_s = len(clean_obs_samples)
                step_s = 1.0 / max(0.5, sample_fps)
                times = [obs[0].t if obs else i * step_s for i, obs in enumerate(clean_obs_samples)]
                bnds = sorted({0, max(1, n_s)} | {i for i in cut_indices if 0 < i < n_s})
                locked_pts: list[tuple[float, float, float, float, float]] = []
                last_obs: list[FaceObs] = []
                for bi0, bi1 in zip(bnds, bnds[1:]):
                    s_t = 0.0 if bi0 == 0 else (times[bi0] if bi0 < len(times) else bi0 * step_s)
                    shot_obs = [max(obs, key=lambda o: o.area) for obs in clean_obs_samples[bi0:bi1] if obs]
                    if not shot_obs:
                        shot_obs = last_obs or (tracks[0].obs if tracks else [])
                    else:
                        last_obs = shot_obs
                    lx, ly, lcw, lch = compute_locked_scene_crop(
                        shot_obs, src_w, src_h, W, H, fcfg,
                        wide_scale=wide_scale, default_crop_x_frac=float(cfg.get("crop_x", 0.5)),
                    )
                    locked_pts.append((float(s_t), float(lx), float(ly), float(lcw), float(lch)))
                if not locked_pts:
                    lx, ly, lcw, lch = compute_locked_scene_crop([], src_w, src_h, W, H, fcfg, wide_scale=wide_scale)
                    locked_pts = [(0.0, float(lx), float(ly), float(lcw), float(lch))]
                fx_traj = _remap_box_traj(locked_pts)
                cmd_name = f"cmd_{clip_id}_std.txt"
                write_sendcmd(out_dir / cmd_name, fx_traj, target_filter="crop@std")
                x0, y0 = int(round(fx_traj[0][1])), int(round(fx_traj[0][2]))
                cw0, ch0 = even(fx_traj[0][3]), even(fx_traj[0][4])
                filt = (
                    f"[0:v]sendcmd=f={cmd_name},crop@std={cw0}:{ch0}:{x0}:{y0},"
                    f"scale={W}:{H}:flags=lanczos,setsar=1,ass={ass_name}[v]"
                )
                notes.append("Locked full-frame podcast framing (wide frame, cut-only switches).")
                return {
                    "mode_requested": "podcast",
                    "mode_used": "podcast_single_fallback",
                    "out_width": W,
                    "out_height": H,
                    "ass_layout": "full",
                    "faces_tracked": len(tracks),
                    "visual_surprise_score": compute_visual_surprise_score(tracks),
                    "scene_cut_count": len(cut_indices),
                    "single_ratio": 1.0 if len(tracks) <= 1 else single_ratio,
                    "locked_frame": True,
                    "wide_frame_scale": wide_scale,
                    "extra_inputs": [],
                    "filter_complex": filt,
                    "notes": notes,
                }

            if len(tracks) >= 2 and all(s["layout"] == "single" for s in scenes):
                best_per_frame = [max(obs, key=lambda o: o.area) for obs in clean_obs_samples if obs]
                active_track = FaceTrack(track_id=0, obs=best_per_frame) if best_per_frame else select_primary_track(tracks, src_w, src_h)
                step_s = 1.0 / max(0.5, sample_fps)
                cut_ts = [i * step_s for i in cut_indices]
                cw, ch, traj = compute_crop_trajectory(
                    active_track, duration_s, src_w, src_h, W, H, fcfg,
                    default_crop_x_frac=float(cfg.get("crop_x", 0.5)), sample_fps=sample_fps,
                    cut_times=cut_ts,
                )
                traj = _remap_box_traj(traj)
                fx_traj = apply_camera_fx(traj, cw, ch, src_w, src_h, events, "podcast", cfg)
                cmd_name = f"cmd_{clip_id}_std.txt"
                write_sendcmd(out_dir / cmd_name, fx_traj, target_filter="crop@std")
                x0, y0 = int(round(fx_traj[0][1])), int(round(fx_traj[0][2]))
                cw0, ch0 = even(fx_traj[0][3]), even(fx_traj[0][4])
                filt = (
                    f"[0:v]sendcmd=f={cmd_name},crop@std={cw0}:{ch0}:{x0}:{y0},"
                    f"scale={W}:{H}:flags=lanczos,setsar=1,ass={ass_name}[v]"
                )
                notes.append("Alternating single-speaker shots detected; following active speaker across cuts.")
                return {
                    "mode_requested": "podcast",
                    "mode_used": "podcast_single_fallback",
                    "out_width": W,
                    "out_height": H,
                    "ass_layout": "full",
                    "faces_tracked": len(tracks),
                    "visual_surprise_score": compute_visual_surprise_score(tracks),
                    "scene_cut_count": len(cut_indices),
                    "single_ratio": single_ratio,
                    "locked_frame": False,
                    "wide_frame_scale": wide_scale,
                    "extra_inputs": [],
                    "filter_complex": filt,
                    "notes": notes,
                }
            plan = plan_standard(
                video_path, offset_s, duration_s, out_dir, clip_id, cfg, ass_name,
                samples=(src_w, src_h, 30.0, clean_obs_samples, cut_indices),
            )
            plan["mode_requested"] = "podcast"
            plan["mode_used"] = "podcast_single_fallback"
            plan["scene_cut_count"] = len(cut_indices)
            plan["single_ratio"] = 1.0 if len(tracks) <= 1 else single_ratio
            plan["locked_frame"] = False
            plan["notes"].append("Only <=1 speaker detected; switched to full-frame face-aware composition.")
            return plan

    split_segs = [s for s in scenes if s["layout"] == "split"]
    single_segs = [s for s in scenes if s["layout"] == "single"]
    lb_segs = [s for s in scenes if s["layout"].startswith("letterbox:")]

    # Uniform split-only podcast
    if split_segs and not single_segs and not lb_segs:
        if len(tracks) > 2:
            scored = sorted(
                tracks,
                key=lambda t: (t.activity_score * 0.6 + len(t.obs) * 0.4) * (t.median_area ** 0.35),
                reverse=True,
            )
            selected = sorted(scored[:2], key=lambda t: t.median_cx)
            notes.append(
                f"{len(tracks)} speakers detected; ranked top 2 via visual mouth/motion activity "
                "(no multi-mic audio diarization)."
            )
        else:
            selected = sorted(tracks[:2], key=lambda t: t.median_cx)
        split_ratio = clamp(float(pcfg.get("split_ratio", 0.5)), 0.3, 0.7)
        top_h = even(H * split_ratio)
        bot_h = H - top_h
        if bot_h % 2 != 0:
            top_h -= 1
            bot_h += 1
        split_screen = _split_screen_bounds(selected, src_w)
        max_w_cap = int(src_w * 0.49) if split_screen else None
        merged_fcfg = {**fcfg, "max_zoom": float(pcfg.get("max_zoom", 1.35))}
        b1 = (0.0, 0.0, float(src_w // 2), float(src_h)) if split_screen else None
        b2 = (float(src_w // 2), 0.0, float(src_w), float(src_h)) if split_screen else None
        mapper = None
        if keeps and len(keeps) > 1:
            from editor import TimelineMapper
            mapper = TimelineMapper(keeps)
        if lock_frame:
            fx_traj1, fx_traj2 = [], []
            for sc in split_segs:
                sc_obs1 = [o for o in selected[0].obs if sc["start_s"] <= o.t <= sc["end_s"]] or selected[0].obs
                sc_obs2 = [o for o in selected[1].obs if sc["start_s"] <= o.t <= sc["end_s"]] or selected[1].obs
                lx1, ly1, lcw1, lch1 = compute_locked_scene_crop(
                    sc_obs1, src_w, src_h, W, top_h, merged_fcfg, wide_scale=wide_scale,
                    default_crop_x_frac=float(pcfg.get("speaker1_crop_x") or 0.25),
                    max_width_cap=max_w_cap, bounds=b1,
                )
                lx2, ly2, lcw2, lch2 = compute_locked_scene_crop(
                    sc_obs2, src_w, src_h, W, bot_h, merged_fcfg, wide_scale=wide_scale,
                    default_crop_x_frac=float(pcfg.get("speaker2_crop_x") or 0.75),
                    max_width_cap=max_w_cap, bounds=b2,
                )
                fx_traj1.append((float(sc["start_s"]), float(lx1), float(ly1), float(lcw1), float(lch1)))
                fx_traj2.append((float(sc["start_s"]), float(lx2), float(ly2), float(lcw2), float(lch2)))
            fx_traj1 = _remap_box_traj(fx_traj1)
            fx_traj2 = _remap_box_traj(fx_traj2)
        else:
            cw1, ch1, traj1 = compute_crop_trajectory(
                selected[0], duration_s, src_w, src_h, W, top_h, merged_fcfg,
                default_crop_x_frac=float(pcfg.get("speaker1_crop_x") or 0.25),
                max_width_cap=max_w_cap, sample_fps=sample_fps,
            )
            cw2, ch2, traj2 = compute_crop_trajectory(
                selected[1], duration_s, src_w, src_h, W, bot_h, merged_fcfg,
                default_crop_x_frac=float(pcfg.get("speaker2_crop_x") or 0.75),
                max_width_cap=max_w_cap, sample_fps=sample_fps,
            )
            if split_screen:
                half_x = src_w // 2
                traj1 = [(t, clamp(x, 0.0, max(0.0, float(half_x - cw1))), y) for t, x, y in traj1]
                traj2 = [(t, clamp(x, float(half_x), max(float(half_x), float(src_w - cw2))), y) for t, x, y in traj2]
            if mapper is not None:
                traj1 = mapper.remap_trajectory(traj1)
                traj2 = mapper.remap_trajectory(traj2)
            fx_traj1 = apply_camera_fx(traj1, cw1, ch1, src_w, src_h, events, "podcast", cfg, bounds=b1)
            fx_traj2 = apply_camera_fx(traj2, cw2, ch2, src_w, src_h, events, "podcast", cfg, bounds=b2)
        cmd1, cmd2 = f"cmd_{clip_id}_pod1.txt", f"cmd_{clip_id}_pod2.txt"
        write_sendcmd(out_dir / cmd1, fx_traj1, target_filter="crop@p1")
        write_sendcmd(out_dir / cmd2, fx_traj2, target_filter="crop@p2")
        x1, y1 = int(round(fx_traj1[0][1])), int(round(fx_traj1[0][2]))
        cw1_0, ch1_0 = even(fx_traj1[0][3]), even(fx_traj1[0][4])
        x2, y2 = int(round(fx_traj2[0][1])), int(round(fx_traj2[0][2]))
        cw2_0, ch2_0 = even(fx_traj2[0][3]), even(fx_traj2[0][4])
        filt = (
            f"[0:v]split=2[p1][p2];"
            f"[p1]sendcmd=f={cmd1},crop@p1={cw1_0}:{ch1_0}:{x1}:{y1},scale={W}:{top_h}:flags=lanczos[top];"
            f"[p2]sendcmd=f={cmd2},crop@p2={cw2_0}:{ch2_0}:{x2}:{y2},scale={W}:{bot_h}:flags=lanczos[bot];"
            f"[top][bot]vstack=inputs=2,setsar=1,ass={ass_name}[v]"
        )
        return {
            "mode_requested": "podcast",
            "mode_used": "podcast_stacked",
            "out_width": W,
            "out_height": H,
            "ass_layout": "podcast_split",
            "letterbox_ratios_used": [],
            "content_ratio": content_ratio_cfg,
            "faces_tracked": len(tracks),
            "visual_surprise_score": compute_visual_surprise_score(tracks),
            "scene_cut_count": len(cut_indices),
            "single_ratio": 0.0,
            "locked_frame": lock_frame,
            "wide_frame_scale": wide_scale,
            "split_heights": [top_h, bot_h],
            "extra_inputs": [],
            "filter_complex": filt,
            "notes": notes,
        }

    # Mixed multi-scene composition across split / single / letterbox:*
    remapped_scenes = _remap_scenes_list(scenes)
    scenes_meta = [{"start_s": round(s["start_s"], 2), "end_s": round(s["end_s"], 2), "layout": s["layout"]} for s in remapped_scenes]

    split_labels: list[str] = []
    branch_chains: list[str] = []
    branch_outputs: dict[str, str] = {}
    split_heights_out: Optional[list[int]] = None

    if split_segs and len(tracks) >= 2:
        selected = sorted(tracks[:2], key=lambda t: t.median_cx)
        split_ratio = clamp(float(pcfg.get("split_ratio", 0.5)), 0.3, 0.7)
        top_h = even(H * split_ratio)
        bot_h = H - top_h
        if bot_h % 2 != 0:
            top_h -= 1
            bot_h += 1
        split_heights_out = [top_h, bot_h]
        split_screen = _split_screen_bounds(selected, src_w)
        max_w_cap = int(src_w * 0.49) if split_screen else None
        merged_fcfg = {**fcfg, "max_zoom": float(pcfg.get("max_zoom", 1.35))}
        b1 = (0.0, 0.0, float(src_w // 2), float(src_h)) if split_screen else None
        b2 = (float(src_w // 2), 0.0, float(src_w), float(src_h)) if split_screen else None
        if lock_frame:
            fx_traj1, fx_traj2 = [], []
            for sc in split_segs:
                sc_obs1 = [o for o in selected[0].obs if sc["start_s"] <= o.t <= sc["end_s"]] or selected[0].obs
                sc_obs2 = [o for o in selected[1].obs if sc["start_s"] <= o.t <= sc["end_s"]] or selected[1].obs
                lx1, ly1, lcw1, lch1 = compute_locked_scene_crop(
                    sc_obs1, src_w, src_h, W, top_h, merged_fcfg, wide_scale=wide_scale,
                    default_crop_x_frac=float(pcfg.get("speaker1_crop_x") or 0.25), max_width_cap=max_w_cap, bounds=b1,
                )
                lx2, ly2, lcw2, lch2 = compute_locked_scene_crop(
                    sc_obs2, src_w, src_h, W, bot_h, merged_fcfg, wide_scale=wide_scale,
                    default_crop_x_frac=float(pcfg.get("speaker2_crop_x") or 0.75), max_width_cap=max_w_cap, bounds=b2,
                )
                fx_traj1.append((float(sc["start_s"]), float(lx1), float(ly1), float(lcw1), float(lch1)))
                fx_traj2.append((float(sc["start_s"]), float(lx2), float(ly2), float(lcw2), float(lch2)))
            fx_traj1, fx_traj2 = _remap_box_traj(fx_traj1), _remap_box_traj(fx_traj2)
        else:
            cw1, ch1, traj1 = compute_crop_trajectory(selected[0], duration_s, src_w, src_h, W, top_h, merged_fcfg, max_width_cap=max_w_cap, sample_fps=sample_fps)
            cw2, ch2, traj2 = compute_crop_trajectory(selected[1], duration_s, src_w, src_h, W, bot_h, merged_fcfg, max_width_cap=max_w_cap, sample_fps=sample_fps)
            fx_traj1 = apply_camera_fx(_remap_box_traj(traj1), cw1, ch1, src_w, src_h, events, "podcast", cfg, bounds=b1)
            fx_traj2 = apply_camera_fx(_remap_box_traj(traj2), cw2, ch2, src_w, src_h, events, "podcast", cfg, bounds=b2)
        cmd1, cmd2 = f"cmd_{clip_id}_pod1.txt", f"cmd_{clip_id}_pod2.txt"
        write_sendcmd(out_dir / cmd1, fx_traj1, target_filter="crop@p1")
        write_sendcmd(out_dir / cmd2, fx_traj2, target_filter="crop@p2")
        x1, y1, cw1_0, ch1_0 = int(round(fx_traj1[0][1])), int(round(fx_traj1[0][2])), even(fx_traj1[0][3]), even(fx_traj1[0][4])
        x2, y2, cw2_0, ch2_0 = int(round(fx_traj2[0][1])), int(round(fx_traj2[0][2])), even(fx_traj2[0][3]), even(fx_traj2[0][4])
        split_labels.extend(["[p1]", "[p2]"])
        branch_chains.append(
            f"[p1]sendcmd=f={cmd1},crop@p1={cw1_0}:{ch1_0}:{x1}:{y1},scale={W}:{top_h}:flags=lanczos[top];"
            f"[p2]sendcmd=f={cmd2},crop@p2={cw2_0}:{ch2_0}:{x2}:{y2},scale={W}:{bot_h}:flags=lanczos[bot];"
            f"[top][bot]vstack=inputs=2[split_v]"
        )
        branch_outputs["split"] = "[split_v]"

    if single_segs:
        single_obs_samples = [[o for o in obs] for i, obs in enumerate(clean_obs_samples) if any(s["i0"] <= i < s["i1"] for s in single_segs)]
        single_tracks = track_faces(single_obs_samples, src_w, src_h) if single_obs_samples else []
        single_primary = select_primary_track(single_tracks or tracks, src_w, src_h)
        if lock_frame:
            fx_trajs = []
            for sc in single_segs:
                sc_obs = [max(obs, key=lambda o: o.area) for obs in clean_obs_samples[sc["i0"]:sc["i1"]] if obs]
                if not sc_obs and single_primary:
                    sc_obs = single_primary.obs
                lxs, lys, lcws, lchs = compute_locked_scene_crop(
                    sc_obs, src_w, src_h, W, H, fcfg, wide_scale=wide_scale,
                    default_crop_x_frac=float(cfg.get("crop_x", 0.5)),
                )
                fx_trajs.append((float(sc["start_s"]), float(lxs), float(lys), float(lcws), float(lchs)))
            fx_trajs = _remap_box_traj(fx_trajs)
        else:
            cws, chs, trajs = compute_crop_trajectory(single_primary, duration_s, src_w, src_h, W, H, fcfg, sample_fps=sample_fps)
            fx_trajs = apply_camera_fx(_remap_box_traj(trajs), cws, chs, src_w, src_h, events, "podcast", cfg)
        cmds = f"cmd_{clip_id}_pods.txt"
        write_sendcmd(out_dir / cmds, fx_trajs, target_filter="crop@ps")
        xs, ys, cws_0, chs_0 = int(round(fx_trajs[0][1])), int(round(fx_trajs[0][2])), even(fx_trajs[0][3]), even(fx_trajs[0][4])
        split_labels.append("[ps]")
        branch_chains.append(f"[ps]sendcmd=f={cmds},crop@ps={cws_0}:{chs_0}:{xs}:{ys},scale={W}:{H}:flags=lanczos[single_v]")
        branch_outputs["single"] = "[single_v]"

    lb_content_hs: list[int] = []
    lb_color = str(pcfg.get("letterbox_color", "black") or "black")
    for k_idx, r_str in enumerate(lb_ratios_used):
        lay_key = f"letterbox:{r_str}"
        r_segs = [s for s in lb_segs if s["layout"] == lay_key]
        lb_traj = []
        lb0 = None
        for sc in r_segs:
            sc_obs = [o for obs in clean_obs_samples[sc["i0"]:sc["i1"]] for o in obs]
            lb_s = compute_letterbox_crop(sc_obs, src_w, src_h, W, H, r_str, cfg)
            if lb0 is None:
                lb0 = lb_s
            lb_traj.append((float(sc["start_s"]), float(lb_s["x"]), float(lb_s["y"]), float(lb_s["cw"]), float(lb_s["ch"])))
        lb_traj = _remap_box_traj(lb_traj)
        cmd_lb = f"cmd_{clip_id}_lb{k_idx}.txt"
        write_sendcmd(out_dir / cmd_lb, lb_traj, target_filter=f"crop@lb{k_idx}")
        lx0, ly0, lcw0, lch0 = int(round(lb_traj[0][1])), int(round(lb_traj[0][2])), even(lb_traj[0][3]), even(lb_traj[0][4])
        in_lbl = f"[lb_in{k_idx}]"
        out_lbl = f"[lb_v{k_idx}]"
        split_labels.append(in_lbl)
        branch_chains.append(
            f"{in_lbl}sendcmd=f={cmd_lb},crop@lb{k_idx}={lcw0}:{lch0}:{lx0}:{ly0},"
            f"scale={lb0['content_w']}:{lb0['content_h']}:flags=lanczos,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color={lb_color}{out_lbl}"
        )
        branch_outputs[lay_key] = out_lbl
        lb_content_hs.append(int(lb0["content_h"]))

    base_key = "split" if "split" in branch_outputs else next(iter(branch_outputs))
    cur_stream = branch_outputs[base_key]
    overlay_steps: list[str] = []
    ov_keys = [k for k in branch_outputs if k != base_key]
    for oi, ov_k in enumerate(ov_keys):
        ov_segs = [s for s in remapped_scenes if s["layout"] == ov_k]
        en_expr = "+".join(f"between(t,{s['start_s']:.3f},{s['end_s']:.3f})" for s in ov_segs) or "0"
        nxt_stream = f"[mix{oi}]"
        overlay_steps.append(f"{cur_stream}{branch_outputs[ov_k]}overlay=0:0:enable='{en_expr}':eof_action=pass{nxt_stream}")
        cur_stream = nxt_stream

    filt = (
        (f"[0:v]split={len(split_labels)}{''.join(split_labels)};" if len(split_labels) > 1 else f"[0:v]null{split_labels[0]};")
        + ";".join(branch_chains)
        + (";" + ";".join(overlay_steps) if overlay_steps else "")
        + f";{cur_stream}setsar=1,ass={ass_name}[v]"
    )
    notes.append(f"Dynamic podcast switching across {len(scenes)} scenes ({len(single_segs)} full-frame, {len(lb_segs)} letterbox).")
    return {
        "mode_requested": "podcast",
        "mode_used": "podcast_dynamic",
        "out_width": W,
        "out_height": H,
        "ass_layout": f"letterbox:{lb_ratios_used[0]}" if (lb_ratios_used and single_ratio < 0.5 and not split_segs) else ("podcast_split" if single_ratio < 0.5 else "full"),
        "letterbox_content_h": min(lb_content_hs) if lb_content_hs else None,
        "letterbox_ratios_used": lb_ratios_used,
        "content_ratio": content_ratio_cfg,
        "faces_tracked": len(tracks),
        "visual_surprise_score": compute_visual_surprise_score(tracks),
        "scene_cut_count": len(cut_indices),
        "single_ratio": single_ratio,
        "locked_frame": lock_frame,
        "wide_frame_scale": wide_scale,
        "scenes": scenes_meta,
        "split_heights": split_heights_out,
        "extra_inputs": [],
        "filter_complex": filt,
        "notes": notes,
    }


def _detect_embedded_webcam_box(
    frame_bgr: np.ndarray, face: FaceObs
) -> tuple[int, int, int, int]:
    """Estimate the embedded webcam rectangle around a corner face."""
    h_src, w_src = frame_bgr.shape[:2]
    # Anchor to the nearest corner and use standard webcam geometry around the face
    on_right = face.cx > w_src * 0.5
    on_bottom = face.cy > h_src * 0.5

    # Default webcam bounds derived from face scale (~22-35% of frame width)
    est_w = even(clamp(max(face.w * 4.5, w_src * 0.24), w_src * 0.18, w_src * 0.40))
    est_h = even(clamp(est_w * 0.62, face.h * 2.4, h_src * 0.42))

    # Refine inner edge via horizontal/vertical gradient peak near estimated boundary
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gx = np.abs(np.diff(gray.astype(np.float32), axis=1))
    gy = np.abs(np.diff(gray.astype(np.float32), axis=0))

    if on_right:
        search_x0 = max(int(w_src * 0.5), int(face.x - face.w * 3.5))
        search_x1 = max(search_x0 + 4, int(face.x - face.w * 0.3))
        band_y0 = 0 if not on_bottom else max(0, h_src - est_h)
        band_y1 = min(h_src, band_y0 + est_h)
        col_energy = gx[band_y0:band_y1, search_x0:search_x1].mean(axis=0)
        wx = search_x0 + int(np.argmax(col_energy)) if len(col_energy) else (w_src - est_w)
        ww = even(clamp(w_src - wx, face.w * 2.5, w_src * 0.42))
        wx = max(0, w_src - ww)
    else:
        wx = 0
        search_x0 = min(w_src - 4, int(face.x + face.w * 1.3))
        search_x1 = min(w_src - 2, int(face.x + face.w * 4.5))
        band_y0 = 0 if not on_bottom else max(0, h_src - est_h)
        band_y1 = min(h_src, band_y0 + est_h)
        col_energy = gx[band_y0:band_y1, search_x0:search_x1].mean(axis=0)
        ww = even(clamp((search_x0 + int(np.argmax(col_energy))) if len(col_energy) else est_w, face.w * 2.5, w_src * 0.42))

    if not on_bottom:
        wy = 0
        search_y0 = min(h_src - 4, int(face.y + face.h * 1.2))
        search_y1 = min(h_src - 2, int(face.y + face.h * 3.5))
        row_energy = gy[search_y0:search_y1, wx:wx + ww].mean(axis=1)
        wh = even(clamp((search_y0 + int(np.argmax(row_energy))) if len(row_energy) else est_h, face.h * 2.2, h_src * 0.45))
    else:
        search_y0 = max(int(h_src * 0.45), int(face.y - face.h * 2.5))
        search_y1 = max(search_y0 + 4, int(face.y - face.h * 0.2))
        row_energy = gy[search_y0:search_y1, wx:wx + ww].mean(axis=1)
        wy = search_y0 + int(np.argmax(row_energy)) if len(row_energy) else (h_src - est_h)
        wh = even(clamp(h_src - wy, face.h * 2.2, h_src * 0.45))
        wy = max(0, h_src - wh)

    return int(wx), int(wy), int(ww), int(wh)


def _create_pip_assets(
    out_dir: Path,
    clip_id: int,
    pip_w: int,
    pip_h: int,
    radius: int,
    border_px: int,
    border_hex: str,
) -> tuple[Path, Optional[Path]]:
    """Generate anti-aliased rounded-corner grayscale alpha mask & optional border PNG."""
    yy, xx = np.mgrid[0:pip_h, 0:pip_w].astype(np.float32)
    r = float(clamp(radius, 0, min(pip_w, pip_h) // 2 - 1))

    if r > 0:
        # Signed distance to rounded rectangle
        qx = np.maximum(np.abs(xx - (pip_w - 1) * 0.5) - (pip_w * 0.5 - r), 0.0)
        qy = np.maximum(np.abs(yy - (pip_h - 1) * 0.5) - (pip_h * 0.5 - r), 0.0)
        dist = np.hypot(qx, qy) - r
        alpha = np.clip(0.5 - dist, 0.0, 1.0) * 255.0
    else:
        alpha = np.full((pip_h, pip_w), 255.0, dtype=np.float32)

    mask_path = out_dir / f"pip_mask_{clip_id}.png"
    cv2.imwrite(str(mask_path), alpha.astype(np.uint8))

    border_path = None
    if border_px > 0:
        hx = border_hex.lstrip("#")
        rgb = tuple(int(hx[i:i + 2], 16) for i in (0, 2, 4)) if len(hx) == 6 else (255, 255, 255)
        b_bgra = np.zeros((pip_h, pip_w, 4), dtype=np.uint8)
        b_bgra[:, :, 0] = rgb[2]
        b_bgra[:, :, 1] = rgb[1]
        b_bgra[:, :, 2] = rgb[0]
        if r > 0:
            inner_dist = dist + float(border_px)
            ring_alpha = np.clip(0.5 - dist, 0.0, 1.0) * (1.0 - np.clip(0.5 - inner_dist, 0.0, 1.0))
        else:
            edge = (xx < border_px) | (xx >= pip_w - border_px) | (yy < border_px) | (yy >= pip_h - border_px)
            ring_alpha = edge.astype(np.float32)
        b_bgra[:, :, 3] = (ring_alpha * 255.0).astype(np.uint8)
        border_path = out_dir / f"pip_border_{clip_id}.png"
        cv2.imwrite(str(border_path), b_bgra)
    return mask_path, border_path


def estimate_audio_sync_offset(
    main_video: Path | str,
    main_offset_s: float,
    webcam_video: Path | str,
    duration_s: float = 15.0,
) -> float:
    """Estimate webcam-to-gameplay delay (seconds) via 100 Hz audio envelope correlation."""
    def extract_env(path: Path | str, start: float) -> Optional[np.ndarray]:
        cmd = [
            "ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}",
            "-i", str(path), "-t", f"{duration_s:.3f}",
            "-vn", "-ac", "1", "-ar", "4000", "-f", "s16le", "-",
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0 or len(res.stdout) < 800:
            return None
        pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32)
        # Downsample magnitude envelope to 100 Hz (40 samples per bin)
        n = (len(pcm) // 40) * 40
        if n < 400:
            return None
        env = np.abs(pcm[:n].reshape(-1, 40)).mean(axis=1)
        env -= env.mean()
        std = env.std()
        return env / std if std > 1e-6 else None

    e1 = extract_env(main_video, main_offset_s)
    e2 = extract_env(webcam_video, 0.0)
    if e1 is None or e2 is None:
        return 0.0
    corr = np.correlate(e1, e2, mode="full")
    lags = np.arange(-(len(e2) - 1), len(e1))
    # Search within +-5.0 seconds
    mask = np.abs(lags) <= 500
    best_lag = lags[mask][int(np.argmax(corr[mask]))]
    return round(float(best_lag) / 100.0, 3)


def _pip_coords(pos: str, W: int, H: int, pw: int, ph: int, margin: int) -> tuple[int, int]:
    positions = {
        "top-right": (W - pw - margin, margin),
        "top-left": (margin, margin),
        "bottom-right": (W - pw - margin, H - ph - margin),
        "bottom-left": (margin, H - ph - margin),
        "top-center": ((W - pw) // 2, margin),
        "bottom-center": ((W - pw) // 2, H - ph - margin),
    }
    return positions.get(pos, positions["top-right"])


def plan_gaming(
    video_path: Path,
    offset_s: float,
    duration_s: float,
    out_dir: Path,
    clip_id: int,
    cfg: dict,
    ass_name: str,
) -> dict:
    """Gaming mode: split_1_3 (1/3 facecam + 2/3 gameplay) or floating PiP layout."""
    W, H = resolve_output_dims(cfg)
    fcfg = cfg.get("framing", {})
    gcfg = cfg.get("gaming", {})
    sample_fps = float(fcfg.get("sample_fps", 4.0))
    layout = str(gcfg.get("layout", "split_1_3")).lower()
    if layout not in ("split_1_3", "pip"):
        layout = "split_1_3"

    if layout == "split_1_3":
        cam_w = W
        cam_h = even(H / 3.0)
        gp_h = H - cam_h
        if gp_h % 2 != 0:
            cam_h -= 1
            gp_h += 1
    else:
        cam_w = even(clamp(float(gcfg.get("pip_size", 0.30)), 0.15, 0.55) * W)
        cam_h = even(cam_w * 0.75)

    margin = int(gcfg.get("pip_margin", 24))
    radius = int(gcfg.get("pip_radius", 20))
    border_px = int(gcfg.get("pip_border_px", 4))
    border_color = str(gcfg.get("pip_border_color", "#FFFFFF"))
    pip_pos = str(gcfg.get("pip_position", "top-right"))
    px, py = _pip_coords(pip_pos, W, H, cam_w, cam_h, margin)

    webcam_src = str(gcfg.get("webcam_source", "") or "").strip()
    manual_box = gcfg.get("webcam_box")
    gameplay_fit = str(gcfg.get("gameplay_fit", "contain"))
    notes: list[str] = []
    extra_inputs: list[list[str]] = []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open gameplay video: {video_path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, offset_s + min(1.0, duration_s * 0.25)) * 1000.0)
    ok, sample_frame = cap.read()
    cap.release()

    sync_val = gcfg.get("sync_offset_s", 0.0)
    sync_offset_s = 0.0
    has_webcam = False
    delogo_box: Optional[tuple[int, int, int, int]] = None
    wb_pts_filter = ""
    wb_tracks_for_score: list[FaceTrack] = []

    if webcam_src:
        wb_path = Path(webcam_src).resolve()
        if not wb_path.is_file():
            raise RuntimeError(f"Gaming webcam_source not found: {wb_path}")
        if str(sync_val).lower() == "auto":
            sync_offset_s = estimate_audio_sync_offset(video_path, offset_s, wb_path)
            notes.append(f"Auto-estimated webcam sync offset: {sync_offset_s:+.3f}s")
        else:
            sync_offset_s = float(sync_val)
        wb_w, wb_h, _, wb_samples = sample_video_faces(
            wb_path, max(0.0, offset_s - sync_offset_s), duration_s, sample_fps=sample_fps,
            conf_thresh=float(fcfg.get("min_confidence", 0.55)),
        )
        wb_tracks = track_faces(wb_samples, wb_w, wb_h, max_gap_s=float(fcfg.get("max_missing_s", 1.5)))
        wb_tracks_for_score = wb_tracks
        wb_primary = select_primary_track(wb_tracks, wb_w, wb_h)
        cw, ch, traj = compute_crop_trajectory(
            wb_primary, duration_s, wb_w, wb_h, cam_w, cam_h, fcfg, sample_fps=sample_fps
        )
        keeps = cfg.get("_keep_segments")
        events = cfg.get("_audio_events") or []
        if keeps and len(keeps) > 1:
            from editor import TimelineMapper
            traj = TimelineMapper(keeps).remap_trajectory(traj)
        fx_traj = apply_camera_fx(traj, cw, ch, wb_w, wb_h, events, "gaming", cfg)
        cmd_pip = f"cmd_{clip_id}_pip.txt"
        write_sendcmd(out_dir / cmd_pip, fx_traj, target_filter="crop@pip")
        x0, y0 = int(round(fx_traj[0][1])), int(round(fx_traj[0][2]))
        cw0, ch0 = even(fx_traj[0][3]), even(fx_traj[0][4])

        wb_seek = max(0.0, offset_s - sync_offset_s)
        wb_delay = max(0.0, sync_offset_s - offset_s)
        wb_in_args = (["-ss", f"{wb_seek:.3f}"] if wb_seek > 0 else []) + ["-i", str(wb_path)]
        extra_inputs.append(wb_in_args)
        wb_stream = "1:v"
        wb_pts_filter = f",setpts=PTS+{wb_delay:.3f}/TB" if wb_delay > 0 else ",setpts=PTS-STARTPTS"
        has_webcam = True
    elif isinstance(manual_box, (list, tuple)) and len(manual_box) == 4:
        wx, wy, ww, wh = [int(v) for v in manual_box]
        wx = int(clamp(wx, 0, src_w - 4))
        wy = int(clamp(wy, 0, src_h - 4))
        ww = even(clamp(ww, 4, src_w - wx))
        wh = even(clamp(wh, 4, src_h - wy))
        _, _, _, roi_samples = sample_video_faces(
            video_path, offset_s, duration_s, sample_fps=sample_fps,
            conf_thresh=float(fcfg.get("min_confidence", 0.55)), roi=(wx, wy, ww, wh),
        )
        roi_tracks = track_faces(roi_samples, src_w, src_h, max_gap_s=float(fcfg.get("max_missing_s", 1.5)))
        wb_tracks_for_score = roi_tracks
        cam_track = select_primary_track(roi_tracks, src_w, src_h)
        cw, ch, traj = compute_crop_trajectory(
            cam_track, duration_s, src_w, src_h, cam_w, cam_h,
            {**fcfg, "max_zoom": 3.5}, max_width_cap=ww, sample_fps=sample_fps,
        )
        cw = even(min(cw, ww))
        ch = even(min(ch, cw * cam_h / cam_w))
        if ch > wh:
            ch = even(wh)
            cw = even(ch * cam_w / cam_h)
        if cam_track is None:
            cx_m = clamp(wx + (ww - cw) * 0.5, float(wx), float(wx + ww - cw))
            cy_m = clamp(wy + (wh - ch) * 0.35, float(wy), float(wy + wh - ch))
            clamped_traj = [(0.0, cx_m, cy_m)]
        else:
            clamped_traj = [
                (t, clamp(x, float(wx), float(wx + ww - cw)), clamp(y, float(wy), float(wy + wh - ch)))
                for t, x, y in traj
            ]
        keeps = cfg.get("_keep_segments")
        events = cfg.get("_audio_events") or []
        if keeps and len(keeps) > 1:
            from editor import TimelineMapper
            clamped_traj = TimelineMapper(keeps).remap_trajectory(clamped_traj)
        fx_traj = apply_camera_fx(
            clamped_traj, cw, ch, src_w, src_h, events, "gaming", cfg,
            bounds=(float(wx), float(wy), float(wx + ww), float(wy + wh)),
        )
        cmd_pip = f"cmd_{clip_id}_pip.txt"
        write_sendcmd(out_dir / cmd_pip, fx_traj, target_filter="crop@pip")
        x0, y0 = int(round(fx_traj[0][1])), int(round(fx_traj[0][2]))
        cw0, ch0 = even(fx_traj[0][3]), even(fx_traj[0][4])
        wb_stream = "0:v"
        has_webcam = True
        notes.append(f"Using manual webcam_box [{wx},{wy},{ww},{wh}].")
        if gcfg.get("reposition_embedded_webcam", True):
            delogo_box = (max(1, wx), max(1, wy), min(src_w - max(1, wx) - 1, ww), min(src_h - max(1, wy) - 1, wh))
    else:
        _, _, _, full_samples = sample_video_faces(
            video_path, offset_s, duration_s, sample_fps=sample_fps,
            conf_thresh=float(fcfg.get("min_confidence", 0.55)),
        )
        full_tracks = track_faces(full_samples, src_w, src_h, max_gap_s=float(fcfg.get("max_missing_s", 1.5)))
        wb_tracks_for_score = full_tracks
        corner_tracks = [
            t for t in full_tracks
            if (t.median_cx < src_w * 0.35 or t.median_cx > src_w * 0.65)
            and (np.median([o.cy for o in t.obs]) < src_h * 0.40 or np.median([o.cy for o in t.obs]) > src_h * 0.60)
        ]
        cam_track = select_primary_track(corner_tracks or full_tracks, src_w, src_h)
        if cam_track is not None and ok and sample_frame is not None:
            med_ob = cam_track.obs[len(cam_track.obs) // 2]
            wx, wy, ww, wh = _detect_embedded_webcam_box(sample_frame, med_ob)
            cw, ch, traj = compute_crop_trajectory(
                cam_track, duration_s, src_w, src_h, cam_w, cam_h,
                {**fcfg, "max_zoom": 3.5}, max_width_cap=ww, sample_fps=sample_fps,
            )
            cw = even(min(cw, ww))
            ch = even(min(ch, cw * cam_h / cam_w))
            if ch > wh:
                ch = even(wh)
                cw = even(ch * cam_w / cam_h)
            clamped_traj = [
                (t, clamp(x, float(wx), float(wx + ww - cw)), clamp(y, float(wy), float(wy + wh - ch)))
                for t, x, y in traj
            ]
            keeps = cfg.get("_keep_segments")
            events = cfg.get("_audio_events") or []
            if keeps and len(keeps) > 1:
                from editor import TimelineMapper
                clamped_traj = TimelineMapper(keeps).remap_trajectory(clamped_traj)
            fx_traj = apply_camera_fx(
                clamped_traj, cw, ch, src_w, src_h, events, "gaming", cfg,
                bounds=(float(wx), float(wy), float(wx + ww), float(wy + wh)),
            )
            cmd_pip = f"cmd_{clip_id}_pip.txt"
            write_sendcmd(out_dir / cmd_pip, fx_traj, target_filter="crop@pip")
            x0, y0 = int(round(fx_traj[0][1])), int(round(fx_traj[0][2]))
            cw0, ch0 = even(fx_traj[0][3]), even(fx_traj[0][4])
            wb_stream = "0:v"
            has_webcam = True
            if gcfg.get("reposition_embedded_webcam", True):
                delogo_box = (max(1, wx), max(1, wy), min(src_w - max(1, wx) - 1, ww), min(src_h - max(1, wy) - 1, wh))
        else:
            notes.append("No embedded webcam detected; rendering gameplay only.")

    gp_target_h = gp_h if (layout == "split_1_3" and has_webcam) else H
    gp_delogo = (
        f"delogo=x={delogo_box[0]}:y={delogo_box[1]}:w={delogo_box[2]}:h={delogo_box[3]},"
        if delogo_box else ""
    )
    if gameplay_fit == "fill":
        gp_chain = f"{gp_delogo}scale={W}:{gp_target_h}:force_original_aspect_ratio=increase,crop={W}:{gp_target_h}"
    else:
        fg_h = even(min(gp_target_h, W * src_h / src_w))
        fg_w = even(fg_h * src_w / src_h)
        gp_chain = (
            f"{gp_delogo}split=2[gbg][gfg];"
            f"[gbg]scale={max(16, W // 4)}:{max(16, gp_target_h // 4)}:force_original_aspect_ratio=increase,"
            f"crop={max(16, W // 4)}:{max(16, gp_target_h // 4)},boxblur=6,scale={W}:{gp_target_h}[gbg2];"
            f"[gfg]scale={fg_w}:{fg_h}:flags=lanczos[gfg2];"
            f"[gbg2][gfg2]overlay=(W-w)/2:(H-h)/2"
        )

    if not has_webcam:
        if gameplay_fit == "fill":
            filt = f"[0:v]{gp_chain},setsar=1,ass={ass_name}[v]"
        else:
            filt = f"[0:v]{gp_chain}[gp];[gp]setsar=1,ass={ass_name}[v]"
        return {
            "mode_requested": "gaming",
            "mode_used": "gaming_gameplay_only",
            "layout": layout,
            "out_width": W,
            "out_height": H,
            "ass_layout": "full",
            "webcam_detected": False,
            "visual_surprise_score": 0.0,
            "sync_offset_s": sync_offset_s,
            "extra_inputs": extra_inputs,
            "filter_complex": filt,
            "notes": notes,
        }

    gp_prefix = (
        f"[0:v]{gp_chain}[gp];" if wb_stream != "0:v"
        else f"[0:v]split=2[gp0][wb0];[gp0]{gp_chain}[gp];"
    )
    wb_in = "[wb0]" if wb_stream == "0:v" else f"[{wb_stream}]"

    if layout == "split_1_3":
        cam_chain = (
            f"{wb_in}sendcmd=f={cmd_pip},crop@pip={cw0}:{ch0}:{x0}:{y0},"
            f"scale={cam_w}:{cam_h}:flags=lanczos{wb_pts_filter}[cam_top];"
            f"[cam_top][gp]vstack=inputs=2,setsar=1,ass={ass_name}[v]"
        )
        return {
            "mode_requested": "gaming",
            "mode_used": "gaming_split_1_3_separate" if webcam_src else "gaming_split_1_3_embedded",
            "layout": "split_1_3",
            "out_width": W,
            "out_height": H,
            "ass_layout": "gaming_split_1_3",
            "split_heights": [cam_h, gp_h],
            "webcam_detected": True,
            "visual_surprise_score": compute_visual_surprise_score(wb_tracks_for_score),
            "delogo_box": list(delogo_box) if delogo_box else None,
            "sync_offset_s": sync_offset_s,
            "extra_inputs": extra_inputs,
            "filter_complex": gp_prefix + cam_chain,
            "notes": notes,
        }

    mask_path, border_path = _create_pip_assets(
        out_dir, clip_id, cam_w, cam_h, radius, border_px, border_color
    )
    mask_idx = 1 + len(extra_inputs)
    extra_inputs.append(["-loop", "1", "-i", str(mask_path)])
    if border_path is not None:
        border_idx = 1 + len(extra_inputs)
        extra_inputs.append(["-loop", "1", "-i", str(border_path)])

    pip_chain = (
        f"{wb_in}sendcmd=f={cmd_pip},crop@pip={cw0}:{ch0}:{x0}:{y0},"
        f"scale={cam_w}:{cam_h}:flags=lanczos{wb_pts_filter},format=yuva420p[pip_raw];"
        f"[{mask_idx}:v]format=gray[pip_m];"
        f"[pip_raw][pip_m]alphamerge=shortest=1[pip_masked];"
        f"[gp][pip_masked]overlay={px}:{py}:shortest=1"
    )
    if border_path is not None:
        pip_chain += f"[gp_pip];[gp_pip][{border_idx}:v]overlay={px}:{py}:shortest=1"
    pip_chain += f",setsar=1,ass={ass_name}[v]"

    return {
        "mode_requested": "gaming",
        "mode_used": "gaming_separate_webcam" if webcam_src else "gaming_embedded_webcam",
        "layout": "pip",
        "out_width": W,
        "out_height": H,
        "ass_layout": "full",
        "webcam_detected": True,
        "visual_surprise_score": compute_visual_surprise_score(wb_tracks_for_score),
        "pip_rect": [px, py, cam_w, cam_h],
        "delogo_box": list(delogo_box) if delogo_box else None,
        "sync_offset_s": sync_offset_s,
        "extra_inputs": extra_inputs,
        "filter_complex": gp_prefix + pip_chain,
        "notes": notes,
    }


def plan_composition(
    video_path: Path,
    offset_s: float,
    duration_s: float,
    out_dir: Path,
    clip_id: int,
    cfg: dict,
    ass_name: str,
) -> dict:
    """Dispatch to the requested composition strategy."""
    mode = str(cfg.get("content_mode", "standard")).lower()
    if mode == "podcast":
        return plan_podcast(video_path, offset_s, duration_s, out_dir, clip_id, cfg, ass_name)
    if mode == "gaming":
        return plan_gaming(video_path, offset_s, duration_s, out_dir, clip_id, cfg, ass_name)
    return plan_standard(video_path, offset_s, duration_s, out_dir, clip_id, cfg, ass_name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--offset", type=float, required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--clip-id", type=int, required=True)
    ap.add_argument("--ass", required=True)
    ap.add_argument("--config", required=True, help="JSON config string")
    ap.add_argument("--plan-out", required=True)
    a = ap.parse_args()
    cfg = json.loads(a.config)
    plan = plan_composition(
        Path(a.input).resolve(), a.offset, a.duration, Path(a.out_dir).resolve(),
        a.clip_id, cfg, a.ass,
    )
    Path(a.plan_out).write_text(json.dumps(plan, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
