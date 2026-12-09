"""Phase E4: Remotion alpha-transparent overlay bridge with automatic Pillow fallback."""
import json
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional

import overlays

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
DEFAULT_REMOTION_DIR = REPO_ROOT / "remotion"


def is_remotion_ready(remotion_dir: Optional[Path] = None) -> tuple[bool, str]:
    """Return (ready, reason) checking remotion/node_modules and npx availability."""
    rdir = Path(remotion_dir or DEFAULT_REMOTION_DIR)
    if not rdir.is_dir():
        return False, f"remotion directory missing ({rdir})"
    if not (rdir / "node_modules").is_dir():
        return False, f"remotion/node_modules not installed (run scripts/setup_remotion.ps1)"
    if shutil.which("npx") is None:
        return False, "npx not found on PATH"
    return True, "ok"


def build_remotion_props(edit_plan: dict, plan: dict, hook: str, cfg: dict) -> dict:
    """Serialize composition inputProps for HookCard, ReactionBadge, and ProgressBar."""
    ecfg = cfg.get("editing", {})
    out_w = int(plan.get("out_width") or cfg.get("out_width", 720))
    out_h = int(plan.get("out_height") or cfg.get("out_height", 1280))
    edited_dur = max(0.5, float(edit_plan.get("edited_duration_s", 1.0)))
    accent = str(ecfg.get("progress_color", "#FFD700"))

    hook_props = {
        "hook": " ".join(str(hook or "").split()).strip(),
        "accentColor": accent,
        "outWidth": out_w,
        "outHeight": out_h,
    }

    badges: list[dict] = []
    last_t = -10.0
    for ev in (edit_plan.get("audio_events") or []):
        et = float(ev.get("t", 0.0))
        if et - last_t < 3.0 or len(badges) >= 2:
            continue
        kind = "shock_burst" if str(ev.get("kind")) == "shock_burst" else "loud_spike"
        label = "WAIT WHAT?!" if kind == "shock_burst" else "PEAK MOMENT!"
        st = round(max(0.0, et - 0.1), 3)
        en = round(min(edited_dur, et + 1.1), 3)
        if en - st >= 0.3:
            badges.append({
                "start_s": st,
                "end_s": en,
                "props": {"label": label, "kind": kind, "outWidth": out_w, "outHeight": out_h},
            })
            last_t = et

    ticks = [round(float(jt) / edited_dur, 4) for jt in (edit_plan.get("jump_cut_times") or []) if 0 < jt < edited_dur]
    progress_props = {
        "color": accent,
        "height": int(ecfg.get("progress_height", 6)),
        "ticks": ticks,
        "outWidth": out_w,
        "outHeight": out_h,
    }
    return {
        "out_width": out_w,
        "out_height": out_h,
        "edited_duration_s": edited_dur,
        "hook_card": hook_props,
        "reaction_badges": badges,
        "progress_bar": progress_props,
    }


def build_remotion_render_cmd(
    comp_id: str,
    props_path: Path,
    out_path: Path,
    remotion_dir: Optional[Path] = None,
    codec: str = "vp9",
    image_format: str = "png",
) -> list[str]:
    """Build the npx remotion render CLI command for an alpha-transparent overlay clip."""
    npx_bin = shutil.which("npx") or "npx"
    pix_fmt = "yuva420p"
    cmd = [
        npx_bin, "remotion", "render", "src/index.ts", comp_id, str(out_path),
        f"--props={props_path}",
        f"--codec={codec}",
        f"--pixel-format={pix_fmt}",
        f"--image-format={image_format}",
        "--log=error",
    ]
    return cmd


def build_remotion_overlays(
    edit_plan: dict,
    plan: dict,
    hook: str,
    out_dir: Path,
    clip_id: int,
    cfg: dict,
    remotion_dir: Optional[Path] = None,
    runner: Optional[Callable[..., object]] = None,
) -> dict:
    """Render alpha WebM overlays via Remotion, or cleanly fall back to Pillow if unavailable."""
    rdir = Path(remotion_dir or DEFAULT_REMOTION_DIR)
    ready, reason = is_remotion_ready(rdir)
    if not ready:
        res = overlays.build_pillow_overlays(edit_plan, plan, hook, out_dir, clip_id, cfg)
        res["engine_requested"] = "remotion"
        res["notes"].append(f"Remotion unavailable ({reason}); fell back to Pillow overlays.")
        return res

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_remotion_props(edit_plan, plan, hook, cfg)
    img_fmt = str(cfg.get("editing", {}).get("remotion_image_format", "png"))
    exec_fn = runner or (lambda cmd, cwd: subprocess.run(cmd, cwd=cwd, check=True))
    tracks: list[dict] = []

    try:
        if bundle["hook_card"]["hook"]:
            props_p = out_dir / f"remotion_{clip_id}_hook_props.json"
            out_webm = out_dir / f"remotion_{clip_id}_hook.webm"
            props_p.write_text(json.dumps(bundle["hook_card"]), encoding="utf-8")
            cmd = build_remotion_render_cmd("HookCard", props_p, out_webm, remotion_dir=rdir, image_format=img_fmt)
            exec_fn(cmd, str(rdir))
            tracks.append({
                "kind": "hook_card",
                "path": str(out_webm),
                "start_s": 0.0,
                "end_s": round(min(3.0, bundle["edited_duration_s"]), 3),
                "x": 0,
                "y": 0,
                "is_video": True,
            })

        for idx, badge in enumerate(bundle["reaction_badges"]):
            props_p = out_dir / f"remotion_{clip_id}_badge_{idx}_props.json"
            out_webm = out_dir / f"remotion_{clip_id}_badge_{idx}.webm"
            props_p.write_text(json.dumps(badge["props"]), encoding="utf-8")
            cmd = build_remotion_render_cmd("ReactionBadge", props_p, out_webm, remotion_dir=rdir, image_format=img_fmt)
            exec_fn(cmd, str(rdir))
            tracks.append({
                "kind": "reaction_badge",
                "path": str(out_webm),
                "start_s": badge["start_s"],
                "end_s": badge["end_s"],
                "x": 0,
                "y": 0,
                "is_video": True,
            })

        return {
            "engine_requested": "remotion",
            "engine_used": "remotion",
            "overlay_tracks": tracks,
            "notes": [],
        }
    except Exception as exc:
        res = overlays.build_pillow_overlays(edit_plan, plan, hook, out_dir, clip_id, cfg)
        res["engine_requested"] = "remotion"
        res["notes"].append(f"Remotion render failed ({exc}); fell back to Pillow overlays.")
        return res
