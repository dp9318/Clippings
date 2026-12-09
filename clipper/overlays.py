"""Phase E3: Pillow RGBA overlay engine (Hook Card & Reaction Badges) + engine dispatch."""
import argparse
import json
import os
import sys
import textwrap
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load bold display font from assets/fonts or Windows Fonts, with default fallback."""
    candidates: list[Path] = []
    fonts_dir = ASSETS_DIR / "fonts"
    if fonts_dir.is_dir():
        for ext in ("*.ttf", "*.otf"):
            candidates.extend(sorted(fonts_dir.glob(ext)))
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "arial.ttf"):
        candidates.append(win_fonts / name)
    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _parse_hex_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    s = hex_color.strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), alpha)
        except ValueError:
            pass
    return (255, 215, 0, alpha)


def render_hook_card(
    hook_text: str,
    out_path: Path,
    out_w: int,
    out_h: int,
    accent_hex: str = "#FFD700",
) -> tuple[int, int]:
    """Render a crisp transparent RGBA rounded Hook Card pill PNG."""
    text = " ".join(str(hook_text or "").split()).strip()
    max_w = max(220, int(out_w * 0.86))
    font_size = max(22, int(out_h * 0.028))
    font = _load_font(font_size)

    # Wrap cleanly so text fits within pill width
    wrap_chars = max(16, int((max_w - 48) / max(10, font_size * 0.56)))
    lines = textwrap.wrap(text, width=wrap_chars)[:3] or [text[:36]]

    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    line_heights: list[int] = []
    line_widths: list[int] = []
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        line_widths.append(max(1, bbox[2] - bbox[0]))
        line_heights.append(max(font_size, bbox[3] - bbox[1]))

    pad_x = max(22, int(out_w * 0.035))
    pad_y = max(14, int(out_h * 0.014))
    line_gap = max(6, int(font_size * 0.25))
    card_w = min(max_w, max(line_widths) + pad_x * 2)
    card_h = sum(line_heights) + line_gap * (len(lines) - 1) + pad_y * 2
    shadow = 6
    canvas_w = card_w + shadow * 2
    canvas_h = card_h + shadow * 2

    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    radius = max(14, int(card_h * 0.22))
    accent = _parse_hex_rgba(accent_hex, 255)

    # Soft drop shadow
    d.rounded_rectangle(
        (shadow, shadow + 3, shadow + card_w, shadow + card_h + 3),
        radius=radius, fill=(0, 0, 0, 120),
    )
    # Dark pill body + bright accent border
    d.rounded_rectangle(
        (shadow, shadow, shadow + card_w, shadow + card_h),
        radius=radius, fill=(14, 16, 24, 224), outline=accent, width=3,
    )

    cur_y = shadow + pad_y
    for i, ln in enumerate(lines):
        lw, lh = line_widths[i], line_heights[i]
        tx = shadow + (card_w - lw) // 2
        d.text((tx + 1, cur_y + 2), ln, font=font, fill=(0, 0, 0, 180))
        d.text((tx, cur_y), ln, font=font, fill=(255, 255, 255, 255))
        cur_y += lh + line_gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
    return canvas_w, canvas_h


def render_reaction_badge(
    badge_text: str,
    out_path: Path,
    out_w: int,
    out_h: int,
    kind: str = "loud_spike",
) -> tuple[int, int]:
    """Render a transparent RGBA reaction callout badge PNG for peak moments."""
    font_size = max(18, int(out_h * 0.022))
    font = _load_font(font_size)
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), badge_text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(font_size, bbox[3] - bbox[1])

    pad_x, pad_y = 18, 10
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    img = Image.new("RGBA", (bw + 8, bh + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    fill_col = (220, 38, 38, 230) if kind == "shock_burst" else (245, 158, 11, 232)
    text_col = (255, 255, 255, 255) if kind == "shock_burst" else (15, 18, 25, 255)
    d.rounded_rectangle((4, 6, 4 + bw, 6 + bh), radius=bh // 2, fill=(0, 0, 0, 110))
    d.rounded_rectangle((4, 4, 4 + bw, 4 + bh), radius=bh // 2, fill=fill_col, outline=(255, 255, 255, 230), width=2)
    d.text((4 + pad_x, 4 + pad_y - 1), badge_text, font=font, fill=text_col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
    return bw + 8, bh + 8


def build_pillow_overlays(
    edit_plan: dict,
    plan: dict,
    hook: str,
    out_dir: Path,
    clip_id: int,
    cfg: dict,
) -> dict:
    """Generate Pillow RGBA PNG overlays and return FFmpeg overlay_tracks."""
    ecfg = cfg.get("editing", {})
    out_w = int(plan.get("out_width") or cfg.get("out_width", 720))
    out_h = int(plan.get("out_height") or cfg.get("out_height", 1280))
    edited_dur = max(0.5, float(edit_plan.get("edited_duration_s", 1.0)))
    layout = str(plan.get("ass_layout") or "full")
    accent = str(ecfg.get("progress_color", "#FFD700"))

    tracks: list[dict] = []
    out_dir = Path(out_dir)

    if hook and str(hook).strip():
        hook_path = out_dir / f"ovl_{clip_id}_hook.png"
        cw, ch = render_hook_card(str(hook), hook_path, out_w, out_h, accent_hex=accent)
        hook_y = int(out_h * (0.025 if layout in ("podcast_split", "gaming_split_1_3") else 0.055))
        tracks.append({
            "kind": "hook_card",
            "path": str(hook_path),
            "start_s": 0.0,
            "end_s": round(min(3.0, edited_dur), 3),
            "x": max(0, (out_w - cw) // 2),
            "y": hook_y,
            "is_video": False,
        })

    # Add up to 2 peak reaction badges timed cleanly away from initial hook overlap
    badge_idx = 0
    last_t = -10.0
    for ev in (edit_plan.get("audio_events") or []):
        et = float(ev.get("t", 0.0))
        if et - last_t < 3.0 or badge_idx >= 2:
            continue
        kind = str(ev.get("kind", "loud_spike"))
        label = "WAIT WHAT?!" if kind == "shock_burst" else "PEAK MOMENT!"
        badge_path = out_dir / f"ovl_{clip_id}_badge_{badge_idx}.png"
        bw, bh = render_reaction_badge(label, badge_path, out_w, out_h, kind=kind)
        bx = max(12, int(out_w * 0.04))
        by = int(out_h * (0.42 if layout == "podcast_split" else (0.34 if layout == "gaming_split_1_3" else 0.16)))
        st = round(max(0.0, et - 0.1), 3)
        en = round(min(edited_dur, et + 1.05), 3)
        if en - st >= 0.3:
            tracks.append({
                "kind": "reaction_badge",
                "path": str(badge_path),
                "start_s": st,
                "end_s": en,
                "x": bx,
                "y": by,
                "is_video": False,
            })
            badge_idx += 1
            last_t = et

    return {
        "engine_requested": str(ecfg.get("overlay_engine", "pillow")),
        "engine_used": "pillow",
        "overlay_tracks": tracks,
        "notes": [],
    }


def build_overlays(
    edit_plan: dict,
    plan: dict,
    hook: str,
    out_dir: Path,
    clip_id: int,
    cfg: dict,
    engine_override: Optional[str] = None,
) -> dict:
    """Dispatch overlay generation ('none', 'pillow', or 'remotion' in E4 with pillow fallback)."""
    ecfg = cfg.get("editing", {})
    engine = str(engine_override or ecfg.get("overlay_engine", "pillow")).lower()
    if engine == "none":
        return {"engine_requested": "none", "engine_used": "none", "overlay_tracks": [], "notes": []}
    if engine == "remotion":
        try:
            import remotion_bridge
            return remotion_bridge.build_remotion_overlays(edit_plan, plan, hook, out_dir, clip_id, cfg)
        except Exception as exc:
            res = build_pillow_overlays(edit_plan, plan, hook, out_dir, clip_id, cfg)
            res["engine_requested"] = "remotion"
            res["notes"].append(f"Remotion unavailable ({exc}); fell back to Pillow overlays.")
            return res
    return build_pillow_overlays(edit_plan, plan, hook, out_dir, clip_id, cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--edit-plan", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--clip-id", type=int, required=True)
    ap.add_argument("--hook", default="")
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--engine")
    ap.add_argument("--out-json")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    edit_plan = json.loads(Path(args.edit_plan).read_text(encoding="utf-8"))
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    res = build_overlays(edit_plan, plan, args.hook, Path(args.out_dir), args.clip_id, cfg, engine_override=args.engine)
    out_p = Path(args.out_json) if args.out_json else (Path(args.out_dir) / f"overlays_{args.clip_id}.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
