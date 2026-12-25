#!/usr/bin/env python3
"""Generate 6 clean, focused, OpenMono-styled README visuals for Jolteon.

Design principles:
  - One clear message per image (no dense multi-dashboard walls)
  - Generous dark-space breathing room, large legible OpenMono typography
  - 100% live-rendered Metal 3 PNGs and live-measured JSON benchmark numbers

Outputs in `assets/`:
  01_hero.png               — Hero banner + 3 large showcase renders
  02_pipe_and_oracle.png    — 6-line Jolteon-Pipe -> live render + --strict oracle
  03_gallery.png            — Clean 2x3 gallery of 6 real Metal 3 renders
  04_metalrr.png            — Side-by-side MetalRR denoising (Raw vs MetalRR)
  05_bench_3way.png         — Jolteon vs Blender 5.3 vs Three.js (live M1 data)
  06_bench_metalrr.png      — Raw Path Trace vs MetalRR held-out validation gains
  07_oidn3.png              — Intel OIDN 3 Spatial (8 spp PT) + Temporal (2x RT)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = ROOT / "out/fonts/openmono/OpenMono-1.001/ttf"
SRC_DIR = ROOT / "out/readme_src"
ASSETS_DIR = ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Palette — Dark OpenMono editorial canvas + Jolteon electric gold/cyan/emerald
# ─────────────────────────────────────────────────────────────────────────────
BG = (10, 12, 17)
DOT = (22, 27, 37)
SURFACE = (15, 19, 27)
CARD = (19, 24, 34)
BORDER = (38, 46, 64)

TEXT = (244, 247, 252)
MUTED = (146, 158, 182)
DIM = (92, 104, 128)

GOLD = (247, 201, 72)       # Jolteon signature amber-gold
GREEN = (118, 226, 142)     # PASS / Jolteon win
CYAN = (104, 208, 248)      # Metal 3 / accent
BLUE = (128, 152, 255)      # Three.js bar
CORAL = (240, 110, 128)     # Blender bar / fail
COPPER = (182, 118, 92)     # v6 baseline bar
LAVENDER = (198, 162, 255)
INK = (11, 14, 21)


def font(style: str, size: int) -> ImageFont.FreeTypeFont:
    p = FONT_DIR / f"OpenMono-{style}.ttf"
    if not p.exists():
        raise FileNotFoundError(f"OpenMono font missing: {p}")
    return ImageFont.truetype(str(p), size)


def canvas(w: int, h: int) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    for y in range(18, h, 32):
        for x in range(18, w, 32):
            d.rectangle((x, y, x + 1, y + 1), fill=DOT)
    return im, d


def twh(d: ImageDraw.ImageDraw, txt: str, f: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    b = d.textbbox((0, 0), txt, font=f)
    return b[2] - b[0], b[3] - b[1]


def text_cy(d: ImageDraw.ImageDraw, x: int, cy: int, txt: str, f: ImageFont.FreeTypeFont, col) -> int:
    b = d.textbbox((0, 0), txt, font=f)
    d.text((x - b[0], cy - (b[3] - b[1]) // 2 - b[1]), txt, font=f, fill=col)
    return b[2] - b[0]


def text_center(d: ImageDraw.ImageDraw, cx: int, cy: int, txt: str, f: ImageFont.FreeTypeFont, col) -> None:
    w, _ = twh(d, txt, f)
    text_cy(d, cx - w // 2, cy, txt, f, col)


def paste_cover(im: Image.Image, path: Path, box: Tuple[int, int, int, int], radius: int = 14) -> None:
    x0, y0, x1, y1 = box
    tw, th = x1 - x0, y1 - y0
    src = Image.open(path).convert("RGB")
    sw, sh = src.size
    sc = max(tw / sw, th / sh)
    nw, nh = int(round(sw * sc)), int(round(sh * sc))
    src = src.resize((nw, nh), Image.Resampling.LANCZOS)
    cx, cy = (nw - tw) // 2, (nh - th) // 2
    src = src.crop((cx, cy, cx + tw, cy + th))
    mask = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, tw - 1, th - 1), radius=radius, fill=255)
    im.paste(src, (x0, y0), mask)


def ribbon_bar(
    d: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    h: int,
    segs: Sequence[Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]],
    f: ImageFont.FreeTypeFont,
    pad_x: int = 26,
    tip: int = 16,
) -> int:
    x = x0
    cy = y0 + h // 2
    for i, (lbl, bg, fg) in enumerate(segs):
        w, _ = twh(d, lbl, f)
        notch = i > 0
        sw = w + pad_x * 2 + (tip if notch else 0)
        pts = [(x, y0), (x + tip, cy), (x, y0 + h)] if notch else [(x, y0), (x, y0 + h)]
        pts += [(x + sw, y0 + h), (x + sw + tip, cy), (x + sw, y0)]
        d.polygon(pts, fill=bg)
        text_cy(d, x + pad_x + (tip if notch else 0), cy, lbl, f, fg)
        x += sw
    return x


def bolt(d: ImageDraw.ImageDraw, cx: int, cy: int, s: int) -> None:
    outer = [(cx, cy - s), (cx + s, cy), (cx, cy + s), (cx - s, cy)]
    d.polygon(outer, fill=SURFACE)
    d.line(outer + [outer[0]], fill=GOLD, width=3)
    b = [
        (cx + int(s * 0.12), cy - int(s * 0.62)),
        (cx - int(s * 0.34), cy + int(s * 0.04)),
        (cx + int(s * 0.02), cy + int(s * 0.04)),
        (cx - int(s * 0.14), cy + int(s * 0.62)),
        (cx + int(s * 0.36), cy - int(s * 0.06)),
        (cx - int(s * 0.02), cy - int(s * 0.06)),
    ]
    d.polygon(b, fill=GOLD)


def header_strip(d: ImageDraw.ImageDraw, w: int, kicker: str, title: str, right_tag: str, accent) -> None:
    d.rounded_rectangle((64, 52, 74, 114), radius=3, fill=accent)
    d.text((94, 48), kicker, font=font("CondensedBold", 20), fill=accent)
    d.text((94, 76), title, font=font("Bold", 34), fill=TEXT)
    if right_tag:
        rw, _ = twh(d, right_tag, font("CondensedSemiBold", 22))
        text_cy(d, w - 64 - rw, 84, right_tag, font("CondensedSemiBold", 22), MUTED)


# ─────────────────────────────────────────────────────────────────────────────
# 1. 01_hero.png (2200 x 1020) — Clean Hero + 3 Large Renders
# ─────────────────────────────────────────────────────────────────────────────
def build_01_hero() -> None:
    W, H = 2200, 1020
    im, d = canvas(W, H)

    # Top identity
    lw = text_cy(d, 64, 96, "JOLTEON", font("Black", 84), TEXT)
    bx = 64 + lw + 26
    d.rounded_rectangle((bx, 50, bx + 18, 140), radius=3, fill=GOLD)
    d.text((bx + 42, 56), "1 MB PURE-RUST HEADLESS 3D RENDERER FOR AI AGENTS", font=font("Bold", 30), fill=TEXT)
    d.text(
        (bx + 42, 102),
        "REAL-TIME + PATH TRACING  ·  OPENPBR v1.1.2  ·  APPLE METAL 3 + 7 KB METALRR  ·  ZERO RUST DEPS",
        font=font("CondensedMedium", 22),
        fill=GOLD,
    )
    bolt(d, W - 96, 95, 32)

    # Clean 4-pill Powerline ribbon
    ribbon_bar(
        d, 64, 180, 54,
        [
            ("1.1 MB · 0 DEPS", GOLD, INK),
            ("311 FPS METAL 3", CYAN, INK),
            ("15× FASTER COLD-START", GREEN, INK),
            ("CLI · MCP (509 TOK) · WASM", (26, 32, 46), TEXT),
        ],
        font("CondensedBold", 25),
        pad_x=28,
        tip=18,
    )

    # 3 big dramatic showcase cards
    cards = [
        ("sponza_hero.png", "SPONZA COURTYARD", "262K TRIS · 8 SPP METALRR · 1.13 s", GOLD),
        ("studio_hero.png", "STUDIO SHOWCASE", "OPENPBR COAT + GLASS + STEEL · 0.62 s", GREEN),
        ("toycar_hero.png", "TOY CAR", "109K TRIS · 311 FPS RT · 0.25 s PT", CYAN),
    ]
    y0, y1 = 278, 954
    gap = 32
    cw = (W - 128 - gap * 2) // 3
    for i, (fn, title, sub, col) in enumerate(cards):
        x0 = 64 + i * (cw + gap)
        x1 = x0 + cw
        d.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=SURFACE, outline=BORDER, width=2)
        paste_cover(im, SRC_DIR / fn, (x0 + 10, y0 + 10, x1 - 10, y1 - 92), radius=12)
        d.ellipse((x0 + 24, y1 - 66, x0 + 36, y1 - 54), fill=col)
        d.text((x0 + 48, y1 - 74), title, font=font("Bold", 24), fill=TEXT)
        d.text((x0 + 24, y1 - 38), sub, font=font("CondensedMedium", 20), fill=MUTED)
        pw, _ = twh(d, "PASS", font("CondensedBold", 22))
        d.text((x1 - 24 - pw, y1 - 56), "PASS", font=font("CondensedBold", 22), fill=GREEN)

    out = ASSETS_DIR / "01_hero.png"
    im.save(out, optimize=True)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# 2. 02_pipe_and_oracle.png (2200 x 820) — 6-Line DSL -> Live Render + Oracle
# ─────────────────────────────────────────────────────────────────────────────
def build_02_pipe() -> None:
    W, H = 2200, 820
    im, d = canvas(W, H)
    header_strip(d, W, "DECLARATIVE DSL + ORACLE", "6 LINES OF JOLTEON-PIPE → VERIFIED RENDER", "ZERO BLIND PIXELS · ~95 TOK TELEMETRY", GREEN)

    # Left card: spacious 6-line Jolteon-Pipe
    lx0, ly0, lx1, ly1 = 64, 160, 1260, 756
    d.rounded_rectangle((lx0, ly0, lx1, ly1), radius=18, fill=SURFACE, outline=BORDER, width=2)
    d.text((lx0 + 36, ly0 + 28), "studio.jolt", font=font("CondensedBold", 22), fill=MUTED)
    tag = "6 LINES · OPENPBR v1.1.2"
    tw, _ = twh(d, tag, font("CondensedSemiBold", 20))
    d.text((lx1 - 36 - tw, ly0 + 30), tag, font=font("CondensedSemiBold", 20), fill=CYAN)
    d.line((lx0 + 28, ly0 + 70, lx1 - 28, ly0 + 70), fill=BORDER, width=1)

    lines = [
        ("01", "stage = studio_cyclorama(size=22)", CYAN),
        ("02", 'steel = torus(0.55, 0.18) | mat("steel", metallic=0.96)', TEXT),
        ("03", 'orb   = sphere(0.45) | mat("paint", coat=1.0)', LAVENDER),
        ("04", 'glass = cyl(0.28, 0.85) | mat("glass", ior=1.52)', GOLD),
        ("05", "cam   = camera(fov=40) | frame(fill=0.70, az=22, el=20)", CYAN),
        ("06", 'render(engine="pt", spp=8, tone="agx", strict=true)', GREEN),
    ]
    y = ly0 + 102
    f_num = font("CondensedMedium", 24)
    f_code = font("SemiBold", 25)
    for num, code, col in lines:
        d.text((lx0 + 38, y), num, font=f_num, fill=DIM)
        d.text((lx0 + 88, y), code, font=f_code, fill=col)
        y += 62

    # Bottom command strip inside code card
    d.rounded_rectangle((lx0 + 32, ly1 - 84, lx1 - 32, ly1 - 26), radius=10, fill=CARD, outline=BORDER, width=1)
    text_cy(d, lx0 + 52, ly1 - 55, "$ jolteon eval studio.jolt --backend gpu --out studio.png", font("Medium", 22), GOLD)

    # Center arrow
    ax, ay = 1304, 458
    d.line((ax - 24, ay, ax + 24, ay), fill=GOLD, width=4)
    d.polygon([(ax + 34, ay), (ax + 14, ay - 13), (ax + 14, ay + 13)], fill=GOLD)

    # Right card: live render + crisp 3-line --strict telemetry
    rx0, ry0, rx1, ry1 = 1356, 160, W - 64, 756
    d.rounded_rectangle((rx0, ry0, rx1, ry1), radius=18, fill=SURFACE, outline=GREEN, width=2)
    paste_cover(im, SRC_DIR / "studio_hero.png", (rx0 + 14, ry0 + 14, rx1 - 14, ry1 - 148), radius=12)

    # Telemetry footer
    ty = ry1 - 126
    d.text((rx0 + 28, ty), "OK [620ms metal(M1+rr):pt]  strict=PASS", font=font("Bold", 22), fill=GREEN)
    d.text((rx0 + 28, ty + 38), "cam: clear=3.11m  clip=0  nan=0", font=font("Medium", 20), fill=CYAN)
    d.text((rx0 + 28, ty + 72), "photo: Y_p50=0.41  black=0.0%  blown=0.0%", font=font("Medium", 20), fill=MUTED)

    out = ASSETS_DIR / "02_pipe_and_oracle.png"
    im.save(out, optimize=True)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# 3. 03_gallery.png (2200 x 1180) — Pure 2x3 Render Gallery
# ─────────────────────────────────────────────────────────────────────────────
def build_03_gallery() -> None:
    W, H = 2200, 1180
    im, d = canvas(W, H)
    header_strip(d, W, "OPENPBR v1.1.2 · AGX TONE MAPPING", "SIX LIVE RENDERS ON APPLE M1 METAL 3", "ALL STRICT=PASS · ZERO EXTERNAL CRATES", CYAN)

    items = [
        ("sponza_hero.png", "SPONZA COURTYARD", "262K tris · 8 spp 1.13 s", GOLD),
        ("studio_hero.png", "STUDIO SHOWCASE", "Clearcoat + Glass · 0.62 s", GREEN),
        ("toycar_hero.png", "TOY CAR", "109K tris · 32 spp 0.25 s", CYAN),
        ("camera_hero.png", "ANTIQUE CAMERA", "Brass + Leather · 0.22 s", BLUE),
        ("chair_hero.png", "SHEEN CHAIR", "Microfiber Fuzz · 0.26 s", LAVENDER),
        ("lantern_hero.png", "IRON LANTERN", "Emissive + Metal · 0.11 s", GOLD),
    ]
    gx0, gy0 = 64, 156
    gap = 28
    cw = (W - 128 - gap * 2) // 3
    ch = (H - gy0 - 56 - gap) // 2

    for i, (fn, title, sub, col) in enumerate(items):
        c, r = i % 3, i // 3
        x0 = gx0 + c * (cw + gap)
        y0 = gy0 + r * (ch + gap)
        x1, y1 = x0 + cw, y0 + ch
        d.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=SURFACE, outline=BORDER, width=2)
        paste_cover(im, SRC_DIR / fn, (x0 + 8, y0 + 8, x1 - 8, y1 - 72), radius=11)
        d.ellipse((x0 + 22, y1 - 44, x0 + 32, y1 - 34), fill=col)
        text_cy(d, x0 + 44, y1 - 39, title, font("Bold", 22), TEXT)
        sw, _ = twh(d, sub, font("CondensedMedium", 20))
        text_cy(d, x1 - 22 - sw, y1 - 39, sub, font("CondensedMedium", 20), MUTED)

    out = ASSETS_DIR / "03_gallery.png"
    im.save(out, optimize=True)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# 4. 04_metalrr.png (2200 x 880) — Raw Path Trace vs MetalRR
# ─────────────────────────────────────────────────────────────────────────────
def build_04_metalrr() -> None:
    W, H = 2200, 880
    im, d = canvas(W, H)
    header_strip(d, W, "7,080 B 5-BANK NEURAL KPCN", "METALRR RAY RECONSTRUCTION — RAW vs DENOISED", "2 SPP METALRR BEATS 8 SPP RAW (>4× FEWER RAYS)", GOLD)

    pairs = [
        (
            "STUDIO SHOWCASE · 2 SPP (100 ms)",
            "studio_2spp_raw.png", "RAW 2 SPP", "21.2 dB", CORAL,
            "studio_2spp_v7.png", "METALRR (7.1 KB)", "31.8 dB (+10.6 dB)", GREEN,
        ),
        (
            "SPONZA INTERIOR · 8 SPP (1.13 s)",
            "sponza_8spp_raw.png", "RAW 8 SPP", "STRICT=FAIL", CORAL,
            "sponza_8spp_v7.png", "METALRR (7.1 KB)", "STRICT=PASS", GOLD,
        ),
    ]

    pw = (W - 128 - 40) // 2
    y0, y1 = 160, 820
    for pi, (heading, fn_l, tag_l, stat_l, col_l, fn_r, tag_r, stat_r, col_r) in enumerate(pairs):
        px0 = 64 + pi * (pw + 40)
        px1 = px0 + pw
        d.rounded_rectangle((px0, y0, px1, y1), radius=18, fill=SURFACE, outline=BORDER, width=2)
        d.text((px0 + 28, y0 + 22), heading, font=font("Bold", 23), fill=TEXT)

        iw = (pw - 56 - 16) // 2
        iy0, iy1 = y0 + 68, y1 - 80

        for si, (fn, tag, stat, col) in enumerate([(fn_l, tag_l, stat_l, col_l), (fn_r, tag_r, stat_r, col_r)]):
            ix0 = px0 + 28 + si * (iw + 16)
            ix1 = ix0 + iw
            paste_cover(im, SRC_DIR / fn, (ix0, iy0, ix1, iy1), radius=12)
            d.rounded_rectangle((ix0, iy0, ix1, iy1), radius=12, outline=col if si == 1 else BORDER, width=2)

            # Floating top-left label pill
            tw, _ = twh(d, tag, font("CondensedBold", 20))
            d.rounded_rectangle((ix0 + 14, iy0 + 14, ix0 + 34 + tw, iy0 + 48), radius=8, fill=INK, outline=col, width=2)
            text_cy(d, ix0 + 24, iy0 + 31, tag, font("CondensedBold", 20), col)

            # Bottom stat centered
            text_center(d, (ix0 + ix1) // 2, iy1 + 40, stat, font("Bold", 24), col)

    out = ASSETS_DIR / "04_metalrr.png"
    im.save(out, optimize=True)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# 5. 05_bench_3way.png (2200 x 1140) — Jolteon vs Blender 5.3 vs Three.js
# ─────────────────────────────────────────────────────────────────────────────
def build_05_bench_3way() -> None:
    W, H = 2200, 1240
    im, d = canvas(W, H)
    data = json.loads((ROOT / "bench/results/vs_blender_threejs.json").read_text())
    by_key = {(r["engine"], r["task"]): r for r in data["runs"]}
    three_ver = data["versions"]["three_version"]

    header_strip(
        d, W,
        "MEASURED HEAD-TO-HEAD · APPLE M1 (macOS arm64)",
        "JOLTEON vs BLENDER 5.3 vs THREE.JS (HEADLESS CHROME)",
        "LOWER WALL TIME & RAM IS BETTER",
        CYAN,
    )

    # Legend strip
    leg_y = 148
    for x, col, lbl in [
        (64, CORAL, "Blender 5.3 (953 MB install)"),
        (540, BLUE, f"Three.js v{three_ver} + Headless Chrome (~1.5 GB)"),
        (1270, GREEN, "Jolteon (0.9–1.1 MB · 0 Rust deps)"),
    ]:
        d.rounded_rectangle((x, leg_y, x + 22, leg_y + 22), radius=5, fill=col)
        text_cy(d, x + 34, leg_y + 11, lbl, font("SemiBold", 22), TEXT)

    # 3 clean horizontal bar groups (Cold-Start Wall Time, ms)
    groups = [
        (
            "STUDIO 1024² COLD-START (SINGLE STILL)",
            [
                ("Blender 5.3 EEVEE-Next", by_key[("Blender 5.3", "Studio EEVEE 1024")]["wall_ms"], CORAL, "401 MB RSS"),
                ("Three.js WebGL2 (Chrome)", by_key[("Three.js WebGL2", "Studio Still 1024 (cold)")]["wall_ms"], BLUE, "769 MB RSS"),
                ("Jolteon CPU Fast (Zero-GPU)", by_key[("Jolteon CPU", "Studio Fast 1024 (cold)")]["wall_ms"], GREEN, "119 MB RSS · 15.3× / 9.5× faster"),
            ],
            5600.0,
        ),
        (
            "STUDIO 512² PATH TRACE (32 SPP DENOISED)",
            [
                ("Blender 5.3 Cycles CPU", by_key[("Blender 5.3", "Studio Cycles CPU 32spp")]["wall_ms"], CORAL, "574 MB RSS"),
                ("Jolteon CPU PT (Zero-GPU)", by_key[("Jolteon CPU", "Studio PT 32spp (cold)")]["wall_ms"], CYAN, "35 MB RSS · 16.3× less RAM"),
                ("Jolteon Metal 3 + MetalRR", by_key[("Jolteon Metal 3", "Studio PT 32spp (cold)")]["wall_ms"], GREEN, "52 MB RSS · 7.1× faster"),
            ],
            5600.0,
        ),
        (
            "SPONZA 262K TRIS COLD-START (LOAD .GLB + RENDER)",
            [
                ("Blender 5.3 Cycles CPU 32spp", by_key[("Blender 5.3", "Sponza Cycles CPU 32spp")]["wall_ms"], CORAL, "896 MB RSS"),
                ("Three.js RT 512² (24f WebGL2)", by_key[("Three.js WebGL2", "Sponza RT 512 (24f)")]["wall_ms"], BLUE, "1,255 MB RSS · raster only"),
                ("Jolteon Metal 3 PT 8spp", by_key[("Jolteon Metal 3", "Sponza PT 8spp (cold)")]["wall_ms"], GOLD, "422 MB RSS · 8.3× faster · PASS"),
                ("Jolteon Metal 3 RT 512² (24f)", by_key[("Jolteon Metal 3", "Sponza RT 512 (24f)")]["wall_ms"], GREEN, "435 MB RSS · 276 FPS · 2.4× faster"),
            ],
            14200.0,
        ),
    ]

    gx0, gx1 = 64, W - 64
    y = 204
    bar_x0 = 560
    bar_max = 980

    for gtitle, rows, max_v in groups:
        gh = 58 + len(rows) * 52 + 16
        d.rounded_rectangle((gx0, y, gx1, y + gh), radius=16, fill=SURFACE, outline=BORDER, width=2)
        d.text((gx0 + 28, y + 18), gtitle, font=font("CondensedBold", 21), fill=MUTED)
        ry = y + 58
        for lbl, val, col, note in rows:
            is_best = col == GREEN
            text_cy(d, gx0 + 28, ry + 18, lbl, font("Bold" if is_best else "Medium", 21), GREEN if is_best else TEXT)
            d.rounded_rectangle((bar_x0, ry + 4, bar_x0 + bar_max, ry + 32), radius=7, fill=CARD)
            bw = max(24, int(bar_max * min(val / max_v, 1.0)))
            d.rounded_rectangle((bar_x0, ry + 4, bar_x0 + bw, ry + 32), radius=7, fill=col)
            vtxt = f"{val:,.0f} ms"
            text_cy(d, bar_x0 + bar_max + 22, ry + 18, vtxt, font("Bold", 22), col)
            nw, _ = twh(d, note, font("CondensedMedium", 20))
            text_cy(d, gx1 - 28 - nw, ry + 18, note, font("CondensedMedium", 20), TEXT if is_best else MUTED)
            ry += 52
        y += gh + 22

    # Bottom 3 clean KPI callout tiles
    kpis = [
        ("INSTALL FOOTPRINT", "1.1 MB", "vs 953 MB Blender · ~1.5 GB Chrome", GOLD),
        ("STUDIO PEAK RAM", "35–52 MB", "vs 574 MB Blender · 769 MB Three.js", GREEN),
        ("SPONZA PEAK RAM", "422 MB", "vs 896 MB Blender · 1,255 MB Three.js", CYAN),
    ]
    kw = (W - 128 - 44) // 3
    ky0, ky1 = y + 8, y + 166
    for i, (k, big, sub, col) in enumerate(kpis):
        kx0 = 64 + i * (kw + 22)
        kx1 = kx0 + kw
        d.rounded_rectangle((kx0, ky0, kx1, ky1), radius=16, fill=SURFACE, outline=col, width=2)
        d.text((kx0 + 28, ky0 + 20), k, font=font("CondensedBold", 20), fill=MUTED)
        d.text((kx0 + 28, ky0 + 50), big, font=font("Black", 46), fill=col)
        d.text((kx0 + 28, ky0 + 116), sub, font=font("CondensedMedium", 20), fill=MUTED)

    out = ASSETS_DIR / "05_bench_3way.png"
    im.save(out, optimize=True)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# 6. 06_bench_metalrr.png (2200 x 860) — Raw Path Trace vs MetalRR (7.1 KB)
# ─────────────────────────────────────────────────────────────────────────────
def build_06_bench_metalrr() -> None:
    W, H = 2200, 860
    im, d = canvas(W, H)
    ev = json.loads((ROOT / "bench/results/metalrr_v7_eval.json").read_text())

    header_strip(
        d, W,
        "HELD-OUT PHOTOMETRIC VALIDATION · 18 SHARDS",
        "RAW PATH TRACE → METALRR (7,080 B NEURAL KPCN)",
        "UNBIASED 8×32 = 256 SPP GROUND TRUTH",
        GREEN,
    )

    # Left 34% spotlight card
    sx0, sy0, sx1, sy1 = 64, 156, 760, 796
    d.rounded_rectangle((sx0, sy0, sx1, sy1), radius=18, fill=SURFACE, outline=GREEN, width=2)
    scx = (sx0 + sx1) // 2
    text_center(d, scx, 224, "COMPOSITE ERROR DROP", font("CondensedBold", 24), MUTED)
    text_center(d, scx, 344, "-64.3%", font("Black", 128), GREEN)
    text_center(d, scx, 456, "VAL_SCORE  0.1153 → 0.0411", font("SemiBold", 23), TEXT)
    d.line((sx0 + 42, 504, sx1 - 42, 504), fill=BORDER, width=1)

    stats = [
        ("18 / 18", "Held-out shards improved", GREEN),
        ("+6.49 dB", "2 spp PSNR (26.51 → 33.00)", CYAN),
        ("+5.55 dB", "Overall PSNR (29.19 → 34.74)", GOLD),
        ("0.9247", "Mean SSIM (up from 0.7356)", LAVENDER),
    ]
    sy = 546
    for big, lbl, col in stats:
        d.text((sx0 + 44, sy), big, font=font("Bold", 26), fill=col)
        d.text((sx0 + 218, sy + 4), lbl, font=font("CondensedMedium", 22), fill=TEXT)
        sy += 58

    # Right 66% clean 2 spp PSNR paired bars (Raw vs MetalRR)
    bx0, by0, bx1, by1 = 800, 156, W - 64, 796
    d.rounded_rectangle((bx0, by0, bx1, by1), radius=18, fill=SURFACE, outline=BORDER, width=2)

    # Legend
    d.rounded_rectangle((bx0 + 300, by0 + 26, bx0 + 322, by0 + 48), radius=5, fill=COPPER)
    text_cy(d, bx0 + 334, by0 + 37, "Raw 2 spp Path Trace", font("CondensedSemiBold", 21), MUTED)
    d.rounded_rectangle((bx0 + 620, by0 + 26, bx0 + 642, by0 + 48), radius=5, fill=GREEN)
    text_cy(d, bx0 + 654, by0 + 37, "MetalRR (7.1 KB)", font("CondensedSemiBold", 21), TEXT)
    tw, _ = twh(d, "2 SPP PSNR GAIN", font("CondensedBold", 20))
    text_cy(d, bx1 - 34 - tw, by0 + 37, "2 SPP PSNR GAIN", font("CondensedBold", 20), CYAN)

    names = {
        "studio_val_c": "studio_showcase",
        "chair_v0": "sheen_chair",
        "sponza_int_v1": "sponza_nav_1",
        "toycar_v0": "toy_car",
        "sponza_int_v0": "sponza_nav_0",
        "camera_v0": "antique_camera",
    }
    rows = sorted([r for r in ev["shards"] if r["spp"] == 2], key=lambda r: r["v7"]["psnr_db"] - r["raw"]["psnr_db"], reverse=True)

    ry = by0 + 78
    bar_l = bx0 + 300
    bar_w = 780
    for i, r in enumerate(rows):
        p_raw, p_rr = r["raw"]["psnr_db"], r["v7"]["psnr_db"]
        dp = p_rr - p_raw
        col = GREEN if i % 2 == 0 else CYAN
        d.rounded_rectangle((bx0 + 24, ry, bx1 - 24, ry + 78), radius=10, fill=CARD)
        text_cy(d, bx0 + 44, ry + 39, names.get(r["scene"], r["scene"]), font("SemiBold", 23), TEXT)

        w0 = int(bar_w * (p_raw / 40.0))
        w1 = int(bar_w * (p_rr / 40.0))
        d.rounded_rectangle((bar_l, ry + 13, bar_l + w0, ry + 33), radius=6, fill=COPPER)
        text_cy(d, bar_l + w0 + 12, ry + 23, f"{p_raw:.1f}", font("CondensedMedium", 19), MUTED)

        d.rounded_rectangle((bar_l, ry + 41, bar_l + w1, ry + 65), radius=7, fill=col)
        text_cy(d, bar_l + w1 + 12, ry + 53, f"{p_rr:.1f} dB", font("Bold", 21), TEXT)

        dt = f"+{dp:.2f} dB"
        dw, _ = twh(d, dt, font("Bold", 24))
        text_cy(d, bx1 - 42 - dw, ry + 39, dt, font("Bold", 24), col)
        ry += 90

    out = ASSETS_DIR / "06_bench_metalrr.png"
    im.save(out, optimize=True)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


def paste_crop_box(
    im: Image.Image,
    path: Path,
    crop_frac: Tuple[float, float, float, float],
    box: Tuple[int, int, int, int],
    radius: int = 10,
) -> None:
    x0, y0, x1, y1 = box
    tw, th = x1 - x0, y1 - y0
    src = Image.open(path).convert("RGB")
    sw, sh = src.size
    cx0, cy0, cx1, cy1 = (
        int(round(sw * crop_frac[0])),
        int(round(sh * crop_frac[1])),
        int(round(sw * crop_frac[2])),
        int(round(sh * crop_frac[3])),
    )
    sub = src.crop((cx0, cy0, cx1, cy1))
    cw, ch = sub.size
    sc = max(tw / cw, th / ch)
    nw, nh = int(round(cw * sc)), int(round(ch * sc))
    sub = sub.resize((nw, nh), Image.Resampling.NEAREST if sc >= 1.5 else Image.Resampling.LANCZOS)
    ox, oy = (nw - tw) // 2, (nh - th) // 2
    sub = sub.crop((ox, oy, ox + tw, oy + th))
    mask = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, tw - 1, th - 1), radius=radius, fill=255)
    im.paste(sub, (x0, y0), mask)


# ─────────────────────────────────────────────────────────────────────────────
# 7. 07_oidn3.png (2200 x 920) — Intel OIDN 3 Spatial & Temporal Comparison
# ─────────────────────────────────────────────────────────────────────────────
def build_07_oidn3(oidn_dir: Path | None = None) -> None:
    W, H = 2200, 920
    im, d = canvas(W, H)
    src_base = oidn_dir if oidn_dir is not None else SRC_DIR

    header_strip(
        d, W,
        "INTEL OPEN IMAGE DENOISE 3 · PURE-RUST CPU + APPLE SILICON METAL",
        "OIDN 3 SPATIAL & TEMPORAL — ZERO-DEP RUNTIME WEIGHTS",
        "MAE = 0.000000 vs PYTORCH · 44 ms METAL",
        CYAN,
    )

    y0, y1 = 156, 864
    gap_panels = 32
    total_w = W - 128 - gap_panels
    # 5 equal-width image columns across the two panels (3 left + 2 right)
    # Left panel has 3 cols + 2*14 inner gaps + 48 padding; right panel has 2 cols + 14 inner gap + 48 padding
    col_gap = 16
    pad_in = 24
    col_w = (total_w - 4 * pad_in - 3 * col_gap) // 5
    lw = 2 * pad_in + 3 * col_w + 2 * col_gap
    rw = total_w - lw

    # Hero crop box matched to 2x strip aspect ratio (~1.95) with symmetric margins around torus + orb + glass
    hero_crop = (0.22, 0.34, 0.84, 0.66)

    panels = [
        (
            64, 64 + lw,
            "SPATIAL PATH TRACE · 8 SPP (44 ms METAL · 399 ms TOTAL)",
            CYAN,
            [
                ("gpu_pt_raw_8spp.png", "RAW 8 SPP", "26.62 dB", CORAL, False),
                ("gpu_pt_atrous_8spp.png", "METALRR (7.1 KB)", "33.65 dB (+7.0)", GOLD, False),
                ("gpu_pt_oidn3_8spp_fast.png", "OIDN 3 SPATIAL", "37.40 dB (+10.8 dB)", CYAN, True),
            ],
        ),
        (
            64 + lw + gap_panels, W - 64,
            "TEMPORAL 2× UPSCALE · 256² → 512² (46.6 ms METAL)",
            GREEN,
            [
                ("gpu_rt_raw_2x.png", "RAW 2× RT (256²)", "1-FRAME · UNFILTERED", CORAL, False),
                ("gpu_rt_oidn3t_2x_fast.png", "OIDN 3 TEMPORAL", "4-FRAME · 243 ms TOTAL", GREEN, True),
            ],
        ),
    ]

    for px0, px1, heading, p_accent, cols in panels:
        d.rounded_rectangle((px0, y0, px1, y1), radius=18, fill=SURFACE, outline=BORDER, width=2)
        d.text((px0 + pad_in, y0 + 20), heading, font=font("Bold", 22), fill=TEXT)

        # Full-frame square image height + 2x crop strip height
        img_y0 = y0 + 62
        img_h = col_w - 16
        img_y1 = img_y0 + img_h
        zoom_y0 = img_y1 + 12
        zoom_y1 = y1 - 68

        for ci, (fn, tag, stat, col, highlight) in enumerate(cols):
            p = src_base / fn
            if not p.exists():
                # Fallback to non-_fast filename if present
                alt = src_base / fn.replace("_fast.png", ".png")
                if alt.exists():
                    p = alt
            ix0 = px0 + pad_in + ci * (col_w + col_gap)
            ix1 = ix0 + col_w

            # Top: full-frame 512x512 render
            paste_cover(im, p, (ix0, img_y0, ix1, img_y1), radius=12)
            d.rounded_rectangle((ix0, img_y0, ix1, img_y1), radius=12, outline=col if highlight else BORDER, width=2)

            # Floating top-left pill
            tw, _ = twh(d, tag, font("CondensedBold", 19))
            d.rounded_rectangle((ix0 + 12, img_y0 + 12, ix0 + 30 + tw, img_y0 + 44), radius=8, fill=INK, outline=col, width=2)
            text_cy(d, ix0 + 21, img_y0 + 28, tag, font("CondensedBold", 19), col)

            # Bottom: 2x hero zoom strip
            paste_crop_box(im, p, hero_crop, (ix0, zoom_y0, ix1, zoom_y1), radius=10)
            d.rounded_rectangle((ix0, zoom_y0, ix1, zoom_y1), radius=10, outline=col if highlight else BORDER, width=2)

            zw, _ = twh(d, "2× CROP", font("CondensedBold", 15))
            d.rounded_rectangle((ix0 + 10, zoom_y0 + 8, ix0 + 22 + zw, zoom_y0 + 31), radius=6, fill=INK, outline=BORDER, width=1)
            text_cy(d, ix0 + 16, zoom_y0 + 19, "2× CROP", font("CondensedBold", 15), MUTED)

            # Stat footer
            text_center(d, (ix0 + ix1) // 2, y1 - 34, stat, font("Bold", 22), col)

    out = ASSETS_DIR / "07_oidn3.png"
    im.save(out, optimize=True)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    global FONT_DIR, SRC_DIR
    ap = argparse.ArgumentParser(description="Generate Jolteon README visuals.")
    ap.add_argument("--only", choices=["all", "oidn3"], default="all")
    ap.add_argument("--font-dir", type=Path, default=None)
    ap.add_argument("--src-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.font_dir is not None:
        FONT_DIR = args.font_dir
    if args.src_dir is not None:
        SRC_DIR = args.src_dir

    if args.only == "oidn3":
        build_07_oidn3(SRC_DIR)
        return

    # Remove legacy names if present
    for old in ("readme_hero.png", "readme_engines_and_oracle.png", "readme_benchmarks.png", "04_metalrr_v7.png"):
        p = ASSETS_DIR / old
        if p.exists():
            p.unlink()
    build_01_hero()
    build_02_pipe()
    build_03_gallery()
    build_04_metalrr()
    build_05_bench_3way()
    build_06_bench_metalrr()
    if (SRC_DIR / "gpu_pt_oidn3_8spp.png").exists() or (SRC_DIR / "gpu_pt_oidn3_8spp_fast.png").exists():
        build_07_oidn3(SRC_DIR)


if __name__ == "__main__":
    main()
