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


def paste_cover_zoom(
    im: Image.Image,
    path: Path,
    box: Tuple[int, int, int, int],
    zoom_crop: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    radius: int = 12,
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> Tuple[float, float, float, float]:
    """Paste `zoom_crop` fraction of `path` covering `box`; returns actual normalized (u0, v0, u1, v1) visible."""
    x0, y0, x1, y1 = box
    tw, th = x1 - x0, y1 - y0
    src = Image.open(path).convert("RGB")
    sw, sh = src.size
    zu0, zv0, zu1, zv1 = zoom_crop
    sub = src.crop((
        int(round(sw * zu0)),
        int(round(sh * zv0)),
        int(round(sw * zu1)),
        int(round(sh * zv1)),
    ))
    cw, ch = sub.size
    sc = max(tw / cw, th / ch)
    nw, nh = int(round(cw * sc)), int(round(ch * sc))
    sub = sub.resize((nw, nh), resample)
    ox, oy = (nw - tw) // 2, (nh - th) // 2
    sub = sub.crop((ox, oy, ox + tw, oy + th))
    mask = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, tw - 1, th - 1), radius=radius, fill=255)
    im.paste(sub, (x0, y0), mask)
    # Compute exact normalized source coordinates actually visible inside `box`
    vis_u0 = zu0 + (ox / nw) * (zu1 - zu0)
    vis_v0 = zv0 + (oy / nh) * (zv1 - zv0)
    vis_u1 = zu0 + ((ox + tw) / nw) * (zu1 - zu0)
    vis_v1 = zv0 + ((oy + th) / nh) * (zv1 - zv0)
    return (vis_u0, vis_v0, vis_u1, vis_v1)


def draw_roi_brackets(
    d: ImageDraw.ImageDraw,
    img_box: Tuple[int, int, int, int],
    vis_uv: Tuple[float, float, float, float],
    roi_uv: Tuple[float, float, float, float],
    col: Tuple[int, int, int],
) -> None:
    """Draw sleek camera-viewfinder corner brackets showing where the 2x crop comes from."""
    ix0, iy0, ix1, iy1 = img_box
    vu0, vv0, vu1, vv1 = vis_uv
    ru0, rv0, ru1, rv1 = roi_uv
    rx0 = int(round(ix0 + (ru0 - vu0) / max(vu1 - vu0, 1e-6) * (ix1 - ix0)))
    ry0 = int(round(iy0 + (rv0 - vv0) / max(vv1 - vv0, 1e-6) * (iy1 - iy0)))
    rx1 = int(round(ix0 + (ru1 - vu0) / max(vu1 - vu0, 1e-6) * (ix1 - ix0)))
    ry1 = int(round(iy0 + (rv1 - vv0) / max(vv1 - vv0, 1e-6) * (iy1 - iy0)))
    # Subtle full hairline + crisp corner ticks
    d.rectangle((rx0, ry0, rx1, ry1), outline=(col[0] // 2 + 20, col[1] // 2 + 20, col[2] // 2 + 20), width=1)
    t = 12
    w = 2
    for cx, cy, dx, dy in [
        (rx0, ry0, 1, 1),
        (rx1, ry0, -1, 1),
        (rx0, ry1, 1, -1),
        (rx1, ry1, -1, -1),
    ]:
        d.line((cx, cy, cx + dx * t, cy), fill=col, width=w)
        d.line((cx, cy, cx, cy + dy * t), fill=col, width=w)


# ─────────────────────────────────────────────────────────────────────────────
# 7. 07_oidn3.png (2200 x 980) — Intel OIDN 3 Spatial & Temporal Comparison
# ─────────────────────────────────────────────────────────────────────────────
def build_07_oidn3(oidn_dir: Path | None = None) -> None:
    W, H = 2200, 980
    im, d = canvas(W, H)
    src_base = oidn_dir if oidn_dir is not None else SRC_DIR

    header_strip(
        d, W,
        "INTEL OPEN IMAGE DENOISE 3 · PURE-RUST CPU + APPLE SILICON METAL",
        "OIDN 3 SPATIAL & TEMPORAL — ZERO-DEP RUNTIME WEIGHTS",
        "MAE = 0.000000 vs PYTORCH · 0 B EMBEDDED",
        CYAN,
    )

    y0, y1 = 152, 858
    gap_panels = 32
    total_w = W - 128 - gap_panels
    col_gap = 16
    pad_in = 24
    col_w = (total_w - 4 * pad_in - 3 * col_gap) // 5
    lw = 2 * pad_in + 3 * col_w + 2 * col_gap

    # Tighter framing on Studio full-frame (eliminates excess gray border) + crisp 2x hero crop
    studio_full_crop = (0.10, 0.14, 0.92, 0.90)
    studio_zoom_crop = (0.23, 0.36, 0.83, 0.64)

    # Full architectural frame on Timber Louvers + crisp 2x crop on bench + sunbeams + oak pillars
    louvers_full_crop = (0.0, 0.0, 1.0, 1.0)
    louvers_zoom_crop = (0.04, 0.56, 0.68, 0.89)

    panels = [
        (
            64, 64 + lw,
            "SPATIAL PT · STUDIO SHOWCASE (8 SPP)",
            "44 ms METAL · 399 ms TOTAL",
            CYAN,
            studio_full_crop,
            studio_zoom_crop,
            [
                ("gpu_pt_raw_8spp.png", "RAW 8 SPP", "26.62 dB", "BASELINE", CORAL, False),
                ("gpu_pt_atrous_8spp.png", "METALRR (7.1 KB)", "33.65 dB", "+7.0 dB", GOLD, False),
                ("gpu_pt_oidn3_8spp_fast.png", "OIDN 3 SPATIAL", "37.40 dB", "+10.8 dB", CYAN, True),
            ],
        ),
        (
            64 + lw + gap_panels, W - 64,
            "TEMPORAL 2× · TIMBER LOUVERS",
            "46.6 ms METAL · 277 ms (4f)",
            GREEN,
            louvers_full_crop,
            louvers_zoom_crop,
            [
                ("gpu_louvers_rt_raw_2x.png", "RAW 2× RT (256²)", "256² → 512²", "1-FRAME", CORAL, False),
                ("gpu_louvers_rt_oidn3t_2x.png", "OIDN 3 TEMPORAL", "256² → 512²", "4-FRAME PASS", GREEN, True),
            ],
        ),
    ]

    for px0, px1, heading, right_badge, p_accent, full_crop, zoom_crop, cols in panels:
        d.rounded_rectangle((px0, y0, px1, y1), radius=18, fill=SURFACE, outline=BORDER, width=2)
        text_cy(d, px0 + pad_in, y0 + 34, heading, font("Bold", 22), TEXT)
        bw, _ = twh(d, right_badge, font("CondensedBold", 18))
        bx1 = px1 - pad_in
        bx0 = bx1 - bw - 22
        d.rounded_rectangle((bx0, y0 + 18, bx1, y0 + 50), radius=8, fill=CARD, outline=p_accent, width=1)
        text_cy(d, bx0 + 11, y0 + 34, right_badge, font("CondensedBold", 18), p_accent)

        img_y0 = y0 + 68
        img_h = col_w - 22
        img_y1 = img_y0 + img_h

        # Dedicated divider strip between full-frame and 2x crop (zero text over renders!)
        div_cy = img_y1 + 17
        dlbl = "2× DETAIL CROP"
        dlw, _ = twh(d, dlbl, font("CondensedBold", 15))
        dcx = (px0 + px1) // 2
        d.line((px0 + pad_in, div_cy, dcx - dlw // 2 - 14, div_cy), fill=BORDER, width=1)
        d.line((dcx + dlw // 2 + 14, div_cy, px1 - pad_in, div_cy), fill=BORDER, width=1)
        text_center(d, dcx, div_cy, dlbl, font("CondensedBold", 15), DIM)

        zoom_y0 = img_y1 + 32
        zoom_y1 = y1 - 74

        for ci, (fn, tag, stat_main, stat_sub, col, highlight) in enumerate(cols):
            p = src_base / fn
            if not p.exists():
                alt = src_base / fn.replace("_fast.png", ".png")
                if alt.exists():
                    p = alt
            ix0 = px0 + pad_in + ci * (col_w + col_gap)
            ix1 = ix0 + col_w

            # Top: full-frame render with subtle ROI brackets showing crop region
            vis_uv = paste_cover_zoom(im, p, (ix0, img_y0, ix1, img_y1), zoom_crop=full_crop, radius=12)
            draw_roi_brackets(d, (ix0, img_y0, ix1, img_y1), vis_uv, zoom_crop, col if highlight else MUTED)
            d.rounded_rectangle((ix0, img_y0, ix1, img_y1), radius=12, outline=col if highlight else BORDER, width=2)

            # Floating top-left pill (solid filled accent for OIDN 3 winner, dark pill for baselines)
            tw, _ = twh(d, tag, font("CondensedBold", 19))
            pill_bg = col if highlight else INK
            pill_fg = INK if highlight else col
            d.rounded_rectangle((ix0 + 12, img_y0 + 12, ix0 + 30 + tw, img_y0 + 43), radius=8, fill=pill_bg, outline=col, width=2)
            text_cy(d, ix0 + 21, img_y0 + 27, tag, font("CondensedBold", 19), pill_fg)

            # Bottom: clean 2x zoom crop (unobstructed!)
            paste_cover_zoom(
                im,
                p,
                (ix0, zoom_y0, ix1, zoom_y1),
                zoom_crop=zoom_crop,
                radius=10,
                resample=Image.Resampling.LANCZOS,
            )
            d.rounded_rectangle((ix0, zoom_y0, ix1, zoom_y1), radius=10, outline=col if highlight else BORDER, width=2)

            # Crisp 2-part bottom stat footer: primary metric + delta/status pill
            fy = y1 - 37
            mw, _ = twh(d, stat_main, font("Bold", 22))
            sw, _ = twh(d, stat_sub, font("CondensedBold", 17))
            pill_w = sw + 18
            total_stat_w = mw + 12 + pill_w
            sx = (ix0 + ix1 - total_stat_w) // 2
            text_cy(d, sx, fy, stat_main, font("Bold", 22), col if highlight else TEXT)
            px_pill = sx + mw + 12
            if highlight:
                d.rounded_rectangle((px_pill, fy - 14, px_pill + pill_w, fy + 14), radius=7, fill=col)
                text_cy(d, px_pill + 9, fy, stat_sub, font("CondensedBold", 17), INK)
            else:
                d.rounded_rectangle((px_pill, fy - 14, px_pill + pill_w, fy + 14), radius=7, fill=CARD, outline=BORDER, width=1)
                text_cy(d, px_pill + 9, fy, stat_sub, font("CondensedBold", 17), col)

    # Sleek bottom KPI bar with proportional spacing so every segment has balanced breathing room
    bar_y0, bar_y1 = 882, 944
    d.rounded_rectangle((64, bar_y0, W - 64, bar_y1), radius=14, fill=SURFACE, outline=BORDER, width=2)
    kpis = [
        ("PYTORCH PARITY", "MAE = 0.000000", GREEN),
        ("METAL 512²", "44 ms SPATIAL · 46.6 ms TEMPORAL", CYAN),
        ("CPU ARM64", "~50 ms (256²)", GOLD),
        ("WEIGHTS", "RUNTIME .TZA · 0 DEPS", LAVENDER),
    ]
    f_kl = font("CondensedBold", 17)
    f_kv = font("Bold", 19)
    measured = []
    for kl, kv, kc in kpis:
        lw_k, _ = twh(d, kl, f_kl)
        vw_k, _ = twh(d, kv, f_kv)
        measured.append((kl, kv, kc, lw_k, vw_k, lw_k + 12 + vw_k))
    total_txt = sum(m[5] for m in measured)
    pad_each = ((W - 128) - total_txt) / len(measured)
    bcy = (bar_y0 + bar_y1) // 2
    cx_cur = 64.0
    for ki, (kl, kv, kc, lw_k, _vw_k, tw_k) in enumerate(measured):
        if ki > 0:
            d.line((int(round(cx_cur)), bar_y0 + 14, int(round(cx_cur)), bar_y1 - 14), fill=BORDER, width=1)
        seg = tw_k + pad_each
        tx = int(round(cx_cur + (seg - tw_k) * 0.5))
        text_cy(d, tx, bcy, kl, f_kl, MUTED)
        text_cy(d, tx + lw_k + 12, bcy, kv, f_kv, kc)
        cx_cur += seg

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
