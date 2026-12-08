#!/usr/bin/env python3
"""Render 6 full-res 1920x1080 draft storyboard stills (+ 2x3 contact sheet) for Jolteon's 60s video."""

import base64
import json
from pathlib import Path
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

import os
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
TUT_ROOT = Path(os.environ.get("TEXELATLAS_TUTORIALS_DIR", str(REPO.parent / "tutorials")))
SRC_DIR = REPO / "out" / "readme_src"
BUILD_HTML = ROOT / "build" / "draft_harness.html"
STILLS_DIR = ROOT / "stills"

W, H = 1920, 1080

# 56.0s total (6 punchy cuts — strictly under 1 minute)
SCHEDULE = [
    {"id": "j60_b01", "label": "Cut 1 · Cold-Start Race",        "start_sec": 0.0,  "end_sec": 9.5,  "dur_sec": 9.5},
    {"id": "j60_b02", "label": "Cut 2 · 6-Line Pipe + Oracle",   "start_sec": 9.5,  "end_sec": 19.0, "dur_sec": 9.5},
    {"id": "j60_b03", "label": "Cut 3 · 311 FPS & Lean Memory",  "start_sec": 19.0, "end_sec": 28.5, "dur_sec": 9.5},
    {"id": "j60_b04", "label": "Cut 4 · 7 KB MetalRR Denoiser",  "start_sec": 28.5, "end_sec": 38.5, "dur_sec": 10.0},
    {"id": "j60_b05", "label": "Cut 5 · Path-Tracing Speedrun",  "start_sec": 38.5, "end_sec": 48.0, "dur_sec": 9.5},
    {"id": "j60_b06", "label": "Cut 6 · Finale & Full Cast",     "start_sec": 48.0, "end_sec": 56.0, "dur_sec": 8.0},
]

# Representative mid-action still timestamps across the 56s timeline
STILL_SHOTS = [
    ("still_01_t02s.png", 1.75,  "0:02 · Cut 1: Live 1× Cold-Start Race (348 ms vs Chrome & Blender)"),
    ("still_02_t12s.png", 11.75, "0:12 · Cut 2: 6 Scene Lines + 9 Strict Checks (95 Tokens)"),
    ("still_03_t21s.png", 20.85, "0:21 · Cut 3: Live Metal Ray Tracing 311/276 FPS & 2.9× Less RAM"),
    ("still_04_t33s.png", 32.72, "0:33 · Cut 4: 7 KB MetalRR Split-Wipe (2 Samples > 8 Raw Avg)"),
    ("still_05_t40s.png", 40.25, "0:40 · Cut 5: Metal GPU vs Cycles CPU Path Tracing + Cast Wave"),
    ("still_06_t49s.png", 49.05, "0:49 · Cut 6: 4-Render Shelf + Full Cast + JOLTEON Wordmark"),
]

IMAGE_KEYS = [
    "studio_hero",
    "sponza_hero",
    "toycar_hero",
    "camera_hero",
    "studio_2spp_raw",
    "studio_2spp_v7",
    "sponza_8spp_raw",
    "sponza_8spp_v7",
]


def encode_img_b64(path: Path) -> str:
    raw = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def build_harness() -> Path:
    key = json.loads((TUT_ROOT / "key/aesthetic_key.json").read_text())
    cat = json.loads((TUT_ROOT / "data/texelatlas_catalog.json").read_text())
    cat.pop("source_repo", None)
    prism_js = (TUT_ROOT / "src/prismatlas_engine.js").read_text()
    eng_js = (ROOT / "jolteon_cyclo_fun_engine.js").read_text()

    font_dir = (TUT_ROOT / "assets/fonts/openmono").resolve()
    font_weights = [
        (400, "OpenMono-Regular.woff2"),
        (500, "OpenMono-Medium.woff2"),
        (600, "OpenMono-SemiBold.woff2"),
        (700, "OpenMono-Bold.woff2"),
        (800, "OpenMono-ExtraBold.woff2"),
        (900, "OpenMono-Black.woff2"),
    ]
    font_css = "\n".join(
        f"@font-face {{ font-family:'OpenMono'; src:url(data:font/woff2;base64,"
        f"{base64.b64encode((font_dir / fn).read_bytes()).decode('ascii')}) format('woff2'); "
        f"font-weight:{w}; font-style:normal; font-display:block; }}"
        for w, fn in font_weights if (font_dir / fn).exists()
    )

    images = {}
    for k in IMAGE_KEYS:
        p = SRC_DIR / f"{k}.png"
        if not p.exists():
            raise FileNotFoundError(f"Missing render asset: {p}")
        images[k] = encode_img_b64(p)

    html = f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"><style>
{font_css}
html, body {{ margin:0; padding:0; overflow:hidden; background:#090b0f; width:{W}px; height:{H}px; font-family:'OpenMono', monospace; }}
canvas {{ display:block; width:{W}px; height:{H}px; background:#090b0f; }}
</style></head>
<body>
<canvas id="out" width="{W}" height="{H}"></canvas>
<script>
window.AESTHETIC_KEY = {json.dumps(key)};
window.TEXELATLAS_CATALOG = {json.dumps(cat)};
window.JOLTEON_60S_SCHEDULE = {json.dumps(SCHEDULE)};
window.IMAGE_DATA = {json.dumps(images)};
{prism_js}
{eng_js}

const outCanvas = document.getElementById("out");
const outCtx = outCanvas.getContext("2d");
window.PRISM = new PrismAtlasEngine(window.AESTHETIC_KEY, window.TEXELATLAS_CATALOG);
window.IMAGES = {{}};
const imgPromises = Object.entries(window.IMAGE_DATA).map(([k, src]) => new Promise((res) => {{
  const im = new Image();
  im.onload = () => {{ window.IMAGES[k] = im; res(); }};
  im.onerror = (e) => {{ console.error("Failed image", k, e); res(); }};
  im.src = src;
}}));
window.ENGINE = new JolteonCyclo60sEngine(window.PRISM, window.JOLTEON_60S_SCHEDULE, window.IMAGES);
window.READY = false;
Promise.all([
  ...imgPromises,
  document.fonts.load("500 24px OpenMono"),
  document.fonts.load("600 24px OpenMono"),
  document.fonts.load("700 24px OpenMono"),
  document.fonts.load("800 32px OpenMono"),
  document.fonts.load("900 114px OpenMono"),
  document.fonts.ready,
]).then(() => {{ window.READY = true; }});

window.renderAt = function(tGlobal) {{
  outCtx.setTransform(1, 0, 0, 1, 0, 0);
  outCtx.clearRect(0, 0, {W}, {H});
  window.ENGINE.renderFrame(outCtx, {W}, {H}, tGlobal);
  return true;
}};
</script>
</body>
</html>
"""
    BUILD_HTML.parent.mkdir(parents=True, exist_ok=True)
    BUILD_HTML.write_text(html)
    return BUILD_HTML


def make_contact_sheet(paths: list[Path], out_path: Path):
    tw, th = 960, 540
    pad = 24
    cols, rows = 2, 3
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (242, 245, 250))
    draw = ImageDraw.Draw(sheet)
    for idx, p in enumerate(paths):
        im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (th + pad)
        sheet.paste(im, (x, y))
        draw.rectangle([x - 1, y - 1, x + tw, y + th], outline=(205, 214, 228), width=2)
    sheet.save(out_path, optimize=True)


def main():
    harness = build_harness()
    STILLS_DIR.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on("console", lambda msg: errors.append(f"[{msg.type}] {msg.text}") if msg.type == "error" else None)
        page.goto(f"file://{harness.resolve()}")
        page.wait_for_function("window.READY === true", timeout=20000)

        for fname, t_sec, desc in STILL_SHOTS:
            page.evaluate(f"window.renderAt({t_sec:.4f})")
            out_file = STILLS_DIR / fname
            page.screenshot(path=str(out_file), type="png")
            rendered.append(out_file)
            print(f"  [OK] {out_file.name:20s} @ t={t_sec:5.2f}s  ({desc})")

        browser.close()

    if errors:
        print("PAGE ERRORS:", errors)
        raise SystemExit(1)

    sheet_path = STILLS_DIR / "storyboard_sheet.png"
    make_contact_sheet(rendered, sheet_path)
    print(f"  [OK] {sheet_path.name} ({sheet_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
