#!/usr/bin/env python3
"""
Compose the final 1080p @ 24fps Jolteon 60-Second White-Cyclorama Showcase MP4!
- Uses locked timeline (`output/jolteon_fun_60s_locked.json`) + mastered Liam audio (`output/jolteon_fun_60s_master.wav`)
- Loads live orbiting Metal 3 3D turntable frames (`frames_3d/{studio_orbit,toycar_orbit,sponza_glide}`)
- 4 parallel Chromium/Playwright workers piping raw RGB24 to libx264 CRF 15 -> faststart AAC 256k MP4
- Outputs `demo_video/output/jolteon_fun_60s_1080p.mp4`
"""
import argparse
import base64
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

import os
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
TUT_ROOT = Path(os.environ.get("TEXELATLAS_TUTORIALS_DIR", str(REPO.parent / "tutorials")))
ARCH_STILLS_DIR = ROOT / "arch_stills"
FRAMES_3D = ROOT / "frames_3d"
OUT_DIR = ROOT / "output"
CHUNKS_DIR = OUT_DIR / "chunks_60s"
HARNESS_HTML = OUT_DIR / "_jolteon_60s_harness.html"
DEFAULT_LOCKED = OUT_DIR / "jolteon_fun_60s_locked.json"
DEFAULT_OUT_MP4 = OUT_DIR / "jolteon_fun_60s_1080p.mp4"

W, H = 1920, 1080
FPS = 60

IMAGE_KEYS = [
    "exeter_hero",
    "pavilion_hero",
    "louvers_hero",
    "optics_hero",
    "exeter_2spp_raw",
    "exeter_2spp_rr",
    "pavilion_2spp_raw",
    "pavilion_2spp_rr",
]

SEQ_NAMES = ["exeter_dolly", "pavilion_dolly", "louvers_dolly", "optics_dolly"]


def encode_img_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def load_schedule(locked_path: Path) -> tuple[list, Path, float]:
    locked = json.loads(locked_path.read_text())
    sched = []
    for s in locked["segments"]:
        sched.append({
            "id": s["seg_id"],
            "start_sec": float(s["start_sec"]),
            "end_sec": float(s["end_sec"]),
            "dur_sec": float(s["duration_sec"]),
        })
    master = Path(locked["master_wav"])
    if not master.is_absolute():
        master = ROOT / master
    return sched, master, float(locked["total_duration_sec"])


def build_harness(schedule: list) -> Path:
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

    images = {k: encode_img_b64(ARCH_STILLS_DIR / f"{k}.png") for k in IMAGE_KEYS}
    seq_urls = {}
    for name in SEQ_NAMES:
        d = FRAMES_3D / name
        if d.exists():
            seq_urls[name] = [f"file://{p.resolve()}" for p in sorted(d.glob("frame_*.jpg"))]
        else:
            seq_urls[name] = []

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
window.JOLTEON_60S_SCHEDULE = {json.dumps(schedule)};
window.IMAGE_DATA = {json.dumps(images)};
window.SEQ_URLS = {json.dumps(seq_urls)};
{prism_js}
{eng_js}

const outCanvas = document.getElementById("out");
const outCtx = outCanvas.getContext("2d");
window.PRISM = new PrismAtlasEngine(window.AESTHETIC_KEY, window.TEXELATLAS_CATALOG);
window.IMAGES = {{}};
window.SEQUENCES = {{}};

const imgPromises = Object.entries(window.IMAGE_DATA).map(([k, src]) => new Promise((res) => {{
  const im = new Image();
  im.onload = () => {{ window.IMAGES[k] = im; res(); }};
  im.onerror = () => res();
  im.src = src;
}}));

const seqPromises = [];
for (const [name, urls] of Object.entries(window.SEQ_URLS)) {{
  window.SEQUENCES[name] = new Array(urls.length);
  urls.forEach((u, idx) => {{
    seqPromises.push(new Promise((res) => {{
      const im = new Image();
      im.onload = () => {{ window.SEQUENCES[name][idx] = im; res(); }};
      im.onerror = () => res();
      im.src = u;
    }}));
  }});
}}

window.ENGINE = new JolteonCyclo60sEngine(window.PRISM, window.JOLTEON_60S_SCHEDULE, window.IMAGES, window.SEQUENCES);
window.READY = false;
Promise.all([
  ...imgPromises,
  ...seqPromises,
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
    HARNESS_HTML.parent.mkdir(parents=True, exist_ok=True)
    HARNESS_HTML.write_text(html)
    return HARNESS_HTML


def render_worker(worker_id: int, f_start: int, f_end: int, chunk_mp4: Path):
    ff = subprocess.Popen([
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "15", "-profile:v", "high", "-level", "4.2",
        "-r", str(FPS), "-vsync", "cfr", "-threads", "2", "-pix_fmt", "yuv420p",
        str(chunk_mp4),
    ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    t0 = time.time()
    n_tot = f_end - f_start
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        page.goto(f"file://{HARNESS_HTML.resolve()}")
        page.wait_for_function("window.READY === true", timeout=60000)

        for idx, fi in enumerate(range(f_start, f_end)):
            t_g = fi / float(FPS)
            page.evaluate(f"window.renderAt({t_g:.6f})")
            jpg_bytes = page.screenshot(type="jpeg", quality=98)
            rgb = np.ascontiguousarray(np.asarray(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"), dtype=np.uint8))
            ff.stdin.write(rgb.tobytes())
            if (idx + 1) % 150 == 0 or (idx + 1) == n_tot:
                el = time.time() - t0
                print(f"  [W{worker_id}] {idx + 1}/{n_tot} ({(idx + 1)/max(0.01, el):.1f} fps)", flush=True)

        browser.close()

    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError(f"Worker {worker_id} ffmpeg failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--locked-json", default=str(DEFAULT_LOCKED))
    parser.add_argument("--out-mp4", default=str(DEFAULT_OUT_MP4))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--worker", type=int, default=-1)
    parser.add_argument("--f-start", type=int, default=0)
    parser.add_argument("--f-end", type=int, default=0)
    parser.add_argument("--chunk-out", default="")
    args = parser.parse_args()

    if args.worker >= 0:
        render_worker(args.worker, args.f_start, args.f_end, Path(args.chunk_out))
        return

    schedule, master_wav, total_dur = load_schedule(Path(args.locked_json))
    build_harness(schedule)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    total_frames = int(round(total_dur * FPS))
    n_w = max(1, args.workers)
    step = int(math.ceil(total_frames / n_w))

    print(f"Rendering Jolteon 60s Showcase ({total_dur:.2f}s, {total_frames} frames @ {FPS}fps, {n_w} workers)...", flush=True)
    t0 = time.time()
    procs, chunk_paths = [], []
    for wi in range(n_w):
        fs = wi * step
        fe = min(total_frames, (wi + 1) * step)
        if fs >= fe:
            continue
        cp = CHUNKS_DIR / f"chunk_{wi:02d}.mp4"
        chunk_paths.append(cp)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker", str(wi), "--f-start", str(fs), "--f-end", str(fe),
            "--chunk-out", str(cp),
        ]
        procs.append(subprocess.Popen(cmd))

    for proc in procs:
        if proc.wait() != 0:
            raise RuntimeError("A render worker failed!")

    concat_txt = CHUNKS_DIR / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{cp.name}'" for cp in chunk_paths) + "\n")

    out_mp4 = Path(args.out_mp4)
    mux_cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-i", str(master_wav),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
        "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(mux_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sz_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"JOLTEON_60S_VIDEO_DONE in {time.time() - t0:.1f}s -> {out_mp4} ({sz_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
