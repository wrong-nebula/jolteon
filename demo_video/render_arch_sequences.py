#!/usr/bin/env python3
"""
Render dense glacial Third-&-The-Seventh slider-dolly sequences & 2spp MetalRR split-wipe pairs
on live Metal 3 for Jolteon's 60 fps Carbon-Obsidian showcase video.

Outputs:
  demo_video/frames_3d/exeter_dolly/frame_0000.jpg .. frame_0059.jpg
  demo_video/frames_3d/pavilion_dolly/frame_0000.jpg .. frame_0059.jpg
  demo_video/frames_3d/louvers_dolly/frame_0000.jpg .. frame_0059.jpg
  demo_video/frames_3d/optics_dolly/frame_0000.jpg .. frame_0059.jpg
  demo_video/arch_stills/{exeter,pavilion}_2spp_{raw,rr}.png
  demo_video/arch_stills/{exeter,pavilion,louvers,optics}_hero.png
"""

from __future__ import annotations

import concurrent.futures
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
JOLTEON = REPO / "target" / "release" / "jolteon"
SCENES = REPO / "examples" / "scenes"
FRAMES_ROOT = ROOT / "frames_3d"
STILLS_DIR = ROOT / "arch_stills"

sys.path.insert(0, str(ROOT))
from grade_third_seventh import grade_frame

N_FRAMES = 60


def render_jolt_to_jpg(jolt_text: str, out_jpg: Path, seed: int, apply_grade: bool = True, vignette: float = 0.36):
    if out_jpg.exists():
        return
    with tempfile.TemporaryDirectory() as td:
        jolt_path = Path(td) / "shot.jolt"
        png_path = Path(td) / "out.png"
        jolt_path.write_text(jolt_text)
        subprocess.run(
            [str(JOLTEON), "eval", str(jolt_path), "--backend", "gpu", "--no-strict", "--out", str(png_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        arr = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.uint8)
        if apply_grade:
            arr = grade_frame(arr, seed=seed, vignette_strength=vignette)
        Image.fromarray(arr).save(out_jpg, format="JPEG", quality=94, optimize=True)


def render_jolt_to_png(jolt_text: str, out_png: Path):
    if out_png.exists():
        return
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        jolt_path = Path(td) / "shot.jolt"
        jolt_path.write_text(jolt_text)
        subprocess.run(
            [str(JOLTEON), "eval", str(jolt_path), "--backend", "gpu", "--no-strict", "--out", str(out_png)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def render_exeter(i: int):
    u = i / max(1, N_FRAMES - 1)
    # Glacial upward & rightward architectural slider across Louis Kahn's Exeter atrium
    px = -5.55 + 0.72 * u
    py = -5.85 + 0.65 * u
    pz = 1.72 + 0.42 * u
    tx = 1.05 + 0.28 * u
    ty = 5.10 - 0.15 * u
    tz = 9.35 + 0.48 * u
    sun_az = 34.5 + 3.2 * u
    jolt = f"""\
exeter = import("{SCENES / 'exeter_library.glb'}")
rig = env("arch_overcast", ev=0.35, rot=18)
  + sun_light("clerestory_sun", az={sun_az:.3f}, el=54, power=24.0, temp=5350, angle=1.8)
cam = camera(fov=58, pos=({px:.3f}, {py:.3f}, {pz:.3f}), target=({tx:.3f}, {ty:.3f}, {tz:.3f}))
render(engine="pt", res=(960, 540), spp=24, tone="agx", denoise="atrous", ev=0.30, bloom=0.04, strict=false)
"""
    render_jolt_to_jpg(jolt, FRAMES_ROOT / "exeter_dolly" / f"frame_{i:04d}.jpg", seed=i, vignette=0.34)


def render_pavilion(i: int):
    u = i / max(1, N_FRAMES - 1)
    # Glacial forward slider push along the obsidian mirror pool toward the giant concrete oculus
    px = 0.42 - 0.52 * u
    py = -1.05 + 1.55 * u
    pz = 2.36 - 0.10 * u
    tx = -0.05 + 0.10 * u
    ty = 14.8
    tz = 2.68 + 0.16 * u
    sun_az = 33.0 + 3.0 * u
    jolt = f"""\
pavilion = import("{SCENES / 'concrete_water_pavilion.glb'}")
rig = env("arch_overcast", ev=0.55, rot=12)
  + sun_light("slot_sun", az={sun_az:.3f}, el=46, power=24.0, temp=5450, angle=1.4)
cam = camera(fov=40, pos=({px:.3f}, {py:.3f}, {pz:.3f}), target=({tx:.3f}, {ty:.3f}, {tz:.3f}))
render(engine="pt", res=(960, 540), spp=24, tone="agx", denoise="atrous", ev=0.22, bloom=0.04, strict=false)
"""
    render_jolt_to_jpg(jolt, FRAMES_ROOT / "pavilion_dolly" / f"frame_{i:04d}.jpg", seed=100 + i, vignette=0.36)


def render_louvers(i: int):
    u = i / max(1, N_FRAMES - 1)
    # Glacial lateral slider parallel to the smoked-oak louvers as raking sunlight drifts over travertine bench
    px = -3.15 + 0.92 * u
    py = -4.55 + 0.35 * u
    pz = 1.28 + 0.08 * math.sin(u * math.pi)
    tx = 0.85 + 0.32 * u
    ty = 2.40
    tz = 1.24 + 0.05 * u
    sun_az = 149.5 + 5.2 * u
    jolt = f"""\
gallery = import("{SCENES / 'timber_louvers_gallery.glb'}")
rig = env("arch_overcast", ev=0.18, rot=10)
  + sun_light("low_raking_sun", az={sun_az:.3f}, el=24, power=28.0, temp=5150, angle=1.0)
cam = camera(fov=36, pos=({px:.3f}, {py:.3f}, {pz:.3f}), target=({tx:.3f}, {ty:.3f}, {tz:.3f}))
render(engine="pt", res=(960, 540), spp=24, tone="agx", denoise="atrous", ev=0.22, bloom=0.04, strict=false)
"""
    render_jolt_to_jpg(jolt, FRAMES_ROOT / "louvers_dolly" / f"frame_{i:04d}.jpg", seed=200 + i, vignette=0.32)


def render_optics(i: int):
    u = i / max(1, N_FRAMES - 1)
    # Glacial parallax slider past 21 suspended refractive water spheres in front of backlit bronze mullions
    px = -0.52 + 1.04 * u
    py = -2.62 + 0.32 * u
    pz = 1.98 + 0.08 * math.sin(u * math.pi)
    tx = 0.04 * (u - 0.5)
    ty = 3.00
    tz = 2.02
    jolt = f"""\
optics = import("{SCENES / 'refractive_optics_hall.glb'}")
rig = env("arch_overcast", ev=1.45, rot=0)
  + area_light("back_grid", size=(7.2, 5.8), ev=3.2, temp=6100, pos=(0.0, 7.6, 3.4)) | aim((0.0, 2.4, 2.0))
cam = camera(fov=32, pos=({px:.3f}, {py:.3f}, {pz:.3f}), target=({tx:.3f}, {ty:.3f}, {tz:.3f}))
render(engine="pt", res=(960, 540), spp=40, tone="agx", denoise="atrous", ev=-0.12, bloom=0.05, strict=false)
"""
    render_jolt_to_jpg(jolt, FRAMES_ROOT / "optics_dolly" / f"frame_{i:04d}.jpg", seed=300 + i, vignette=0.34)


def render_split_wipe_pairs():
    """Render honest, ungraded RAW 2spp vs MetalRR 2spp (7 KB denoiser) split-wipe pairs on Metal 3."""
    STILLS_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Exeter Library: raw 2spp (denoise="none") vs MetalRR 2spp (denoise="atrous")
    for tag, denoise in [("raw", "none"), ("rr", "atrous")]:
        jolt = f"""\
exeter = import("{SCENES / 'exeter_library.glb'}")
rig = env("arch_overcast", ev=0.35, rot=18)
  + sun_light("clerestory_sun", az=36, el=54, power=24.0, temp=5350, angle=1.8)
cam = camera(fov=58, pos=(-5.3, -5.7, 1.85), target=(1.2, 5.0, 9.6))
render(engine="pt", res=(1280, 720), spp=2, tone="agx", denoise="{denoise}", ev=0.30, bloom=0.04, strict=false)
"""
        render_jolt_to_png(jolt, STILLS_DIR / f"exeter_2spp_{tag}.png")

    # 2. Concrete Water Pavilion: raw 2spp vs MetalRR 2spp
    for tag, denoise in [("raw", "none"), ("rr", "atrous")]:
        jolt = f"""\
pavilion = import("{SCENES / 'concrete_water_pavilion.glb'}")
rig = env("arch_overcast", ev=0.55, rot=12)
  + sun_light("slot_sun", az=34, el=46, power=24.0, temp=5450, angle=1.4)
cam = camera(fov=40, pos=(0.15, -0.6, 2.30), target=(0.0, 14.8, 2.70))
render(engine="pt", res=(1280, 720), spp=2, tone="agx", denoise="{denoise}", ev=0.22, bloom=0.04, strict=false)
"""
        render_jolt_to_png(jolt, STILLS_DIR / f"pavilion_2spp_{tag}.png")

    # Copy high-res graded hero stills for Cut 6 fallback / posters
    graded = REPO / "out" / "arch_preview_graded"
    mapping = {
        "exeter_hero.png": graded / "exeter_library.png",
        "pavilion_hero.png": graded / "concrete_water_pavilion.png",
        "louvers_hero.png": graded / "timber_louvers_gallery.png",
        "optics_hero.png": graded / "refractive_optics_hall.png",
    }
    for dst_name, src in mapping.items():
        if src.exists():
            shutil.copy2(src, STILLS_DIR / dst_name)
    print("  [OK] split-wipe 2spp pairs & hero stills ready", flush=True)


def run_seq(name: str, fn, workers: int = 2):
    (FRAMES_ROOT / name).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, i) for i in range(N_FRAMES)]
        for f in concurrent.futures.as_completed(futs):
            f.result()
            done += 1
            if done % 15 == 0 or done == N_FRAMES:
                print(f"  [{name:14s}] {done}/{N_FRAMES} ({time.time() - t0:.1f}s)", flush=True)


def main():
    print("Rendering 4 Third-&-The-Seventh Metal 3 architectural dolly sequences (60 frames each) + 2spp split-wipes...", flush=True)
    t0 = time.time()
    render_split_wipe_pairs()
    run_seq("exeter_dolly", render_exeter, workers=1)
    run_seq("pavilion_dolly", render_pavilion, workers=1)
    run_seq("louvers_dolly", render_louvers, workers=1)
    run_seq("optics_dolly", render_optics, workers=1)
    print(f"ALL_ARCH_SEQUENCES_DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
