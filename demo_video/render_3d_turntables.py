#!/usr/bin/env python3
"""Render smooth 48-frame live Metal 3 3D turntable/glide sequences for Jolteon's 60s showcase."""

import concurrent.futures
import math
import subprocess
import tempfile
import time
from pathlib import Path
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
JOLTEON = REPO / "target" / "release" / "jolteon"
ASSETS = REPO / "bench" / "cc0_assets"
FRAMES_ROOT = Path(__file__).resolve().parent / "frames_3d"

N_STUDIO = 120
N_TOYCAR = 120
N_SPONZA = 96

STUDIO_TEMPLATE = """\
stage = studio_cyclorama(size=48, color=(0.14, 0.15, 0.18), rough=0.82)

steel_torus = torus(0.55, 0.18, z0=0.02)
  | move(-0.75, 0.0, 0.0)
  | rot(28, 0, 15)
  | place(z=0.0)
  | mat("brushed_steel", base=(0.72, 0.76, 0.82), metallic=0.96, rough=0.20, aniso=0.6)

paint_orb = sphere(0.45, z0=0.0)
  | move(0.35, -0.15, 0.0)
  | mat("car_paint", base=(0.62, 0.06, 0.08), metallic=0.35, rough=0.26, coat=1.0, coat_rough=0.03)

glass_cyl = cyl(0.28, 0.85, z0=0.0)
  | move(1.15, 0.25, 0.0)
  | mat("glass", trans=1.0, ior=1.52, rough=0.02, trans_color=(0.90, 0.98, 0.96))

rig = env("studio_3point", ev=0.0, rot=25)
  + area_light("key", size=(2.6, 1.6), ev=4.0, temp=5500) | aim(paint_orb, az=38, el=42, dist=5.0)
  + area_light("rim", size=(1.2, 3.0), ev=3.4, temp=7600) | aim(paint_orb, az=-138, el=26, dist=4.6)

cam = camera(fov=36) | frame(fill=0.82, az={az:.3f}, el={el:.3f})
render(engine="pt", res=(768, 576), spp=12, tone="agx", denoise="atrous", bloom=0.03, strict=false)
"""

SPONZA_TEMPLATE = """\
sponza = import("{sponza_glb}")
rig = env("clear_day_sky", ev=0.5, sun_el=72, sun_az={sun_az:.3f})
  + sun_light("sun", az={sun_az:.3f}, el=72, power=14.0, temp=5400, angle=1.5)
cam = camera(fov=55, pos=({px:.3f}, {py:.3f}, {pz:.3f}), target=(4.5, 0.0, 2.6))
render(engine="pt", res=(768, 460), spp=8, tone="agx", denoise="atrous", strict=false)
"""


def save_jpg(png_path: Path, jpg_path: Path):
    im = Image.open(png_path).convert("RGB")
    im.save(jpg_path, format="JPEG", quality=93, optimize=True)
    png_path.unlink(missing_ok=True)


def render_studio_frame(i: int):
    out_dir = FRAMES_ROOT / "studio_orbit"
    jpg = out_dir / f"frame_{i:04d}.jpg"
    if jpg.exists():
        return
    u = i / max(1, N_STUDIO - 1)
    az = 12.0 + 24.0 * u
    el = 17.0 + 4.0 * math.sin(u * math.pi)
    with tempfile.TemporaryDirectory() as td:
        jolt = Path(td) / "s.jolt"
        png = Path(td) / "out.png"
        jolt.write_text(STUDIO_TEMPLATE.format(az=az, el=el))
        subprocess.run(
            [str(JOLTEON), "eval", str(jolt), "--backend", "gpu", "--no-strict", "--out", str(png)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        save_jpg(png, jpg)


def render_toycar_frame(i: int):
    out_dir = FRAMES_ROOT / "toycar_orbit"
    jpg = out_dir / f"frame_{i:04d}.jpg"
    if jpg.exists():
        return
    u = i / max(1, N_TOYCAR - 1)
    az = 10.0 + 52.0 * u
    el = 19.0 + 3.5 * math.sin(u * math.pi)
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "out.png"
        subprocess.run(
            [
                str(JOLTEON), "render", str(ASSETS / "ToyCar.glb"),
                "--mode", "pt", "--backend", "gpu", "--res", "768x460",
                "--spp", "12", "--tone", "agx", "--denoise", "atrous",
                "--env", "product_dark_rim", "--az", f"{az:.3f}", "--el", f"{el:.3f}",
                "--fill", "0.92", "--no-strict", "--out", str(png),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        save_jpg(png, jpg)


def render_sponza_frame(i: int):
    out_dir = FRAMES_ROOT / "sponza_glide"
    jpg = out_dir / f"frame_{i:04d}.jpg"
    if jpg.exists():
        return
    u = i / max(1, N_SPONZA - 1)
    px = -9.2 + 1.8 * u
    py = -0.15 + 0.30 * u
    pz = 2.15 + 0.14 * math.sin(u * math.pi)
    sun_az = 19.0 + 6.0 * u
    with tempfile.TemporaryDirectory() as td:
        jolt = Path(td) / "s.jolt"
        png = Path(td) / "out.png"
        jolt.write_text(SPONZA_TEMPLATE.format(sponza_glb=str(ASSETS / "Sponza.glb"), px=px, py=py, pz=pz, sun_az=sun_az))
        subprocess.run(
            [str(JOLTEON), "eval", str(jolt), "--backend", "gpu", "--no-strict", "--out", str(png)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        save_jpg(png, jpg)


def run_seq(name: str, fn, workers: int, n_frames: int):
    (FRAMES_ROOT / name).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, i) for i in range(n_frames)]
        for f in concurrent.futures.as_completed(futs):
            f.result()
    print(f"  [OK] {name:14s} {n_frames} frames in {time.time() - t0:.1f}s", flush=True)


def main():
    print("Rendering high-density live Metal 3 sequences (120 / 120 / 96)...", flush=True)
    run_seq("studio_orbit", render_studio_frame, workers=4, n_frames=N_STUDIO)
    run_seq("toycar_orbit", render_toycar_frame, workers=4, n_frames=N_TOYCAR)
    run_seq("sponza_glide", render_sponza_frame, workers=1, n_frames=N_SPONZA)
    print("ALL_3D_TURNTABLES_DONE", flush=True)


if __name__ == "__main__":
    main()
