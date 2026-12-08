"""Benchmark the isolated CPU renderer with Radiant's WebGPU three-bounce predictions."""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENES = (
    "cornell",
    "base_color",
    "camera_depth_of_field",
    "camera_polygonal_bokeh",
    "dispersion",
    "tex_voronoi",
    "bmw27_cpu",
    "cube_diorama",
    "classroom",
    "cozy_kitchen",
)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run(args, directory, log, env=None):
    start = time.perf_counter()
    with (directory / log).open("w") as output:
        subprocess.run(
            args,
            cwd=directory,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return time.perf_counter() - start


def rgb(path):
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
        gray = Image.new("RGBA", image.size, (74, 77, 80, 255))
        return np.asarray(
            Image.alpha_composite(gray, rgba).convert("RGB"), dtype=np.float64
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/radiant")
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("scenes", nargs="*")
    options = parser.parse_args()
    base = options.output.resolve()
    cli = base / "build/target/release/jolteon"
    for name in options.scenes or SCENES:
        if name not in SCENES:
            raise ValueError(name)
        directory = base / name
        with Image.open(directory / "reference.png") as ref:
            w, h = ref.size
        args = [
            cli,
            "render",
            directory / "scene.glb",
            "--backend",
            "cpu",
            "--mode",
            "pt",
            "--res",
            f"{w}x{h}",
            "--no-strict",
            "--seed",
            "173",
            "--denoise",
            "off",
        ]
        env = os.environ.copy()
        env.pop("JOLTEON_PROBE_MODE", None)
        env["JOLTEON_PROBE_DIR"] = str(directory)
        run(
            [*args, "--spp", "1", "--out", directory / "export.png"],
            directory,
            "tokens.log",
            dict(env, JOLTEON_PROBE_MODE="export"),
        )
        if options.prepare_only:
            continue
        infer_wall = run(
            ["node", HERE / "infer_gpu.mjs", options.upstream.resolve(), directory],
            directory,
            "infer.log",
        )
        modes = ("path", "direct", "radiant")
        timings = {mode: [] for mode in modes}
        walls = {mode: [] for mode in modes}
        for trial in range(options.trials):
            # Rotate the first renderer so startup/thermal drift is shared across modes.
            for mode in modes[trial % 3 :] + modes[: trial % 3]:
                log = f"{mode}-{trial}.log"
                walls[mode].append(
                    run(
                        [*args, "--spp", "16", "--out", directory / f"{mode}.png"],
                        directory,
                        log,
                        env if mode == "path" else dict(env, JOLTEON_PROBE_MODE=mode),
                    )
                )
                message = (directory / log).read_text()
                timing = re.search(r"\[([\d.]+)ms cpu:pt 16spp\]", message)
                if not timing or "nan=0" not in message:
                    raise ValueError(f"Unexpected render output in {directory / log}")
                timings[mode].append(float(timing[1]))
        reference = rgb(directory / "reference.png")
        result = {
            "size": [w, h],
            "spp_cap": 16,
            "seed": 173,
            "cycles_spp": 128,
            "cycles_seed": 4153,
            "gpu": json.loads((directory / "gpu.json").read_text()),
            "gpu_harness_wall_s": infer_wall,
            "probe": (directory / "tokens.log")
            .read_text()
            .split("probe tokens=")[-1]
            .splitlines()[0],
            "sha256": {
                key: digest(directory / key)
                for key in ("scene.glb", "reference.png", "tokens.f32", "sh.f32")
            },
            "modes": {},
        }
        for mode in modes:
            delta = rgb(directory / f"{mode}.png") - reference
            result["modes"][mode] = {
                "mae": float(np.abs(delta).mean()),
                "psnr_db": float(10 * np.log10(255**2 / np.mean(delta**2))),
                "render_ms": timings[mode],
                "median_ms": statistics.median(timings[mode]),
                "cli_wall_s": walls[mode],
                "sha256": digest(directory / f"{mode}.png"),
            }
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            name,
            [
                (m, round(x["mae"], 2), x["median_ms"])
                for m, x in result["modes"].items()
            ],
            "GPU",
            round(result["gpu"]["timings"]["gpuMs"]["median"], 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
