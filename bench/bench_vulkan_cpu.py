"""Compare CPU and hardware Vulkan on the same headless host. Run from the repository root."""

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parents[1]
SCENES = {
    "studio": "examples/studio_showcase_pt.jolt",
    "gallery": "examples/scenes/timber_louvers_gallery.jolt",
}
SUMMARY = re.compile(r"\[([\d.]+)ms (cpu|vulkan\([^)]+\)(?:[^:]*)):(\w+)")


def describe(command):
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=15, check=False
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def worker_message(pipe):
    message = bytearray()
    while True:
        byte = pipe.read(1)
        if not byte:
            raise RuntimeError("eval-worker closed its output before replying")
        if byte == b"\0":
            return message.decode("utf-8")
        message.extend(byte)


def render(binary, scene, backend, png, workers, cleanup):
    env = os.environ.copy()
    env.pop("JOLTEON_VULKAN_ALLOW_SOFTWARE", None)
    png.unlink(missing_ok=True)
    start = time.perf_counter()
    ready_ms = None
    if workers is None:
        proc = subprocess.run(
            [
                str(binary),
                "eval",
                str(scene),
                "--no-strict",
                "--backend",
                backend,
                "--out",
                str(png),
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        summary = proc.stdout
    else:
        if backend not in workers:
            worker = cleanup.enter_context(
                subprocess.Popen(
                    [str(binary), "eval-worker", "--no-strict", "--backend", backend],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    env=env,
                )
            )
            workers[backend] = worker
            if worker_message(worker.stdout) != "READY":
                raise RuntimeError("invalid worker startup response")
            ready_ms = round(1000 * (time.perf_counter() - start), 3)
        worker = workers[backend]
        worker.stdin.write(str(scene).encode() + b"\0" + str(png).encode() + b"\0")
        worker.stdin.flush()
        status, _, summary = worker_message(worker.stdout).partition("\n")
        if status != "OK":
            raise RuntimeError(summary)
    wall_ms = 1000 * (time.perf_counter() - start)
    match = SUMMARY.search(summary)
    if not match or not match[2].startswith(backend):
        raise RuntimeError(f"{backend} render failed: {summary}")
    if "nan=0" not in summary or not png.is_file():
        raise RuntimeError(f"invalid output: {summary}")
    sample = {
        "wall_ms": round(wall_ms, 3),
        "render_ms": float(match[1]),
        "backend": match[2],
        "summary": summary.strip(),
        "png_sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
    }
    if ready_ms is not None:
        sample["launch_to_ready_ms"] = ready_ms
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "target/release/jolteon")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--path-spp", type=int, default=8)
    parser.add_argument("--path-only", action="store_true")
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Reuse a separate eval-worker per backend for each case. The warmup includes launch.",
    )
    args = parser.parse_args()
    if min(args.repeats, args.path_spp) < 1:
        parser.error("--repeats and --path-spp must be positive")
    binary = args.bin.resolve()
    result = {
        "process_mode": "worker" if args.worker else "standalone",
        "platform": platform.platform(),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "cpu": describe(["lscpu"]),
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "gpu": describe(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv",
            ]
        ),
        "cpu_quota": Path("/sys/fs/cgroup/cpu.max").read_text().strip()
        if Path("/sys/fs/cgroup/cpu.max").is_file()
        else None,
        "repeats": args.repeats,
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        for name, relative in SCENES.items():
            original = ROOT / relative
            source = original.read_text()
            source = re.sub(
                r'import\("([^"]+)"',
                lambda m, parent=original.parent: (
                    f'import("{(parent / m[1]).as_posix()}"'
                ),
                source,
            )
            modes = [("pt", args.path_spp)]
            if not args.path_only:
                modes.append(("realtime", 1))
            for mode, spp in modes:
                line = (
                    f'render(engine="{mode}", res=(512,512), spp={spp}, bounces=6, taa=1, '
                    'rt_scale=1.0, denoise="off", bloom=0, ev=0, tone="agx", strict=false)'
                )
                scene = temp / f"{name}-{mode}.jolt"
                scene.write_text(re.sub(r"(?m)^render\(.*\)$", line, source))
                backends = ["cpu", "vulkan"]
                case = {
                    "scene": relative,
                    "settings": line,
                    "warmup": {},
                    "samples": {b: [] for b in backends},
                    "median": {},
                }
                with ExitStack() as cleanup:
                    workers = {} if args.worker else None
                    for i in range(args.repeats + 1):
                        for backend in backends if i % 2 == 0 else reversed(backends):
                            sample = render(
                                binary,
                                scene,
                                backend,
                                temp / f"{name}-{mode}-{backend}.png",
                                workers,
                                cleanup,
                            )
                            if i:
                                case["samples"][backend].append(sample)
                            else:
                                case["warmup"][backend] = sample
                            print(
                                name,
                                mode,
                                i,
                                backend,
                                sample["wall_ms"],
                                sample["render_ms"],
                                flush=True,
                            )
                for backend in backends:
                    case["median"][backend] = {
                        k: statistics.median(s[k] for s in case["samples"][backend])
                        for k in ("wall_ms", "render_ms")
                    }
                case["cpu_over_vulkan"] = {
                    k: case["median"]["cpu"][k] / case["median"]["vulkan"][k]
                    for k in ("wall_ms", "render_ms")
                }
                imgs = [
                    Image.open(temp / f"{name}-{mode}-{b}.png").convert("RGB")
                    for b in backends
                ]
                case["mean_abs_rgb_0_1"] = (
                    statistics.mean(ImageStat.Stat(ImageChops.difference(*imgs)).mean)
                    / 255
                )
                result["cases"].append(case)
                args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
