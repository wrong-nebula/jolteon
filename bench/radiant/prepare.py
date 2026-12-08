"""Build the experimental renderer and prepare the ten Blender inputs from the local suite."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from run import HERE, ROOT, SCENES, digest


def build(directory):
    destination = directory / "build"
    destination.mkdir(exist_ok=False)
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copy2(ROOT / name, destination / name)
    shutil.copytree(ROOT / "crates", destination / "crates")
    subprocess.run(
        ["patch", "-p1", "-i", HERE / "path_cycles.patch"], cwd=destination, check=True
    )
    shutil.copy2(HERE / "radiant_probe.rs", destination / "crates/jolteon-cpu/src")
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "--bin", "jolteon"],
        cwd=destination,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/radiant")
    parser.add_argument(
        "--blender",
        default=os.environ.get(
            "BLENDER_BIN", "/Applications/Blender.app/Contents/MacOS/Blender"
        ),
    )
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--scenes-only", action="store_true")
    parser.add_argument(
        "--bmw-exporter",
        type=Path,
        help="Optional exporter from the earlier ten-scene suite",
    )
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if not args.scenes_only:
        build(dest)
    if args.build_only:
        return
    fixtures = ROOT / "out/blend-web-test"
    specs = json.loads((fixtures / "manifest.json").read_text())["scenes"]
    for name in SCENES:
        spec = specs[name]
        source = (fixtures / spec["path"]).resolve()
        if digest(source) != spec["sha256"]:
            raise ValueError(f"Source hash mismatch for {name}")
        scene = dest / name
        scene.mkdir(exist_ok=True)
        exporter = ROOT / "crates/jolteon-cpu/src/blender_export.py"
        if name == "bmw27_cpu" and args.bmw_exporter:
            exporter = args.bmw_exporter.resolve()
        cmd = [args.blender, "-b", "--factory-startup", "--disable-autoexec", source]
        w, h = spec["scene"]["size"]
        for threads, script, suffix, arguments in [
            (1, exporter, "export", [scene / "scene.glb"]),
            (
                8,
                HERE / "cycles_reference.py",
                "reference",
                [scene / "reference.png", str(w), str(h), "128", "4153"],
            ),
        ]:
            with (scene / f"{suffix}.log").open("w") as log:
                subprocess.run(
                    [
                        *cmd,
                        "-t",
                        str(threads),
                        "--python-exit-code",
                        "1",
                        "--python",
                        script,
                        "--",
                        *arguments,
                    ],
                    cwd=scene,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )


if __name__ == "__main__":
    main()
