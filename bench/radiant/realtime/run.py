"""Run the resident Metal frame benchmark using the GLBs and tokens from the ten-scene suite."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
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


def build(base):
    dst = base / "build"
    dst.mkdir(parents=True, exist_ok=False)
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copy2(ROOT / name, dst / name)
    shutil.copytree(ROOT / "crates", dst / "crates")
    subprocess.run(
        ["patch", "-p1", "-i", str(HERE / "metal.patch")], cwd=dst, check=True
    )
    package = dst / "crates/jolteon-gpu"
    # Metal and Vulkan normally share shader inputs. Keep the experiment Metal-only.
    shader = package / "src/shaders.metal"
    shader.rename(shader.with_name("shaders_radiant.metal"))
    shutil.copy2(ROOT / "crates/jolteon-gpu/src/shaders.metal", shader)
    shutil.copy2(HERE / "bounce.metal", package / "src")
    shutil.copy2(HERE / "cornell_rt.rs", package / "examples")
    probe = package / "examples/probe"
    probe.mkdir(exist_ok=True)
    (probe / "mod.rs").write_text(
        (HERE.parent / "radiant_probe.rs").read_text()
        + (HERE / "probe_extension.rs").read_text()
    )
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "-p",
            "jolteon-gpu",
            "--example",
            "cornell_rt",
        ],
        cwd=dst,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "out/radiant-realtime-repeat"
    )
    parser.add_argument("--suite", type=Path, default=ROOT / "out/radiant")
    parser.add_argument("--upstream", type=Path, default=ROOT.parent / "radiant")
    parser.add_argument("scenes", nargs="*")
    opts = parser.parse_args()
    names = opts.scenes or SCENES
    if set(names) - set(SCENES):
        parser.error("Unknown scene")
    base = opts.output.resolve()
    build(base)
    exe = base / "build/target/release/examples/cornell_rt"
    for name in names:
        source = opts.suite.resolve() / name
        dest = base / name
        dest.mkdir()
        shutil.copy2(source / "tokens.f32", dest)
        subprocess.run(
            ["node", HERE.parent / "infer_gpu.mjs", opts.upstream.resolve(), dest],
            check=True,
        )
        with Image.open(source / "reference.png") as ref:
            dims = f"{ref.width}x{ref.height}"
        cmd = [exe, source / "scene.glb"]
        env = os.environ.copy()
        env.pop("JOLTEON_RT_ENDPOINT_CONTROL", None)
        subprocess.run(
            [*cmd, dest, "cornell" if name == "cornell" else "compare", dims],
            env=env,
            check=True,
        )
        if name == "cornell":
            for label in ("zero", "endpoint"):
                control = base / label
                control.mkdir()
                shutil.copy2(dest / "tokens.f32", control)
                buf = (dest / "sh.f32").read_bytes()
                (control / "sh.f32").write_bytes(
                    bytes(len(buf)) if label == "zero" else buf
                )
                if label == "zero":
                    subprocess.run([*cmd, control, "control"], env=env, check=True)
                    assert (dest / "off.png").read_bytes() == (
                        control / "on.png"
                    ).read_bytes()
                else:
                    subprocess.run(
                        [*cmd, control],
                        env=dict(env, JOLTEON_RT_ENDPOINT_CONTROL="1"),
                        check=True,
                    )


if __name__ == "__main__":
    main()
