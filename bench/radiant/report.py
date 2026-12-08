"""Validate saved renders and assemble the result table and side-by-side images."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from run import ROOT, SCENES, digest, rgb

NAMES = (
    "Cornell Box",
    "Base color",
    "Depth of field",
    "Polygonal bokeh",
    "Dispersion",
    "Voronoi",
    "BMW27",
    "Cube Diorama",
    "Classroom",
    "Cozy Kitchen",
)
COLUMNS = [
    ("reference", "Cycles reference"),
    ("direct", "Diffuse bounce off"),
    ("radiant", "Jolteon + Radiant"),
    ("path", "Jolteon path tracing"),
]


def font(size):
    for face in ("Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def sheet(base, rows, target, cell_width):
    padding, label_height = 12, 44
    width = 2 * padding + 4 * cell_width + 3 * padding
    row_heights = [round(cell_width * s["size"][1] / s["size"][0]) for _, _, s in rows]
    canvas = Image.new(
        "RGB",
        (width, 40 + sum(n + label_height + padding for n in row_heights)),
        "#fafafa",
    )
    draw = ImageDraw.Draw(canvas)
    for col, (_, title) in enumerate(COLUMNS):
        draw.text(
            (padding + col * (cell_width + padding), 13),
            title,
            font=font(17),
            fill="#24272b",
        )
    top = 40
    for (scene, label, result), height in zip(rows, row_heights):
        gpu_ms = result["gpu"]["timings"]["gpuMs"]["median"]
        draw.text((padding, top + 10), label, font=font(20), fill="#17191c")
        for col, (mode, _) in enumerate(COLUMNS):
            x = padding + col * (cell_width + padding)
            if mode != "reference":
                metric = result["modes"][mode]["mae"]
                draw.text(
                    (x, top + 14), f"MAE {metric:.2f}", font=font(15), fill="#51575e"
                )
                if mode == "radiant":
                    draw.text(
                        (x + 95, top + 14),
                        f"GI {gpu_ms:.2f} ms",
                        font=font(15),
                        fill="#51575e",
                    )
            pixels = rgb(base / scene / (mode + ".png")).astype(np.uint8)
            frame = Image.fromarray(pixels).resize(
                (cell_width, height), Image.Resampling.LANCZOS
            )
            canvas.paste(frame, (x, top + label_height))
        top += label_height + height + padding
    canvas.save(target, lossless=True, method=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/radiant")
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    base = args.output.resolve()
    results = ROOT / "bench/results"
    rows = []
    sources = json.loads((ROOT / "out/blend-web-test/manifest.json").read_text())[
        "scenes"
    ]
    for scene, label in zip(SCENES, NAMES):
        d = base / scene
        result = json.loads((d / "result.json").read_text())
        assert result["gpu"]["timings"]["gpuMs"]["n"] == 15
        for filename, sha in result["sha256"].items():
            assert digest(d / filename) == sha
        direct_rgb = rgb(d / "direct.png")
        reference = rgb(d / "reference.png")
        for mode, data in result["modes"].items():
            pixels = rgb(d / (mode + ".png"))
            assert digest(d / (mode + ".png")) == data["sha256"]
            assert np.isclose(np.abs(pixels - reference).mean(), data["mae"])
            data["strict"] = [
                next(
                    line.split("strict=")[-1]
                    for line in log.read_text().splitlines()
                    if "strict=" in line
                )
                for log in sorted(d.glob(f"{mode}-*.log"))
            ]
        result["source"] = {k: sources[scene][k] for k in ("download", "sha256")}
        result["radiant_changed_pixels_pct_vs_direct"] = 100 * np.mean(
            np.any(rgb(d / "radiant.png") != direct_rgb, axis=2)
        )
        rows.append((scene, label, result))
    # Guard against a disabled integrator on the canonical diffuse scene.
    cornell = rows[0][2]
    assert cornell["radiant_changed_pixels_pct_vs_direct"] > 1
    jolt = subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
    ).strip()
    rev = subprocess.check_output(
        ["git", "-C", args.upstream, "rev-parse", "HEAD"], text=True
    ).strip()
    metadata = {
        "jolteon_base": jolt,
        "jolteon_source": "working tree snapshot with benchmark patch",
        "binary_sha256": digest(base / "build/target/release/jolteon"),
        "radiant_commit": rev,
        "rdg8_sha256": digest(args.upstream / "artifacts/radiant_gi_q8.bin"),
        "method": "Three-bounce WebGPU RDG8 diffuse lookup in the CPU path tracer. MAE in display RGB 0–255, alpha over RGB (74,77,80).",
        "scenes": {scene: data for scene, _, data in rows},
    }
    (results / "radiant_jolteon.json").write_text(json.dumps(metadata, indent=2) + "\n")
    sheet(base, rows[:1], results / "radiant_cornell.webp", 320)
    sheet(base, rows, results / "radiant_ten_scenes.webp", 256)
    print(
        "| Scene | Bounce off | Radiant | Path | GPU update ms | Radiant frame ms | Path frame ms |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for _, label, r in rows:
        mode = r["modes"]
        mae = " | ".join(f"{mode[m]['mae']:.2f}" for m in ("direct", "radiant", "path"))
        print(
            f"| {label} | {mae} | {r['gpu']['timings']['gpuMs']['median']:.2f} | {mode['radiant']['median_ms']:.0f} | {mode['path']['median_ms']:.0f} |"
        )


if __name__ == "__main__":
    main()
