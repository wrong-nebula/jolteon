"""Report the realtime comparisons and Cornell lighting controls."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from run import ROOT, SCENES

LUMA = np.array([0.2126, 0.7152, 0.0722])
LABELS = (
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


def read_rgb(path):
    with Image.open(path) as img:
        rgba = img.convert("RGBA")
        return np.asarray(
            Image.alpha_composite(
                Image.new("RGBA", img.size, (74, 77, 80, 255)), rgba
            ).convert("RGB"),
            dtype="float64",
        )


def stats(x, reference):
    err = x - reference
    return {
        "mae": np.abs(err).mean(),
        "psnr_db": float(10 * np.log10(255**2 / np.mean(err**2))),
        "display_luma": (x @ LUMA).mean(),
    }


def timing(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    out = {}
    for mode in ("on", "off"):
        records = [r for r in data if (r["gi"] == "true") == (mode == "on")]
        times = [float(r["ms"]) for r in records]
        assert len(times) == 256 and min(times) > 0
        out[mode] = {
            "frames": len(times),
            "median_ms": np.median(times),
            "p95_ms": np.percentile(times, 95),
            "block_medians_ms": [
                np.median([float(r["ms"]) for r in records if r["block"] == b])
                for b in sorted({r["block"] for r in records})
            ],
        }
    return out


def font(size):
    for face in ("Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def picture(rows, path, width):
    gap = 12
    heights = [round(width * row[0][1].shape[0] / row[0][1].shape[1]) for row in rows]
    columns = len(rows[0])
    sheet = Image.new(
        "RGB",
        (columns * (width + gap) + gap, sum(h + 56 for h in heights) + gap),
        "#fafafa",
    )
    draw = ImageDraw.Draw(sheet)
    y = gap
    for row, height in zip(rows, heights):
        for i, (label, pixels, detail) in enumerate(row):
            x = gap + (width + gap) * i
            draw.text((x, y), label, font=font(17), fill="#171b20")
            draw.text((x, y + 22), detail, font=font(13), fill="#43515e")
            sheet.paste(
                Image.fromarray(pixels.astype("uint8")).resize(
                    (width, height), Image.Resampling.LANCZOS
                ),
                (x, y + 43),
            )
        y += height + 56
    sheet.save(path, lossless=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/radiant-realtime")
    parser.add_argument("--suite", type=Path, default=ROOT / "out/radiant")
    args = parser.parse_args()
    base = args.output.resolve()
    suite = args.suite.resolve()
    destination = ROOT / "bench/results"
    report = {
        "method": {
            "radiant_revision": "43784223b520773c5ed17c0d76a6a6abcbb82d37",
            "gpu": "Apple M1 Metal realtime, published RDG8 three-bounce WebGPU weights",
            "frame": "Static camera, scale 1, MetalSR temporal path, 16 warm-up and 64 measured frames per block, eight balanced blocks, seeds and frame indices matched",
            "reference": "128-spp Cycles, authored display settings, RGB composited over (74,77,80)",
        },
        "scenes": {},
    }
    sheet = []
    for name, label in zip(SCENES, LABELS):
        dest = base / name
        ref = read_rgb(suite / name / "reference.png")
        m = timing(dest / "frames.csv")
        m["size"] = [ref.shape[1], ref.shape[0]]
        m["patches"] = (dest / "sh.f32").stat().st_size // 48
        row = [(label, ref, "Cycles reference · 128 samples")]
        for mode in ("off", "on"):
            img = read_rgb(dest / (mode + ".png"))
            m[mode].update(stats(img, ref))
            row.append(
                (
                    "Radiant " + mode,
                    img,
                    f"MAE {m[mode]['mae']:.2f}  ·  {m[mode]['median_ms']:.2f} ms",
                )
            )
        sheet.append(row)
        report["scenes"][name] = m
    dest = base / "cornell"
    reference = read_rgb(suite / "cornell/reference.png")
    cornell = report["cornell_controls"] = {}
    images = {"cycles": reference}
    for key, folder, file in [
        ("off", "cornell", "off"),
        ("on", "cornell", "on"),
        ("traced", "cornell", "traced"),
        ("endpoint_off", "endpoint", "off"),
        ("endpoint_on", "endpoint", "on"),
        ("endpoint_traced", "endpoint", "traced"),
    ]:
        images[key] = read_rgb(base / folder / (file + ".png"))
    for face in ("face", "top"):
        raw = (base / "endpoint" / (face + "-mask.u8")).read_bytes()
        mask = (
            np.asarray(
                Image.frombytes("L", (320, 320), raw).filter(ImageFilter.MinFilter(5))
            )
            > 0
        )
        cornell[face] = {
            key: {
                "mean_display_luma": float((img[mask] @ LUMA).mean()),
                "mae": float(np.abs(img[mask] - reference[mask]).mean()),
            }
            for key, img in images.items()
        }
        cornell[face]["pixels"] = int(mask.sum())
    cornell["source_cosine_range"] = list(
        map(float, (dest / "light-cosines.txt").read_text().split())
    )
    cornell["same_patch_tracing_rays_per_position"] = 65536
    with (dest / "patches.csv").open() as f:
        patches = [
            r
            for r in csv.DictReader(f)
            if r["patch"] == "small_box" and float(r["ny"]) < -0.9
        ]
    cornell["front_patches"] = len(patches)
    cornell["patch_incident_luma"] = {
        k: np.mean([[float(r[k + "_" + c]) for c in "rgb"] for r in patches], axis=0)
        @ LUMA
        for k in ("pred", "traced")
    }
    cornell["endpoint_quality"] = {
        k: stats(v, reference) for k, v in images.items() if k != "cycles"
    }
    cornell["zero_coefficients_match_off"] = bool(
        (dest / "off.png").read_bytes() == (base / "zero/on.png").read_bytes()
    )
    assert cornell["zero_coefficients_match_off"] and len(patches) == 6
    cornell["gpu_update"] = json.loads((dest / "gpu.json").read_text())
    cornell["tokens_sha256"] = hashlib.sha256(
        (dest / "tokens.f32").read_bytes()
    ).hexdigest()
    cornell["sh_sha256"] = hashlib.sha256((dest / "sh.f32").read_bytes()).hexdigest()
    cornell["endpoint_timings"] = timing(base / "endpoint/frames.csv")
    cornell_rows = [
        [
            ("Cycles reference", images["cycles"], "128 samples per pixel"),
            ("Realtime · GI off", images["off"], "Stock shadow rays"),
            ("Realtime · Radiant on", images["on"], "Stock shadow rays"),
        ],
        [
            (
                "Corrected shadow · GI off",
                images["endpoint_off"],
                "Lamp endpoint control",
            ),
            (
                "Corrected shadow · Radiant on",
                images["endpoint_on"],
                "Same Radiant coefficients",
            ),
            (
                "Corrected shadow · traced GI",
                images["endpoint_traced"],
                "Same 192 patches, traced coefficients",
            ),
        ],
    ]
    picture(cornell_rows, destination / "radiant_realtime_cornell.webp", 320)
    picture(sheet, destination / "radiant_realtime_suite.webp", 256)
    (destination / "radiant_realtime.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("| Scene | GI off ms | GI on ms | GI off MAE | GI on MAE |")
    print("|---|---:|---:|---:|---:|")
    for (name, r), label in zip(report["scenes"].items(), LABELS):
        print(
            f"| {label} | {r['off']['median_ms']:.2f} | {r['on']['median_ms']:.2f} | {r['off']['mae']:.2f} | {r['on']['mae']:.2f} |"
        )


if __name__ == "__main__":
    main()
