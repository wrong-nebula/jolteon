#!/usr/bin/env python3
"""
Subtle Third & The Seventh OKLab Hue-Helix + Celadon Halation optical finisher.
Self-contained (numpy + Pillow only, zero external asset/path dependencies).

Applies:
  1. Soft celadon-ivory halation bloom on luminous skylight & specular peaks
  2. OKLab luminance-coupled Hue Helix split-toning (warm olive-umber shadows 103 deg
     pivoting smoothly into misty celadon-jade highlights 158 deg) while preserving
     warm architectural timber tones
  3. Gentle physical radial lens vignette V(r) = 1 - alpha*(0.5374*r^2 + 0.1436*r^4)
  4. Subtle 35mm organic film grain (sigma = 0.0024)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def linear_rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.073969566 * b
    # Exact Bjorn Ottosson M1 row 2 sum = 1.0:
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = np.cbrt(np.maximum(0.0, l))
    m_ = np.cbrt(np.maximum(0.0, m))
    s_ = np.cbrt(np.maximum(0.0, s))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_], axis=-1)


def oklab_to_linear_rgb(ok: np.ndarray) -> np.ndarray:
    L, a, b_ = ok[..., 0], ok[..., 1], ok[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b_
    m_ = L - 0.1055613458 * a - 0.0638541728 * b_
    s_ = L - 0.0894841775 * a - 1.2914855480 * b_
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def _fast_bloom(lin: np.ndarray, sigma: float = 11.0) -> np.ndarray:
    luma = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    bright = np.clip(np.maximum(0.0, luma - 0.54)[..., None] * lin, 0.0, 1.0)
    u8 = np.clip(np.round(bright * 255.0), 0, 255).astype(np.uint8)
    blurred = Image.fromarray(u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=sigma))
    return np.asarray(blurred, dtype=np.float32) / 255.0


def grade_frame(
    arr_u8: np.ndarray,
    seed: int = 0,
    vignette_strength: float = 0.38,
    helix_strength: float = 0.58,
    bloom_strength: float = 0.24,
) -> np.ndarray:
    h, w, _ = arr_u8.shape
    srgb = arr_u8.astype(np.float32) / 255.0
    lin = srgb_to_linear(srgb)

    # 1. Soft celadon-ivory halation bloom on luminous skylight peaks
    bloom = _fast_bloom(lin, sigma=max(6.0, w / 95.0))
    lin = np.clip(
        lin + bloom * (bloom_strength * np.array([0.84, 1.04, 0.96], dtype=np.float32)),
        0.0,
        1.25,
    )

    # 2. OKLab chiaroscuro contrast & Luminance-Coupled Hue Helix (103 deg -> 158 deg)
    ok = linear_rgb_to_oklab(np.clip(lin, 0.0, 1.0))
    L, a, b = ok[..., 0], ok[..., 1], ok[..., 2]

    L_shaped = np.clip((L - 0.012) / 0.988, 0.0, 1.0)
    L_shaped = 0.86 * (L_shaped ** 1.05) + 0.14 * (3.0 * L_shaped ** 2 - 2.0 * L_shaped ** 3)
    L_shaped = np.clip(L_shaped, 0.0, 1.0)

    # Gentle whisper-chroma refinement (preserves warm white-oak timber!)
    C = np.hypot(a, b)
    C_safe = np.maximum(C, 1e-6)
    C_new = np.where(C > 1e-5, 0.84 * C / (1.0 + 1.8 * C), 0.0)
    scale_c = np.where(C > 1e-5, C_new / C_safe, 0.0)
    a_g, b_g = a * scale_c, b * scale_c

    sig_L = 1.0 / (1.0 + np.exp(-(L_shaped - 0.545) / 0.065))
    H_rad = np.radians(102.95 + 54.0 * sig_L)
    helix_chroma = 0.0165 * (np.maximum(0.0, np.sin(np.pi * L_shaped)) ** 0.72)
    a_helix = helix_chroma * np.cos(H_rad)
    b_helix = helix_chroma * np.sin(H_rad)

    a_out = 0.78 * a_g + helix_strength * a_helix
    b_out = 0.78 * b_g + helix_strength * b_helix
    lin_out = oklab_to_linear_rgb(np.stack([L_shaped, a_out, b_out], axis=-1))

    # 3. Gentle physical radial lens vignette V(r)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = (yy - (h - 1) * 0.5) / (h * 0.5)
    xn = (xx - (w - 1) * 0.5) / (w * 0.5)
    r2 = (xn ** 2 + yn ** 2) * 0.5
    vig = np.clip(1.0 - vignette_strength * (0.5374 * r2 + 0.1436 * (r2 ** 2)), 0.35, 1.0)
    lin_out *= vig[..., None]

    # 4. Back to sRGB + fine organic 35mm grain
    srgb_out = linear_to_srgb(lin_out)
    rng = np.random.default_rng(seed + 7001)
    grain_mask = 4.0 * srgb_out * (1.0 - srgb_out)
    grain = rng.normal(0.0, 0.0024, size=(h, w, 1)).astype(np.float32) * (0.35 + 0.65 * grain_mask)
    srgb_out = np.clip(srgb_out + grain, 0.0, 1.0)
    return np.clip(np.round(srgb_out * 255.0), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--vignette", type=float, default=0.38)
    args = ap.parse_args()

    inp, out = Path(args.input), Path(args.output)
    if inp.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(Image.open(inp).convert("RGB"), dtype=np.uint8)
        Image.fromarray(grade_frame(arr, seed=0, vignette_strength=args.vignette)).save(out)
    else:
        out.mkdir(parents=True, exist_ok=True)
        for i, fp in enumerate(sorted(inp.glob("*.png"))):
            arr = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
            Image.fromarray(grade_frame(arr, seed=i, vignette_strength=args.vignette)).save(out / fp.name)


if __name__ == "__main__":
    main()
