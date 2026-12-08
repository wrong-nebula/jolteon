#!/usr/bin/env python3
"""
Procedural Architectural & Optical Showcase Scene Builder for Jolteon.
Generates 4 self-contained, textured PBR .glb scenes + .jolt lookdev scripts in examples/scenes/:
  1. exeter_library.glb          — Louis Kahn's Phillips Exeter Academy Library Atrium
  2. concrete_water_pavilion.glb — Monumental Concrete Oculus, Cantilever Stair & Mirror Pool
  3. timber_louvers_gallery.glb  — Smoked-Oak Vertical Louvers, Travertine Bench & Birch Courtyard
  4. refractive_optics_hall.glb  — Suspended Refractive Water Spheres & Backlit Mullion Curtain Wall

100% procedural (numpy + PIL + glTF 2.0 binary) — zero external assets or textures required.
"""

from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "examples" / "scenes"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Procedural 512x512 Architectural PBR Texture Generators (Albedo, ORM, Normal)
# ─────────────────────────────────────────────────────────────────────────────

def height_to_normal_png(h: np.ndarray, strength: float = 2.5) -> bytes:
    """Convert 2D float heightfield [0,1] into tangent-space RGB normal map PNG."""
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * strength
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * strength
    nx = -gx
    ny = -gy
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([(nx * inv * 0.5 + 0.5), (ny * inv * 0.5 + 0.5), (nz * inv * 0.5 + 0.5)], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def rgb_to_png(rgb_f: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgb_f * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def value_noise_2d(size: int, freq: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.random((freq, freq), dtype=np.float32)
    y = np.linspace(0, freq, size, endpoint=False, dtype=np.float32)
    x = np.linspace(0, freq, size, endpoint=False, dtype=np.float32)
    yi = np.floor(y).astype(np.int32)
    xi = np.floor(x).astype(np.int32)
    yf = y - yi
    xf = x - xi
    yf = yf * yf * (3.0 - 2.0 * yf)
    xf = xf * xf * (3.0 - 2.0 * xf)
    y0 = yi % freq
    y1 = (yi + 1) % freq
    x0 = xi % freq
    x1 = (xi + 1) % freq
    v00 = grid[np.ix_(y0, x0)]
    v10 = grid[np.ix_(y0, x1)]
    v01 = grid[np.ix_(y1, x0)]
    v11 = grid[np.ix_(y1, x1)]
    top = v00 * (1.0 - xf[None, :]) + v10 * xf[None, :]
    bot = v01 * (1.0 - xf[None, :]) + v11 * xf[None, :]
    return top * (1.0 - yf[:, None]) + bot * yf[:, None]


def fbm_2d(size: int, base_freq: int, octaves: int, seed: int) -> np.ndarray:
    out = np.zeros((size, size), dtype=np.float32)
    amp, norm = 0.5, 0.0
    for o in range(octaves):
        out += amp * value_noise_2d(size, base_freq * (2 ** o), seed + o * 17)
        norm += amp
        amp *= 0.5
    return out / max(norm, 1e-6)


def make_board_formed_concrete_textures(size: int = 512) -> tuple[bytes, bytes, bytes]:
    """Louis Kahn / Tadao Ando board-formed concrete: panel seams, tie-holes, micro-mottle."""
    n_macro = fbm_2d(size, 4, 4, seed=101)
    n_micro = fbm_2d(size, 16, 3, seed=202)
    # Horizontal timber formwork grain imprint
    y_idx = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x_idx = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    board_bands = np.sin(y_idx * 2 * np.pi * 16.0) * 0.5 + 0.5
    wood_imprint = fbm_2d(size, 8, 2, seed=303) * 0.5 + board_bands * 0.15

    # Panel seam grid (2 panels wide x 4 panels high per UV repeat)
    seam = np.zeros((size, size), dtype=np.float32)
    for k in range(2):
        cx = int(k * size / 2)
        seam[:, max(0, cx - 1):min(size, cx + 2)] = 1.0
    for k in range(4):
        cy = int(k * size / 4)
        seam[max(0, cy - 1):min(size, cy + 2), :] = 1.0

    # Recessed formwork tie-hole cones (2 per panel!)
    holes = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for py in range(4):
        cy = (py + 0.5) * (size / 4.0)
        for px in range(4):
            cx = (px + 0.5) * (size / 4.0)
            dist = np.hypot(xx - cx, yy - cy)
            holes = np.maximum(holes, np.clip(1.0 - dist / 4.8, 0.0, 1.0))

    # Subtle olive-warm raw concrete tone (Third & The Seventh #595a4a .. #7c8176)
    base_val = 0.44 + 0.15 * n_macro + 0.06 * n_micro + 0.03 * wood_imprint
    base_val = base_val * (1.0 - 0.34 * seam) * (1.0 - 0.45 * holes)
    # Slight per-panel shade variation
    panel_id = (np.floor(y_idx * 4).astype(np.int32) * 3 + np.floor(x_idx * 2).astype(np.int32))
    panel_shift = ((panel_id * 37) % 11 - 5) * 0.008
    base_val = np.clip(base_val + panel_shift, 0.08, 0.85)

    albedo = np.stack([base_val * 0.99, base_val * 1.00, base_val * 0.93], axis=-1)
    rough = np.clip(0.66 + 0.18 * (1.0 - n_macro) + 0.08 * n_micro + 0.14 * seam, 0.45, 0.94)
    ao = np.clip(1.0 - 0.28 * seam - 0.38 * holes, 0.35, 1.0)
    orm = np.stack([ao, rough, np.zeros_like(rough)], axis=-1)
    height = np.clip(0.55 + 0.12 * n_macro + 0.06 * n_micro - 0.22 * seam - 0.32 * holes, 0.0, 1.0)
    return rgb_to_png(albedo), rgb_to_png(orm), height_to_normal_png(height, strength=1.9)


def make_travertine_textures(size: int = 512) -> tuple[bytes, bytes, bytes]:
    """Honed pitted travertine architectural slabs with subtle veins & tile seams."""
    n1 = fbm_2d(size, 6, 4, seed=401)
    n2 = fbm_2d(size, 24, 3, seed=402)
    y_idx = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    vein = np.sin((y_idx * 10.0 + n1 * 1.8) * np.pi) * 0.5 + 0.5
    pits = np.clip((n2 - 0.72) * 4.5, 0.0, 1.0)

    seam = np.zeros((size, size), dtype=np.float32)
    for k in range(2):
        p = int(k * size / 2)
        seam[:, max(0, p - 1):min(size, p + 1)] = 1.0
        seam[max(0, p - 1):min(size, p + 1), :] = 1.0

    v = 0.62 + 0.11 * vein + 0.07 * n1 - 0.16 * pits - 0.25 * seam
    albedo = np.stack([v * 1.02, v * 1.00, v * 0.91], axis=-1)
    rough = np.clip(0.28 + 0.16 * n1 + 0.38 * pits + 0.25 * seam, 0.18, 0.92)
    orm = np.stack([np.clip(1.0 - 0.25 * seam - 0.2 * pits, 0.4, 1.0), rough, np.zeros_like(rough)], axis=-1)
    height = np.clip(0.6 + 0.08 * vein - 0.28 * pits - 0.30 * seam, 0.0, 1.0)
    return rgb_to_png(albedo), rgb_to_png(orm), height_to_normal_png(height, strength=2.6)


def make_smoked_oak_textures(size: int = 512, dark: bool = False) -> tuple[bytes, bytes, bytes]:
    """Warm white-oak (Louis Kahn Exeter Library) or smoked dark-oak (louvers) timber."""
    n = fbm_2d(size, 4, 4, seed=501 if not dark else 555)
    x_idx = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    y_idx = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    grain = np.sin((x_idx * 42.0 + n * 4.5 + np.sin(y_idx * 6.0) * 0.3) * np.pi) * 0.5 + 0.5
    planks = np.zeros((size, size), dtype=np.float32)
    for k in range(6):
        cx = int(k * size / 6)
        planks[:, max(0, cx - 1):min(size, cx + 1)] = 1.0

    if dark:
        r = 0.09 + 0.05 * grain + 0.03 * n
        g = 0.075 + 0.04 * grain + 0.025 * n
        b = 0.058 + 0.03 * grain + 0.018 * n
        rough = np.clip(0.38 + 0.14 * (1.0 - grain), 0.26, 0.65)
    else:
        # Warm architectural honey-smoked white oak (Exeter Library!)
        r = 0.44 + 0.14 * grain + 0.06 * n
        g = 0.30 + 0.10 * grain + 0.05 * n
        b = 0.16 + 0.06 * grain + 0.03 * n
        rough = np.clip(0.42 + 0.16 * (1.0 - grain), 0.28, 0.72)

    albedo = np.stack([r, g, b], axis=-1) * (1.0 - 0.30 * planks)[..., None]
    orm = np.stack([np.clip(1.0 - 0.3 * planks, 0.5, 1.0), rough, np.zeros_like(rough)], axis=-1)
    height = np.clip(0.55 + 0.14 * grain - 0.25 * planks, 0.0, 1.0)
    return rgb_to_png(albedo), rgb_to_png(orm), height_to_normal_png(height, strength=2.2)


def make_bookshelf_texture(size: int = 512) -> tuple[bytes, bytes, bytes]:
    """Dense academic library book-spine mosaic (muted linen, umber, ochre, slate, forest)."""
    rng = np.random.default_rng(777)
    palette = np.array([
        [0.42, 0.36, 0.27],  # linen tan
        [0.32, 0.22, 0.16],  # leather umber
        [0.24, 0.28, 0.24],  # sage cloth
        [0.48, 0.34, 0.18],  # warm ochre
        [0.19, 0.20, 0.23],  # charcoal slate
        [0.38, 0.19, 0.16],  # muted oxblood
        [0.54, 0.50, 0.41],  # parchment ivory
        [0.26, 0.30, 0.34],  # slate blue
    ], dtype=np.float32)

    albedo = np.full((size, size, 3), [0.06, 0.045, 0.03], dtype=np.float32)
    height = np.full((size, size), 0.15, dtype=np.float32)
    n_shelves = 6
    sh_h = size // n_shelves
    for s in range(n_shelves):
        y0 = s * sh_h
        y1 = min(size, (s + 1) * sh_h)
        # Oak shelf plank at bottom
        albedo[y1 - 8:y1, :, :] = [0.36, 0.25, 0.14]
        height[y1 - 8:y1, :] = 0.88
        x = 2
        while x < size - 6:
            bw = int(rng.integers(7, 19))
            bh = int(rng.integers(int(sh_h * 0.58), int(sh_h * 0.84)))
            col = palette[int(rng.integers(0, len(palette)))] * float(rng.uniform(0.84, 1.14))
            x1 = min(size - 1, x + bw - 1)
            by0 = max(y0 + 3, y1 - 8 - bh)
            albedo[by0:y1 - 8, x:x1, :] = np.clip(col, 0.04, 0.85)
            # Subtle spine gilt band
            if rng.random() < 0.45 and (y1 - 8 - by0) > 20:
                albedo[by0 + 8:by0 + 11, x + 1:x1 - 1, :] = [0.64, 0.54, 0.32]
            height[by0:y1 - 8, x:x1] = float(rng.uniform(0.55, 0.78))
            x += bw + int(rng.integers(1, 3))

    rough = np.full((size, size), 0.76, dtype=np.float32)
    orm = np.stack([np.ones_like(rough), rough, np.zeros_like(rough)], axis=-1)
    return rgb_to_png(albedo), rgb_to_png(orm), height_to_normal_png(height, strength=3.0)


def make_birch_bark_textures(size: int = 256) -> tuple[bytes, bytes, bytes]:
    """Chalky silver-birch paper bark with dark horizontal lenticels and peeling seams."""
    rng = np.random.default_rng(888)
    n1 = fbm_2d(size, 6, 4, seed=801)
    n2 = fbm_2d(size, 24, 2, seed=802)
    base = 0.72 + 0.14 * n1 - 0.06 * n2
    lenticels = np.zeros((size, size), dtype=np.float32)
    for _ in range(180):
        y = int(rng.integers(0, size))
        x = int(rng.integers(0, size))
        w = int(rng.integers(8, 36))
        h = int(rng.integers(1, 3))
        darkness = float(rng.uniform(0.45, 0.85))
        for dy in range(h):
            yy = (y + dy) % size
            for dx in range(w):
                xx = (x + dx) % size
                lenticels[yy, xx] = max(lenticels[yy, xx], darkness)
    val = np.clip(base * (1.0 - 0.78 * lenticels), 0.08, 0.92)
    albedo = np.stack([val * 1.00, val * 0.99, val * 0.94], axis=-1)
    rough = np.clip(0.68 + 0.18 * lenticels + 0.08 * n2, 0.55, 0.95)
    orm = np.stack([np.clip(1.0 - 0.35 * lenticels, 0.5, 1.0), rough, np.zeros_like(rough)], axis=-1)
    height = np.clip(0.65 - 0.45 * lenticels + 0.1 * n1, 0.0, 1.0)
    return rgb_to_png(albedo), rgb_to_png(orm), height_to_normal_png(height, strength=2.2)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Clean Z-up Mesh Builder & glTF 2.0 (.glb) Exporter
# ─────────────────────────────────────────────────────────────────────────────

class MeshAccumulator:
    """Accumulates Z-up geometry per material, then exports valid glTF 2.0 Y-up .glb."""

    def __init__(self):
        self.materials: list[dict] = []
        self.textures_png: list[bytes] = []
        self.buckets: dict[int, dict[str, list]] = {}

    def add_texture_png(self, png_bytes: bytes) -> int:
        idx = len(self.textures_png)
        self.textures_png.append(png_bytes)
        return idx

    def add_material(
        self,
        name: str,
        base=(0.5, 0.5, 0.5, 1.0),
        metallic=0.0,
        roughness=0.6,
        emissive=None,
        transmission=0.0,
        ior=1.5,
        base_tex: int | None = None,
        orm_tex: int | None = None,
        normal_tex: int | None = None,
        double_sided: bool = False,
    ) -> int:
        mat = {
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": list(base),
                "metallicFactor": float(metallic),
                "roughnessFactor": float(roughness),
            },
            "doubleSided": double_sided,
        }
        if base_tex is not None:
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": base_tex}
        if orm_tex is not None:
            mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": orm_tex}
            mat["occlusionTexture"] = {"index": orm_tex, "strength": 0.85}
        if normal_tex is not None:
            mat["normalTexture"] = {"index": normal_tex, "scale": 1.0}
        if emissive is not None:
            mat["emissiveFactor"] = list(emissive)
        if transmission > 0.0:
            mat.setdefault("extensions", {})
            mat["extensions"]["KHR_materials_transmission"] = {"transmissionFactor": float(transmission)}
            mat["extensions"]["KHR_materials_ior"] = {"ior": float(ior)}
        idx = len(self.materials)
        self.materials.append(mat)
        self.buckets[idx] = {"pos": [], "nrm": [], "uv": [], "idx": []}
        return idx

    def _bucket(self, mat_idx: int):
        return self.buckets[mat_idx]

    def add_quad(self, mat_idx: int, p0, p1, p2, p3, uv_scale: float = 0.25, uv_axes=None):
        """Add planar quad (p0,p1,p2,p3) in Z-up CCW order with explicit or world-aligned UVs."""
        p0, p1, p2, p3 = [np.asarray(p, dtype=np.float32) for p in (p0, p1, p2, p3)]
        e1 = p1 - p0
        e2 = p3 - p0
        n = np.cross(e1, e2)
        ln = float(np.linalg.norm(n))
        if ln < 1e-7:
            return
        n /= ln
        if uv_axes is not None:
            u_dir, v_dir = uv_axes
        else:
            u_dir = e1 / max(float(np.linalg.norm(e1)), 1e-6)
            v_dir = np.cross(n, u_dir)
        b = self._bucket(mat_idx)
        base_v = len(b["pos"])
        for p in (p0, p1, p2, p3):
            b["pos"].append(p)
            b["nrm"].append(n)
            b["uv"].append(np.array([float(np.dot(p, u_dir)) * uv_scale, float(np.dot(p, v_dir)) * uv_scale], dtype=np.float32))
        b["idx"].extend([base_v, base_v + 1, base_v + 2, base_v, base_v + 2, base_v + 3])

    def add_box(self, mat_idx: int, x0, y0, z0, x1, y1, z1, uv_scale: float = 0.28):
        """Axis-aligned solid box in Z-up coordinates."""
        if x0 > x1: x0, x1 = x1, x0
        if y0 > y1: y0, y1 = y1, y0
        if z0 > z1: z0, z1 = z1, z0
        # 6 outward-facing CCW faces
        self.add_quad(mat_idx, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), uv_scale)  # +Z
        self.add_quad(mat_idx, (x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0), uv_scale)  # -Z
        self.add_quad(mat_idx, (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), uv_scale)  # +X
        self.add_quad(mat_idx, (x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), uv_scale)  # -X
        self.add_quad(mat_idx, (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1), uv_scale)  # +Y
        self.add_quad(mat_idx, (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), uv_scale)  # -Y

    def add_oriented_beam(self, mat_idx: int, p_start, p_end, width: float, height: float, uv_scale: float = 0.25):
        """Horizontal/diagonal architectural beam between two 3D points (Z-up)."""
        a = np.asarray(p_start, dtype=np.float32)
        b = np.asarray(p_end, dtype=np.float32)
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-5:
            return
        fwd = d / ln
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(np.dot(fwd, up_ref))) > 0.95:
            up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        side = np.cross(fwd, up_ref)
        side /= max(float(np.linalg.norm(side)), 1e-6)
        up = np.cross(side, fwd)
        hw, hh = width * 0.5, height * 0.5

        c0 = a - side * hw - up * hh
        c1 = a + side * hw - up * hh
        c2 = a + side * hw + up * hh
        c3 = a - side * hw + up * hh
        d0 = b - side * hw - up * hh
        d1 = b + side * hw - up * hh
        d2 = b + side * hw + up * hh
        d3 = b - side * hw + up * hh

        self.add_quad(mat_idx, c3, c2, d2, d3, uv_scale)  # top
        self.add_quad(mat_idx, c0, d0, d1, c1, uv_scale)  # bottom
        self.add_quad(mat_idx, c1, d1, d2, c2, uv_scale)  # +side
        self.add_quad(mat_idx, d0, c0, c3, d3, uv_scale)  # -side
        self.add_quad(mat_idx, c0, c1, c2, c3, uv_scale)  # start cap
        self.add_quad(mat_idx, d1, d0, d3, d2, uv_scale)  # end cap

    def add_wall_with_circular_oculus(
        self,
        mat_idx: int,
        center,
        axis: str,
        width: float,
        height: float,
        thickness: float,
        radius: float,
        segs: int = 64,
        uv_scale: float = 0.22,
    ):
        """Monumental architectural wall pierced by a true deep circular concrete oculus!"""
        cx, cy, cz = center
        hw, hh, ht = width * 0.5, height * 0.5, thickness * 0.5
        # Local basis: U along wall width, V along wall height (Z), N normal to wall
        if axis == "y":
            u_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            n_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            u_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            n_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v_vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        origin = np.array([cx, cy, cz], dtype=np.float32)

        def outer_pt(theta: float):
            ca, sa = math.cos(theta), math.sin(theta)
            # Ray-box intersection to project angle onto outer rectangular wall boundary
            tx = hw / abs(ca) if abs(ca) > 1e-6 else 1e9
            ty = hh / abs(sa) if abs(sa) > 1e-6 else 1e9
            t = min(tx, ty)
            return ca * t, sa * t

        # Ensure exact 4 corners are included in angular sweep so outer rectangle has sharp corners!
        corner_angles = [math.atan2(hh, hw), math.atan2(hh, -hw), math.atan2(-hh, -hw), math.atan2(-hh, hw)]
        angles = sorted(set([2.0 * math.pi * i / segs for i in range(segs)] + [(a % (2.0 * math.pi)) for a in corner_angles]))

        for i in range(len(angles)):
            a0 = angles[i]
            a1 = angles[(i + 1) % len(angles)]
            iu0, iv0 = radius * math.cos(a0), radius * math.sin(a0)
            iu1, iv1 = radius * math.cos(a1), radius * math.sin(a1)
            ou0, ov0 = outer_pt(a0)
            ou1, ov1 = outer_pt(a1)

            pi0_f = origin + u_vec * iu0 + v_vec * iv0 + n_vec * ht
            pi1_f = origin + u_vec * iu1 + v_vec * iv1 + n_vec * ht
            po0_f = origin + u_vec * ou0 + v_vec * ov0 + n_vec * ht
            po1_f = origin + u_vec * ou1 + v_vec * ov1 + n_vec * ht

            pi0_b = origin + u_vec * iu0 + v_vec * iv0 - n_vec * ht
            pi1_b = origin + u_vec * iu1 + v_vec * iv1 - n_vec * ht
            po0_b = origin + u_vec * ou0 + v_vec * ov0 - n_vec * ht
            po1_b = origin + u_vec * ou1 + v_vec * ov1 - n_vec * ht

            # Front wall face (+N) with strictly orthogonal horizontal/vertical board-formed UVs!
            self.add_quad(mat_idx, pi0_f, po0_f, po1_f, pi1_f, uv_scale, uv_axes=(u_vec, v_vec))
            # Back wall face (-N) with strictly orthogonal horizontal/vertical UVs!
            self.add_quad(mat_idx, pi1_b, po1_b, po0_b, pi0_b, uv_scale, uv_axes=(u_vec, v_vec))
            # Inner circular concrete drum reveal (faces INWARD toward circle center!)
            self.add_quad(mat_idx, pi0_b, pi0_f, pi1_f, pi1_b, uv_scale)

    def add_cylinder(self, mat_idx: int, p0, p1, r0: float, r1: float | None = None, segs: int = 16, uv_scale: float = 0.4):
        """Tapered cylinder/trunk between p0 and p1."""
        if r1 is None:
            r1 = r0
        a = np.asarray(p0, dtype=np.float32)
        b = np.asarray(p1, dtype=np.float32)
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-5:
            return
        fwd = d / ln
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(fwd[2]) > 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        u = np.cross(fwd, ref); u /= max(float(np.linalg.norm(u)), 1e-6)
        v = np.cross(fwd, u)
        for i in range(segs):
            a0 = 2.0 * math.pi * i / segs
            a1 = 2.0 * math.pi * (i + 1) / segs
            d0 = u * math.cos(a0) + v * math.sin(a0)
            d1 = u * math.cos(a1) + v * math.sin(a1)
            self.add_quad(mat_idx, a + d0 * r0, a + d1 * r0, b + d1 * r1, b + d0 * r1, uv_scale)

    def add_sphere(self, mat_idx: int, center, radius: float, stacks: int = 24, slices: int = 36):
        """Smooth UV sphere for suspended refractive optics."""
        cx, cy, cz = center
        b = self._bucket(mat_idx)
        base_v = len(b["pos"])
        for i in range(stacks + 1):
            phi = math.pi * i / stacks
            sp, cp = math.sin(phi), math.cos(phi)
            for j in range(slices + 1):
                th = 2.0 * math.pi * j / slices
                st, ct = math.sin(th), math.cos(th)
                nx, ny, nz = sp * ct, sp * st, cp
                b["pos"].append(np.array([cx + radius * nx, cy + radius * ny, cz + radius * nz], dtype=np.float32))
                b["nrm"].append(np.array([nx, ny, nz], dtype=np.float32))
                b["uv"].append(np.array([j / slices, i / stacks], dtype=np.float32))
        stride = slices + 1
        for i in range(stacks):
            for j in range(slices):
                i0 = base_v + i * stride + j
                i1 = i0 + 1
                i2 = i0 + stride
                i3 = i2 + 1
                if i != 0:
                    b["idx"].extend([i0, i2, i1])
                if i != stacks - 1:
                    b["idx"].extend([i1, i2, i3])

    def export_glb(self, out_path: Path):
        """Pack geometry + embedded PNG textures into a clean Y-up glTF 2.0 .glb binary."""
        bin_buf = bytearray()
        buffer_views = []
        accessors = []
        primitives = []

        def pad4():
            while len(bin_buf) % 4 != 0:
                bin_buf.append(0)

        def append_view(data: bytes, target: int | None = None) -> int:
            pad4()
            off = len(bin_buf)
            bin_buf.extend(data)
            bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
            if target is not None:
                bv["target"] = target
            idx = len(buffer_views)
            buffer_views.append(bv)
            return idx

        # Pack embedded PNG textures
        images = []
        textures = []
        for ti, png_bytes in enumerate(self.textures_png):
            bv_idx = append_view(png_bytes)
            images.append({"bufferView": bv_idx, "mimeType": "image/png"})
            textures.append({"source": ti, "sampler": 0})

        # Convert Z-up (x, y, z) -> standard glTF Y-up (x, z, -y) so Jolteon's loader restores exact Z-up!
        for mat_idx, b in self.buckets.items():
            if not b["idx"]:
                continue
            pos_z = np.asarray(b["pos"], dtype=np.float32)
            nrm_z = np.asarray(b["nrm"], dtype=np.float32)
            uv = np.asarray(b["uv"], dtype=np.float32)
            idx = np.asarray(b["idx"], dtype=np.uint32)

            pos_y = np.stack([pos_z[:, 0], pos_z[:, 2], -pos_z[:, 1]], axis=-1).astype(np.float32)
            nrm_y = np.stack([nrm_z[:, 0], nrm_z[:, 2], -nrm_z[:, 1]], axis=-1).astype(np.float32)

            bv_pos = append_view(pos_y.tobytes(), 34962)
            bv_nrm = append_view(nrm_y.tobytes(), 34962)
            bv_uv = append_view(uv.tobytes(), 34962)
            bv_idx = append_view(idx.tobytes(), 34963)

            acc_pos = len(accessors)
            accessors.append({
                "bufferView": bv_pos, "componentType": 5126, "count": len(pos_y), "type": "VEC3",
                "min": pos_y.min(axis=0).tolist(), "max": pos_y.max(axis=0).tolist(),
            })
            acc_nrm = len(accessors)
            accessors.append({"bufferView": bv_nrm, "componentType": 5126, "count": len(nrm_y), "type": "VEC3"})
            acc_uv = len(accessors)
            accessors.append({"bufferView": bv_uv, "componentType": 5126, "count": len(uv), "type": "VEC2"})
            acc_idx = len(accessors)
            accessors.append({"bufferView": bv_idx, "componentType": 5125, "count": len(idx), "type": "SCALAR"})

            primitives.append({
                "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv},
                "indices": acc_idx,
                "material": mat_idx,
            })

        pad4()
        extensions_used = []
        if any("extensions" in m and "KHR_materials_transmission" in m["extensions"] for m in self.materials):
            extensions_used.extend(["KHR_materials_transmission", "KHR_materials_ior"])

        gltf = {
            "asset": {"version": "2.0", "generator": "Jolteon Procedural Architectural Builder"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "name": out_path.stem}],
            "meshes": [{"name": out_path.stem, "primitives": primitives}],
            "materials": self.materials,
            "buffers": [{"byteLength": len(bin_buf)}],
            "bufferViews": buffer_views,
            "accessors": accessors,
        }
        if textures:
            gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
            gltf["images"] = images
            gltf["textures"] = textures
        if extensions_used:
            gltf["extensionsUsed"] = extensions_used

        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        while len(json_bytes) % 4 != 0:
            json_bytes += b" "

        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
        header = struct.pack("<III", 0x46546C67, 2, total_len)
        j_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
        b_chunk = struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(header + j_chunk + b_chunk)
        n_tris = sum(len(b["idx"]) // 3 for b in self.buckets.values())
        print(f"  [GLB] {out_path.name:30s} {n_tris:6d} tris  ({out_path.stat().st_size / 1024:.0f} KB)", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Shared Architectural Material Library
# ─────────────────────────────────────────────────────────────────────────────

def register_arch_materials(m: MeshAccumulator, tex_cache: dict) -> dict[str, int]:
    c_alb, c_orm, c_nrm = [m.add_texture_png(b) for b in tex_cache["concrete"]]
    t_alb, t_orm, t_nrm = [m.add_texture_png(b) for b in tex_cache["travertine"]]
    o_alb, o_orm, o_nrm = [m.add_texture_png(b) for b in tex_cache["oak"]]
    d_alb, d_orm, d_nrm = [m.add_texture_png(b) for b in tex_cache["dark_oak"]]
    b_alb, b_orm, b_nrm = [m.add_texture_png(b) for b in tex_cache["books"]]
    br_alb, br_orm, br_nrm = [m.add_texture_png(b) for b in tex_cache["birch"]]

    return {
        "concrete": m.add_material("board_concrete", base=(1, 1, 1, 1), metallic=0.0, roughness=1.0, base_tex=c_alb, orm_tex=c_orm, normal_tex=c_nrm),
        "concrete_dark": m.add_material("dark_concrete", base=(0.42, 0.43, 0.40, 1), metallic=0.0, roughness=0.88, base_tex=c_alb, orm_tex=c_orm, normal_tex=c_nrm),
        "travertine": m.add_material("honed_travertine", base=(1, 1, 1, 1), metallic=0.0, roughness=1.0, base_tex=t_alb, orm_tex=t_orm, normal_tex=t_nrm),
        "oak": m.add_material("white_oak", base=(1, 1, 1, 1), metallic=0.0, roughness=1.0, base_tex=o_alb, orm_tex=o_orm, normal_tex=o_nrm),
        "dark_oak": m.add_material("smoked_oak", base=(1, 1, 1, 1), metallic=0.0, roughness=1.0, base_tex=d_alb, orm_tex=d_orm, normal_tex=d_nrm),
        "books": m.add_material("library_books", base=(1, 1, 1, 1), metallic=0.0, roughness=1.0, base_tex=b_alb, orm_tex=b_orm, normal_tex=b_nrm),
        "bronze": m.add_material("dark_bronze", base=(0.12, 0.11, 0.085, 1), metallic=0.92, roughness=0.34),
        "brass": m.add_material("warm_brass", base=(0.72, 0.58, 0.34, 1), metallic=0.95, roughness=0.24),
        # Mirror-still obsidian water: pure smooth specular reflection (eliminates dielectric diffuse/spec branch fireflies!)
        "water": m.add_material("mirror_water", base=(0.12, 0.145, 0.138, 1), metallic=0.92, roughness=0.008),
        # Pure delta-specular optical water/crystal glass
        "glass": m.add_material("refractive_glass", base=(0.97, 0.995, 0.99, 1), metallic=0.0, roughness=0.0, transmission=1.0, ior=1.333),
        "birch": m.add_material("silver_birch", base=(1, 1, 1, 1), metallic=0.0, roughness=1.0, base_tex=br_alb, orm_tex=br_orm, normal_tex=br_nrm),
        "skylight": m.add_material("skylight_glow", base=(0.86, 0.93, 0.90, 1), metallic=0.0, roughness=0.9, emissive=(2.2, 2.55, 2.40)),
        "warm_glow": m.add_material("gallery_warm_glow", base=(0.98, 0.82, 0.56, 1), metallic=0.0, roughness=0.9, emissive=(2.6, 1.72, 0.85)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Scene 1 — Louis Kahn's Phillips Exeter Academy Library Atrium
# ─────────────────────────────────────────────────────────────────────────────

def build_exeter_library(tex_cache: dict):
    m = MeshAccumulator()
    mt = register_arch_materials(m, tex_cache)

    S = 6.8  # True Exeter central atrium half-span (13.6m x 13.6m court)
    H = 17.8  # Atrium concrete drum height
    W_TH = 0.76  # Massive 76cm board-formed concrete wall thickness

    # 1. Honed travertine atrium floor + dark bronze architectural floor inlay grid
    m.add_box(mt["travertine"], -S - 5.5, -S - 5.5, -0.35, S + 5.5, S + 5.5, 0.0, uv_scale=0.35)
    for g in (-3.4, 0.0, 3.4):
        m.add_box(mt["bronze"], g - 0.025, -S, -0.002, g + 0.025, S, 0.004)
        m.add_box(mt["bronze"], -S, g - 0.025, -0.002, S, g + 0.025, 0.004)

    # 2. Four colossal board-formed concrete atrium walls with giant 8.2m circular oculi!
    oculus_z = 9.4
    oculus_r = 4.10
    wall_h = 12.6  # spans z = 3.1 .. 15.7
    m.add_wall_with_circular_oculus(mt["concrete"], (0.0, S, oculus_z), "y", S * 2.0 + W_TH, wall_h, W_TH, oculus_r, segs=72, uv_scale=0.22)
    m.add_wall_with_circular_oculus(mt["concrete"], (0.0, -S, oculus_z), "y", S * 2.0 + W_TH, wall_h, W_TH, oculus_r, segs=72, uv_scale=0.22)
    m.add_wall_with_circular_oculus(mt["concrete"], (S, 0.0, oculus_z), "x", S * 2.0 + W_TH, wall_h, W_TH, oculus_r, segs=72, uv_scale=0.22)
    m.add_wall_with_circular_oculus(mt["concrete"], (-S, 0.0, oculus_z), "x", S * 2.0 + W_TH, wall_h, W_TH, oculus_r, segs=72, uv_scale=0.22)

    # Massive corner concrete piers running full ground-to-roof height (0..17.8m)
    pier = 1.65
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py = sx * S, sy * S
            m.add_box(mt["concrete"], px - pier * 0.5, py - pier * 0.5, 0.0, px + pier * 0.5, py + pier * 0.5, H, uv_scale=0.22)

    # Ground-floor concrete spandrel/lintel beams (z = 2.65..3.25m) framing the quiet entry galleries
    m.add_box(mt["concrete"], -S, S - W_TH * 0.5, 2.65, S, S + W_TH * 0.5, 3.25, uv_scale=0.22)
    m.add_box(mt["concrete"], -S, -S - W_TH * 0.5, 2.65, S, -S + W_TH * 0.5, 3.25, uv_scale=0.22)
    m.add_box(mt["concrete"], S - W_TH * 0.5, -S, 2.65, S + W_TH * 0.5, S, 3.25, uv_scale=0.22)
    m.add_box(mt["concrete"], -S - W_TH * 0.5, -S, 2.65, -S + W_TH * 0.5, S, 3.25, uv_scale=0.22)

    # 3. Kahn's iconic MONUMENTAL CROSSED DIAGONAL CONCRETE CEILING X-BEAMS (3.1m deep baffles!)
    m.add_oriented_beam(mt["concrete"], (-S, -S, 16.4), (S, S, 16.4), width=0.62, height=3.10, uv_scale=0.20)
    m.add_oriented_beam(mt["concrete"], (-S, S, 16.4), (S, -S, 16.4), width=0.62, height=3.10, uv_scale=0.20)
    # Upper clerestory concrete ring rim leaving open skylight gaps for dramatic angled sun shafts!
    m.add_box(mt["concrete"], -S - 5.5, S - 0.5, 15.65, S + 5.5, S + 5.5, 18.2, uv_scale=0.20)
    m.add_box(mt["concrete"], -S - 5.5, -S - 5.5, 15.65, S + 5.5, -S + 0.5, 18.2, uv_scale=0.20)
    m.add_box(mt["concrete"], S - 0.5, -S, 15.65, S + 5.5, S, 18.2, uv_scale=0.20)
    m.add_box(mt["concrete"], -S - 5.5, -S, 15.65, -S + 0.5, S, 18.2, uv_scale=0.20)

    # 4. Multi-story warm white-oak book-stack galleries behind ALL FOUR circular concrete openings!
    outer = S + 5.0
    m.add_box(mt["concrete_dark"], -outer - 0.4, outer, 0.0, outer + 0.4, outer + 0.4, 17.5, uv_scale=0.22)
    m.add_box(mt["concrete_dark"], -outer - 0.4, -outer - 0.4, 0.0, outer + 0.4, -outer, 17.5, uv_scale=0.22)
    m.add_box(mt["concrete_dark"], outer, -outer, 0.0, outer + 0.4, outer, 17.5, uv_scale=0.22)
    m.add_box(mt["concrete_dark"], -outer - 0.4, -outer, 0.0, -outer, outer, 17.5, uv_scale=0.22)

    gallery_levels = [3.3, 6.8, 10.3, 13.8]
    for gz in gallery_levels:
        # Warm white-oak mezzanine floor slabs surrounding the atrium
        m.add_box(mt["oak"], -outer, S + 0.35, gz - 0.24, outer, outer, gz, uv_scale=0.35)
        m.add_box(mt["oak"], -outer, -outer, gz - 0.24, outer, -S - 0.35, gz, uv_scale=0.35)
        m.add_box(mt["oak"], S + 0.35, -S - 0.35, gz - 0.24, outer, S + 0.35, gz, uv_scale=0.35)
        m.add_box(mt["oak"], -outer, -S - 0.35, gz - 0.24, -S - 0.35, S + 0.35, gz, uv_scale=0.35)

        # Warm white-oak mezzanine balustrades + brushed bronze handrail + delicate vertical bronze balusters!
        parapet_h = 0.98
        # North gallery rail
        m.add_box(mt["oak"], -S + 0.7, S + 0.55, gz, S - 0.7, S + 0.72, gz + 0.76, uv_scale=0.45)
        m.add_box(mt["bronze"], -S + 0.7, S + 0.54, gz + parapet_h, S - 0.7, S + 0.74, gz + parapet_h + 0.05)
        for rx in np.linspace(-5.0, 5.0, 11):
            m.add_box(mt["bronze"], rx - 0.02, S + 0.61, gz + 0.76, rx + 0.02, S + 0.67, gz + parapet_h)
        # East gallery rail
        m.add_box(mt["oak"], S + 0.55, -S + 0.7, gz, S + 0.72, S - 0.7, gz + 0.76, uv_scale=0.45)
        m.add_box(mt["bronze"], S + 0.54, -S + 0.7, gz + parapet_h, S + 0.74, S - 0.7, gz + parapet_h + 0.05)
        for ry in np.linspace(-5.0, 5.0, 11):
            m.add_box(mt["bronze"], S + 0.61, ry - 0.02, gz + 0.76, S + 0.67, ry + 0.02, gz + parapet_h)
        # West gallery rail
        m.add_box(mt["oak"], -S - 0.72, -S + 0.7, gz, -S - 0.55, S - 0.7, gz + 0.76, uv_scale=0.45)
        m.add_box(mt["bronze"], -S - 0.74, -S + 0.7, gz + parapet_h, -S - 0.54, S - 0.7, gz + parapet_h + 0.05)

        if gz < 13.5:
            # Dense rows of warm white-oak bookcases packed with academic books on North, East, West galleries!
            for bx in np.linspace(-4.8, 4.8, 7):
                m.add_box(mt["oak"], bx - 0.66, S + 2.35, gz, bx + 0.66, S + 3.05, gz + 2.65, uv_scale=0.4)
                m.add_box(mt["books"], bx - 0.60, S + 2.29, gz + 0.14, bx + 0.60, S + 2.39, gz + 2.52, uv_scale=0.58)
            for by in np.linspace(-4.8, 4.8, 7):
                m.add_box(mt["oak"], S + 2.35, by - 0.66, gz, S + 3.05, by + 0.66, gz + 2.65, uv_scale=0.4)
                m.add_box(mt["books"], S + 2.29, by - 0.60, gz + 0.14, S + 2.39, by + 0.60, gz + 2.52, uv_scale=0.58)
                m.add_box(mt["oak"], -S - 3.05, by - 0.66, gz, -S - 2.35, by + 0.66, gz + 2.65, uv_scale=0.4)
                m.add_box(mt["books"], -S - 2.39, by - 0.60, gz + 0.14, -S - 2.29, by + 0.60, gz + 2.52, uv_scale=0.58)

            # Deeply recessed oak valance baffle completely hiding warm amber light strip from upward sightlines!
            m.add_box(mt["oak"], -5.8, S + 1.85, gz + 2.68, 5.8, S + 1.98, gz + 3.26, uv_scale=0.45)
            m.add_box(mt["warm_glow"], -5.6, S + 2.18, gz + 3.16, 5.6, S + 2.42, gz + 3.24)
            m.add_box(mt["oak"], S + 1.85, -5.8, gz + 2.68, S + 1.98, 5.8, gz + 3.26, uv_scale=0.45)
            m.add_box(mt["warm_glow"], S + 2.18, -5.6, gz + 3.16, S + 2.42, 5.6, gz + 3.24)
            m.add_box(mt["oak"], -S - 1.98, -5.8, gz + 2.68, -S - 1.85, 5.8, gz + 3.26, uv_scale=0.45)
            m.add_box(mt["warm_glow"], -S - 2.42, -5.6, gz + 3.16, -S - 2.18, 5.6, gz + 3.24)

    # 5. Sculptural honed-travertine reading table & benches in the sunlit central atrium (grounds human scale!)
    m.add_box(mt["travertine"], -2.4, -0.45, 0.72, 2.4, 0.45, 0.84, uv_scale=0.5)
    m.add_box(mt["dark_oak"], -1.9, -0.36, 0.0, -1.68, 0.36, 0.72, uv_scale=0.5)
    m.add_box(mt["dark_oak"], 1.68, -0.36, 0.0, 1.9, 0.36, 0.72, uv_scale=0.5)

    glb_path = OUT_DIR / "exeter_library.glb"
    m.export_glb(glb_path)
    (OUT_DIR / "exeter_library.jolt").write_text(
        """# Louis Kahn Phillips Exeter Academy Library Atrium (Third & The Seventh Style)
exeter = import("exeter_library.glb")
rig = env("arch_overcast", ev=0.35, rot=18)
  + sun_light("clerestory_sun", az=36, el=54, power=24.0, temp=5350, angle=1.8)
cam = camera(fov=58, pos=(-5.3, -5.7, 1.85), target=(1.2, 5.0, 9.6))
render(engine="pt", res=(1280, 720), spp=48, tone="agx", denoise="atrous", ev=0.30, bloom=0.04, strict=false)
"""
    )


# ─────────────────────────────────────────────────────────────────────────────
# 5. Scene 2 — Concrete Oculus, Cantilever Stair & Mirror-Water Pavilion (M1+M5)
# ─────────────────────────────────────────────────────────────────────────────

def build_concrete_water_pavilion(tex_cache: dict):
    m = MeshAccumulator()
    mt = register_arch_materials(m, tex_cache)

    W, L, H = 6.2, 16.0, 9.4
    # Mirror-still obsidian reflecting pool spanning the whole hall floor!
    m.add_box(mt["water"], -W, -2.0, -0.25, W, L + 4.0, 0.0)
    # Flanking travertine walkways on left & right of the black reflecting canal
    m.add_box(mt["travertine"], -W, -2.0, -0.25, -3.4, L, 0.16, uv_scale=0.35)
    m.add_box(mt["travertine"], 3.4, -2.0, -0.25, W, L, 0.16, uv_scale=0.35)

    # Side monumental board-formed concrete walls + deep architectural piers (Third & The Seventh M5!)
    m.add_box(mt["concrete"], -W - 0.5, -2.0, 0.0, -W, L + 3.5, H, uv_scale=0.25)
    m.add_box(mt["concrete"], W, -2.0, 0.0, W + 0.5, L + 3.5, H, uv_scale=0.25)
    for py in (2.4, 6.4, 10.4):
        m.add_box(mt["concrete"], -W, py - 0.45, 0.0, -3.9, py + 0.45, H, uv_scale=0.25)
        m.add_box(mt["concrete"], 3.9, py - 0.45, 0.0, W, py + 0.45, H, uv_scale=0.25)

    # End wall with giant 5.4m circular concrete oculus!
    m.add_wall_with_circular_oculus(mt["concrete"], (0.0, L - 1.2, 5.15), "y", W * 2.1, H, 0.78, 2.72, segs=72, uv_scale=0.25)
    # Recessed sanctuary light-well behind the circular oculus: split concrete monolith walls opening onto a luminous sky slit!
    m.add_box(mt["concrete"], -W, L + 2.8, 0.0, -0.44, L + 3.4, H, uv_scale=0.25)
    m.add_box(mt["concrete"], 0.44, L + 2.8, 0.0, W, L + 3.4, H, uv_scale=0.25)
    m.add_box(mt["concrete"], -0.44, L + 2.8, 6.2, 0.44, L + 3.4, H, uv_scale=0.25)
    # Sunlit alabaster sanctuary reflector behind the vertical slit (naturally lit by sky + sun — ZERO noisy emissive!)
    m.add_box(mt["travertine"], -2.2, L + 5.6, 0.0, 2.2, L + 6.0, H, uv_scale=0.22)

    # Monolithic suspended honed-travertine bridge slab floating above the obsidian mirror pool!
    m.add_box(mt["travertine"], -3.8, L - 3.6, 1.24, 3.8, L - 2.35, 1.50, uv_scale=0.45)
    m.add_box(mt["bronze"], -2.6, L - 3.45, -0.2, -2.45, L - 2.45, 1.24)
    m.add_box(mt["bronze"], 2.45, L - 3.45, -0.2, 2.6, L - 2.45, 1.24)

    # Cantilevered floating concrete staircase steps emerging from left wall (M1 homage!)
    for i in range(9):
        sz = 0.42 + i * 0.34
        sy = 4.2 + i * 0.48
        m.add_box(mt["travertine"], -W, sy, sz, -2.5 + i * 0.14, sy + 0.44, sz + 0.14, uv_scale=0.4)

    # Ceiling with carved skylight slots so sunbeams slice diagonally across walls and back sanctuary!
    m.add_box(mt["concrete"], -W - 0.5, -2.0, H, W + 0.5, 4.0, H + 0.6, uv_scale=0.22)
    m.add_box(mt["concrete"], -W - 0.5, 6.6, H, W + 0.5, 11.4, H + 0.6, uv_scale=0.22)
    m.add_oriented_beam(mt["concrete"], (-W, 3.5, H - 0.4), (W, 9.5, H - 1.6), width=0.55, height=1.45, uv_scale=0.25)

    # Back enclosure behind camera so reflections stay moody and authentic
    m.add_box(mt["concrete_dark"], -W - 0.5, -2.5, 0.0, W + 0.5, -2.0, H + 0.6, uv_scale=0.25)

    glb_path = OUT_DIR / "concrete_water_pavilion.glb"
    m.export_glb(glb_path)
    (OUT_DIR / "concrete_water_pavilion.jolt").write_text(
        """# Monumental Concrete Oculus & Mirror-Water Pavilion (Third & The Seventh M1+M5)
pavilion = import("concrete_water_pavilion.glb")
rig = env("arch_overcast", ev=0.55, rot=12)
  + sun_light("slot_sun", az=34, el=46, power=24.0, temp=5450, angle=1.4)
cam = camera(fov=40, pos=(0.15, -0.6, 2.30), target=(0.0, 14.8, 2.70))
render(engine="pt", res=(1280, 720), spp=48, tone="agx", denoise="atrous", ev=0.22, bloom=0.04, strict=false)
"""
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. Scene 3 — Smoked-Oak Louvers, Travertine Bench & Birch Courtyard (M3)
# ─────────────────────────────────────────────────────────────────────────────

def build_timber_louvers_gallery(tex_cache: dict):
    m = MeshAccumulator()
    mt = register_arch_materials(m, tex_cache)

    # Honed travertine gallery floor & serene courtyard reflecting trough
    m.add_box(mt["travertine"], -10.0, -6.0, -0.3, 14.0, 8.2, 0.0, uv_scale=0.38)
    m.add_box(mt["water"], -10.0, 8.2, -0.18, 14.0, 11.4, -0.02)
    m.add_box(mt["travertine"], -10.0, 11.4, -0.3, 14.0, 14.5, 0.0, uv_scale=0.38)
    # Concrete gallery ceiling + architectural fascia beam framing upper view
    m.add_box(mt["concrete"], -10.0, -6.0, 4.4, 14.0, 2.2, 5.2, uv_scale=0.25)
    m.add_box(mt["concrete_dark"], -10.0, -6.4, 0.0, 14.0, -6.0, 5.2, uv_scale=0.25)
    m.add_box(mt["concrete_dark"], -10.4, -6.0, 0.0, -10.0, 14.5, 5.2, uv_scale=0.25)

    # Rhythmic colonnade of 18 vertical dark smoked-oak architectural louvers casting crisp striped sunlight!
    for i in range(18):
        lx = -5.4 + i * 0.64
        m.add_box(mt["dark_oak"], lx - 0.072, 1.55, 0.0, lx + 0.072, 2.02, 4.4, uv_scale=0.5)

    # Sculptural honed-travertine gallery bench bathed in raking striped sunlight from courtyard!
    m.add_box(mt["travertine"], -1.6, -0.55, 0.44, 2.6, 0.35, 0.62, uv_scale=0.5)
    m.add_box(mt["dark_oak"], -1.25, -0.45, 0.0, -0.92, 0.25, 0.44, uv_scale=0.5)
    m.add_box(mt["dark_oak"], 1.92, -0.45, 0.0, 2.25, 0.25, 0.44, uv_scale=0.5)

    # Complete stepped minimalist Tadao Ando concrete courtyard enclosure (eliminates empty grey horizon void!)
    m.add_box(mt["concrete"], -10.0, 11.4, 0.0, 4.2, 11.9, 4.2, uv_scale=0.24)
    m.add_box(mt["concrete"], 5.8, 12.6, 0.0, 16.0, 13.1, 5.0, uv_scale=0.24)
    m.add_box(mt["concrete"], 13.4, 2.0, 0.0, 14.0, 13.1, 5.0, uv_scale=0.24)

    # Procedural slender silver-birch trunks & delicate branches outside in the misty courtyard!
    birch_specs = [
        (-4.0, 4.6, 0.12, 0.06, 6.6),
        (-2.4, 6.2, 0.14, 0.07, 7.2),
        (-0.8, 5.2, 0.10, 0.05, 6.4),
        (1.4, 6.8, 0.14, 0.07, 7.0),
        (3.1, 4.9, 0.11, 0.06, 6.8),
        (4.8, 7.2, 0.15, 0.07, 7.4),
        (6.4, 5.6, 0.12, 0.06, 6.8),
        (8.0, 7.8, 0.13, 0.07, 7.2),
    ]
    for idx, (bx, by, r0, r1, bh) in enumerate(birch_specs):
        lean = 0.24 * (1 if idx % 2 == 0 else -1)
        m.add_cylinder(mt["birch"], (bx, by, 0.0), (bx + lean, by + 0.15, bh), r0, r1, segs=14, uv_scale=0.6)
        m.add_cylinder(mt["birch"], (bx + lean * 0.42, by + 0.05, 2.2 + (idx % 3) * 0.35), (bx + lean + 1.15, by + 0.35, 3.9 + (idx % 3) * 0.3), r0 * 0.34, 0.014, segs=8, uv_scale=0.6)
        m.add_cylinder(mt["birch"], (bx + lean * 0.60, by + 0.08, 3.1 + (idx % 2) * 0.4), (bx + lean - 0.95, by - 0.2, 4.7 + (idx % 2) * 0.35), r0 * 0.28, 0.012, segs=8, uv_scale=0.6)

    # Dark foreground louver edge framing left margin
    m.add_box(mt["dark_oak"], -4.8, -3.4, 0.0, -4.52, -3.1, 4.4, uv_scale=0.5)

    glb_path = OUT_DIR / "timber_louvers_gallery.glb"
    m.export_glb(glb_path)
    (OUT_DIR / "timber_louvers_gallery.jolt").write_text(
        """# Smoked-Oak Louvers, Travertine Bench & Birch Courtyard (Third & The Seventh M3)
gallery = import("timber_louvers_gallery.glb")
rig = env("arch_overcast", ev=0.18, rot=10)
  + sun_light("low_raking_sun", az=152, el=24, power=28.0, temp=5150, angle=1.0)
cam = camera(fov=36, pos=(-2.8, -4.4, 1.32), target=(1.0, 2.4, 1.25))
render(engine="pt", res=(1280, 720), spp=48, tone="agx", denoise="atrous", ev=0.22, bloom=0.04, strict=false)
"""
    )


# ─────────────────────────────────────────────────────────────────────────────
# 7. Scene 4 — Suspended Refractive Spheres & Mullion Curtain Wall (M2)
# ─────────────────────────────────────────────────────────────────────────────

def build_refractive_optics_hall(tex_cache: dict):
    m = MeshAccumulator()
    mt = register_arch_materials(m, tex_cache)

    # Obsidian mirror reflecting pool flanking a floating honed-travertine museum walkway!
    m.add_box(mt["water"], -8.0, -4.0, -0.25, 8.0, 12.0, 0.0)
    m.add_box(mt["travertine"], -1.65, -2.0, 0.0, 1.65, 5.4, 0.56, uv_scale=0.5)
    m.add_box(mt["bronze"], -1.68, -2.0, 0.52, -1.64, 5.4, 0.57)
    m.add_box(mt["bronze"], 1.64, -2.0, 0.52, 1.68, 5.4, 0.57)

    # Open backlit monumental structural mullion curtain wall (y = 8.4m) opening straight onto smooth overcast sky (zero emissive noise!)
    for mx in np.linspace(-5.6, 5.6, 9):
        m.add_box(mt["bronze"], mx - 0.065, 8.25, 0.0, mx + 0.065, 8.62, 8.2)
    for mz in np.linspace(0.6, 7.6, 6):
        m.add_box(mt["bronze"], -6.4, 8.25, mz - 0.06, 6.4, 8.62, mz + 0.06)

    # Deep board-formed architectural framing piers on left & right margins + coffered ceiling soffit!
    m.add_box(mt["concrete"], -6.8, -4.0, 0.0, -3.55, 8.6, 8.4, uv_scale=0.25)
    m.add_box(mt["concrete"], 3.55, -4.0, 0.0, 6.8, 8.6, 8.4, uv_scale=0.25)
    m.add_box(mt["concrete"], -6.8, -4.0, 6.8, 6.8, 8.6, 8.4, uv_scale=0.25)
    m.add_box(mt["concrete_dark"], -6.8, -4.5, 0.0, 6.8, -4.0, 8.4, uv_scale=0.25)

    # 21 suspended crystal-clear refractive water spheres (roughness=0.0, ior=1.333) in sculptural depth!
    spheres = [
        (0.00, 3.05, 2.75, 0.34),
        (-0.85, 2.85, 1.98, 0.28),
        (0.98, 2.65, 1.58, 0.31),
        (-0.08, 3.15, 1.94, 0.25),
        (-0.42, 3.55, 2.38, 0.16),
        (0.45, 3.45, 2.24, 0.17),
        (0.05, 2.95, 1.16, 0.19),
        (-1.45, 2.35, 2.40, 0.22),
        (1.52, 2.90, 2.88, 0.24),
        (-1.82, 3.20, 1.68, 0.14),
        (1.85, 3.40, 2.12, 0.15),
        (-0.55, 2.50, 1.44, 0.13),
        (0.62, 2.45, 2.64, 0.14),
        (-1.18, 3.85, 2.94, 0.18),
        (1.25, 3.90, 1.22, 0.16),
        (-2.15, 2.10, 2.14, 0.16),
        (2.12, 2.25, 1.44, 0.15),
        (-0.22, 2.25, 3.26, 0.14),
        (0.42, 2.20, 3.12, 0.11),
        (-1.05, 2.20, 1.12, 0.11),
        (0.75, 3.85, 1.84, 0.12),
    ]
    for sx, sy, sz, sr in spheres:
        m.add_sphere(mt["glass"], (sx, sy, sz), sr, stacks=32, slices=48)

    glb_path = OUT_DIR / "refractive_optics_hall.glb"
    m.export_glb(glb_path)
    (OUT_DIR / "refractive_optics_hall.jolt").write_text(
        """# Suspended Refractive Water Spheres & Mullion Curtain Wall (Third & The Seventh M2)
optics = import("refractive_optics_hall.glb")
rig = env("arch_overcast", ev=1.45, rot=0)
  + area_light("back_grid", size=(7.2, 5.8), ev=3.2, temp=6100, pos=(0.0, 7.6, 3.4)) | aim((0.0, 2.4, 2.0))
cam = camera(fov=32, pos=(0.0, -2.5, 2.02), target=(0.0, 3.0, 2.02))
render(engine="pt", res=(1280, 720), spp=112, tone="agx", denoise="atrous", ev=-0.12, bloom=0.05, strict=false)
"""
    )


def main():
    print("Synthesizing 512x512 procedural architectural PBR textures (albedo + ORM + normal)...", flush=True)
    tex_cache = {
        "concrete": make_board_formed_concrete_textures(512),
        "travertine": make_travertine_textures(512),
        "oak": make_smoked_oak_textures(512, dark=False),
        "dark_oak": make_smoked_oak_textures(512, dark=True),
        "books": make_bookshelf_texture(512),
        "birch": make_birch_bark_textures(256),
    }
    print("Building 4 Third-&-The-Seventh inspired architectural .glb scenes...", flush=True)
    build_exeter_library(tex_cache)
    build_concrete_water_pavilion(tex_cache)
    build_timber_louvers_gallery(tex_cache)
    build_refractive_optics_hall(tex_cache)
    print("ALL_ARCH_SCENES_BUILT", flush=True)


if __name__ == "__main__":
    main()
