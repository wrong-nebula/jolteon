#!/usr/bin/env python3
"""Real light units and an incident meter, checked against CIE 171:2006 and Mitsuba 3.

Every case is measured two ways in Jolteon:
  * meter  - the `incident()` probe (lux, per light), and
  * render - linear radiance read back from `--exr` on a Lambertian receiver,
             converted to illuminance with E = pi * L / rho.
Mitsuba 3 renders the same scene with the same units as the outside check.

References
  * CIE 171:2006 TC 5.2 (point source, Lambertian intensity I = 1000 cos(theta) cd, 3 m) and
    TC 5.8 (4 m cube, 10 000 lm isotropic source, diffuse inter-reflection): the tabulated
    CIE values as reprinted in the public DDCI validation report for NVIDIA Iray (2016).
  * Area source, isotropic point source, sun: closed forms (Lambert's polygon formula,
    cosine inverse-square law, cosine law). CIE 171's own area case (TC 5.3) is a measured
    luminaire whose intensity table is not public, so it is replaced by an exact analytic
    rectangle of the same kind.
  * Flux conservation (TC 5.4 / 5.8 idea): in a closed room with uniform reflectance rho, the
    flux landing on all surfaces is Phi / (1 - rho); with direct light only it is Phi.

Pass rule: direct-light cases fail above 2 % error; flux conservation fails above 1 %.

Usage: taskpolicy -b python3 bench/bench_photometry_cie171.py [--only tc52,flux] [--no-mitsuba] [--threads 2]
(`taskpolicy -b` keeps the run on efficiency cores at background priority.)
"""

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

KM = 683.0                     # lm/W, LUMENS_PER_WATT in jolteon-ir
DIRECT_TOL = 0.02
FLUX_TOL = 0.01
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# CIE 171:2006 TC 5.2, Lambertian ("diffuse photometry") column: point -> (x, y, E lx).
TC52 = {
    "A": (0.0, 0.0, 111.11), "B": (0.5, 0.0, 105.21), "C": (1.0, 0.0, 90.02),
    "D": (1.5, 0.0, 71.11), "E": (0.5, 0.5, 99.73), "F": (1.0, 0.5, 85.64),
    "G": (1.5, 0.5, 68.06), "H": (1.0, 1.0, 74.36), "I": (1.5, 1.0, 59.98),
    "J": (1.5, 1.5, 49.39),
}
# CIE 171:2006 TC 5.8: average indirect illuminance (lx) for reflectance rho.
TC58_EAV = {0.05: 5.48, 0.10: 11.60, 0.20: 26.00, 0.30: 44.60, 0.40: 69.40, 0.50: 104.00,
            0.60: 156.00, 0.70: 243.00, 0.80: 417.00, 0.90: 937.00, 0.95: 1979.00}


# ─── Jolteon plumbing ────────────────────────────────────────────────────────

METER_RE = re.compile(
    r"incident '(?P<label>[^']*)' @\([^)]*\) n=\([^)]*\): E=(?P<total>[-\d.]+) lx \| (?P<parts>.*?) \| "
    r"EV100=(?P<ev100>[-\d.]+) .*ev_hint=(?P<hint>[-+\d.]+)")


def parse_meters(summary):
    out = {}
    for m in METER_RE.finditer(summary):
        parts = {}
        for p in m.group("parts").split(", "):
            name, val = p.split(" ")[0], float(p.split(" ")[1])
            parts[name] = val
        out[m.group("label")] = {"total": float(m.group("total")), "parts": parts,
                                 "ev100": float(m.group("ev100")), "ev_hint": float(m.group("hint"))}
    return out


def run_jolteon(exe, script, exr=None, strict=False, png=None):
    with tempfile.NamedTemporaryFile("w", suffix=".jolt", delete=False) as f:
        f.write(script)
        path = f.name
    cmd = [exe, "eval", path, "--backend", "cpu", "--strict" if strict else "--no-strict"]
    if exr:
        cmd += ["--exr", exr]
    if png:
        cmd += ["--out", png]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    os.unlink(path)
    if p.returncode != 0 and not strict:
        raise RuntimeError(f"jolteon failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
    return p.stdout, p.returncode, time.time() - t0


def read_exr_rgb(path):
    """Read Jolteon's uncompressed scanline OpenEXR (half/float channels) -> HxWx3 float64."""
    data = open(path, "rb").read()
    assert data[:4] == b"\x76\x2f\x31\x01", "not an OpenEXR file"
    pos, attrs = 8, {}
    while data[pos] != 0:
        end = data.index(b"\0", pos); name = data[pos:end].decode(); pos = end + 1
        end = data.index(b"\0", pos); pos = end + 1
        size = struct.unpack_from("<I", data, pos)[0]; pos += 4
        attrs[name] = data[pos:pos + size]; pos += size
    pos += 1
    chans, cp = [], 0
    raw = attrs["channels"]
    while raw[cp] != 0:
        end = raw.index(b"\0", cp); name = raw[cp:end].decode(); cp = end + 1
        ptype = struct.unpack_from("<i", raw, cp)[0]; cp += 16
        chans.append((name, ptype))
    xmin, ymin, xmax, ymax = struct.unpack("<iiii", attrs["dataWindow"])
    w, h = xmax - xmin + 1, ymax - ymin + 1
    pos += 8 * h  # offset table
    planes = {n: np.zeros((h, w)) for n, _ in chans}
    for _ in range(h):
        y = struct.unpack_from("<i", data, pos)[0] - ymin; pos += 8
        for name, ptype in chans:
            if ptype == 1:
                planes[name][y] = np.frombuffer(data, "<f2", w, pos); pos += 2 * w
            else:
                planes[name][y] = np.frombuffer(data, "<f4", w, pos); pos += 4 * w
    return np.stack([planes["R"], planes["G"], planes["B"]], -1)


def lum(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def cam_basis(pos, target, up=(0, 0, 1)):
    f = np.subtract(target, pos); f = f / np.linalg.norm(f)
    up = np.array(up, float)
    if abs(f @ up) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f); u /= np.linalg.norm(u)
    return r, u, f


def project(point, pos, target, fov_y, w, h):
    """World point -> continuous pixel coords (x, y) with pixel centres at i + 0.5 (Jolteon camera)."""
    r, u, f = cam_basis(pos, target)
    d = np.subtract(point, pos)
    half_h = math.tan(math.radians(fov_y) / 2); half_w = half_h * w / h
    ndc_x = (d @ r) / (d @ f) / half_w
    ndc_y = (d @ u) / (d @ f) / half_h
    return (ndc_x + 1) / 2 * w, (1 - ndc_y) / 2 * h


def bilinear(img, x, y):
    x -= 0.5; y -= 0.5
    x0, y0 = int(math.floor(x)), int(math.floor(y)); tx, ty = x - x0, y - y0
    a = img[y0, x0] * (1 - tx) + img[y0, x0 + 1] * tx
    b = img[y0 + 1, x0] * (1 - tx) + img[y0 + 1, x0 + 1] * tx
    return a * (1 - ty) + b * ty


def lux_from_radiance(L, rho):
    """Illuminance (lx) on a Lambertian surface of reflectance rho from its radiance (render W)."""
    return KM * math.pi * float(lum(L)) / rho


# ─── Analytic references ─────────────────────────────────────────────────────

def lambert_polygon(p, n, verts, L):
    """Illuminance at p (normal n) from a Lambertian polygon of luminance L (cd/m²), unoccluded and
    entirely above the receptor plane (Lambert's formula, exact)."""
    n = np.asarray(n, float); n /= np.linalg.norm(n)
    v = [np.subtract(q, p) for q in verts]
    v = [x / np.linalg.norm(x) for x in v]
    s = 0.0
    for i in range(len(v)):
        a, b = v[i], v[(i + 1) % len(v)]
        c = np.cross(a, b)
        s += math.acos(max(-1.0, min(1.0, a @ b))) * (c @ n) / np.linalg.norm(c)
    return abs(s) * L / 2.0


def point_cos(p, n, src, I):
    d = np.subtract(src, p); r2 = d @ d
    return I * max(0.0, (d @ np.asarray(n, float)) / math.sqrt(r2)) / r2


def rel(a, b):
    return (a - b) / b


# ─── Cases ───────────────────────────────────────────────────────────────────

LAMBERT = 'mat("lambert", base=({r},{r},{r}), metallic=0, spec=0, diff_rough=0)'
BLACK_ENV = 'env("solid", color=(0,0,0))'


def floor_render(exe, lights, points, rho, spp, tag, outdir, extra=""):
    """Render a Lambertian floor from straight above and read illuminance at `points` (x, y)."""
    xs = [p[0] for p in points]; ys = [p[1] for p in points]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 0.25
    height, res = 8.0, 516
    fov = math.degrees(2 * math.atan(half / height))
    pos, tgt = (cx, cy, height), (cx, cy, 0.0)
    script = "\n".join([
        BLACK_ENV,
        f"floor = plane(12) | {LAMBERT.format(r=rho)}",
        *lights,
        extra,
        f"camera(fov={fov:.6f}, pos=({pos[0]},{pos[1]},{pos[2]}), target=({tgt[0]},{tgt[1]},{tgt[2]}))",
        f'render(engine="pt", res=({res},{res}), spp={spp}, bloom=0, denoise="off", bounces=1)',
    ])
    exr = os.path.join(outdir, f"{tag}.exr")
    out, _, secs = run_jolteon(exe, script, exr=exr)
    img = read_exr_rgb(exr)
    vals = []
    for (x, y) in points:
        px, py = project((x, y, 0.0), pos, tgt, fov, res, res)
        vals.append(lux_from_radiance(bilinear(img, px, py), rho))
    return vals, secs, parse_meters(out)


def meter_script(lights, points, normal=(0, 0, 1), extra=""):
    lines = [BLACK_ENV, *lights, extra]
    for name, p in points:
        lines.append(f'incident("{name}", pos=({p[0]},{p[1]},{p[2]}), normal=({normal[0]},{normal[1]},{normal[2]}))')
    lines.append('render(engine="fast", res=(32,32))')
    return "\n".join(lines)


def case_tc52(exe, outdir, mts):
    lights = ['area_light("lum", size=(0.01,0.01), pos=(0,0,3), target=(0,0,0), cd=1000)']
    pts = list(TC52.items())
    meter = parse_meters(run_jolteon(exe, meter_script(lights, [(k, (v[0], v[1], 0.0)) for k, v in pts]))[0])
    render, secs, _ = floor_render(exe, lights, [(v[0], v[1]) for _, v in pts], 0.8, 64, "tc52", outdir)
    mit = mts.tc52([(v[0], v[1]) for _, v in pts]) if mts else None
    rows = []
    for i, (k, (x, y, ref)) in enumerate(pts):
        rows.append({"point": k, "ref_lx": ref, "meter_lx": meter[k]["total"], "render_lx": render[i],
                     "mitsuba_lx": mit[i] if mit else None})
    return {"name": "TC 5.2 point source, Lambertian I = 1000 cos(theta) cd at 3 m", "kind": "direct",
            "reference": "CIE 171:2006 Table (via DDCI Iray report)", "rows": rows, "render_s": secs}


def case_iso_point(exe, outdir, mts):
    src, I = (0.0, 0.0, 3.0), 1000.0
    lights = [f'point_light("iso", pos=(0,0,3), cd={I}, radius=0)']
    xy = [(v[0], v[1]) for v in TC52.values()]
    names = list(TC52)
    meter = parse_meters(run_jolteon(exe, meter_script(lights, [(k, (x, y, 0.0)) for k, (x, y) in zip(names, xy)]))[0])
    render, secs, _ = floor_render(exe, lights, xy, 0.8, 16, "iso", outdir)
    mit = mts.iso_point(xy, I) if mts else None
    rows = [{"point": k, "ref_lx": point_cos((x, y, 0), (0, 0, 1), src, I), "meter_lx": meter[k]["total"],
             "render_lx": render[i], "mitsuba_lx": mit[i] if mit else None}
            for i, (k, (x, y)) in enumerate(zip(names, xy))]
    return {"name": "Isotropic point source, 1000 cd at 3 m (TC 5.2 grid)", "kind": "direct",
            "reference": "cosine inverse-square law", "rows": rows, "render_s": secs}


PANEL = dict(sx=2.0, sy=1.0, z=2.5, lumens=3000.0)


def panel_verts():
    hx, hy, z = PANEL["sx"] / 2, PANEL["sy"] / 2, PANEL["z"]
    return [(-hx, -hy, z), (hx, -hy, z), (hx, hy, z), (-hx, hy, z)]


def panel_luminance():
    return PANEL["lumens"] / (math.pi * PANEL["sx"] * PANEL["sy"])


def case_area_parallel(exe, outdir, mts):
    light = f'area_light("panel", size=({PANEL["sx"]},{PANEL["sy"]}), pos=(0,0,{PANEL["z"]}), target=(0,0,0), lumens={PANEL["lumens"]})'
    pts = [(x, y) for y in (0.0, 0.5, 1.0) for x in (0.0, 0.5, 1.0, 1.5, 2.0)]
    names = [f"P{x:g},{y:g}" for x, y in pts]
    meter = parse_meters(run_jolteon(exe, meter_script([light], [(n, (x, y, 0.0)) for n, (x, y) in zip(names, pts)]))[0])
    render, secs, _ = floor_render(exe, [light], pts, 0.8, 256, "panel_floor", outdir)
    mit = mts.panel_floor(pts) if mts else None
    Lv = panel_luminance()
    rows = [{"point": n, "ref_lx": lambert_polygon((x, y, 0), (0, 0, 1), panel_verts(), Lv), "meter_lx": meter[n]["total"],
             "render_lx": render[i], "mitsuba_lx": mit[i] if mit else None} for i, (n, (x, y)) in enumerate(zip(names, pts))]
    return {"name": "Lambertian 2 x 1 m panel, 3000 lm at 2.5 m -> parallel floor", "kind": "direct",
            "reference": "Lambert polygon formula (exact)", "rows": rows, "render_s": secs}


def case_area_perpendicular(exe, outdir, mts):
    light = f'area_light("panel", size=({PANEL["sx"]},{PANEL["sy"]}), pos=(0,0,{PANEL["z"]}), target=(0,0,0), lumens={PANEL["lumens"]})'
    wall_x, rho = 1.5, 0.8
    pts = [(y, z) for z in (0.5, 1.0, 1.5, 2.0) for y in (0.0, 0.5, 1.0)]
    names = [f"W{y:g},{z:g}" for y, z in pts]
    meter = parse_meters(run_jolteon(exe, meter_script([light], [(n, (wall_x, y, z)) for n, (y, z) in zip(names, pts)], normal=(-1, 0, 0)))[0])
    pos, tgt, res = (-2.0, 0.5, 1.25), (wall_x, 0.5, 1.25), 512
    fov = math.degrees(2 * math.atan(1.0 / (wall_x - pos[0])))
    script = "\n".join([
        BLACK_ENV,
        f"wall = box(0.2, 8, 6, at=({wall_x + 0.1},0,0), z0=-1) | {LAMBERT.format(r=rho)}",
        light,
        f"camera(fov={fov:.6f}, pos=({pos[0]},{pos[1]},{pos[2]}), target=({tgt[0]},{tgt[1]},{tgt[2]}))",
        f'render(engine="pt", res=({res},{res}), spp=256, bloom=0, denoise="off", bounces=1)',
    ])
    exr = os.path.join(outdir, "panel_wall.exr")
    _, _, secs = run_jolteon(exe, script, exr=exr)
    img = read_exr_rgb(exr)
    render = [lux_from_radiance(bilinear(img, *project((wall_x, y, z), pos, tgt, fov, res, res)), rho) for y, z in pts]
    mit = mts.panel_wall(pts, wall_x) if mts else None
    Lv = panel_luminance()
    rows = [{"point": n, "ref_lx": lambert_polygon((wall_x, y, z), (-1, 0, 0), panel_verts(), Lv), "meter_lx": meter[n]["total"],
             "render_lx": render[i], "mitsuba_lx": mit[i] if mit else None} for i, (n, (y, z)) in enumerate(zip(names, pts))]
    return {"name": "Same panel -> perpendicular wall at x = 1.5 m", "kind": "direct",
            "reference": "Lambert polygon formula (exact)", "rows": rows, "render_s": secs}


def case_sun(exe, outdir, mts):
    lux, el = 100000.0, 40.0
    light = f'sun_light("sun", az=30, el={el}, lux={lux}, angle=0.53)'
    pts = [(0.0, 0.0), (1.0, 0.5)]
    meter = parse_meters(run_jolteon(exe, meter_script([light], [(f"S{i}", (x, y, 0.0)) for i, (x, y) in enumerate(pts)]))[0])
    render, secs, _ = floor_render(exe, [light], pts, 0.5, 16, "sun", outdir)
    mit = mts.sun(pts, lux, el, 30.0) if mts else None
    ref = lux * math.sin(math.radians(el))
    rows = [{"point": f"S{i}", "ref_lx": ref, "meter_lx": meter[f"S{i}"]["total"], "render_lx": render[i],
             "mitsuba_lx": mit[i] if mit else None} for i in range(len(pts))]
    return {"name": "Sun, 100 000 lx at 40 deg elevation -> horizontal", "kind": "direct",
            "reference": "cosine law", "rows": rows, "render_s": secs}


def cube_faces(c, h):
    """(name, camera target, face normal into room, face center) for a cube of half-size h centred at c."""
    out = []
    for axis, name in ((0, "x"), (1, "y"), (2, "z")):
        for s in (1, -1):
            d = np.zeros(3); d[axis] = s
            out.append((("+" if s > 0 else "-") + name, tuple(np.add(c, d)), tuple(-d), tuple(np.add(c, d * h))))
    return out


def room_flux_render(exe, light, rho, outdir, tag, res=192, spp=64, bounces=16, seed=42):
    """Total flux (lm) landing on all six faces of a 4 m cube, from six 90-degree renders at its centre."""
    c, h = (0.0, 0.0, 2.0), 2.0
    total, secs = 0.0, 0.0
    face_avgs = {}
    for name, tgt, _, _ in cube_faces(c, h):
        script = "\n".join([
            BLACK_ENV,
            f"room = box(4, 4, 4, z0=0) | {LAMBERT.format(r=rho)}",
            light,
            f"camera(fov=90, pos=({c[0]},{c[1]},{c[2]}), target=({tgt[0]},{tgt[1]},{tgt[2]}))",
            f'render(engine="pt", res=({res},{res}), spp={spp}, bloom=0, denoise="off", bounces={bounces}, seed={seed})',
        ])
        exr = os.path.join(outdir, f"{tag}_{name}.exr")
        _, _, s = run_jolteon(exe, script, exr=exr)
        secs += s
        img = read_exr_rgb(exr)
        # A 90-degree view from the centre of a cube covers one face with equal area per pixel.
        e_avg = KM * math.pi * float(lum(img).mean()) / rho
        face_avgs[name] = e_avg
        total += e_avg * (2 * h) ** 2
    return total, face_avgs, secs


def meter_room_flux(exe, light, n=40, strata=16):
    """Direct flux (lm) onto the cube's six inner faces, integrating incident() over an n x n grid each."""
    c, h = np.array([0.0, 0.0, 2.0]), 2.0
    lines = [BLACK_ENV, "room = box(4, 4, 4, z0=0) | " + LAMBERT.format(r=0.5), light]
    k = 0
    for name, _, nrm, center in cube_faces(c, h):
        nrm = np.array(nrm)
        axes = [a for a in range(3) if nrm[a] == 0]
        for i in range(n):
            for j in range(n):
                p = np.array(center, float)
                p[axes[0]] += -h + (i + 0.5) * 2 * h / n
                p[axes[1]] += -h + (j + 0.5) * 2 * h / n
                p = p + nrm * 1e-3
                lines.append(f'incident("m{k}", pos=({p[0]:.6f},{p[1]:.6f},{p[2]:.6f}), normal=({nrm[0]:g},{nrm[1]:g},{nrm[2]:g}), strata={strata})')
                k += 1
    lines.append('render(engine="fast", res=(32,32))')
    out, _, secs = run_jolteon(exe, "\n".join(lines))
    m = parse_meters(out)
    assert len(m) == k, f"expected {k} readings, parsed {len(m)}"
    da = (2 * h / n) ** 2
    return sum(v["total"] for v in m.values()) * da, secs


FLUX_SOURCES = {
    # Isotropic 10 000 lm source at the cube centre (TC 5.8 geometry).
    "point": ("point 10 000 lm @ centre", 'point_light("lamp", pos=(0,0,2), lumens=10000, radius=0)', 10000.0),
    # A 5700 lm downlight, as in TC 5.4.2.2's electric-lighting flux check.
    "area": ("0.6 m downlight 5 700 lm", 'area_light("lum", size=(0.6,0.6), pos=(0.4,-0.3,3.8), target=(0.4,-0.3,0), lumens=5700)', 5700.0),
}


def case_flux(exe, outdir, mts, kind):
    label, light, phi = FLUX_SOURCES[kind]
    rows = []
    direct, s = meter_room_flux(exe, light)
    rows.append({"point": f"meter, direct: {label}", "ref_lm": phi, "measured_lm": direct, "meter_s": s})
    for rho, seed in ((0.2, 42), (0.5, 42), (0.7, 42), (0.7, 7)):
        tag = f"room_{kind}_{int(rho * 100)}_s{seed}"
        total, faces, secs = room_flux_render(exe, light, rho, outdir, tag, seed=seed)
        ref = phi / (1 - rho)
        row = {"point": f"render, rho={rho}, seed={seed}: {label}", "ref_lm": ref, "measured_lm": total, "render_s": secs,
               "bounce_truncation": rho ** 17}
        if mts and seed == 42:
            row["mitsuba_lm"] = mts.room_flux(light_kind=kind, phi=phi, rho=rho)
        if kind == "point":
            a = 96.0
            row["indirect_avg_lx"] = total / a - phi / a
            row["indirect_ref_lx"] = phi * rho / (a * (1 - rho))
            row["indirect_cie_lx"] = TC58_EAV.get(rho)
        rows.append(row)
    return {"name": f"Flux conservation in a closed 4 m cube, {label} (TC 5.4 / 5.8)", "kind": "flux",
            "reference": "Phi (direct) and Phi / (1 - rho) (all bounces); CIE TC 5.8 Eav", "rows": rows}


# ─── Portrait rigs set by meter (ISO 2720 incident readings) ─────────────────

HEAD = (0.0, 0.0, 1.6)
HEAD_R = 0.12


def portrait_script(key_cd, fill_cd, extra_lines, render_line, backdrop=True):
    lines = [
        BLACK_ENV,
        f"head = sphere({HEAD_R}, segs=192, at=({HEAD[0]},{HEAD[1]},{HEAD[2] - HEAD_R}), z0={HEAD[2] - HEAD_R}) | {LAMBERT.format(r=0.18)}",
    ]
    if backdrop:
        lines.append(f"stage = studio_cyclorama(size=10, color=(0.18,0.18,0.18), rough=1) | move(0, 3, 0)")
    lines += [
        f'key = area_light("key", size=(0.9,0.9), cd={key_cd}) | aim(head, az=60, el=25, dist=2.0)',
        f'fill = area_light("fill", size=(1.2,1.2), cd={fill_cd}) | aim(head, az=-20, el=5, dist=2.5)',
        "camera(fov=22, pos=(0,-1.5,1.6), target=(0,0,1.6))",
        *extra_lines,
        render_line,
    ]
    return "\n".join(lines)


def cheek(sign):
    a = math.radians(50.0) * sign
    n = np.array([math.sin(a), -math.cos(a), 0.0])
    return tuple(np.add(HEAD, n * HEAD_R)), tuple(n)


def portrait_meters(key_cd, fill_cd, exe, bounce=4096):
    (pk, nk), (pf, nf) = cheek(+1), cheek(-1)
    front = np.add(HEAD, np.array([0, -1.0, 0]) * HEAD_R)
    lines = [
        f'incident("key_side", pos=({pk[0]:.6f},{pk[1]:.6f},{pk[2]:.6f}), normal=({nk[0]:.6f},{nk[1]:.6f},{nk[2]:.6f}), bounce={bounce})',
        f'incident("fill_side", pos=({pf[0]:.6f},{pf[1]:.6f},{pf[2]:.6f}), normal=({nf[0]:.6f},{nf[1]:.6f},{nf[2]:.6f}), bounce={bounce})',
        f'incident("subject", pos=({front[0]:.6f},{front[1]:.6f},{front[2]:.6f}), facing="camera", bounce={bounce})',
    ]
    out, _, _ = run_jolteon(exe, portrait_script(key_cd, fill_cd, lines, 'render(engine="fast", res=(32,32))'))
    return parse_meters(out)


def case_portrait(exe, outdir, ratio):
    """Set the fill by meter so key-side : fill-side incident readings equal `ratio`, then check the render."""
    key = 400.0
    m0 = portrait_meters(key, 0.0, exe)
    m1 = portrait_meters(key, 100.0, exe)
    # Readings are affine in fill intensity (bounce included), so two readings solve the fill.
    k0, f0 = m0["key_side"]["total"], m0["fill_side"]["total"]
    dk, df = (m1["key_side"]["total"] - k0) / 100.0, (m1["fill_side"]["total"] - f0) / 100.0
    fill = (k0 - ratio * f0) / (ratio * df - dk)
    m = portrait_meters(key, fill, exe)
    metered = m["key_side"]["total"] / m["fill_side"]["total"]
    ev = m["subject"]["ev_hint"]
    res = 640
    pos, tgt, fov = (0, -1.5, 1.6), (0, 0, 1.6), 22.0
    exr = os.path.join(outdir, f"portrait_{ratio:g}to1.exr")
    png = os.path.join(outdir, f"portrait_{ratio:g}to1.png")
    script = portrait_script(key, fill, [], f'render(engine="pt", res=({res},{res}), spp=256, bloom=0, denoise="off", bounces=8, ev={ev:.3f}, tone="agx")')
    out, code, secs = run_jolteon(exe, script, exr=exr, png=png, strict=True)
    img = read_exr_rgb(exr)
    (pk, _), (pf, _) = cheek(+1), cheek(-1)
    lk = float(lum(bilinear(img, *project(pk, pos, tgt, fov, res, res))))
    lf = float(lum(bilinear(img, *project(pf, pos, tgt, fov, res, res))))
    strict_line = next((l for l in out.splitlines() if "strict=" in l), out.splitlines()[0] if out else "")
    return {"name": f"Portrait {ratio:g}:1 rig set by incident meter", "kind": "direct", "target_ratio": ratio,
            "key_cd": key, "fill_cd_solved": fill, "metered_ratio": metered, "render_ratio": lk / lf,
            "ev_from_meter": ev, "subject_lux": m["subject"]["total"], "ev100": m["subject"]["ev100"],
            "strict_exit": code, "strict_pass": code == 0 and "EXP_OK" not in out, "strict_line": strict_line.strip(),
            "png": os.path.relpath(png, ROOT), "render_s": secs}


# ─── Mitsuba 3 outside check ─────────────────────────────────────────────────

class Mitsuba:
    def __init__(self):
        import mitsuba as mi
        for v in ("llvm_ad_rgb", "scalar_rgb"):
            try:
                mi.set_variant(v); break
            except Exception:
                continue
        self.mi = mi
        self.variant = mi.variant()
        self.version = mi.__version__

    def _floor_scene(self, emitters, rho, pts, spp):
        mi = self.mi; T = mi.ScalarTransform4f
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 0.25
        # Mitsuba emitters are scene geometry, so the camera sits below every light to see the floor.
        cam_z = 2.0
        d = {"type": "scene", "integrator": {"type": "aov", "aovs": "p:position", "inner": {"type": "direct"}},
             "sensor": {"type": "perspective", "fov": math.degrees(2 * math.atan(half / cam_z)), "fov_axis": "y",
                        "to_world": T().look_at(origin=[cx, cy, cam_z], target=[cx, cy, 0.0], up=[0, 1, 0]),
                        "film": {"type": "hdrfilm", "width": 256, "height": 256, "pixel_format": "rgb", "rfilter": {"type": "box"}},
                        "sampler": {"type": "independent", "sample_count": spp}},
             "floor": {"type": "rectangle", "to_world": T().scale([6, 6, 1]),
                       "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [rho] * 3}}}}
        d.update(emitters)
        return d

    def _read_points(self, scene_dict, pts, rho, z=None, plane_axis=2, plane_val=0.0):
        mi = self.mi
        img = np.array(mi.render(mi.load_dict(scene_dict)))
        rgb, pos = img[..., :3], img[..., 3:6]
        out = []
        for p in pts:
            target = np.array(p, float)
            dist = np.linalg.norm(pos - target, axis=-1)
            iy, ix = np.unravel_index(np.argmin(dist), dist.shape)
            sl = (slice(max(iy - 3, 0), iy + 4), slice(max(ix - 3, 0), ix + 4))
            P = pos[sl].reshape(-1, 3); Y = lum(rgb[sl]).reshape(-1)
            free = [a for a in range(3) if a != plane_axis]
            A = np.c_[np.ones(len(P)), P[:, free[0]], P[:, free[1]]]
            coef = np.linalg.lstsq(A, Y, rcond=None)[0]
            y = coef @ [1, target[free[0]], target[free[1]]]
            out.append(KM * math.pi * y / rho)
        return out

    def tc52(self, pts):
        T = self.mi.ScalarTransform4f
        size, I = 0.01, 1000.0 / KM
        em = {"lum": {"type": "rectangle", "to_world": T().translate([0, 0, 3]) @ T().rotate([1, 0, 0], 180) @ T().scale([size / 2, size / 2, 1]),
                      "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [I / size ** 2] * 3}}}}
        return self._read_points(self._floor_scene(em, 0.8, pts, 256), [(x, y, 0) for x, y in pts], 0.8)

    def iso_point(self, pts, I):
        em = {"iso": {"type": "point", "position": [0, 0, 3], "intensity": {"type": "rgb", "value": [I / KM] * 3}}}
        return self._read_points(self._floor_scene(em, 0.8, pts, 16), [(x, y, 0) for x, y in pts], 0.8)

    def _panel(self):
        T = self.mi.ScalarTransform4f
        L = PANEL["lumens"] / KM / (math.pi * PANEL["sx"] * PANEL["sy"])
        return {"panel": {"type": "rectangle",
                          "to_world": T().translate([0, 0, PANEL["z"]]) @ T().rotate([1, 0, 0], 180) @ T().scale([PANEL["sx"] / 2, PANEL["sy"] / 2, 1]),
                          "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [L] * 3}}}}

    def panel_floor(self, pts):
        return self._read_points(self._floor_scene(self._panel(), 0.8, pts, 1024), [(x, y, 0) for x, y in pts], 0.8)

    def panel_wall(self, pts, wall_x):
        mi = self.mi; T = mi.ScalarTransform4f
        d = self._floor_scene(self._panel(), 0.8, [(0, 0), (1, 1)], 1024)
        del d["floor"]
        d["sensor"]["to_world"] = T().look_at(origin=[-2.0, 0.5, 1.25], target=[wall_x, 0.5, 1.25], up=[0, 0, 1])
        d["sensor"]["fov"] = math.degrees(2 * math.atan(1.0 / (wall_x + 2.0)))
        d["wall"] = {"type": "rectangle", "to_world": T().translate([wall_x, 0, 1.5]) @ T().rotate([0, 1, 0], -90) @ T().scale([4, 4, 1]),
                     "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.8] * 3}}}
        return self._read_points(d, [(wall_x, y, z) for y, z in pts], 0.8, plane_axis=0)

    def sun(self, pts, lux, el, az):
        a, e = math.radians(az), math.radians(el)
        to_sun = [math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]
        em = {"sun": {"type": "directional", "direction": [-c for c in to_sun], "irradiance": {"type": "rgb", "value": [lux / KM] * 3}}}
        return self._read_points(self._floor_scene(em, 0.5, pts, 16), [(x, y, 0) for x, y in pts], 0.5)

    def room_flux(self, light_kind, phi, rho, res=96, spp=128):
        mi = self.mi; T = mi.ScalarTransform4f
        c = np.array([0.0, 0.0, 2.0])
        if light_kind == "point":
            em = {"type": "point", "position": c.tolist(), "intensity": {"type": "rgb", "value": [phi / KM / (4 * math.pi)] * 3}}
        else:
            L = phi / KM / (math.pi * 0.36)
            # Jolteon's analytic area lights are invisible to the camera and do not occlude:
            # match that with a null BSDF on the emitter and hide_emitters on the integrator.
            em = {"type": "rectangle", "to_world": T().translate([0.4, -0.3, 3.8]) @ T().rotate([1, 0, 0], 180) @ T().scale([0.3, 0.3, 1]),
                  "bsdf": {"type": "null"},
                  "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [L] * 3}}}
        total = 0.0
        for _, tgt, _, _ in cube_faces(tuple(c), 2.0):
            up = [0, 0, 1] if abs(np.subtract(tgt, c)[2]) < 0.5 else [0, 1, 0]
            d = {"type": "scene", "integrator": {"type": "path", "max_depth": -1, "rr_depth": 64, "hide_emitters": True},
                 "sensor": {"type": "perspective", "fov": 90, "to_world": T().look_at(origin=c.tolist(), target=list(tgt), up=up),
                            "film": {"type": "hdrfilm", "width": res, "height": res, "pixel_format": "rgb", "rfilter": {"type": "box"}},
                            "sampler": {"type": "independent", "sample_count": spp}},
                 "room": {"type": "cube", "flip_normals": True, "to_world": T().translate(c.tolist()) @ T().scale(2.0),
                          "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [rho] * 3}}},
                 "light": em}
            img = np.array(mi.render(mi.load_dict(d)))
            # Mitsuba scalar mode can emit a rare NaN sample; drop those pixels rather than the face.
            total += KM * math.pi * float(np.nanmean(lum(img[..., :3]))) / rho * 16.0
        return total


# ─── Report ──────────────────────────────────────────────────────────────────

def grade(case):
    tol = FLUX_TOL if case["kind"] == "flux" else DIRECT_TOL
    worst = {}
    for row in case.get("rows", []):
        ref = row.get("ref_lx", row.get("ref_lm"))
        for key in ("meter_lx", "render_lx", "mitsuba_lx", "measured_lm", "mitsuba_lm"):
            if row.get(key) is not None:
                e = abs(rel(row[key], ref))
                row[key.replace("_lx", "_err").replace("_lm", "_err")] = rel(row[key], ref)
                src = key.split("_")[0]
                worst[src] = max(worst.get(src, 0.0), e)
    if "target_ratio" in case:
        worst["meter"] = abs(rel(case["metered_ratio"], case["target_ratio"]))
        worst["render"] = abs(rel(case["render_ratio"], case["target_ratio"]))
    case["tolerance"] = tol
    case["worst_err"] = worst
    case["pass"] = all(v <= tol for v in worst.values()) and case.get("strict_pass", True)
    return case


CASES = {
    "tc52": lambda exe, work, mts: case_tc52(exe, work, mts),
    "iso": lambda exe, work, mts: case_iso_point(exe, work, mts),
    "panel_floor": lambda exe, work, mts: case_area_parallel(exe, work, mts),
    "panel_wall": lambda exe, work, mts: case_area_perpendicular(exe, work, mts),
    "sun": lambda exe, work, mts: case_sun(exe, work, mts),
    "flux_point": lambda exe, work, mts: case_flux(exe, work, mts, "point"),
    "flux_area": lambda exe, work, mts: case_flux(exe, work, mts, "area"),
    "portrait2": lambda exe, work, mts: case_portrait(exe, work, 2.0),
    "portrait4": lambda exe, work, mts: case_portrait(exe, work, 4.0),
}


def describe(c):
    if "target_ratio" in c:
        return (f"metered {c['metered_ratio']:.4f}:1, rendered {c['render_ratio']:.4f}:1, fill {c['fill_cd_solved']:.1f} cd, "
                f"ev {c['ev_from_meter']:+.2f}, strict exit {c['strict_exit']}")
    return "worst " + ", ".join(f"{k} {v * 100:.3f}%" for k, v in c["worst_err"].items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jolteon", default=os.path.join(ROOT, "target", "release", "jolteon"))
    ap.add_argument("--no-mitsuba", action="store_true")
    ap.add_argument("--only", default=",".join(CASES), help="comma-separated subset of: " + ", ".join(CASES))
    ap.add_argument("--threads", type=int, default=2, help="Mitsuba render threads")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results", "photometry_cie171.json"))
    ap.add_argument("--work", default=os.path.join(ROOT, "out", "photometry"))
    args = ap.parse_args()
    if not os.path.exists(args.jolteon):
        sys.exit(f"jolteon binary not found at {args.jolteon}; run: cargo build --release --bin jolteon")
    os.makedirs(args.work, exist_ok=True)

    mts = None
    if not args.no_mitsuba:
        try:
            mts = Mitsuba()
            import drjit as dr
            dr.set_thread_count(args.threads)
            print(f"Mitsuba {mts.version} ({mts.variant}, {args.threads} threads)")
        except ImportError:
            print("Mitsuba 3 not installed; skipping the outside check (pip install mitsuba)")

    # Results accumulate across runs, keyed by case, and are saved after every case.
    report = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            report = json.load(f)
    done = report.get("cases", {})
    for key in args.only.split(","):
        t0 = time.time()
        c = grade(CASES[key](args.jolteon, args.work, mts))
        c["seconds"] = round(time.time() - t0, 1)
        done[key] = c
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {c['name']}: {describe(c)}  ({c['seconds']}s)", flush=True)
        report = {"date": time.strftime("%Y-%m-%d"), "jolteon": os.path.relpath(args.jolteon, ROOT),
                  "mitsuba": f"{mts.version} {mts.variant}" if mts else report.get("mitsuba"), "lumens_per_watt": KM,
                  "direct_tolerance": DIRECT_TOL, "flux_tolerance": FLUX_TOL,
                  "complete": sorted(done) == sorted(CASES),
                  "all_pass": all(c["pass"] for c in done.values()), "cases": done}
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
    print(f"\n{len(done)}/{len(CASES)} cases recorded, {'all pass' if report['all_pass'] else 'SOME FAIL'} -> {os.path.relpath(args.out, ROOT)}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
