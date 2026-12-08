"""Train and measure five-pass CPU denoiser policies. Run this in the checkout on Colab."""
import argparse
import csv
import json
import platform
import statistics
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["stock", "fixed", "variance", "learned", "hindsight"]
PASSES = np.arange(1, 6)
TILE = 16


def load_image(path):
    raw = np.fromfile(path, dtype="<f4").reshape(-1, 160, 3)
    assert np.isfinite(raw).all() and raw.min() >= 0, path
    return raw / (1 + raw)


def tile_means(image):
    h, w = image.shape
    return image.reshape(h // TILE, TILE, w // TILE, TILE).mean((1, 3)).reshape(-1)


def errors(image, reference):
    diff = image - reference
    color = abs(diff).mean(2)
    dx = abs(np.diff(diff, axis=1)).mean(2)
    dy = abs(np.diff(diff, axis=0)).mean(2)
    gradient = (np.pad(dx, ((0, 0), (1, 0))) + np.pad(dy, ((1, 0), (0, 0)))) / 2
    seams = np.concatenate([dx[:, TILE-1::TILE].flatten(), dy[TILE-1::TILE, :].flatten()])
    return tile_means(color + 0.5 * gradient), float(color.mean()), float(seams.mean())


def read_scene(folder):
    reference = load_image(folder / "reference.rgb")
    xs, costs = [], []
    for spp in (2, 8):
        sample = folder / str(spp)
        x = np.fromfile(sample / "input.u8", dtype=np.uint8).reshape(-1, 6)
        losses = np.stack([errors(load_image(sample/f"p{p}.rgb"), reference)[0] for p in PASSES], axis=1)
        # Accept a tile within 2% of the stock edge-aware loss, plus half a millilevel
        # of compressed radiance to avoid treating near-zero differences as artifacts.
        tolerance = 0.0005 + 0.02 * losses[:, -1:]
        excess = np.maximum(0, (losses - losses[:, -1:]) / tolerance - 1)
        target = (excess == 0).argmax(1) + 1
        target.astype("u1").tofile(sample / "hindsight.u8")
        cost = excess + (PASSES - 1) * 0.025
        xs.append(x)
        costs.append(cost)
    return np.concatenate(xs), np.concatenate(costs)


def fit(x, costs):
    # Ignore tiles the stock kernel already bypasses, even in its full configuration.
    active = x[:, 1] > 0
    x = x[active]
    costs = costs[active]
    fixed = int(1 + costs.mean(0).argmin())
    # Fit a one-threshold rule on exactly the same inputs, folds and objective.
    best = np.inf
    lookup = np.full(128, fixed, dtype=np.uint8)
    for t in range(1, 128):
        lo = x[:, 0] < t
        if lo.all() or not lo.any():
            continue
        a, b = costs[lo].sum(0), costs[~lo].sum(0)
        if a.min() + b.min() < best:
            best = a.min() + b.min()
            lookup = np.where(np.arange(128) < t, 1+a.argmin(), 1+b.argmin()).astype("u1")
    torch.manual_seed(41)
    net = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 5))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.015)
    xt = torch.tensor(x / 127, dtype=torch.float32)
    ct = torch.tensor(costs, dtype=torch.float32)
    for _ in range(1200):
        logits = net(xt)
        loss = (logits.softmax(1) * ct).sum(1).mean() + (logits**2).mean()*0.00002
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    w1, b1, w2, b2 = [p.detach().numpy() for p in net.parameters()]
    s1, s2 = abs(w1).max()/127, abs(w2).max()/127
    w1 = np.rint(w1/s1).astype("i1")
    b1 = np.rint(b1*127/s1).astype("<i4")
    w2 = np.rint(w2/s2).astype("i1")
    b2 = np.rint(b2*127/(s1*s2)).astype("<i4")
    return (w1, b1, w2, b2), fixed, lookup


def predict(model, x):
    w1, b1, w2, b2 = model
    hidden = np.maximum(0, x.astype("i4") @ w1.T + b1)
    return (1 + (hidden @ w2.T + b2).argmax(1)).astype("u1")


def train(data):
    torch.set_num_threads(1)
    folders = sorted(p for p in data.iterdir() if (p/"reference.rgb").exists())
    if len(folders) < 3:
        raise ValueError("At least three complete scene families are required")
    samples = {folder: read_scene(folder) for folder in folders}
    for folder in folders:
        other = [samples[f] for f in folders if f != folder]
        model, fixed, variance = fit(*(np.concatenate(parts) for parts in zip(*other)))
        (folder/"model.bin").write_bytes(b"".join(a.tobytes() for a in model))
        variance.tofile(folder/"variance.bin")
        np.array([fixed], dtype="u1").tofile(folder/"fixed.u8")
        for spp in (2, 8):
            point = folder/str(spp)
            x = np.fromfile(point/"input.u8", dtype="u1").reshape(-1,6)
            predict(model, x).tofile(point/"predicted.u8")


    final_model, _, _ = fit(*(np.concatenate(parts) for parts in zip(*samples.values())))
    (data/"pass_policy_int8.bin").write_bytes(b"".join(a.tobytes() for a in final_model))


def report(data):
    rows = []
    for folder in sorted(p for p in data.iterdir() if (p/"reference.rgb").exists()):
        reference = load_image(folder/"reference.rgb")
        for spp in (2, 8):
            point = folder/str(spp)
            with (point/"timing.csv").open() as f:
                timings = list(csv.DictReader(f))
            for name in NAMES:
                trials = [t for t in timings if t["method"] == name]
                ms = statistics.median(float(t["filter_ms"]) for t in trials)
                trace = float(trials[0]["trace_ms"])
                x = np.fromfile(point/"input.u8",dtype="u1").reshape(-1,6)
                active = x[:,1].astype(float)
                if name == "stock":
                    passes = np.full(len(x),5)
                elif name == "fixed":
                    passes = np.full(len(x),(folder/"fixed.u8").read_bytes()[0])
                elif name == "variance":
                    passes = np.fromfile(folder/"variance.bin",dtype="u1")[x[:,0]]
                else:
                    passes = np.fromfile(point/("predicted.u8" if name=="learned" else "hindsight.u8"),dtype="u1")
                _, color, seam = errors(load_image(point/f"{name}.rgb"),reference)
                rows.append(dict(scene=folder.name, spp=spp, method=name, color=color,
                                 boundary_gradient=seam, filter_ms=ms, trace_plus_filter_ms=ms+trace,
                                 active_pixel_weighted_passes=float(np.average(passes,weights=active))))
    summary = {}
    for name in NAMES:
        group = [r for r in rows if r["method"] == name]
        summary[name] = {k:statistics.mean(r[k] for r in group) for k in
                         ("color","boundary_gradient","filter_ms","trace_plus_filter_ms","active_pixel_weighted_passes")}
    paired = []
    for row in (r for r in rows if r["method"]=="stock"):
        other = next(r for r in rows if r["scene"]==row["scene"] and r["spp"]==row["spp"] and r["method"]=="learned")
        paired.append({**{k:row[k] for k in ("scene","spp")}, **{k+"_change_pct":100*(other[k]/row[k]-1) for k in ("color","boundary_gradient","filter_ms")}})
    for name in ("stock", "learned", "variance"):
        medians = []
        for path in sorted(data.glob("*/*/frames.csv")):
            with path.open() as f:
                values = [float(r["ms"]) for r in csv.DictReader(f) if r["method"] == name]
            medians.append(statistics.median(values))
        summary[name]["cached_frame_ms"] = statistics.mean(medians)
    result = dict(hardware=platform.machine(), platform=platform.platform(), torch=torch.__version__,
                  coefficients_bytes=140, reference_spp=256, tile_size=16, split="leave one entire scene out",
                  summary=summary, learned_vs_stock=paired, measurements=rows)
    (data/"results.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--reuse-collection", action="store_true")
    args = parser.parse_args()
    data = args.data.resolve()
    data.mkdir(parents=True, exist_ok=True)
    scenes = sorted((ROOT/"examples/scenes").glob("[!._]*.jolt")) + [
        ROOT/"examples/studio_showcase_pt.jolt", ROOT/"examples/programmable_glass.jolt"]
    if not args.reuse_collection:
        for s in scenes:
            subprocess.run([args.pilot,"collect",s,data], check=True)
    train(data)
    for s in scenes:
        subprocess.run([args.pilot,"evaluate",s,data],check=True)
    report(data)
