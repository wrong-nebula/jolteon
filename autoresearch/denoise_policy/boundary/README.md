# Boundary-only smoothing

The frozen 140-byte tile policy produces 16×16 integer pass budgets. This experiment builds scanline spans for each filter pass. When neighboring tiles agree, the renderer processes or skips the entire span without allocating interpolation weights. Where budgets differ, it stores fixed-point weights only for that transition. A skipped span copies its unchanged color and variance together. Full spans run the original filter taps. Fractional spans use the same partial-pass color and variance blend as the dense smooth implementation.

Two widths are measured. An eight-pixel radius on either side of an unequal boundary reproduces center-to-center interpolation. A four-pixel radius leaves a larger fixed-budget region inside each tile. The two-dimensional interpolation handles corners, partial edge tiles, and adjacent boundaries meeting at different pass budgets.

## Colab benchmark

Use a fresh output directory, a recent stable Rust toolchain, Python, NumPy, and the SheenChair GLB at `bench/cc0_assets/SheenChair.glb`. Run from the checkout root.

```sh
python autoresearch/denoise_policy/boundary/run.py /content/build /content/data
python autoresearch/denoise_policy/boundary/score.py /content/build /content/data
```

Every method renders the same four samples per pixel on the assembly and chair at 1920×1080 and 3840×2160. Each case has four rounds. The order balances measurement positions and immediate predecessors across rounds. Full-frame time includes a fresh BVH and lighting setup, tracing, feature extraction and inference when applicable, filtering, tone mapping and audit. Scene import, image encoding, disk I/O and coverage instrumentation are outside the timer. All methods use the CPU full-buffer path. PNG-only streaming exports omit this filter.

The full-image hashes verify dense/sparse parity for the eight-pixel radius. The narrower radius is scored against independent 256-sample references on the original failing boundaries, a common set of stress segments selected for both sparse variants, and 25 fixed windows in each frame. The weight coverage is the share of frame pixels for which the sparse planner stored an interpolated budget. Span indexes are additional storage. The scratch build contains a dense-versus-sparse filter regression test.

## Results

Median full-frame seconds from four rounds on a Colab Intel Xeon at 2.20 GHz with two logical CPUs. The final column gives the fraction of pixels with a stored weight for the eight-pixel radius.

| Scene | Resolution | Stock | Dense ±8 px | Boundary ±8 px | Boundary ±4 px | Weight coverage |
|---|---|---:|---:|---:|---:|---:|
| Assembly | 1920×1080 | 36.53 | 37.30 | 36.54 | 37.78 | 4.66% |
| Chair | 1920×1080 | 5.43 | 5.95 | 5.63 | 6.78 | 4.52% |
| Assembly | 3840×2160 | 142.97 | 140.45 | 142.05 | 145.06 | 2.56% |
| Chair | 3840×2160 | 21.71 | 22.49 | 22.85 | 22.27 | 2.26% |

The eight-pixel boundary filter matched the dense output byte for byte on all four frames. On the original assembly ring, its gradient error against the 256-sample reference was 2.75 at 1080p and 2.35 at 4K. The four-pixel radius increased those errors to 3.15 and 2.54. Across the sampled 4K assembly stress segments, the largest excess over stock was 3.00 display levels for the eight-pixel radius and 3.10 for the four-pixel radius.

Keep stock as the default. The eight-pixel boundary filter beat stock in three of four 4K assembly rounds, with a median paired improvement of 0.53%. Dense smoothing was faster in all four rounds on that case. Both boundary variants had higher median full-frame times than stock on both chair renders. The four-pixel radius had higher median times than stock on both assembly renders as well.

[Raw timings, hashes and quality measurements](../../../bench/results/denoise_policy_boundary_colab.json) · [Ring crops](../../../bench/results/denoise_policy_boundary_seams.webp)
