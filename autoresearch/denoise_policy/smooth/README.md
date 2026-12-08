# Smooth pass budgets

This experiment uses the existing 140-byte checkpoint and its 16×16 tile features. The hard policy freezes every pixel in a tile after the same integer pass. The smooth variant bilinearly interpolates the four surrounding tile-center budgets, extending the nearest tile at image edges. The resulting pass count is stored in a one-byte fixed-point map with 1/32-pass resolution. A budget of 3.5 runs three passes, blends the input and output of the fourth equally, and skips the fifth. The filter also blends its variance estimate for that partial pass. Object-ID checks and the underlying à-trous taps are shared with the hard implementation.

The extra map takes 2,073,600 bytes at 1920×1080 and 8,294,400 bytes at 3840×2160. The code builds an experimental binary in a scratch checkout. The checkpoint and production renderer defaults retain their original settings.

## Reproduce

With the SheenChair GLB at `bench/cc0_assets/SheenChair.glb`, a stable Rust toolchain, Python and NumPy, run from the checkout root on a Colab CPU runtime. Use a fresh output directory.

```sh
python autoresearch/denoise_policy/smooth/run.py /content/smooth-build /content/smooth-data
python autoresearch/denoise_policy/smooth/evaluate.py /content/smooth-build /content/smooth-data
```

The timing run renders the assembly and chair at 1080p with two repetitions per method, reversing the order, and the assembly at 4K once per method. All cases use the same four samples per pixel. Full-frame time includes fresh BVH and lighting setup, tracing, model inference when applicable, denoising, tone mapping and audit. Import and file I/O are excluded.

The image check measures the previously identified seams as well as six stress segments selected independently from each of the hard and smooth images. The search includes grid lines and lines four, eight and twelve pixels from the grid. Each method is evaluated on the union using independent 256-sample reference rays at the original pixel coordinates. Nearby parallel control lines reveal changes away from the exact boundary. The 25 regularly spaced reference windows from the production study give a separate view of typical image quality. Errors are mean absolute differences in RGB values or signed adjacent-pixel gradients on a 0–255 display scale.

To check full-kernel parity on uniform budgets, run `cargo test --release -p pilot --bin smooth` in the completed scratch build. It compares the smooth and fixed filters on a 33×19 framebuffer with object edges, background pixels and bypassed surfaces, for both filter modes and budgets from one to five.

See `pass_blend.rs` for the spatial interpolation and `build_smooth.py` for its application to the shared production filter.

## Colab result

Smoothing reduced error on the original ring boundary from 12.48 to 2.75 at 1080p and from 11.58 to 2.35 at 4K. Stock scored 1.75 and 2.38, respectively. Across the pooled stress segments, the largest observed excess over stock fell from 10.73 to 1.00 at 1080p and from 9.21 to 3.00 at 4K. On the held-out chair it fell from 1.48 to 0.19.

Median full-frame times in seconds for stock / hard / smooth were 21.30 / 21.28 / 20.96 for the 1080p assembly and 3.38 / 3.21 / 3.66 for the 1080p chair. The single 4K assembly run took 89.84 / 81.94 / 85.38 seconds. The 4K filter itself took 34.49 / 35.08 / 36.88 seconds, so the shorter smooth frame versus stock cannot be attributed to faster filtering. Use smoothing for subsequent adaptive-policy experiments and keep the stock default.

[Per-segment errors and timings](../../../bench/results/denoise_policy_smooth_colab.json) · [Original seam crops](../../../bench/results/denoise_policy_smooth_seams.webp)
