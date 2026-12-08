# Production-resolution CPU pass-policy benchmark

The workloads are a machined assembly with glossy metal, glass and a floor, and Khronos's SheenChair glTF asset. Both scenes are absent from the checkpoint's six training scenes. The benchmark checks the SHA-256 of the frozen 140-byte model before rendering.

## Full-frame time

The two methods render identical samples, with stock five-pass filtering or the learned 16×16 tile budgets. Each timing includes a fresh BVH and environment build, path tracing, filter feature extraction and inference when enabled, tone mapping, and the audit. Scene parsing, mesh import, image encoding and disk writes are outside the timer. Explicit fixed exposure, no bloom and fixed samples make comparisons against sparse high-sample references possible. Pair order alternates. The fine-grained entries in each case report give seconds and order for every frame.

For native CPU PNG-only exports above 2,000,000 pixels, the CLI switches to streaming scanline bands. This route omits the full-buffer à-trous filter. The timed route exercises full-buffer renders such as the image-production stage of a CPU render requesting EXR.

## Tile-boundary artifacts

For each frame, measure RGB gradient changes over every horizontal and vertical 16-pixel boundary and on the subset with different budgets. Generate independent 256-sample references at original pixel coordinates for 25 predetermined 64×64 windows spaced over each frame, plus up to six nonoverlapping stress windows chosen for large aggregate changes in grid gradients. Reference windows use the original projection, exposure, tone mapper and global dither coordinates.

In the reference windows, the error of a gradient is the absolute difference between the tested and reference signed adjacent-pixel gradients, averaged over RGB. The off-grid control is sampled at the parallel half-tile lines, eight pixels from the boundary. Values are display RGB code values on a 0–255 scale. The reports keep the representative grid and deliberately selected stress windows separate. The previews show the largest measured boundary regressions among the sampled windows. The difference panel is amplified eightfold.

## Reproduce on Colab

Use a CPU runtime with Rust, Python, NumPy and Pillow. Place the SheenChair GLB at `bench/cc0_assets/SheenChair.glb` in the checkout. From its root run the following shell commands. Use a fresh output directory for an independent timing run.

```sh
python autoresearch/denoise_policy/production/run.py /content/prod-build /content/prod-data
python autoresearch/denoise_policy/production/artifacts.py /content/prod-build /content/prod-data
```

For the targeted seam test, run `python autoresearch/denoise_policy/production/transitions.py /content/prod-build /content/prod-data`. It selects three disjoint windows per case by the largest stock-to-policy gradient changes along 16-pixel segments separating unequal budgets. At each selected segment it compares stock and policy against a 256-sample reference and against the same error measurements on two parallel control lines eight pixels away. These targeted observations measure the severity of a failure and do not estimate its prevalence.

## Alternate tile layouts

`build_layouts.py /content/prod-build` adds the layout comparison binary to the scratch build. The rectangular configurations are 32×8 and 8×32, both equal in area to 16×16. The adaptive layout begins with 32×32 regions. It samples object IDs, roughness and depth at four-pixel intervals and splits horizontally or vertically across detected discontinuities down to a minimum side of eight pixels. A split prioritizes the direction with more discontinuities. All configurations use the same six features, quantization and frozen weights. Only the tile extent and budget lookup change.

For each held-out scene, run the layout binary with its scene path, a `layouts` subdirectory under its existing production case output, the checkpoint path, width, height, samples and number of rounds. The study used two mirrored rounds on the assembly and four on the chair, at 1920×1080 and four samples. Then run `python autoresearch/denoise_policy/production/layout_quality.py /content/prod-build /content/prod-data`. It first checks square-tile pixel parity with the original run. It compares every layout on the same 25 reference windows, the original worst square seam, and a common pool of the strongest changed eight-pixel transitions from each layout. The worst sampled transition is a stress statistic.

## Decision

Keep stock five-pass filtering as the default. The 140-byte square policy reduced full-frame time by a median paired 1.61% on the 4K assembly. The 4K chair was essentially tied. A hard pass transition under the ring increased gradient error by 10.73 display levels at 1080p and by 9.21 at 4K. At 1080p the wide layout reduced the increase on that original segment to 0.02, but a different sampled segment still rose by 11.71. The adaptive layout reduced the original increase to 6.23. The measurements apply to this frozen checkpoint.

[Production timings and seam measurements](../../../bench/results/denoise_policy_production_colab.json) · [Layout comparison](../../../bench/results/denoise_policy_layouts_colab.json) · [Example crops](../../../bench/results/denoise_policy_layouts.webp)
