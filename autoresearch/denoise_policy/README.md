# CPU denoiser pass selection

This experiment learns one integer pass budget from 1 to 5 per 16×16 tile for Jolteon's 5×5 à-trous filter. The 140-byte policy has six inputs, eight ReLU units and five output scores. The 88 weights use signed bytes and the 13 biases use little-endian signed 32-bit integers. Input quantization uses floating-point framebuffer statistics. The network itself uses integer arithmetic.

## Reproduce the Colab experiment

Use a Colab CPU runtime with this checkout, its six example scenes and their assets, a recent stable Rust toolchain, NumPy and CPU PyTorch. Run from the repository root in a shell cell.

```sh
python autoresearch/denoise_policy/build.py /content/policy-build
python autoresearch/denoise_policy/study.py /content/policy-data /content/policy-build/target/release/pilot
```

The build script instruments a scratch copy of the current renderer. The study renders an independent 256-sample reference and 2- and 8-sample inputs for each scene with adaptive sampling disabled. For each of the six held-out scenes it trains on both sample counts from the other five. It also saves a final research checkpoint trained on all six alongside the fold-specific weights and raw timings.

## Measurements

The training labels use per-tile mean absolute error on RGB compressed by `x / (1 + x)`, plus half the mean absolute error on adjacent-pixel gradients. The hindsight schedule picks the earliest full-frame intermediate pass within the five-pass tile loss times 1.02 plus 0.0005. This schedule is then executed in the mixed-pass kernel. Once a tile stops, its latest color and variance remain visible to neighboring tiles. Empty and bypassed pixels are excluded from the weighted pass count.

The fixed-pass baseline and one-threshold variance rule are fitted on the same training folds and cost used for the MLP. Runtime measurements cover feature extraction, quantized inference and denoising. Each reported filter time is the median of five runs after warm-up, with method order rotated. Cached frame timings are medians of three runs through path tracing, filtering, post-processing and audit, reusing the scene BVH and lighting cache. A separate boundary metric measures gradient error across tile edges against the reference. Aggregate results weight the 12 scene/sample combinations equally.

`results.json` records scene-level quality and denoising timings. Each sample's `frames.csv` contains the individual cached frame timings. `model.bin` in a scene folder is its held-out model. The final `pass_policy_int8.bin` is fit on all scenes and is intended for further testing. The native harness checks the all-five-pass output against the original filter and checks its quantized predictions against the training program. To compare WASM predictions, run the following with the Rust WASM target and Node installed.

```sh
python autoresearch/denoise_policy/check_wasm.py out/denoise_policy/pass-policy-results.zip
```

## Colab results

Two runs on an AMD EPYC 7B12 used the same held-out weights and opposite scene orders. The policy used 4.63 passes averaged over filterable pixels, compared with 5 for stock and 4.84 for the fitted variance rule. Mean learned filter time fell by 7.0% and 10.5% versus stock. Relative to the research implementation running a fixed five passes, the reductions were 2.4% and 5.9%. Cached frame time fell by 2.7% and 0.7% versus stock. Mean color error fell by 1.13% and mean gradient error across tile boundaries fell by 0.71%.

In the timber gallery at 8 samples per pixel, color error fell 5.09%. At the same sample count in the concrete pavilion, boundary gradient error rose 2.15%. All 880 held-out tile decisions matched from the same quantized inputs on x86-64, arm64 and WASM. These are pilot results at 160 pixels wide. The report includes each scene and both timing runs. [Benchmark report](../../bench/results/denoise_policy_colab.json)
