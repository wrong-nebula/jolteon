# Radiant in Jolteon on ten Blender scenes

Cornell Box was the first scene tested. Radiant's three-bounce prediction restored some indirect light to the ceiling and reduced displayed RGB error against Cycles by 8.5% relative to switching diffuse bounce off. The front box and its shadow stayed too dark. Jolteon's ordinary path tracer produced a closer, grainier image at the same 16-sample cap.

![Cornell Box in Cycles, with diffuse bounce off, with Radiant, and with normal path tracing](../results/radiant_cornell.webp)

Classroom had the other clear gain. Its error dropped from 29.69 to 27.85, and 68% of its displayed pixels changed. On the remaining eight scenes, enabling Radiant changed mean error by less than 0.25 on a 0–255 scale in either direction. Across ten equally weighted scenes, mean error was 23.06 with diffuse bounce off, 22.68 with Radiant, and 20.12 with ordinary path tracing. The two lower Radiant errors relative to path tracing on BMW27 and Cube Diorama were already present in the bounce-off control.

[Ten-scene image comparison](../results/radiant_ten_scenes.webp) · [Per-scene measurements, input hashes, and GPU details](../results/radiant_jolteon.json)

## Quality and timing on Apple M1

The three quality columns give mean absolute RGB error against independent Blender 5.3 Cycles CPU references at 128 samples per pixel. Lower is better. Each scene uses the suite's 320-pixel long edge, a common gray background for alpha, and authored display settings. Jolteon used seed 173, adaptive sampling up to 16 spp, and no denoiser. Cycles used seed 4153 with adaptive sampling and denoising disabled. The base-color file uses the suite's automatic framing because it has no camera. Cube Diorama uses the suite's enabled render layer.

| Scene | Bounce off | Radiant | Path | GPU update ms | Radiant frame ms | Path frame ms |
|---|---:|---:|---:|---:|---:|---:|
| Cornell Box | 27.49 | 25.16 | 11.64 | 4.13 | 511 | 516 |
| Base color | 57.96 | 58.19 | 57.99 | 3.38 | 45 | 37 |
| Depth of field | 2.44 | 2.44 | 2.44 | 4.26 | 193 | 195 |
| Polygonal bokeh | 17.55 | 17.55 | 13.67 | 6.55 | 419 | 310 |
| Dispersion | 4.91 | 4.91 | 4.91 | 3.50 | 719 | 672 |
| Voronoi | 5.43 | 5.43 | 5.10 | 3.74 | 437 | 413 |
| BMW27 | 14.46 | 14.46 | 14.56 | 7.66 | 385 | 448 |
| Cube Diorama | 50.33 | 50.38 | 51.81 | 7.99 | 444 | 402 |
| Classroom | 29.69 | 27.85 | 23.80 | 9.50 | 673 | 1082 |
| Cozy Kitchen | 20.37 | 20.40 | 15.32 | 8.25 | 1198 | 1302 |

GPU update time is the median of 15 hardware timestamp measurements after five warm-ups with Radiant's intrinsic cache disabled. Frame times are medians of three fresh Jolteon processes in rotating order. They measure CPU rendering with previously computed coefficients, including the patch lookup and postprocessing. The GPU forward pass, Blender export, GLB load, and browser startup are outside that frame time. The JSON also records wall time per CLI process, GPU update wall time including readback, and the full GPU benchmarking invocation. On Cornell the latter took 1.62 s including browser startup, five warm-ups, 15 timed passes, one final readback, and shutdown. None of the ten Radiant frames passed Jolteon's internal noise threshold at this sample cap. Classroom also flagged camera clearance.

## Integration tested

The isolated benchmark build uses the same Jolteon geometry, direct-light sampler, author camera, BSDF and display transform in all three modes. On an eligible diffuse hit, it substitutes Radiant's normal-gated, order-one spherical harmonic diffuse irradiance for the remaining indirect path. One further ray still collects direct environment and emitter hits for multiple importance sampling. The bounce-off control performs the same termination with zero indirect irradiance. Glass, predominantly metallic surfaces, and unrepresented object/material groups continue through Jolteon's normal path tracer. This experiment evaluates the diffuse contribution. Jolteon handles glossy and transmissive paths through the fallback described above.

The model is Radiant's published INT8 RDG8 checkpoint, running the upstream v4 WebGPU kernels on Apple M1. The benchmark packs Jolteon BVH geometry into world-space surface patches. For each object/material group it samples triangles by area and resolves textured surface properties. For the model's room-scale coordinates it scales the scene's longest dimension to six units and adjusts patch areas quadratically. When peak emission exceeds 12, it divides all emission by a common factor and restores the factor on the predicted coefficients. These rules are shared across scenes. Radiant's Three.js viewer uses its own clustering and distance-based LOD. [Radiant revision tested](https://github.com/wrong-nebula/radiant/tree/43784223b520773c5ed17c0d76a6a6abcbb82d37)

The fixed geometry budget allows up to 96 object/material groups with 4–32 patches each, plus eight patches per independent rectangular or disk light. Emissive groups take priority, then surface area. All six Cornell groups fit. Classroom used 96 of 864 groups, and Cozy Kitchen used 96 of 2,135. These ratios count groups, not visible surface area. Only surface and area emitters have model tokens. Jolteon still evaluates direct world, sun, spot, and point lighting. Depth of Field and Dispersion supplied no emissive tokens, and their displayed images matched the bounce-off control exactly. The current Blender exporter crashed while baking BMW27, so all three Jolteon modes for that scene used the earlier ten-scene benchmark exporter on the same original file. The BMW Cycles reference used the original Blender file.

## Verification and reproduction

The Cornell GPU coefficients matched Radiant's separate FP32 CPU execution of the same quantized weights to a root mean square difference of 0.000066. Replacing every predicted coefficient with zero reproduced the bounce-off PNG byte for byte. Disabling the experiment reproduced the stock Jolteon path-traced PNG byte for byte. The ten CPU library unit tests passed in the isolated build.

The local suite manifest and original Blender inputs are under `out/blend-web-test`. The recorded run's GLBs, Cycles references, tokens, predicted coefficients, PNGs and trial logs are under `out/radiant/<scene>`. The benchmark uses Node 22.18 or newer, Rust, Blender, Python with NumPy and Pillow, and hardware WebGPU with timestamp queries. With the verified Radiant checkout and its npm and Playwright dependencies installed, rerun Cornell and then the suite from the Jolteon repository root.

```sh
python3 bench/radiant/run.py --upstream ../radiant cornell
python3 bench/radiant/run.py --upstream ../radiant
python3 bench/radiant/report.py --upstream ../radiant
```

To rebuild and re-export the inputs into a fresh directory, use the following commands. The earlier BMW exporter is retained locally with the ten-scene suite. The experiment hooks are applied only to the copied source tree.

```sh
python3 bench/radiant/prepare.py --output out/radiant-repeat \
    --bmw-exporter out/blend-eight-workers/build/crates/jolteon-cpu/src/blender_export.py
python3 bench/radiant/run.py --output out/radiant-repeat --upstream ../radiant
python3 bench/radiant/report.py --output out/radiant-repeat --upstream ../radiant
```
