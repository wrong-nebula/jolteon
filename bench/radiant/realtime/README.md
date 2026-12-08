# Radiant in Jolteon’s realtime renderer

On the Apple M1, enabling Radiant on Cornell Box raised median frame time from 2.78 to 3.14 ms and reduced mean absolute RGB error against Cycles from 47.90 to 44.42. Radiant added indirect light to the room, but its prediction for the camera-facing side of the small box was too weak to register in the displayed image.

![Cornell Box and the shadow and indirect-light controls](../../results/radiant_realtime_cornell.webp)

## Frame time and quality across ten scenes

Frame times are medians of 256 stationary-camera frames per mode through Jolteon’s native Metal realtime entry point. Each of eight balanced blocks starts with fresh temporal history, warms up for 16 frames and records 64 frames. The renderer uses resident geometry and lighting coefficients, the same seed and camera for each pair, native resolution with a 320-pixel long edge, MetalSR temporal processing and the usual final sharpening. The timer covers the frame call through pixel readback. Model inference runs separately. For the 192 Cornell patches, an uncached coefficient update took a median of 4.11 ms on the GPU and 5.0 ms wall time with readback over 15 warm trials.

Quality is mean absolute error per displayed RGB channel on a 0–255 scale, measured against the suite’s independent 128-sample Blender Cycles renders with a common background for transparency. Lower is better. The other eight scenes besides Cornell and Classroom changed by less than 0.25 in either direction. Small frame-time differences should be read alongside the per-block medians in the JSON.

| Scene | GI off ms | GI on ms | GI off MAE | GI on MAE |
|---|---:|---:|---:|---:|
| Cornell Box | 2.78 | 3.14 | 47.90 | 44.42 |
| Base color | 1.24 | 1.44 | 57.45 | 57.67 |
| Depth of field | 4.34 | 4.60 | 14.44 | 14.44 |
| Polygonal bokeh | 2.25 | 2.61 | 38.35 | 38.34 |
| Dispersion | 1.04 | 1.08 | 3.74 | 3.74 |
| Voronoi | 5.17 | 5.37 | 12.61 | 12.61 |
| BMW27 | 4.54 | 4.44 | 50.06 | 50.06 |
| Cube Diorama | 4.00 | 4.13 | 56.15 | 56.21 |
| Classroom | 28.05 | 28.39 | 44.96 | 43.02 |
| Cozy Kitchen | 33.78 | 34.49 | 26.17 | 26.17 |

[Ten-scene images](../../results/radiant_realtime_suite.webp) · [Per-scene measurements, percentiles and diagnostic controls](../../results/radiant_realtime.json)

## Why the small box is dark

The vertical front face depends on indirect lighting. Every corner of the ceiling emitter lies behind that face’s tangent plane. Across its six front-facing patches, Radiant produced mean linear incident luminance of 0.00000839. An independent three-bounce estimate at those same locations gave 0.02456, using 65,536 cosine-sampled paths per patch and excluding direct light. Replacing the coefficients at all 192 original positions with traced estimates brightened the front through the identical interpolation, shading and display pipeline. Average displayed luminance across 6,178 interior pixels went from 0.0 to 28.38, compared with 35.19 in Cycles. Setting every coefficient to zero reproduced the GI-off PNG byte for byte. The experiment locates the missing light in the coefficients produced for Jolteon’s patch inputs. It does not establish which part of model training or scene encoding explains the underestimate.

The top face has an independent visibility error. Jolteon computes a direction and distance to the sampled mesh emitter from the surface hit, then offsets the shadow-ray origin while retaining the old direction and distance. The ray can intersect the emitting triangle and count the lamp as its own blocker. A diagnostic build recomputed the direction and endpoint from the offset origin and stopped just before the sample. With GI off, the mean displayed luminance over the 304 interior top pixels rose from 0.0 to 250.96, against 254.50 in Cycles. The vertical face remained black. With the corrected shadow and traced coefficients together, whole-image RGB error fell to 9.18. The table uses the original shadow behavior throughout.

## Reproduce

The runner applies the experimental integration to a local copy of the source. It uses the published INT8 three-bounce weights and upstream v4 WebGPU kernels, then uploads the decoded directional coefficients for evaluation on diffuse hits in the realtime Metal shader before temporal filtering. Geometry, materials and light tokens come from the earlier ten-scene suite, including its patch budget and BMW27 exporter fallback. [Radiant source revision](https://github.com/wrong-nebula/radiant/tree/43784223b520773c5ed17c0d76a6a6abcbb82d37) · [Fixture preparation and input limitations](../README.md)

Run from the Jolteon root on a Metal-capable Mac with Rust, Node, Python with NumPy and Pillow, and the Radiant checkout with its Playwright dependencies in `../radiant`. The runner reads exported GLBs, references and tokens from `out/radiant`. Each invocation creates a fresh build directory.

```sh
python3 bench/radiant/realtime/run.py cornell
python3 bench/radiant/realtime/run.py --output out/radiant-realtime-suite-repeat
python3 bench/radiant/realtime/report.py --output out/radiant-realtime-suite-repeat
```
