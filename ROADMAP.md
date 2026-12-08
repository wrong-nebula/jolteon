# Roadmap

Jolteon already renders Blender scenes, but Cycles is still needed as the final renderer when a scene depends on complex shader node setups. This roadmap targets that gap first. Items are listed in priority order. Each item names its completion criterion.

The ~1 MB, dependency-free CPU build is a fixed constraint. Work that would add LLVM, a shader compiler runtime or a Blender dependency to the core build is out of scope.

## 1. Surface programs on Vulkan

Surface programs (`shader="..."`, `shader_file=`, `jolteon_shader`) run on the CPU and on Metal. The Vulkan backend ignores them: `shader_ops` is bound for every Metal kernel, but `crates/jolteon-gpu/src/vulkan/` and `vulkan/ray_query.slang` never read it. On Windows and Linux, materials that use a surface program render without it.

- Upload `shader_ops` in the Vulkan backend and port `shade_program` from `shaders.metal` to Slang.
- **Done when** `examples/programmable_glass.jolt` matches between `--backend metal` and `--backend vulkan` under `--strict`, and a Vulkan test covers a surface program.

## 2. Cycles parity corpus

Before expanding material support, measure where Jolteon and Cycles differ.

- Collect real `.blend` scenes that cover common material setups: layered Mix Shader materials, procedural textures, glass, emission and bump.
- Render each in Cycles and in Jolteon `pt` at matched sample counts. Record a perceptual difference score per scene in `bench/results/`.
- Tag every scene with the shader nodes it uses, so the differences can be traced to specific nodes.
- **Done when** a single script produces the comparison table. Items 3 and 4 then work through the worst scores first.

## 3. Mix Shader and Add Shader blending

Mix Shader and Add Shader currently reduce their inputs to one layered PBR surface. Cycles blends the two complete shaders instead, so a 50/50 mix of a rough diffuse and a mirror does not render as one half-rough surface. This is the largest known cause of mismatched results.

- Represent a material as a weighted stack of surface layers. Sample and evaluate each layer by its weight in the path tracer. Mix Shader sets the weights; Add Shader adds layers.
- Keep the single-layer case at its current cost.
- **Done when** the corpus scenes that use Mix and Add Shader improve, and the radiometry tests (white furnace, Helmholtz, Chi², Veach MIS) still pass.

## 4. Compile common shader nodes to surface programs

Procedural texture inputs are currently baked on the mesh at up to 512 × 512 pixels per input. Bakes lose detail on close-ups and large surfaces, and cannot vary with the camera.

- In the Blender bridge, translate common nodes into surface programs instead of baking them: Noise, Voronoi, Wave, Color Ramp, Math, Vector Math, Mapping, Mix Color and Bump. Choose further nodes by how often they appear in the corpus.
- Raise the 64-instruction limit (`MAX_OPS` in `crates/jolteon-ir/src/shader.rs`) to fit translated node graphs, on all backends.
- Keep baking as the fallback for nodes without a translation.
- **Done when** the corpus scenes improve and the translated nodes match Blender's output in unit tests.

## 5. MaterialX import

MaterialX is the material interchange standard for USD and glTF material workflows. It includes OpenPBR, the surface model Jolteon already uses.

- Import MaterialX documents (`.mtlx`), alone and as referenced from USD, by compiling their node graphs to surface programs with the same translator as item 4.
- **Done when** the MaterialX reference materials that use supported nodes import and render without errors, and unsupported nodes are reported by name.

## 6. Read material node trees from `.blend` without Blender

Importing a `.blend` file with full materials requires Blender to be installed. The built-in reader loads only static geometry. Material node trees are stored as plain data in the file, so the built-in reader can parse them.

- Read node trees with the built-in reader in `crates/jolteon-cpu/src/blend.rs` and compile them with the item 4 translator.
- Modifiers and Geometry Nodes still require Blender, because evaluating them means reimplementing Blender.
- **Done when** corpus scenes without modifiers render with matching materials both with and without `BLENDER_BIN` set.

## 7. Optional GPU rasterization

Metal and Vulkan find visible surfaces with hardware ray queries. On hardware with ray tracing, rasterization would not be meaningfully faster. It is worth adding for two cases:

- **GPUs without ray-query support.** The Vulkan backend requires `VK_KHR_ray_query`, so older integrated GPUs, MoltenVK and many embedded GPUs fall back to the CPU.
- **Deforming animation.** The BVH must be rebuilt every frame when meshes change shape, which a raster pass avoids.

Proposed design: a raster pass writes the triangle ID and depth for each pixel, and the existing compute kernels shade the result. Shadows and reflections fall back to the shadow-map and screen-space methods already used by the CPU `fast` mode.

- **Start with a benchmark**: compare BVH build plus ray-traced visibility against a raster pass on Sponza at 4K, for static and deforming meshes. Build the mode only if the benchmark or hardware coverage justifies it.
- **Done when** `--raster` renders on a Vulkan device without ray-query support and passes `--strict`.

## Not planned

- **Exact 1:1 reproduction of Cycles shader nodes.** Matching every node and Cycles' sampling behaviour pixel for pixel would mean reimplementing Cycles. Items 2–4 cover the nodes that matter, chosen by measurement.
- **GLSL shaders.** GLSL fragment shaders are written for a raster pipeline and produce pixel colours. They do not describe a surface that a path tracer can sample.
- **Embedding an OSL runtime.** OSL requires LLVM, which would break the dependency-free build. MaterialX (item 5) covers material interchange. A compiler for a subset of OSL may be considered if users ask for Blender Script node support.
