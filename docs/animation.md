# Reviewing skeletal animation

Build the native CLI with `cargo build --release -p jolteon-cli --features animation`. The default renderer and WASM builds keep their existing dependencies.

The example pennant has a fixed base and two clips with different amounts of sway. From the repository root, use the same clock and camera for both clips.

```sh
target/release/jolteon animation sample examples/animation/pennant.json sway examples/animation/sample.json
target/release/jolteon animation compare examples/animation/pennant.json Pennant sway gentle examples/animation/compare.json comparison.png
```

At half a second, the tip is 0.40 m from its starting X position in the first clip and 0.10 m in the second. The comparison reports the time of that 0.30 m difference and zero displacement between the two base poses.

For your own rig, import a skinned triangle mesh with named joints and animation clips. Inspect the resulting document to see its mesh and clip names. Read the import warnings for any dropped attributes, morph targets, or unsupported material features.

```sh
target/release/jolteon animation import character.glb character.json
target/release/jolteon animation inspect character.json
```

Measurements use metres in a right-handed, Y-up coordinate system. Add `relative_to` to the sample request to measure in a named joint’s frame. Samples include the exact clip endpoint. Comparisons hold the shorter clip’s final pose and fit one camera to the motion in both panels.

The native encoder writes animated PNG. An `.mp4` comparison uses FFmpeg with libx264 on the host PATH. Input and output paths are relative to the working directory, or to the directories selected with `--input-root` and `--output-root`. Pass `--overwrite` before the command to replace an existing output.

The panels below show how a shared camera makes a change in reach visible on a character.

![The original pickup stops above the ground. In the revised pose the character crouches and reaches down to the boot.](animation-comparison.jpg)
