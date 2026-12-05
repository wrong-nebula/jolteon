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

## Match the joint order of another export

In the mobile example, the left card lifts 30 cm. Its joint is number 1 in the source and number 2 in the template. To keep the lift attached to the left card, `reuse-rig` moves the joint references in the weights, inverse bind matrices and animation tracks together.

```sh
target/release/jolteon animation reuse-rig examples/animation/rig-order/mobile.json examples/animation/rig-order/template.json ordered.json
target/release/jolteon animation sample ordered.json lift examples/animation/rig-order/sample.json
target/release/jolteon animation export ordered.json mobile.glb
```

![At half a second the same card rises in both joint orders](rig-order.jpg)

Use a template with the same joint names, parents and local rest transforms. The command checks compatibility before writing the output. The output uses the source geometry, materials and clips, with the skeleton in template order.

## Change one key on a copy

This edit duplicates `sway` and moves the tip’s middle X key from 0.40 m to 0.10 m. It preserves the original clip, the other two translation components, and the loop setting.

```sh
target/release/jolteon animation edit examples/animation/pennant.json examples/animation/edit.json edited.json
target/release/jolteon animation compare edited.json Pennant sway sway-small examples/animation/compare.json edit-review.png
target/release/jolteon animation export edited.json edited.glb
```

The time must match an existing key. For cubic curves you can also change the incoming and outgoing tangent of that component. Rotation components must still form a unit quaternion. If an operation fails, the command reports an error before publishing the document. The GLB export contains the supported mesh, material, joint and animation data from the imported document. Check original import warnings before exchanging the result.
