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

## Change one key on a copy

This edit duplicates `sway` and moves the tip’s middle X key from 0.40 m to 0.10 m. It preserves the original clip, the other two translation components, and the loop setting.

```sh
target/release/jolteon animation edit examples/animation/pennant.json examples/animation/edit.json edited.json
target/release/jolteon animation compare edited.json Pennant sway sway-small examples/animation/compare.json edit-review.png
target/release/jolteon animation export edited.json edited.glb
```

The time must match an existing key. For cubic curves you can also change the incoming and outgoing tangent of that component. Rotation components must still form a unit quaternion. If an operation fails, the command reports an error before publishing the document. The GLB export contains the supported mesh, material, joint and animation data from the imported document. Check original import warnings before exchanging the result.

## Transfer motion to a different rig

The blue pennant’s tip moves 40 cm sideways at half a second. The taller pennant has different joint names and a tip 1.5 m above the base. Its mapping sends `base` to `mast` and `tip` to `flag`, with a translation scale of 0.5. The destination flag starts at 1.5 m and sways 20 cm.

```sh
target/release/jolteon animation retarget examples/animation/pennant.json sway examples/animation/retarget/tall-pennant.json examples/animation/retarget/map.json wind 24 tall.json
target/release/jolteon animation sample tall.json wind examples/animation/retarget/sample.json
target/release/jolteon animation playback tall.json TallPennant wind 24 front 256 wind.png
target/release/jolteon animation export tall.json wind.glb
```

![Rest and half-second poses on the source and destination pennants](retarget-pennant.jpg)

Each entry in `joints` maps a source name to a unique destination name. Optional `alignment` is a unit quaternion in XYZW order that rotates source motion into the destination’s axes. Optional `translation_scale` scales translation offsets, with 1 as the default. Rotations transfer relative to each joint’s model-space rest orientation. Unmapped destination joints keep their local rest transforms and follow their parents.

The command bakes a new named clip at the requested frame rate, includes the source key times and carries over the loop setting. It reports animated source joints omitted from the mapping. For a walk, sample the destination foot positions to check ground contact. Foot placement corrections require a separate editing pass.
