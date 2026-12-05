# UV authoring

The two panels in this example share a paint texture. Each panel covers the whole texture, so a lightmap baked with those UVs would put both panels’ shadows in the same place. Copying the coordinates to a second set lets each panel have its own region for lighting.

![Shared paint UVs and separate packed lightmap islands](uv-layout.jpg)

From the repository root, build the native CLI and run the example.

```sh
cargo build --locked -p jolteon-cli --features uv --bin jolteon
target/debug/jolteon uv lightmap examples/uv/panels.json Panels 0 256 4
target/debug/jolteon uv edit examples/uv/panels.json Panels examples/uv/lightmap.json packed.json
target/debug/jolteon uv lightmap packed.json Panels 1 256 4
target/debug/jolteon uv layout packed.json Panels 1 256 layout.png
target/debug/jolteon uv checker packed.json Panels 0 checker.png
target/debug/jolteon uv export packed.json panels.glb
```

The first report lists the overlapping faces. The second reports `"valid":true` for channel 1 at 256 × 256 with four pixels of padding. Use `layout` to see island placement or `checker` to see how the selected coordinates stretch across the surface.

To edit an existing GLB, run `jolteon uv import model.glb model.json`, then `jolteon uv inspect model.json` to find its mesh names and channel counts. Pass a JSON array of operations to `edit`. The command applies the operations in order and writes the resulting asset only after they all succeed.

| Operation | Parameters |
| --- | --- |
| `add_channel` | Optional `copy` channel index, otherwise starts at zero coordinates |
| `remove_channel` | Last `channel` index, which must be unused by its faces’ materials |
| `set_uv` | `face`, `channel`, `coords` in face-corner order |
| `seam` | `edge` as two vertex indices and `marked` as a boolean |
| `unwrap` | `faces` as a list of face names and a destination `channel` |
| `island` | A seed `face` and `channel`, with optional `offset`, `degrees` and `scale` |
| `density` | A seed `face`, `channel`, `resolution` and `pixels_per_meter` |
| `average_island_scale` | `channel` to equalize across islands |
| `pack` | `channel`, atlas `resolution` and pixel `margin` |

Unwrapping uses the Rust crate `uvunwrap`. Rectangle placement and uniform island scaling adapt Blender 4.5.0 routines to Jolteon’s per-corner coordinates. The native CLI runs these in Rust. [Blender packing source](https://github.com/blender/blender/blob/8cb6b388974a817afedf1317ce26f0c75aa5f181/source/blender/geometry/intern/uv_pack.cc) · [Blender island scaling source](https://github.com/blender/blender/blob/8cb6b388974a817afedf1317ce26f0c75aa5f181/source/blender/geometry/intern/uv_parametrizer.cc)
