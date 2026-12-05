//! Optional native animation import, sampling and synchronized visual comparisons.
mod animation;
mod compare;
mod files;
mod glb;
mod import;
mod measure;
mod model;
mod playback;
mod tangent;
#[cfg(feature = "uv")]
mod uv;
#[cfg(feature = "uv")]
mod uv_edit;
#[cfg(feature = "uv")]
mod uv_layout;
use files::{open_root, publish, Dir, ResourceDir};
use glam::{Mat4, Vec3};
use model::*;
use serde_json::{json, Value};
use std::path::Path;

pub const USAGE: &str =
    "jolteon animation [--input-root DIR] [--output-root DIR] [--overwrite] COMMAND ARGS
  import SOURCE.glb OUT.json
  inspect SOURCE.json
  sample SOURCE.json CLIP REQUEST.json
  compare SOURCE.json MESH BEFORE AFTER OPTIONS.json OUT.png|OUT.mp4
  playback SOURCE.json MESH CLIP FPS [VIEW SIZE] OUT.png";
fn mesh<'a>(asset: &'a Asset, name: &str) -> Result<&'a Mesh> {
    asset
        .meshes
        .iter()
        .find(|m| m.name == name)
        .ok_or_else(|| format!("unknown mesh '{name}'"))
}
fn number<T: std::str::FromStr>(s: &str) -> Result<T> {
    s.parse().map_err(|_| format!("invalid value '{s}'"))
}
fn read(root: &Dir, path: &str) -> Result<Vec<u8>> {
    root.read(path).map_err(|e| format!("{path}: {e}"))
}
fn source(root: &Dir, path: &str) -> Result<Asset> {
    let mut asset: Asset =
        serde_json::from_slice(&read(root, path)?).map_err(|e| format!("{path}: {e}"))?;
    asset.validate()?;
    asset.version = 2;
    Ok(asset)
}
fn folder(root: &Dir, path: &str) -> Result<ResourceDir> {
    ResourceDir::for_asset(root, Path::new(path)).map_err(|e| e.to_string())
}
fn info(asset: &Asset) -> Value {
    json!({"name":asset.name,"pivot":asset.pivot,"materials":asset.materials.iter().map(|m|&m.name).collect::<Vec<_>>(),"meshes":asset.meshes.iter().map(|m|json!({"name":m.name,"vertices":m.positions.len(),"triangles":m.tri_count(),"uv_channels":m.channels(),"seams":m.seams.len(),"skinned":!m.weights.is_empty()})).collect::<Vec<_>>(),"bones":asset.bones.len(),"clips":asset.clips.keys().collect::<Vec<_>>()})
}
fn skin_matrices(
    asset: &Asset,
    mesh: &Mesh,
    clip: &str,
    time: f32,
    wrap: bool,
) -> Result<Vec<Mat4>> {
    if !time.is_finite() {
        return Err("invalid pose time".into());
    }
    if mesh.weights.is_empty() {
        return Err("unbound mesh".into());
    }
    let posed = world_matrices(&animation::sample_bones(asset, clip, time, wrap)?);
    let inv = if mesh.inverse_binds.is_empty() {
        asset
            .bind_matrices()
            .into_iter()
            .map(|m| m.inverse())
            .collect()
    } else {
        mesh.inverse_binds.clone()
    };
    Ok(posed
        .into_iter()
        .zip(inv)
        .map(|(pose, inv)| pose * inv)
        .collect())
}
fn skinned_position(
    p: Vec3,
    w: &std::collections::BTreeMap<usize, f32>,
    matrices: &[Mat4],
) -> Vec3 {
    w.iter()
        .map(|(&i, &v)| matrices[i].transform_point3(p) * v)
        .sum()
}
fn posed(asset: &Asset, name: &str, clip: &str, time: f32, wrap: bool) -> Result<Asset> {
    let mut mesh = mesh(asset, name)?.clone();
    let matrices = skin_matrices(asset, &mesh, clip, time, wrap)?;
    for (p, w) in mesh.positions.iter_mut().zip(&mesh.weights) {
        *p = skinned_position(*p, w, &matrices);
    }
    for face in mesh.faces.values_mut() {
        for (n, &v) in face.normals.iter_mut().zip(&face.vertices) {
            let deform = mesh.weights[v]
                .iter()
                .fold(Mat4::ZERO, |acc, (&i, &w)| acc + matrices[i] * w);
            if deform.determinant().abs() < 1e-12 {
                continue;
            }
            *n = deform
                .inverse()
                .transpose()
                .transform_vector3(*n)
                .normalize_or_zero()
        }
    }
    mesh.weights.clear();
    mesh.inverse_binds.clear();
    Ok(Asset {
        version: 2,
        name: asset.name.clone(),
        pivot: asset.pivot,
        materials: asset.materials.clone(),
        images: asset.images.clone(),
        meshes: vec![mesh],
        bones: vec![],
        clips: Default::default(),
        looping: Default::default(),
    })
}

#[cfg(feature = "uv")]
pub const UV_USAGE: &str =
    "jolteon uv [--input-root DIR] [--output-root DIR] [--overwrite] COMMAND ARGS
  import SOURCE.glb OUT.json
  inspect SOURCE.json
  edit SOURCE.json MESH OPERATIONS.json OUT.json
  checker SOURCE.json MESH CHANNEL OUT.png
  layout SOURCE.json MESH CHANNEL RESOLUTION OUT.png
  lightmap SOURCE.json MESH CHANNEL RESOLUTION MARGIN
  export SOURCE.json OUT.glb";

#[cfg(feature = "uv")]
pub fn run_uv(args: &[String]) -> Result<Value> {
    dispatch(args, true)
}

pub fn run(args: &[String]) -> Result<Value> {
    dispatch(args, false)
}

fn dispatch(args: &[String], uv_only: bool) -> Result<Value> {
    let mut args = args.iter().map(String::as_str).peekable();
    let (mut input, mut output, mut overwrite) = (".", ".", false);
    while let Some(&arg) = args.peek() {
        match arg {
            "--input-root" | "--output-root" => {
                args.next();
                let dir = args.next().ok_or("missing root directory")?;
                if arg == "--input-root" {
                    input = dir
                } else {
                    output = dir
                }
            }
            "--overwrite" => {
                args.next();
                overwrite = true
            }
            _ => break,
        }
    }
    let input = open_root(Path::new(input)).map_err(|e| e.to_string())?;
    let output = open_root(Path::new(output)).map_err(|e| e.to_string())?;
    let write = |path: &str, b: &[u8]| {
        publish(&output, Path::new(path), b, overwrite).map_err(|e| format!("{path}: {e}"))
    };
    let save = |path: &str, a: &Asset| -> Result<()> {
        write(path, &serde_json::to_vec(a).map_err(|e| e.to_string())?)
    };
    let args: Vec<_> = args.collect();
    let mut warnings = vec![];
    #[cfg(feature = "uv")]
    if uv_only && !matches!(args.first(), Some(&"import" | &"inspect")) {
        let report = match args.as_slice() {
            ["edit", src, name, ops, out] => {
                let mut a = source(&input, src)?;
                let ops = serde_json::from_slice(&read(&input, ops)?).map_err(|e| e.to_string())?;
                uv_edit::apply(&mut a, name, ops)?;
                save(out, &a)?;
                info(&a)
            }
            ["lightmap", src, name, ch, res, margin] => {
                let a = source(&input, src)?;
                let issues =
                    uv::lightmap(mesh(&a, name)?, number(ch)?, number(res)?, number(margin)?)?;
                json!({"valid":issues.is_empty(),"issues":issues})
            }
            ["checker", src, name, ch, out] => {
                let a = source(&input, src)?;
                let png = uv_layout::checker(
                    &a,
                    name,
                    number(ch)?,
                    &folder(&input, src)?,
                    &mut warnings,
                )?;
                write(out, &png)?;
                info(&a)
            }
            ["layout", src, name, ch, res, out] => {
                let a = source(&input, src)?;
                write(
                    out,
                    &uv_layout::layout(mesh(&a, name)?, number(ch)?, number(res)?)?,
                )?;
                info(&a)
            }
            ["export", src, out] => {
                let a = source(&input, src)?;
                write(out, &glb::export(&a, &folder(&input, src)?, &mut warnings)?)?;
                info(&a)
            }
            _ => return Err(UV_USAGE.into()),
        };
        return Ok(json!({"asset":report,"warnings":warnings}));
    }
    #[cfg(not(feature = "uv"))]
    debug_assert!(!uv_only);
    let result = match args.as_slice() {
        ["compare", src, mesh, before, after, options, out] => {
            let a = source(&input, src)?;
            let options =
                serde_json::from_slice(&read(&input, options)?).map_err(|e| e.to_string())?;
            compare::compare(
                &a,
                mesh,
                [before, after],
                options,
                &folder(&input, src)?,
                (&output, Path::new(out), overwrite),
                &mut warnings,
            )?
        }
        ["sample", src, clip, request] => {
            let options =
                serde_json::from_slice(&read(&input, request)?).map_err(|e| e.to_string())?;
            json!(measure::sample(
                &source(&input, src)?,
                clip,
                &options,
                true
            )?)
        }
        ["playback", src, mesh, clip, fps, options @ .., out] => {
            let a = source(&input, src)?;
            let fps = number(fps)?;
            let (view, size) = match options {
                [] => ("three-quarter", 256),
                [view, pixels] => (*view, number(pixels)?),
                _ => {
                    return Err("expected playback SOURCE MESH CLIP FPS [VIEW SIZE] OUT.png".into())
                }
            };
            let preview = playback::Preview::new(fps, view, size)?;
            let dir = folder(&input, src)?;
            let frames = files::publish_with(&output, Path::new(out), overwrite, |file| {
                playback::render(&a, mesh, clip, preview, &dir, file, &mut warnings)
                    .map_err(std::io::Error::other)
            })
            .map_err(|e| e.to_string())?;
            json!({"clip":clip,"frames":frames,"fps":fps,"looping":a.looping.contains(*clip)})
        }
        ["import", src, out] => {
            let name = Path::new(src)
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or("invalid filename")?;
            let a = import::import(
                &read(&input, src)?,
                &folder(&input, src)?,
                name,
                &mut warnings,
            )?;
            save(out, &a)?;
            info(&a)
        }
        ["inspect", src] => info(&source(&input, src)?),
        _ => return Err(USAGE.into()),
    };
    Ok(json!({"asset":result,"warnings":warnings}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    const PENNANT: &str = include_str!("../../../examples/animation/pennant.json");

    #[test]
    fn imported_clips_report_tip_motion_and_a_fixed_base() {
        let temp = tempfile::tempdir().unwrap();
        let root = open_root(temp.path()).unwrap();
        let dir = folder(&root, "pennant.glb").unwrap();
        let fixture: Asset = serde_json::from_str(PENNANT).unwrap();
        let glb = glb::export(&fixture, &dir, &mut Vec::new()).unwrap();
        fs::write(temp.path().join("pennant.glb"), glb).unwrap();
        let invoke = |args: &[&str]| {
            let path = temp.path().to_str().unwrap();
            run(&["--input-root", path, "--output-root", path]
                .into_iter()
                .chain(args.iter().copied())
                .map(str::to_owned)
                .collect::<Vec<_>>())
        };
        let imported = invoke(&["import", "pennant.glb", "motion.json"]).unwrap();
        let mesh = imported["asset"]["meshes"][0]["name"].as_str().unwrap();
        fs::write(
            temp.path().join("sample.json"),
            r#"{"fps":4,"joints":["tip"],"relative_to":"base"}"#,
        )
        .unwrap();
        let report = invoke(&["sample", "motion.json", "sway", "sample.json"]).unwrap();
        let frames = report["asset"]["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 5);
        assert_eq!(frames[4]["seconds"], 1.);
        assert!((frames[2]["positions"][0][0].as_f64().unwrap() - 0.4).abs() < 1e-6);
        fs::write(
            temp.path().join("compare.json"),
            r#"{"fps":4,"size":48,"view":"front","measure":{"fps":4,"joints":["base","tip"]}}"#,
        )
        .unwrap();
        let args = [
            "compare",
            "motion.json",
            mesh,
            "sway",
            "gentle",
            "compare.json",
            "ab.png",
        ];
        let cmp = invoke(&args).unwrap();
        let peaks = &cmp["asset"]["peak_position_difference"];
        assert_eq!(peaks["base"]["distance_m"], 0.);
        assert_eq!(peaks["tip"]["seconds"], 0.5);
        assert!((peaks["tip"]["distance_m"].as_f64().unwrap() - 0.3).abs() < 1e-6);
        let image = fs::read(temp.path().join("ab.png")).unwrap();
        let reader = png::Decoder::new(std::io::Cursor::new(&image))
            .read_info()
            .unwrap();
        assert_eq!(reader.info().width, 96);
        assert_eq!(reader.info().animation_control.unwrap().num_frames, 4);
        assert!(invoke(&args).is_err());
        assert_eq!(fs::read(temp.path().join("ab.png")).unwrap(), image);
    }

    #[cfg(feature = "uv")]
    #[test]
    fn second_uv_set_packs_and_survives_export() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path();
        fs::write(
            path.join("panels.json"),
            include_bytes!("../../../examples/uv/panels.json"),
        )
        .unwrap();
        fs::write(
            path.join("ops.json"),
            include_bytes!("../../../examples/uv/lightmap.json"),
        )
        .unwrap();
        let invoke = |args: &[&str]| {
            let dir = path.to_str().unwrap();
            run_uv(
                &["--input-root", dir, "--output-root", dir]
                    .into_iter()
                    .chain(args.iter().copied())
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
        };
        let report = |file, name, channel| {
            invoke(&["lightmap", file, name, channel, "256", "4"]).unwrap()["asset"].clone()
        };
        assert!(report("panels.json", "Panels", "0")["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s.as_str().unwrap().contains("overlap")));
        invoke(&["edit", "panels.json", "Panels", "ops.json", "packed.json"]).unwrap();
        assert_eq!(report("packed.json", "Panels", "1")["valid"], true);
        assert_eq!(
            report("packed.json", "Panels", "0"),
            report("panels.json", "Panels", "0")
        );
        let panels =
            |file| serde_json::from_slice::<Asset>(&fs::read(path.join(file)).unwrap()).unwrap();
        for (name, face) in panels("panels.json").meshes[0].faces.iter() {
            assert_eq!(
                face.uv[0],
                panels("packed.json").meshes[0].faces[name].uv[0]
            );
        }
        invoke(&["export", "packed.json", "packed.glb"]).unwrap();
        let imported = invoke(&["import", "packed.glb", "roundtrip.json"]).unwrap();
        assert_eq!(imported["asset"]["meshes"][0]["uv_channels"], 2);
        let mesh = imported["asset"]["meshes"][0]["name"].as_str().unwrap();
        assert_eq!(report("roundtrip.json", mesh, "1")["valid"], true);
        invoke(&["layout", "packed.json", "Panels", "1", "64", "layout.png"]).unwrap();
        invoke(&["checker", "packed.json", "Panels", "1", "checker.png"]).unwrap();
        for file in ["layout.png", "checker.png"] {
            assert_eq!(
                &fs::read(path.join(file)).unwrap()[..8],
                b"\x89PNG\r\n\x1a\n"
            );
        }
        assert!(invoke(&["layout", "packed.json", "Panels", "8", "64", "bad.png"]).is_err());
        assert!(!path.join("bad.png").exists());
        fs::write(path.join("unwrap.json"),r#"[{"op":"seam","edge":[0,1],"marked":true},{"op":"unwrap","channel":0,"faces":["left"]}]"#).unwrap();
        invoke(&[
            "edit",
            "panels.json",
            "Panels",
            "unwrap.json",
            "unwrapped.json",
        ])
        .unwrap();
        assert_eq!(
            panels("unwrapped.json").meshes[0].faces["right"].uv,
            panels("panels.json").meshes[0].faces["right"].uv
        );
    }
}
