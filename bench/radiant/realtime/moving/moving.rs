//! Binary frame protocol for the browser WebGPU to native Metal experiment.
use jolteon_bvh::SceneBvh;
use jolteon_cpu::{encode::encode_png_rgba, env::BakedEnv, loaders::load_glb};
use jolteon_gpu::{render_realtime_step_gpu, GpuContext, GpuRealtimeSession, GpuUploadedScene};
use jolteon_ir::{RenderConfig, RenderEngineKind, Scene};
use std::{
    collections::HashMap,
    error::Error,
    fs,
    io::{self, Read, Write},
    path::PathBuf,
    time::Instant,
};

fn float(b: &[u8]) -> f32 {
    f32::from_le_bytes(b[..4].try_into().unwrap())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [glb, dir] = args.as_slice() else {
        return Err("Expected GLB and run directory".into());
    };
    let mut scene = Scene::default();
    load_glb(&mut scene, &fs::read(glb)?, "scene")?;
    let cfg = RenderConfig {
        width: 320,
        height: 320,
        seed: 173,
        taa_frames: 8,
        engine: RenderEngineKind::Realtime,
        tonemap: scene
            .view_transform
            .unwrap_or(RenderConfig::default().tonemap),
        exposure_ev: scene.exposure_ev.unwrap_or_default(),
        ..RenderConfig::default()
    };
    scene.env.rotation_deg = 0.;
    scene.env.exposure_ev = 0.;
    let bvh = SceneBvh::build(&scene, false, 0);
    let env = BakedEnv::build(&scene.env);
    let ctx = GpuContext::new()?;
    let mut gpu = GpuUploadedScene::upload(&ctx, &scene, &bvh, &env)?;
    let mut groups = HashMap::new();
    for line in fs::read_to_string(dir.join("groups.tsv"))?.lines() {
        let parts: Vec<_> = line.split('\t').collect();
        let [obj, mat, start, count] = parts.as_slice() else {
            return Err("Invalid group".into());
        };
        groups.insert(
            (obj.to_string(), mat.to_string()),
            [start.parse::<u32>()?, count.parse()?],
        );
    }
    let mut ranges = Vec::new();
    let mut verts = Vec::new();
    let mut lamp_verts = Vec::new();
    for tri in &bvh.tris {
        let key = (
            scene.objects[tri.obj_idx as usize].name.clone(),
            scene.materials[tri.mat_idx as usize].name.clone(),
        );
        ranges.push(
            *groups
                .get(&key)
                .ok_or_else(|| format!("Unmatched triangle {key:?}"))?,
        );
        let (a, b, c) = tri.positions(&scene);
        for v in [a, b, c] {
            if key.0 == "Light" {
                lamp_verts.push((verts.len(), v.x));
            }
            verts.push(v.to_array());
        }
    }
    assert_eq!(lamp_verts.len(), 6, "lamp must be a two-triangle quad");
    let bytes = fs::read(dir.join("packed.f32"))?;
    let mut packed: Vec<[f32; 4]> = bytes
        .chunks_exact(16)
        .map(|b| [float(b), float(&b[4..]), float(&b[8..]), float(&b[12..])])
        .collect();
    let count = packed.len() / 8;
    let lamp = groups
        .iter()
        .find(|(k, _)| k.0 == "Light")
        .ok_or("No lamp group")?
        .1;
    let original_patch_x: Vec<_> = (lamp[0]..lamp[0] + lamp[1])
        .map(|p| packed[p as usize * 8][0])
        .collect();
    let original_lamp_x = scene.lights[0].pos.x;
    gpu.install_radiant(&ctx, &ranges, &packed)?;
    let strength: f32 = fs::read_to_string(dir.join("strength.txt"))?
        .trim()
        .parse()?;
    let mut session = GpuRealtimeSession::new(&ctx, 320, 320, scene.lights.len())?;
    let mut input = io::stdin().lock();
    let mut out = io::stdout().lock();
    writeln!(out, "ready")?;
    out.flush()?;
    let mut sh = vec![0; count * 48];
    let mut prev_offset = 0.;
    loop {
        let mut header = [0; 12];
        if let Err(e) = input.read_exact(&mut header) {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                break;
            }
            return Err(e.into());
        }
        let offset = float(&header);
        let flags = u32::from_le_bytes(header[4..8].try_into()?);
        let capture = u32::from_le_bytes(header[8..].try_into()?);
        let on = flags & 1 != 0;
        if on {
            input.read_exact(&mut sh)?;
        }
        if flags & 2 != 0 {
            session = GpuRealtimeSession::new(&ctx, 320, 320, scene.lights.len())?;
        }
        let start = Instant::now();
        if offset != prev_offset {
            for &(vertex, x) in &lamp_verts {
                verts[vertex][0] = x + offset;
            }
            gpu.move_cornell_emitter(&ctx, &verts, original_lamp_x + offset)?;
            prev_offset = offset;
        }
        gpu.radiant_enabled = on;
        if on {
            for (i, &x) in original_patch_x.iter().enumerate() {
                packed[(lamp[0] as usize + i) * 8][0] = x + offset;
            }
            for (patch, coeffs) in packed.chunks_exact_mut(8).zip(sh.chunks_exact(48)) {
                for (v, c) in patch[4..].iter_mut().zip(coeffs.chunks_exact(12)) {
                    *v = [
                        float(c) * strength,
                        float(&c[4..]) * strength,
                        float(&c[8..]) * strength,
                        0.,
                    ];
                }
            }
            gpu.update_radiant_buffer(&packed)?;
        }
        let updated = start.elapsed().as_secs_f64() * 1000.;
        let rgba = render_realtime_step_gpu(&ctx, &gpu, &scene, &cfg, &mut session)?;
        let total = start.elapsed().as_secs_f64() * 1000.;
        if capture != 0 {
            fs::write(
                dir.join(format!("capture-{capture}.png")),
                encode_png_rgba(320, 320, &rgba),
            )?;
        }
        writeln!(out, "{updated:.6} {total:.6}")?;
        out.flush()?;
    }
    Ok(())
}
