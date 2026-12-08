//! Stationary camera benchmark through the native Metal realtime frame entry point.
use jolteon_bvh::SceneBvh;
use jolteon_cpu::{bsdf, encode::encode_png_rgba, env::BakedEnv, loaders::load_glb};
use jolteon_gpu::{render_realtime_step_gpu, GpuContext, GpuRealtimeSession, GpuUploadedScene};
use jolteon_ir::{Ray, RenderConfig, RenderEngineKind, Scene};
use std::{error::Error, fmt::Write, fs, path::PathBuf, time::Instant};

#[path = "probe/mod.rs"]
mod probe;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let glb = PathBuf::from(args.next().ok_or("missing scene GLB")?);
    let dir = PathBuf::from(args.next().ok_or("missing probe directory")?);
    let mode = args.next().unwrap_or_else(|| "cornell".into());
    let control = mode == "control";
    let compare = mode == "compare";
    let dims = args.next().unwrap_or_else(|| "320x320".into());
    let (w, h) = dims
        .to_str()
        .and_then(|s| s.split_once('x'))
        .ok_or("expected WxH")?;
    let (width, height) = (w.parse::<u32>()?, h.parse::<u32>()?);
    let mut scene = Scene::default();
    load_glb(&mut scene, &fs::read(glb)?, "scene")?;
    let cfg = RenderConfig {
        width,
        height,
        engine: RenderEngineKind::Realtime,
        seed: 173,
        taa_frames: 8,
        tonemap: scene
            .view_transform
            .unwrap_or(RenderConfig::default().tonemap),
        exposure_ev: scene.exposure_ev.unwrap_or(0.0),
        ..RenderConfig::default()
    };
    let bounds = scene.hero_bounds(false, 0);
    if !scene.camera_from_asset {
        scene
            .camera
            .frame_aabb(bounds, 0.72, 32.0, 22.0, width as f32 / height as f32);
    }
    scene.env.rotation_deg = 0.0;
    scene.env.exposure_ev = 0.0;
    if !matches!(scene.env.preset, jolteon_ir::EnvPreset::Solid(_))
        && scene.lights.is_empty()
        && bounds.is_valid()
    {
        use jolteon_ir::{kelvin_to_rgb, Light, Vec3};
        let c = bounds.center();
        let dist = (bounds.extent().len() * 2.6).max(3.5);
        for (name, dir, sx, sy, temp, power) in [
            (
                "key_area",
                Vec3::new(0.62, -0.52, 0.58),
                0.45,
                0.32,
                5600.,
                16.,
            ),
            (
                "rim_area",
                Vec3::new(-0.55, 0.72, 0.42),
                0.30,
                0.55,
                7400.,
                10.,
            ),
        ] {
            scene.lights.push(Light::area_rect(
                name,
                c + dir.normalize() * dist,
                c,
                dist * sx,
                dist * sy,
                kelvin_to_rgb(temp),
                dist * dist * power,
            ));
        }
    }
    let bvh = SceneBvh::build(&scene, false, 0);
    let env = BakedEnv::build(&scene.env);
    let mut probe = probe::Probe::prepare(&scene, &bvh, &dir, "radiant")?;
    let ctx = GpuContext::new()?;
    eprintln!("Native device {}", ctx.device_name());
    let mut gpu = GpuUploadedScene::upload(&ctx, &scene, &bvh, &env)?;
    probe.install(&ctx, &mut gpu, &bvh)?;
    let blocks = if control {
        vec![true]
    } else {
        vec![false, true, true, false, true, false, false, true]
    };
    let mut csv = String::from("block,frame,gi,ms\n");
    for (block, on) in blocks.into_iter().enumerate() {
        gpu.radiant_enabled = on;
        let mut session = GpuRealtimeSession::new(&ctx, width, height, scene.lights.len())?;
        let mut rgba = Vec::new();
        for frame in 0..80 {
            let now = Instant::now();
            rgba = render_realtime_step_gpu(&ctx, &gpu, &scene, &cfg, &mut session)?;
            let elapsed = now.elapsed().as_secs_f64() * 1000.;
            if frame >= 16 {
                writeln!(csv, "{block},{frame},{on},{elapsed:.6}")?;
            }
        }
        fs::write(
            dir.join(if on { "on.png" } else { "off.png" }),
            encode_png_rgba(width, height, &rgba),
        )?;
    }
    fs::write(dir.join("frames.csv"), csv)?;
    if control || compare {
        return Ok(());
    }
    // Construct the camera-facing small-box mask from the mesh identity and world normal.
    let (right, up, forward) = scene.camera.basis();
    let f = (0.5 * scene.camera.fov_y_deg.to_radians()).tan();
    let mut mask = Vec::with_capacity(320 * 320);
    let mut top_mask = Vec::with_capacity(320 * 320);
    let mut front_light = 0.0_f64;
    let mut front_samples = 0usize;
    let mut cosine_min = 1.0_f32;
    let mut cosine_max = -1.0_f32;
    for y in 0..320 {
        for x in 0..320 {
            let dir = (forward
                + right * (((x as f32 + 0.5) / 160. - 1.) * f)
                + up * ((1. - (y as f32 + 0.5) / 160.) * f))
                .normalize();
            let ray = Ray::new(
                scene.camera.pos,
                dir,
                scene.camera.z_near,
                scene.camera.z_far,
            );
            let mut top = false;
            let inside = bvh.intersect_closest(&ray).is_some_and(|hit| {
                let tri = &bvh.tris[hit.tri_idx as usize];
                let n = tri.geom_normal();
                top = scene.objects[tri.obj_idx as usize].name == "small_box" && n.z > 0.99;
                if scene.objects[tri.obj_idx as usize].name != "small_box"
                    || n.z.abs() > 0.1
                    || n.dot(-dir) < 0.8
                {
                    return false;
                }
                let (normal, uv, tangent) = tri.interp_shading(&scene, hit.u, hit.v);
                let sp = bsdf::SurfacePoint::resolve(
                    &scene.materials[tri.mat_idx as usize],
                    &scene.textures,
                    ray.at(hit.t),
                    n,
                    normal,
                    tangent,
                    uv,
                    ray.dir.dot(n) <= 0.,
                );
                if let Some(bounce) = probe.bounce((tri.obj_idx, tri.mat_idx), &sp) {
                    front_light += f64::from(bounce.luminance());
                    front_samples += 1;
                }
                for light in &scene.lights {
                    if let jolteon_ir::LightKind::AreaRect { size_x, size_y, .. } = light.kind {
                        let (lr, lu, _) = light.area_frame();
                        for a in [-0.5, 0.5] {
                            for b in [-0.5, 0.5] {
                                let c = n.dot(
                                    (light.pos + lr * (size_x * a) + lu * (size_y * b)
                                        - ray.at(hit.t))
                                    .normalize(),
                                );
                                cosine_min = cosine_min.min(c);
                                cosine_max = cosine_max.max(c);
                            }
                        }
                    }
                }
                true
            });
            top_mask.push(if top { 255 } else { 0 });
            mask.push(if inside { 255 } else { 0 });
        }
    }
    if !mask.contains(&255) {
        return Err("No front-face pixels found".into());
    }
    if front_samples != mask.iter().filter(|&&v| v != 0).count() {
        return Err("Missing front-face GI coverage".into());
    }
    fs::write(
        dir.join("front_linear.txt"),
        format!("{} {}\n", front_samples, front_light / front_samples as f64),
    )?;
    fs::write(dir.join("face-mask.u8"), mask)?;
    fs::write(dir.join("top-mask.u8"), top_mask)?;
    fs::write(
        dir.join("light-cosines.txt"),
        format!("{cosine_min} {cosine_max}\n"),
    )?;
    probe.trace_cornell_patches(&scene, &bvh, &dir.join("patches.csv"))?;
    probe.install(&ctx, &mut gpu, &bvh)?;
    gpu.radiant_enabled = true;
    let mut sess = GpuRealtimeSession::new(&ctx, width, height, scene.lights.len())?;
    let mut rgba = Vec::new();
    for _ in 0..80 {
        rgba = render_realtime_step_gpu(&ctx, &gpu, &scene, &cfg, &mut sess)?;
    }
    fs::write(
        dir.join("traced.png"),
        encode_png_rgba(width, height, &rgba),
    )?;
    Ok(())
}
