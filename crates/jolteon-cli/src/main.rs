//! `jolteon` CLI — Headless Pure-Rust EEVEE-Lite + Cycles-Lite 3D renderer.
//! Works solo or piped with `forma` / `hullyeah` (`forma ... | jolteon render - --format glb`).
//! Supports Layer 1 native `.blend` SDNA + Layer 2 `fnv1a`-cached `--eval-blender` bridge.

use jolteon_cpu::encode::{encode_openexr, encode_png_rgba};
use jolteon_cpu::{render_contact_sheet, render_realtime_step, render_scene, render_scene_with_history, RenderOutput};
use jolteon_dsl::{gbnf_grammar, spec_text, Session};
use jolteon_ir::{
    fnv1a_64, kelvin_to_rgb, DenoiseMode, EnvPreset, Light, RenderConfig, RenderEngineKind,
    Scene, ToneMapper, Vec3,
};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackendPref {
    Auto,
    Cpu,
    Gpu,
}

impl BackendPref {
    fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "gpu" | "metal" => Self::Gpu,
            "cpu" => Self::Cpu,
            _ => Self::Auto,
        }
    }

    fn default_for_build() -> Self {
        #[cfg(feature = "gpu")]
        { Self::Auto }
        #[cfg(not(feature = "gpu"))]
        { Self::Cpu }
    }
}

fn dispatch_render_scene(scene: &Scene, cfg: &RenderConfig, backend: BackendPref) -> Result<RenderOutput, String> {
    match backend {
        BackendPref::Cpu => Ok(render_scene(scene, cfg)),
        BackendPref::Gpu => {
            #[cfg(feature = "gpu")]
            {
                let ctx = jolteon_gpu::GpuContext::new()?;
                jolteon_gpu::render_scene_gpu(&ctx, scene, cfg)
            }
            #[cfg(not(feature = "gpu"))]
            {
                Err("GPU backend not enabled in this binary. Rebuild with `cargo build --release --features gpu --bin jolteon`.".into())
            }
        }
        BackendPref::Auto => {
            #[cfg(feature = "gpu")]
            {
                match jolteon_gpu::GpuContext::new() {
                    Ok(ctx) => match jolteon_gpu::render_scene_gpu(&ctx, scene, cfg) {
                        Ok(out) => Ok(out),
                        Err(e) => {
                            eprintln!("WARN [gpu]: {e}; falling back to Tier 1 CPU");
                            Ok(render_scene(scene, cfg))
                        }
                    },
                    Err(_) => Ok(render_scene(scene, cfg)),
                }
            }
            #[cfg(not(feature = "gpu"))]
            {
                Ok(render_scene(scene, cfg))
            }
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        #[cfg(all(feature = "uv", not(target_arch = "wasm32")))]
        "uv" => {
            if matches!(args.get(1).map(String::as_str), None | Some("-h" | "--help")) {
                println!("{}", jolteon_animation::UV_USAGE);
                return ExitCode::SUCCESS;
            }
            match jolteon_animation::run_uv(&args[1..]) {
                Ok(report) => { println!("{report}"); ExitCode::SUCCESS }
                Err(error) => { eprintln!("{error}"); ExitCode::from(2) }
            }
        }
        #[cfg(all(feature = "animation", not(target_arch = "wasm32")))]
        "animation" => {
            if matches!(args.get(1).map(String::as_str), None | Some("-h" | "--help")) {
                println!("{}", jolteon_animation::USAGE);
                return ExitCode::SUCCESS;
            }
            match jolteon_animation::run(&args[1..]) {
                Ok(report) => { println!("{report}"); ExitCode::SUCCESS }
                Err(error) => { eprintln!("{error}"); ExitCode::from(2) }
            }
        }
        "spec" => {
            if args.iter().any(|a| a == "--gbnf") {
                println!("{}", gbnf_grammar());
            } else {
                println!("{}", spec_text());
            }
            ExitCode::SUCCESS
        }
        "render" => cmd_render(&args[1..]),
        "eval" => cmd_eval(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        other => {
            eprintln!("ERR: unknown command '{other}'. Run `jolteon --help`.");
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    #[cfg(all(feature = "uv", not(target_arch = "wasm32")))]
    println!("UV commands: jolteon uv --help");
    #[cfg(all(feature = "animation", not(target_arch = "wasm32")))]
    println!("Animation commands: jolteon animation --help");
    println!(
        r#"jolteon v0.1.0 — Headless pure-Rust/WASM EEVEE-Lite + Cycles-Lite renderer
Usage:
  jolteon spec [--gbnf]
  jolteon render <file.glb|obj|stl|usda|blend|-> [options]
  jolteon eval [script.jolt] [options]
  jolteon inspect <file.glb|...> [--probe u,v]

Render options:
  --mode realtime|fast|pt  Engine mode (realtime = 3-cascade CSM + SIMD V-Buffer + GTAO + TAA/FXAA;
                           fast = EEVEE-Lite PCSS+LTC+SSILVB+SSR; pt = Cycles-Lite path tracer)
  --backend auto|cpu|gpu   Compute backend (Tier 2 Apple Metal GPU requires `--features gpu`)
  --res WxH                Resolution (default: 512x512)
  --spp N                  Path tracer samples per pixel (default: 16)
  --taa N                  Real-Time mode Halton-jittered TAA accumulation frames (default: 1 = FXAA)
  --csm N                  Real-Time mode Cascaded Shadow Map splits 1..4 (default: 3)
  --rt-scale FLOAT         Real-Time internal render scale 0.5..1.0 (Schuiten pattern, default: 1.0)
  --sharpen FLOAT          Real-Time Contrast-Adaptive Sharpening 0.0..1.0 (CAS, default: 0.35)
  --no-fxaa                Disable FXAA 3.11 in Real-Time mode
  --turntable-bench N      Benchmark N consecutive Real-Time orbit frames (reusing BVH/IBL + TAA)
  --tone agx|agx_punchy|pbr_neutral|aces|standard  Tone mapper (default: agx)
  --denoise atrous|fast|off  Zero-ML À-Trous denoiser (default: atrous)
  --env PRESET|path.hdr    studio_soft|studio_3point|product_dark_rim|arch_overcast|clear_day_sky|golden_hour_sky|sky or Radiance .hdr
  --env-rot DEG            Environment HDRI azimuth rotation in degrees (default: 0.0)
  --env-ev FLOAT           Environment HDRI exposure EV offset (default: 0.0)
  --ev FLOAT               Exposure EV offset (default: 0.0)
  --az DEG --el DEG        Camera orbit azimuth / elevation (default: 32, 22)
  --fill FLOAT             Hero framing fill factor (default: 0.72)
  --format glb|obj|stl|usda  Format when reading from stdin `-`
  --eval-blender           Layer 2 cached Blender depsgraph bridge for dynamic .blend files
  --include-hulls          Render Hullyeah UCX_* collision hulls (default: auto-hidden)
  --lod N                  Select LOD level (default: 0)
  --transparent            Transparent background alpha
  --strict | --no-strict   Enforce 9-invariant mathematical render oracle (default: strict)
  --out path.png           Write PNG render
  --exr path.exr           Write linear multi-AOV + Cryptomatte OpenEXR 2.0
  --sheet turn6|4view      Write 1-call contact sheet PNG to --out
  --dump-aov DIR           Dump raw GPU pre-denoise/post-denoise AOV tensors for autoresearch
  --rr-weights FILE        Override embedded 1,416 B MetalRR KPCN fp16 weights at runtime
  --sr-weights FILE        Override embedded 552 B MetalSR controller fp16 weights at runtime"#
    );
}

fn cmd_render(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("ERR: missing input file (or `-` for stdin)");
        return ExitCode::from(2);
    }
    let input = &args[0];
    let mut cfg = RenderConfig::default();
    let mut out_png: Option<String> = None;
    let mut out_exr: Option<String> = None;
    let mut sheet_kind: Option<String> = None;
    let mut stdin_fmt = "glb".to_string();
    let mut env_name = "studio_soft".to_string();
    let mut env_rot = 0.0f32;
    let mut env_ev = 0.0f32;
    let mut az = 32.0f32;
    let mut el = 22.0f32;
    let mut fill = 0.72f32;
    let mut user_framed = false;
    let mut eval_blender = false;
    let mut add_key_light = true;
    let mut turntable_bench: u32 = 0;
    let mut backend = BackendPref::default_for_build();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" if i + 1 < args.len() => {
                i += 1;
                backend = BackendPref::parse(&args[i]);
            }
            "--mode" | "--engine" if i + 1 < args.len() => {
                i += 1;
                cfg.engine = match args[i].to_ascii_lowercase().as_str() {
                    "pt" | "path" | "cycles" => RenderEngineKind::Path,
                    "realtime" | "rt" | "live" => RenderEngineKind::Realtime,
                    _ => RenderEngineKind::Fast,
                };
            }
            "--res" if i + 1 < args.len() => {
                i += 1;
                if let Some((w, h)) = args[i].split_once('x').or_else(|| args[i].split_once('X')) {
                    if let (Ok(w), Ok(h)) = (w.parse(), h.parse()) { cfg.width = w; cfg.height = h; }
                }
            }
            "--spp" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { cfg.spp = v; } }
            "--taa" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<u32>() { cfg.taa_frames = v.clamp(1, 32); } }
            "--csm" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<u32>() { cfg.csm_cascades = v.clamp(1, 4); } }
            "--rt-scale" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<f32>() { cfg.rt_render_scale = v.clamp(0.5, 1.0); } }
            "--sharpen" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<f32>() { cfg.rt_sharpen = v.clamp(0.0, 1.0); } }
            "--no-fxaa" => cfg.fxaa_enabled = false,
            "--turntable-bench" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { turntable_bench = v; } }
            "--tone" if i + 1 < args.len() => {
                i += 1;
                if let Some(t) = ToneMapper::from_str_opt(&args[i]) { cfg.tonemap = t; }
            }
            "--denoise" if i + 1 < args.len() => {
                i += 1;
                cfg.denoise = match args[i].as_str() {
                    "off" => DenoiseMode::Off,
                    "fast" => DenoiseMode::Fast3x3,
                    _ => DenoiseMode::Atrous5x5,
                };
            }
            "--env" if i + 1 < args.len() => { i += 1; env_name = args[i].clone(); }
            "--env-rot" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { env_rot = v; } }
            "--env-ev" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { env_ev = v; } }
            "--ev" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { cfg.exposure_ev = v; } }
            "--az" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { az = v; user_framed = true; } }
            "--el" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { el = v; user_framed = true; } }
            "--fill" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { fill = v; user_framed = true; } }
            "--auto-frame" => user_framed = true,
            "--format" if i + 1 < args.len() => { i += 1; stdin_fmt = args[i].clone(); }
            "--out" | "-o" if i + 1 < args.len() => { i += 1; out_png = Some(args[i].clone()); }
            "--exr" if i + 1 < args.len() => { i += 1; out_exr = Some(args[i].clone()); }
            "--sheet" if i + 1 < args.len() => { i += 1; sheet_kind = Some(args[i].clone()); }
            "--dump-aov" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_DUMP_AOV", &args[i]); }
            "--rr-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_RR_WEIGHTS", &args[i]); }
            "--sr-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_SR_WEIGHTS", &args[i]); }
            "--lod" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { cfg.lod_level = v; } }
            "--seed" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { cfg.seed = v; } }
            "--eval-blender" => eval_blender = true,
            "--include-hulls" => cfg.include_collision_hulls = true,
            "--transparent" => cfg.transparent_bg = true,
            "--no-key-light" => add_key_light = false,
            "--strict" => cfg.strict = true,
            "--no-strict" => cfg.strict = false,
            _ => {}
        }
        i += 1;
    }

    let mut session = Session::new();
    session.config = cfg;

    if input == "-" {
        let mut buf = Vec::new();
        if let Err(e) = io::stdin().read_to_end(&mut buf) {
            eprintln!("ERR: stdin read failed: {e}");
            return ExitCode::from(1);
        }
        if let Err(e) = session.load_bytes("stdin", &stdin_fmt, &buf) {
            eprintln!("ERR: {e}");
            return ExitCode::from(1);
        }
    } else {
        let path = Path::new(input);
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("glb").to_ascii_lowercase();
        let alias = path.file_stem().and_then(|s| s.to_str()).unwrap_or("hero").to_string();
        if ext == "blend" && eval_blender {
            match eval_blend_cached(path) {
                Ok(glb_path) => {
                    if let Err(e) = session.load_path(&alias, &glb_path) {
                        eprintln!("ERR: {e}");
                        return ExitCode::from(1);
                    }
                }
                Err(e) => { eprintln!("ERR [eval-blender]: {e}"); return ExitCode::from(1); }
            }
        } else if let Err(e) = session.load_path(&alias, path) {
            eprintln!("ERR: {e}");
            return ExitCode::from(1);
        }
    }

    // Configure studio lighting & environment for solo CLI renders (presets or Radiance .hdr)
    session.scene.env.preset = match env_name.as_str() {
        "studio_3point" => EnvPreset::Studio3Point,
        "product_dark_rim" => EnvPreset::ProductDarkRim,
        "arch_overcast" => EnvPreset::ArchOvercast,
        "clear_day_sky" => EnvPreset::ClearDaySky,
        "golden_hour_sky" => EnvPreset::GoldenHourSky,
        "sky" => EnvPreset::PhysicalSky {
            sun_elevation_deg: 38.0, sun_azimuth_deg: 40.0,
            air_density: 1.0, dust_density: 1.0, ozone_density: 1.0, altitude_m: 0.0,
        },
        other if other.to_ascii_lowercase().ends_with(".hdr") || other.to_ascii_lowercase().ends_with(".pic") => {
            match std::fs::read(other).and_then(|b| {
                jolteon_cpu::env::load_radiance_hdr(other, &b)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
            }) {
                Ok(tex) => EnvPreset::Hdri(tex),
                Err(e) => {
                    eprintln!("ERR [hdr]: '{other}': {e}");
                    return ExitCode::from(1);
                }
            }
        }
        _ => EnvPreset::StudioSoft,
    };
    session.scene.env.rotation_deg = env_rot;
    session.scene.env.exposure_ev = env_ev;

    let b = session.scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
    let aspect = cfg.width as f32 / cfg.height.max(1) as f32;
    if !session.scene.camera_from_asset || user_framed {
        session.scene.camera.frame_aabb(b, fill, az, el, aspect);
    }

    if add_key_light && session.scene.lights.is_empty() && b.is_valid() {
        let c = b.center();
        let dist = (b.extent().len() * 2.6).max(3.5);
        let key_pos = c + Vec3::new(0.62, -0.52, 0.58).normalize() * dist;
        let rim_pos = c + Vec3::new(-0.55, 0.72, 0.42).normalize() * dist;
        session.scene.lights.push(Light::area_rect(
            "key_area", key_pos, c, dist * 0.45, dist * 0.32, kelvin_to_rgb(5600.0), dist * dist * 16.0,
        ));
        session.scene.lights.push(Light::area_rect(
            "rim_area", rim_pos, c, dist * 0.30, dist * 0.55, kelvin_to_rgb(7400.0), dist * dist * 10.0,
        ));
    }

    if turntable_bench > 0 {
        use jolteon_bvh::SceneBvh;
        use jolteon_cpu::env::BakedEnv;
        use jolteon_cpu::realtime::TemporalHistory;
        let bvh = SceneBvh::build(&session.scene, session.config.include_collision_hulls, session.config.lod_level);
        let env = BakedEnv::build(&session.scene.env);

        #[cfg(feature = "gpu")]
        if backend != BackendPref::Cpu {
            match jolteon_gpu::GpuContext::new() {
                Ok(ctx) => {
                    let t_up = std::time::Instant::now();
                    let gpu_scene = match jolteon_gpu::GpuUploadedScene::upload(&ctx, &session.scene, &bvh, &env) {
                        Ok(s) => s,
                        Err(e) => { eprintln!("ERR [gpu]: {e}"); return ExitCode::from(1); }
                    };
                    let upload_ms = t_up.elapsed().as_secs_f64() * 1000.0;
                    let scale = session.config.rt_render_scale.clamp(0.5, 1.0);
                    let rw = ((((session.config.width as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
                    let rh = ((((session.config.height as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
                    let mut gpu_sess = match jolteon_gpu::GpuRealtimeSession::new(&ctx, rw, rh, session.scene.lights.len()) {
                        Ok(s) => s,
                        Err(e) => { eprintln!("ERR [gpu]: {e}"); return ExitCode::from(1); }
                    };
                    let mut frame_ms = Vec::with_capacity(turntable_bench as usize);
                    let mut last_rgba = Vec::new();
                    for f in 0..turntable_bench {
                        let cur_az = az + (f as f32) * (360.0 / turntable_bench as f32);
                        session.scene.camera.frame_aabb(b, fill, cur_az, el, aspect);
                        let t0 = std::time::Instant::now();
                        match jolteon_gpu::render_realtime_step_gpu(&ctx, &gpu_scene, &session.scene, &session.config, &mut gpu_sess) {
                            Ok(rgba) => last_rgba = rgba,
                            Err(e) => { eprintln!("ERR [gpu]: {e}"); return ExitCode::from(1); }
                        }
                        frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    frame_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let mean: f64 = frame_ms.iter().sum::<f64>() / frame_ms.len().max(1) as f64;
                    let p95 = frame_ms[((frame_ms.len() - 1) as f64 * 0.95) as usize];
                    println!(
                        "GPU_RT_TURNTABLE [metal:{}] {}x{} frames={} upload={:.1}ms scale={:.2} cas={:.2} | mean={:.2}ms ({:.1} FPS) p95={:.2}ms ({:.1} FPS)",
                        ctx.device_name(), session.config.width, session.config.height, turntable_bench, upload_ms,
                        session.config.rt_render_scale, session.config.rt_sharpen,
                        mean, 1000.0 / mean.max(1e-4), p95, 1000.0 / p95.max(1e-4)
                    );
                    if let Some(ref p) = out_png {
                        let _ = std::fs::write(p, encode_png_rgba(session.config.width, session.config.height, &last_rgba));
                    }
                    return ExitCode::SUCCESS;
                }
                Err(e) if backend == BackendPref::Gpu => {
                    eprintln!("ERR [gpu]: {e}");
                    return ExitCode::from(1);
                }
                Err(_) => {}
            }
        }
        #[cfg(not(feature = "gpu"))]
        if backend == BackendPref::Gpu {
            eprintln!("ERR [gpu]: GPU backend not enabled in this binary. Rebuild with `--features gpu`.");
            return ExitCode::from(2);
        }

        let mut hist = TemporalHistory::new();
        let mut frame_ms = Vec::with_capacity(turntable_bench as usize);
        let mut last_rgba = Vec::new();
        for f in 0..turntable_bench {
            let cur_az = az + (f as f32) * (360.0 / turntable_bench as f32);
            session.scene.camera.frame_aabb(b, fill, cur_az, el, aspect);
            let t0 = std::time::Instant::now();
            last_rgba = render_realtime_step(&session.scene, &bvh, &env, &session.config, &mut hist);
            frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        frame_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean: f64 = frame_ms.iter().sum::<f64>() / frame_ms.len().max(1) as f64;
        let p95 = frame_ms[((frame_ms.len() - 1) as f64 * 0.95) as usize];
        println!(
            "RT_TURNTABLE {}x{} frames={} csm={} taa={} scale={:.2} cas={:.2} | mean={:.2}ms ({:.1} FPS) p95={:.2}ms ({:.1} FPS)",
            session.config.width, session.config.height, turntable_bench,
            session.config.csm_cascades, session.config.taa_frames > 1 || turntable_bench > 1,
            session.config.rt_render_scale, session.config.rt_sharpen,
            mean, 1000.0 / mean.max(1e-4), p95, 1000.0 / p95.max(1e-4)
        );
        if let Some(ref p) = out_png {
            let _ = std::fs::write(p, encode_png_rgba(session.config.width, session.config.height, &last_rgba));
        }
        return ExitCode::SUCCESS;
    }

    // Constant-memory (<32 MB) tiled streaming PNG path for >2MP CPU renders (e.g. 4K)
    if backend == BackendPref::Cpu
        && out_png.is_some()
        && out_exr.is_none()
        && sheet_kind.is_none()
        && (session.config.width as u64 * session.config.height as u64) > 2_000_000
    {
        let p = out_png.as_ref().unwrap();
        let bvh = jolteon_bvh::SceneBvh::build(
            &session.scene,
            session.config.include_collision_hulls,
            session.config.lod_level,
        );
        let env = jolteon_cpu::env::BakedEnv::build(&session.scene.env);
        let file = match std::fs::File::create(p) {
            Ok(f) => f,
            Err(e) => { eprintln!("ERR: create '{p}': {e}"); return ExitCode::from(1); }
        };
        let writer = std::io::BufWriter::with_capacity(65_536, file);
        let (audit, summary) = match jolteon_cpu::render_scene_streaming_png(
            &session.scene, &bvh, &env, &session.config, writer,
        ) {
            Ok(r) => r,
            Err(e) => { eprintln!("ERR: {e}"); return ExitCode::from(1); }
        };
        print!("{summary}");
        if cfg.strict && !audit.strict_pass {
            let _ = std::fs::remove_file(p);
            return ExitCode::from(1);
        }
        return ExitCode::SUCCESS;
    }

    let out = match dispatch_render_scene(&session.scene, &session.config, backend) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("ERR [gpu]: {e}");
            return ExitCode::from(1);
        }
    };
    print!("{}", out.summary);

    if let Some(ref p) = out_png {
        let png = if let Some(ref sk) = sheet_kind {
            match render_contact_sheet(&session.scene, &session.config, sk) {
                Ok(b) => b,
                Err(e) => { eprintln!("ERR: contact sheet failed: {e}"); return ExitCode::from(1); }
            }
        } else {
            encode_png_rgba(session.config.width, session.config.height, &out.rgba8)
        };
        if let Err(e) = std::fs::write(p, png) {
            eprintln!("ERR: write '{p}': {e}");
            return ExitCode::from(1);
        }
    }
    if let Some(ref p) = out_exr {
        let exr = encode_openexr(&out.buffers, &session.scene);
        if let Err(e) = std::fs::write(p, exr) {
            eprintln!("ERR: write '{p}': {e}");
            return ExitCode::from(1);
        }
    }

    if cfg.strict && !out.audit.strict_pass {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

fn cmd_eval(args: &[String]) -> ExitCode {
    let mut strict = true;
    let mut out_png: Option<String> = None;
    let mut out_exr: Option<String> = None;
    let mut sheet_kind: Option<String> = None;
    let mut script_path: Option<String> = None;
    let mut backend = BackendPref::default_for_build();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" if i + 1 < args.len() => { i += 1; backend = BackendPref::parse(&args[i]); }
            "--strict" => strict = true,
            "--no-strict" => strict = false,
            "--out" | "-o" if i + 1 < args.len() => { i += 1; out_png = Some(args[i].clone()); }
            "--exr" if i + 1 < args.len() => { i += 1; out_exr = Some(args[i].clone()); }
            "--sheet" if i + 1 < args.len() => { i += 1; sheet_kind = Some(args[i].clone()); }
            "--dump-aov" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_DUMP_AOV", &args[i]); }
            "--rr-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_RR_WEIGHTS", &args[i]); }
            "--sr-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_SR_WEIGHTS", &args[i]); }
            other if !other.starts_with('-') => script_path = Some(other.to_string()),
            _ => {}
        }
        i += 1;
    }

    let mut session = Session::new();
    let code = if let Some(ref sp) = script_path {
        session.base_dir = Path::new(sp).parent().map(|p| p.to_path_buf());
        match std::fs::read_to_string(sp) {
            Ok(s) => s,
            Err(e) => { eprintln!("ERR: read '{sp}': {e}"); return ExitCode::from(1); }
        }
    } else {
        let mut s = String::new();
        if let Err(e) = io::stdin().read_to_string(&mut s) {
            eprintln!("ERR: stdin read: {e}");
            return ExitCode::from(1);
        }
        s
    };

    // Constant-memory (<32 MB) streaming PNG path for >2MP CPU eval scripts (e.g. 4K)
    if backend == BackendPref::Cpu && out_png.is_some() && out_exr.is_none() && sheet_kind.is_none() {
        let p = out_png.as_ref().unwrap();
        let res = match session.eval_to_png_auto(&code, strict, Path::new(p)) {
            Ok(r) => r,
            Err(e) => { eprintln!("ERR: {e}"); return ExitCode::from(1); }
        };
        print!("{}", res.summary);
        return if !res.ok && strict { ExitCode::from(1) } else { ExitCode::SUCCESS };
    }

    let mut gpu_err: Option<String> = None;
    let res = session.eval_with(&code, strict, |scene, cfg, hist| {
        if backend == BackendPref::Cpu {
            render_scene_with_history(scene, cfg, hist)
        } else {
            match dispatch_render_scene(scene, cfg, backend) {
                Ok(out) => out,
                Err(e) => {
                    gpu_err = Some(e);
                    render_scene_with_history(scene, cfg, hist)
                }
            }
        }
    });
    if let Some(e) = gpu_err {
        eprintln!("ERR [gpu]: {e}");
        return ExitCode::from(1);
    }
    print!("{}", res.summary);
    if !res.ok && strict {
        return ExitCode::from(1);
    }

    if let Some(ref p) = out_png {
        let png = if let Some(ref sk) = sheet_kind {
            match session.export_contact_sheet(sk) {
                Ok(b) => b,
                Err(e) => { eprintln!("ERR: {e}"); return ExitCode::from(1); }
            }
        } else {
            session.export_png()
        };
        if let Err(e) = std::fs::write(p, png) {
            eprintln!("ERR: write '{p}': {e}");
            return ExitCode::from(1);
        }
    }
    if let Some(ref p) = out_exr {
        if let Err(e) = std::fs::write(p, session.export_exr()) {
            eprintln!("ERR: write '{p}': {e}");
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}

fn cmd_inspect(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("ERR: missing input file");
        return ExitCode::from(2);
    }
    let path = Path::new(&args[0]);
    let mut probe: Option<(f32, f32)> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--probe" && i + 1 < args.len() {
            i += 1;
            if let Some((u, v)) = args[i].split_once(',') {
                if let (Ok(u), Ok(v)) = (u.parse(), v.parse()) { probe = Some((u, v)); }
            }
        }
        i += 1;
    }
    let alias = path.file_stem().and_then(|s| s.to_str()).unwrap_or("hero");
    let mut session = Session::new();
    session.config.width = 256;
    session.config.height = 256;
    if let Err(e) = session.load_path(alias, path) {
        eprintln!("ERR: {e}");
        return ExitCode::from(1);
    }
    print!("{}", session.inspect(probe));
    ExitCode::SUCCESS
}

/// Layer 2 Content-Hashed Evaluated-Depsgraph Bridge (`--eval-blender`):
/// Invokes Blender ONCE with `--background --factory-startup` (zero EGL/EEVEE compile!) to evaluate
/// modifiers/GeoNodes/rigs into `.jolteon_cache/<hash>.glb`, then serves cache hits in <5 ms.
fn eval_blend_cached(blend_path: &Path) -> Result<PathBuf, String> {
    let raw = std::fs::read(blend_path).map_err(|e| format!("read blend: {e}"))?;
    let mut salted = Vec::with_capacity(raw.len() + 16);
    salted.extend_from_slice(b"jolteon_eval_v2:");
    salted.extend_from_slice(&raw);
    let hash = fnv1a_64(&salted);
    let cache_dir = PathBuf::from(".jolteon_cache");
    std::fs::create_dir_all(&cache_dir).map_err(|e| format!("mkdir cache: {e}"))?;
    let cached_glb = cache_dir.join(format!("{hash:016x}.glb"));
    if cached_glb.exists() {
        return Ok(cached_glb);
    }

    let blender_bin = find_blender_binary().ok_or(
        "Blender executable not found (checked PATH and /Applications/Blender.app)",
    )?;
    let out_str = cached_glb.to_string_lossy().replace('\\', "/");
    // Export ONLY visible & renderable objects plus the active scene camera & lights (skips hidden asset libraries!)
    let py = format!(
        "import bpy; sc=bpy.context.scene; active_cam=sc.camera; \
[o.hide_set(True) for o in sc.objects if o.type=='CAMERA' and o!=active_cam]; \
bpy.ops.export_scene.gltf(filepath='{out_str}', export_format='GLB', use_visible=True, use_renderable=True, export_apply=True, export_cameras=True, export_lights=True)"
    );
    let status = Command::new(&blender_bin)
        .arg("--background")
        .arg("--factory-startup")
        .arg(blend_path)
        .arg("--python-expr")
        .arg(&py)
        .status()
        .map_err(|e| format!("spawn blender: {e}"))?;
    if !status.success() || !cached_glb.exists() {
        return Err("Blender depsgraph export failed".into());
    }
    Ok(cached_glb)
}

fn find_blender_binary() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BLENDER_BIN") {
        let pb = PathBuf::from(p);
        if pb.exists() { return Some(pb); }
    }
    let mac = PathBuf::from("/Applications/Blender.app/Contents/MacOS/Blender");
    if mac.exists() { return Some(mac); }
    if Command::new("blender").arg("--version").output().is_ok() {
        return Some(PathBuf::from("blender"));
    }
    None
}
