//! `jolteon` CLI — Headless Pure-Rust EEVEE-Lite + Cycles-Lite 3D renderer.
//! Works solo or piped with `forma` / `hullyeah` (`forma ... | jolteon render - --format glb`).
//! Supports Layer 1 native `.blend` SDNA + Layer 2 `fnv1a`-cached `--eval-blender` bridge.

mod cameras;
mod eval_worker;

use jolteon_cpu::encode::{encode_openexr, encode_png_rgba};
use jolteon_cpu::{
    render_contact_sheet, render_realtime_step, render_scene, render_scene_with_cache,
    render_scene_with_history, RenderOutput,
};
use jolteon_dsl::{gbnf_grammar, spec_text, Session};
use jolteon_ir::{
    kelvin_to_rgb, DenoiseMode, EnvPreset, LensDistortion, Light, RenderConfig, RenderEngineKind,
    Scene, ToneMapper, Vec3,
};
use std::io::{self, Read};
use std::path::Path;
use std::process::ExitCode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackendPref {
    Auto,
    Cpu,
    Gpu,
}

impl BackendPref {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "gpu" => Ok(Self::Gpu),
            "metal" if cfg!(target_os = "macos") => Ok(Self::Gpu),
            "vulkan" if cfg!(any(target_os = "windows", target_os = "linux")) => Ok(Self::Gpu),
            "cpu" => Ok(Self::Cpu),
            "auto" => Ok(Self::Auto),
            _ => Err(format!("unavailable backend '{s}' on this platform (choose auto, cpu, or gpu)")),
        }
    }

    fn default_for_build() -> Self {
        #[cfg(feature = "gpu")]
        { Self::Auto }
        #[cfg(not(feature = "gpu"))]
        { Self::Cpu }
    }
}

enum FrameRenderer {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu { context: jolteon_gpu::GpuContext, preference: BackendPref },
}

impl FrameRenderer {
    fn open(preference: BackendPref) -> Result<Self, String> {
        if preference == BackendPref::Cpu {
            return Ok(Self::Cpu);
        }
        #[cfg(feature = "gpu")]
        match jolteon_gpu::GpuContext::new() {
            Ok(context) => Ok(Self::Gpu { context, preference }),
            Err(_) if preference == BackendPref::Auto => Ok(Self::Cpu),
            Err(error) => Err(error),
        }
        #[cfg(not(feature = "gpu"))]
        match preference {
            BackendPref::Gpu => Err("GPU backend requires a build with --features gpu".into()),
            _ => Ok(Self::Cpu),
        }
    }

    #[cfg(feature = "gpu")]
    fn warm_for(&self, cfg: &RenderConfig) {
        if let Self::Gpu { context, .. } = self {
            context.warm_pipelines(cfg);
        }
    }

    fn render(&self, scene: &Scene, cfg: &RenderConfig) -> Result<RenderOutput, String> {
        match self {
            Self::Cpu => Ok(render_scene(scene, cfg)),
            #[cfg(feature = "gpu")]
            Self::Gpu { context, preference } => match jolteon_gpu::render_scene_gpu(context, scene, cfg) {
                Err(error) if *preference == BackendPref::Auto => {
                    eprintln!("WARN [gpu]: {error}; falling back to Tier 1 CPU");
                    Ok(render_scene(scene, cfg))
                }
                result => result,
            },
        }
    }
}

fn dispatch_render_scene(scene: &Scene, cfg: &RenderConfig, backend: BackendPref) -> Result<RenderOutput, String> {
    FrameRenderer::open(backend)?.render(scene, cfg)
}

fn dispatch_contact_sheet(scene: &Scene, cfg: &RenderConfig, kind: &str, backend: BackendPref) -> Result<Vec<u8>, String> {
    #[cfg(feature = "gpu")]
    if backend != BackendPref::Cpu {
        let result = jolteon_gpu::GpuContext::new().and_then(|ctx| {
            jolteon_cpu::render_contact_sheet_with(scene, cfg, kind, |view, tile| {
                jolteon_gpu::render_scene_gpu(&ctx, view, tile).map(|image| image.rgba8)
            })
        });
        match result {
            Err(e) if backend == BackendPref::Auto => eprintln!("WARN [gpu]: {e}; rendering sheet on CPU"),
            result => return result,
        }
    }
    #[cfg(not(feature = "gpu"))]
    if backend == BackendPref::Gpu { return Err("GPU backend requires --features gpu".into()); }
    render_contact_sheet(scene, cfg, kind)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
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
        "eval-worker" => eval_worker::run(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        other => {
            eprintln!("ERR: unknown command '{other}'. Run `jolteon --help`.");
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    println!(
        r#"jolteon v0.1.0 — Headless pure-Rust/WASM EEVEE-Lite + Cycles-Lite renderer
Usage:
  jolteon spec [--gbnf]
  jolteon render <file.glb|obj|stl|usda|blend|-> [options]
  jolteon render <scene.py> [options] -- [script arguments]
    Run a Blender Python script, but record its bpy.ops.render.render calls and render them here.
  jolteon eval [script.jolt] [options]
  jolteon eval-worker [--backend auto|cpu|gpu] [--no-strict] [--no-audit]
    Keep the device, last imported asset, and resident GPU acceleration structures open across
    frames. After READY + NUL, send UTF-8 script and output paths, each terminated by NUL.
    Each reply is OK or ERR, a newline, the render summary or error, and NUL. Close stdin to exit.
  jolteon inspect <file.glb|...> [--probe u,v]

Render options:
  --mode realtime|fast|pt  Engine mode (realtime = 3-cascade CSM + SIMD V-Buffer + GTAO + TAA/FXAA;
                           fast = EEVEE-Lite PCSS+LTC+SSILVB+SSR; pt = Cycles-Lite path tracer)
  --backend auto|cpu|gpu   Compute backend (Metal on macOS, Vulkan on Windows/Linux, requires `--features gpu`)
  --res WxH                Resolution (default: 512x512)
  --spp N                  Path tracer samples per pixel (default: 16)
  --taa N                  Real-Time mode Halton-jittered TAA accumulation frames (default: 1 = FXAA)
  --shadow-samples N       Real-Time / Fast stratified soft shadow rays per light 1..16 (default: auto)
  --csm N                  Real-Time mode Cascaded Shadow Map splits 1..4 (default: 3)
  --rt-scale FLOAT         Real-Time internal render scale 0.34..1.0 (0.5..1.0 for MetalSR, up to 3x for oidn3_temporal; default: 1.0)
  --sharpen FLOAT          Real-Time Contrast-Adaptive Sharpening 0.0..1.0 (CAS, default: 0.35)
  --no-fxaa                Disable FXAA 3.11 in Real-Time mode
  --turntable-bench N      Benchmark N consecutive Real-Time orbit frames (reusing BVH/IBL + TAA)
  --tone agx|agx_punchy|pbr_neutral|aces|filmic|standard  Tone mapper (default: agx)
  --denoise atrous|fast|oidn3|oidn3_temporal|off  Denoiser (default: oidn3 for pt when its weights are installed, else atrous; oidn3/oidn3_temporal load .tza weights at runtime)
  --env PRESET|path.exr|hdr|png|jpg  studio_soft|studio_3point|product_dark_rim|arch_overcast|clear_day_sky|golden_hour_sky|sky or custom map
  --env-rot DEG            Environment HDRI azimuth rotation in degrees (default: 0.0)
  --env-ev FLOAT           Environment HDRI exposure EV offset (default: 0.0)
  --env-bg-blur FLOAT      Camera-visible sky blur 0.0..1.0 without altering lighting (default: 0.0)
  --env-bg-ev FLOAT        Camera-visible sky EV offset without altering lighting (default: 0.0)
  --fog FLOAT              World volumetric fog / god-ray extinction density in m^-1 (default: 0.0)
  --fog-color R,G,B        World fog single-scattering RGB albedo (default: 0.85,0.88,0.92)
  --fog-aniso FLOAT        Henyey-Greenstein phase anisotropy -0.95..0.95 (default: 0.65)
  --fog-height FLOAT       Exponential height falloff m^-1 above --fog-base (default: 0.0)
  --fog-base FLOAT         Height fog base elevation Z in meters (default: 0.0)
  --fog-dist FLOAT         Max volumetric scattering distance in meters (default: auto 60m)
  --ev FLOAT               Exposure EV offset (default: 0.0)
  --lens MM                Perspective lens focal length (36 mm sensor)
  --fstop N                Path-traced aperture (0 = pinhole)
  --focus M                Axial focus distance in meters
  --near M                 Camera near clip distance in meters (default: 0.05)
  --far M|inf              Camera far clip distance in meters, or `inf` (default: inf)
  --distortion k1,k2[,k3,k4,p1,p2]  Brown-Conrady lens distortion coefficients
  --cameras FILE.json      Render a camera trajectory against one resident scene upload
  --frames A..B[:STEP]     Render an animated .blend over one resident upload (requires Blender)
  --motion-blur SHUTTER    Exposure time in frames for --frames and scripts, 0 = off (default: scene setting)
  --motion-steps N         Moments traced inside the exposure (default: --spp, at most 32)
  --az DEG --el DEG        Camera orbit azimuth / elevation (default: 32, 22)
  --fill FLOAT             Hero framing fill factor (default: 0.72)
  --format glb|obj|stl|usda  Format when reading from stdin `-`
  --eval-blender           Layer 2 cached Blender depsgraph bridge for dynamic .blend files
  --include-hulls          Render Hullyeah UCX_* collision hulls (default: auto-hidden)
  --lod N                  Select LOD level (default: 0)
  --transparent            Transparent background alpha
  --strict | --no-strict   Enforce 9-invariant mathematical render oracle (default: strict)
  --no-audit               Skip per-frame full-object audit (recommended for large batch renders)
  --out path.png           Write PNG render (or template like `frame_%05d.png` with --cameras)
  --exr path.exr           Write linear multi-AOV + Cryptomatte OpenEXR 2.0 (supports `%05d`)
  --sheet turn6|4view      Write 1-call contact sheet PNG to --out
  --dump-aov DIR           Dump raw GPU pre-denoise/post-denoise AOV tensors for autoresearch
  --rr-weights FILE        Override embedded 1,416 B MetalRR KPCN fp16 weights at runtime
  --sr-weights FILE        Override embedded 552 B MetalSR controller fp16 weights at runtime
  --oidn3-weights PATH     Path to OIDN 3 spatial .tza weights file or directory (env: JOLTEON_OIDN3_WEIGHTS)
  --oidn3-temporal-weights PATH  Path to OIDN 3 temporal .tza weights file or directory (env: JOLTEON_OIDN3_TEMPORAL_WEIGHTS)"#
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
    let mut env_name = String::new();
    let mut env_rot: Option<f32> = None;
    let mut env_ev: Option<f32> = None;
    let mut env_bg_blur: Option<f32> = None;
    let mut env_bg_ev: Option<f32> = None;
    let mut fog_density: Option<f32> = None;
    let mut fog_color: Option<[f32; 3]> = None;
    let mut fog_aniso: Option<f32> = None;
    let mut fog_height: Option<f32> = None;
    let mut fog_base: Option<f32> = None;
    let mut fog_dist: Option<f32> = None;
    let mut az = 32.0f32;
    let mut el = 22.0f32;
    let mut fill = 0.72f32;
    let (mut lens, mut fstop, mut focus) = (None, None, None);
    let mut near_override: Option<f32> = None;
    let mut far_override: Option<f32> = None;
    let mut distortion_override: Option<LensDistortion> = None;
    let mut cameras_path: Option<String> = None;
    let mut frame_range: Option<(i32, i32, i32)> = None;
    let mut motion_blur: Option<f32> = None;
    let mut motion_steps: Option<u32> = None;
    let mut res_set = false;
    let mut user_framed = false;
    let mut tone_override = None;
    let mut exposure_override = None;
    let mut eval_blender = false;
    let mut denoise_set = false;
    let mut add_key_light = true;
    let mut turntable_bench: u32 = 0;
    let mut backend = BackendPref::default_for_build();

    let (args, script_args) = match args.iter().position(|a| a == "--") {
        Some(split) => (&args[..split], &args[split + 1..]),
        None => (args, &args[..0]),
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" if i + 1 < args.len() => {
                i += 1;
                backend = match BackendPref::parse(&args[i]) {
                    Ok(pref) => pref,
                    Err(e) => { eprintln!("ERR: {e}"); return ExitCode::from(2); }
                };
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
                    if let (Ok(w), Ok(h)) = (w.parse(), h.parse()) { cfg.width = w; cfg.height = h; res_set = true; }
                }
            }
            "--spp" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { cfg.spp = v; } }
            "--taa" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<u32>() { cfg.taa_frames = v.clamp(1, 32); } }
            "--shadow-samples" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<u32>() { cfg.shadow_samples = v.clamp(1, 16); } }
            "--csm" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<u32>() { cfg.csm_cascades = v.clamp(1, 4); } }
            "--rt-scale" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<f32>() { cfg.rt_render_scale = v.clamp(1.0 / 3.0, 1.0); } }
            "--sharpen" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<f32>() { cfg.rt_sharpen = v.clamp(0.0, 1.0); } }
            "--no-fxaa" => cfg.fxaa_enabled = false,
            "--turntable-bench" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { turntable_bench = v; } }
            "--tone" if i + 1 < args.len() => {
                i += 1;
                tone_override = ToneMapper::from_str_opt(&args[i]);
            }
            "--denoise" if i + 1 < args.len() => {
                i += 1;
                denoise_set = true;
                cfg.denoise = match DenoiseMode::from_str_opt(&args[i]) {
                    Some(m) => m,
                    None => {
                        eprintln!("ERR: unknown --denoise '{}' (choose atrous, fast, oidn3, oidn3_temporal, or off)", args[i]);
                        return ExitCode::from(2);
                    }
                };
            }
            "--env" if i + 1 < args.len() => { i += 1; env_name = args[i].clone(); }
            "--env-rot" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { env_rot = Some(v); } }
            "--env-ev" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { env_ev = Some(v); } }
            "--env-bg-blur" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<f32>() { env_bg_blur = Some(v.clamp(0.0, 1.0)); } }
            "--env-bg-ev" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { env_bg_ev = Some(v); } }
            "--fog" | "--vol-density" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<f32>() { fog_density = Some(v.max(0.0)); } }
            "--fog-color" if i + 1 < args.len() => {
                i += 1;
                let parts: Vec<f32> = args[i].split(',').filter_map(|p| p.trim().parse().ok()).collect();
                if parts.len() == 3 { fog_color = Some([parts[0].clamp(0.0, 1.0), parts[1].clamp(0.0, 1.0), parts[2].clamp(0.0, 1.0)]); }
            }
            "--fog-aniso" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<f32>() { fog_aniso = Some(v.clamp(-0.95, 0.95)); } }
            "--fog-height" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<f32>() { fog_height = Some(v.max(0.0)); } }
            "--fog-base" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { fog_base = Some(v); } }
            "--fog-dist" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse::<f32>() { fog_dist = Some(v.max(0.0)); } }
            "--ev" if i + 1 < args.len() => { i += 1; exposure_override = args[i].parse().ok(); }
            "--az" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { az = v; user_framed = true; } }
            "--el" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { el = v; user_framed = true; } }
            "--fill" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { fill = v; user_framed = true; } }
            option @ ("--lens" | "--fstop" | "--focus") => {
                let Some(value) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite())
                    else { eprintln!("ERR: {option} requires a finite number"); return ExitCode::from(2) };
                if value < 0.0 || (option != "--fstop" && value == 0.0) {
                    eprintln!("ERR: invalid {option} value {value}"); return ExitCode::from(2);
                }
                match option {
                    "--lens" => lens = Some(value),
                    "--fstop" => fstop = Some(value),
                    _ => focus = Some(value),
                }
                i += 1;
            }
            "--near" if i + 1 < args.len() => {
                i += 1;
                match args[i].parse::<f32>() {
                    Ok(v) if v.is_finite() && v > 0.0 => near_override = Some(v),
                    _ => { eprintln!("ERR: --near requires a positive finite number"); return ExitCode::from(2); }
                }
            }
            "--far" if i + 1 < args.len() => {
                i += 1;
                if args[i].eq_ignore_ascii_case("inf") || args[i].eq_ignore_ascii_case("infinity") {
                    far_override = Some(f32::INFINITY);
                } else {
                    match args[i].parse::<f32>() {
                        Ok(v) if v.is_finite() && v > 0.0 => far_override = Some(v),
                        _ => { eprintln!("ERR: --far requires a positive number or 'inf'"); return ExitCode::from(2); }
                    }
                }
            }
            "--distortion" if i + 1 < args.len() => {
                i += 1;
                match cameras::parse_distortion_csv(&args[i]) {
                    Ok(d) => distortion_override = Some(d),
                    Err(e) => { eprintln!("ERR: {e}"); return ExitCode::from(2); }
                }
            }
            "--cameras" if i + 1 < args.len() => { i += 1; cameras_path = Some(args[i].clone()); }
            "--frames" => {
                i += 1;
                frame_range = args.get(i).and_then(|v| cameras::parse_frame_range(v));
                if frame_range.is_none() {
                    eprintln!("ERR: --frames requires FIRST..LAST or FIRST..LAST:STEP");
                    return ExitCode::from(2);
                }
            }
            "--motion-blur" => {
                i += 1;
                motion_blur = args.get(i).and_then(|v| v.parse().ok()).filter(|v: &f32| (0.0..=2.0).contains(v));
                if motion_blur.is_none() {
                    eprintln!("ERR: --motion-blur requires an exposure time of 0..2 frames");
                    return ExitCode::from(2);
                }
            }
            "--motion-steps" => {
                i += 1;
                motion_steps = args.get(i).and_then(|v| v.parse().ok()).filter(|v| *v > 0);
                if motion_steps.is_none() {
                    eprintln!("ERR: --motion-steps requires a positive number");
                    return ExitCode::from(2);
                }
            }
            "--auto-frame" => user_framed = true,
            "--format" if i + 1 < args.len() => { i += 1; stdin_fmt = args[i].clone(); }
            "--out" | "-o" if i + 1 < args.len() => { i += 1; out_png = Some(args[i].clone()); }
            "--exr" if i + 1 < args.len() => { i += 1; out_exr = Some(args[i].clone()); }
            "--sheet" if i + 1 < args.len() => { i += 1; sheet_kind = Some(args[i].clone()); }
            "--dump-aov" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_DUMP_AOV", &args[i]); }
            "--rr-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_RR_WEIGHTS", &args[i]); }
            "--sr-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_SR_WEIGHTS", &args[i]); }
            "--oidn3-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_OIDN3_WEIGHTS", &args[i]); }
            "--oidn3-temporal-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_OIDN3_TEMPORAL_WEIGHTS", &args[i]); }
            "--lod" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { cfg.lod_level = v; } }
            "--seed" if i + 1 < args.len() => { i += 1; if let Ok(v) = args[i].parse() { cfg.seed = v; } }
            "--eval-blender" => eval_blender = true,
            "--include-hulls" => cfg.include_collision_hulls = true,
            "--transparent" => cfg.transparent_bg = true,
            "--no-key-light" => add_key_light = false,
            "--strict" => cfg.strict = true,
            "--no-strict" => cfg.strict = false,
            "--no-audit" => cfg.skip_audit = true,
            _ => {}
        }
        i += 1;
    }

    let extension = Path::new(input).extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let animated = extension == "py" || frame_range.is_some();
    if animated && (backend == BackendPref::Cpu || cameras_path.is_some() || sheet_kind.is_some() || turntable_bench > 0) {
        eprintln!("ERR: animations need the GPU backend and cannot be combined with --cameras, --sheet or --turntable-bench");
        return ExitCode::from(2);
    }
    if frame_range.is_some() && extension != "blend" {
        eprintln!("ERR: --frames needs a .blend file");
        return ExitCode::from(2);
    }

    // OIDN 3 is far closer to a converged path trace than à-trous; use it whenever its weights are installed.
    if !denoise_set
        && cfg.engine == RenderEngineKind::Path
        && jolteon_cpu::oidn3::resolve_weights_path(jolteon_cpu::oidn3::Oidn3ModelKind::Spatial).is_ok()
    {
        cfg.denoise = DenoiseMode::Oidn3;
    }

    let mut session = Session::new();
    session.config = cfg;

    // Preflight OIDN 3 weights early so all render paths fail cleanly with setup instructions.
    if session.config.denoise.is_oidn3() {
        let kind = if session.config.denoise == DenoiseMode::Oidn3Temporal {
            jolteon_cpu::oidn3::Oidn3ModelKind::Temporal
        } else {
            jolteon_cpu::oidn3::Oidn3ModelKind::Spatial
        };
        if let Err(e) = jolteon_cpu::oidn3::resolve_weights_path(kind) {
            eprintln!("ERR [oidn3]: {e}");
            return ExitCode::from(2);
        }
    }

    let mut film = None;
    let load_and_setup = |session: &mut Session, film: &mut Option<jolteon_cpu::film::Film>| -> Result<(), ExitCode> {
        if input == "-" {
            let mut buf = Vec::new();
            if let Err(e) = io::stdin().read_to_end(&mut buf) {
                eprintln!("ERR: stdin read failed: {e}");
                return Err(ExitCode::from(1));
            }
            if let Err(e) = session.load_bytes("stdin", &stdin_fmt, &buf) {
                eprintln!("ERR: {e}");
                return Err(ExitCode::from(1));
            }
        } else {
            let path = Path::new(input);
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("glb").to_ascii_lowercase();
            let alias = path.file_stem().and_then(|s| s.to_str()).unwrap_or("hero").to_string();
            if animated {
                use jolteon_cpu::blender_bridge::{load_film, Timeline};
                let timeline = match frame_range {
                    Some((first, last, step)) => Timeline::Frames(first, last, step),
                    None => Timeline::Script(script_args),
                };
                match load_film(&mut session.scene, path, &alias, timeline) {
                    Ok((objects, recorded)) => {
                        session.vars.insert(alias, objects);
                        if !res_set { (session.config.width, session.config.height) = recorded.resolution; }
                        *film = Some(recorded);
                    }
                    Err(e) => { eprintln!("ERR [blender]: {e}"); return Err(ExitCode::from(1)); }
                }
            } else if ext == "blend" && eval_blender {
                match jolteon_cpu::blender_bridge::load(&mut session.scene, path, &alias) {
                    Ok(objects) => { session.vars.insert(alias, objects); }
                    Err(e) => { eprintln!("ERR [eval-blender]: {e}"); return Err(ExitCode::from(1)); }
                }
            } else if let Err(e) = session.load_path(&alias, path) {
                eprintln!("ERR: {e}");
                return Err(ExitCode::from(1));
            }
        }

        if let Some(tone) = tone_override.or(session.scene.view_transform) {
            session.config.tonemap = tone;
        }
        if let Some(ev) = exposure_override.or(session.scene.exposure_ev) {
            session.config.exposure_ev = ev;
        }

        // Configure studio lighting & environment for solo CLI renders (presets or custom HDRI/EXR/LDR)
        let authored_world = matches!(
            session.scene.env.preset,
            EnvPreset::Solid(_) | EnvPreset::Hdri(_) | EnvPreset::PhysicalSky { .. }
        );
        if !env_name.is_empty() {
            session.scene.env.rotation_deg = 0.0;
            session.scene.env.exposure_ev = 0.0;
            session.scene.env.bg_blur = 0.0;
            session.scene.env.bg_exposure_ev = 0.0;
        }
        session.scene.env.preset = match env_name.as_str() {
            "" => session.scene.env.preset.clone(),
            "studio_3point" => EnvPreset::Studio3Point,
            "product_dark_rim" => EnvPreset::ProductDarkRim,
            "arch_overcast" => EnvPreset::ArchOvercast,
            "clear_day_sky" => EnvPreset::ClearDaySky,
            "golden_hour_sky" => EnvPreset::GoldenHourSky,
            "sky" => EnvPreset::PhysicalSky {
                sun_elevation_deg: 38.0, sun_azimuth_deg: 40.0,
                air_density: 1.0, dust_density: 1.0, ozone_density: 1.0, altitude_m: 0.0,
            },
            other if jolteon_cpu::env::is_env_image_path(other) => {
                match std::fs::read(other).and_then(|b| {
                    jolteon_cpu::env::load_env_image(other, &b)
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
                }) {
                    Ok(tex) => EnvPreset::Hdri(tex),
                    Err(e) => {
                        eprintln!("ERR [env]: '{other}': {e}");
                        return Err(ExitCode::from(1));
                    }
                }
            }
            _ => EnvPreset::StudioSoft,
        };
        if let Some(v) = env_rot { session.scene.env.rotation_deg = v; }
        if let Some(v) = env_ev { session.scene.env.exposure_ev = v; }
        if let Some(v) = env_bg_blur { session.scene.env.bg_blur = v; }
        if let Some(v) = env_bg_ev { session.scene.env.bg_exposure_ev = v; }
        if let Some(v) = fog_density { session.scene.volume.density = v; }
        if let Some(c) = fog_color { session.scene.volume.color = Vec3::from_array(c); }
        if let Some(v) = fog_aniso { session.scene.volume.anisotropy = v; }
        if let Some(v) = fog_height { session.scene.volume.height_falloff = v; }
        if let Some(v) = fog_base { session.scene.volume.height_base = v; }
        if let Some(v) = fog_dist { session.scene.volume.max_distance = v; }

        let b = session.scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
        let aspect = cfg.width as f32 / cfg.height.max(1) as f32;
        if let Some(mm) = lens { session.scene.camera.set_lens_mm(mm, 36.0, aspect); }
        if !session.scene.camera_from_asset || user_framed {
            session.scene.camera.frame_aabb(b, fill, az, el, aspect);
        }

        if let Some(n) = fstop { session.scene.camera.f_stop = n; }
        if let Some(m) = focus { session.scene.camera.focus_distance = m; }
        if let Some(n) = near_override { session.scene.camera.z_near = n; }
        if let Some(f) = far_override { session.scene.camera.z_far = f; }
        if !(session.scene.camera.z_near.is_finite()
            && session.scene.camera.z_near > 0.0
            && (session.scene.camera.z_far.is_infinite()
                || session.scene.camera.z_far > session.scene.camera.z_near))
        {
            eprintln!(
                "ERR: need 0 < near < far, got near={} far={}",
                session.scene.camera.z_near, session.scene.camera.z_far
            );
            return Err(ExitCode::from(2));
        }
        if let Some(d) = distortion_override { session.scene.camera.distortion = d; }

        if add_key_light && !authored_world && session.scene.lights.is_empty() && b.is_valid() {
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
        Ok(())
    };

    // Overlap GPU device + shader library initialization with scene loading & texture decoding,
    // moving `session.scene` with zero cloning across the channel.
    #[cfg(feature = "gpu")]
    if backend != BackendPref::Cpu && turntable_bench == 0 && sheet_kind.is_none() && cameras_path.is_none() && !animated {
        let prof = std::env::var_os("JOLTEON_PROFILE").is_some();
        let t_all = std::time::Instant::now();
        return std::thread::scope(|scope| {
            let (job, incoming) = std::sync::mpsc::sync_channel::<(Scene, RenderConfig)>(1);
            let (reply, output) = std::sync::mpsc::sync_channel(1);
            let warm_cfg = session.config;
            scope.spawn(move || {
                let t_open = std::time::Instant::now();
                let renderer = FrameRenderer::open(backend);
                if let Ok(ref r) = renderer {
                    r.warm_for(&warm_cfg);
                }
                let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
                if let Ok((scene, cfg)) = incoming.recv() {
                    let t_ren = std::time::Instant::now();
                    let result = renderer
                        .as_ref()
                        .map_err(Clone::clone)
                        .and_then(|r| r.render(&scene, &cfg));
                    let ren_ms = t_ren.elapsed().as_secs_f64() * 1000.0;
                    let _ = reply.send((result, scene, open_ms, ren_ms));
                }
            });
            let t_load = std::time::Instant::now();
            if let Err(code) = load_and_setup(&mut session, &mut film) {
                drop(job);
                return code;
            }
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let moved_scene = std::mem::take(&mut session.scene);
            if job.send((moved_scene, session.config)).is_err() {
                eprintln!("ERR [gpu]: renderer worker terminated unexpectedly");
                return ExitCode::from(1);
            }
            drop(job);
            let (out, returned_scene, open_ms, ren_ms) = match output.recv() {
                Ok((Ok(o), s, om, rm)) => (o, s, om, rm),
                Ok((Err(e), _, _, _)) => {
                    eprintln!("ERR [gpu]: {e}");
                    return ExitCode::from(1);
                }
                Err(e) => {
                    eprintln!("ERR [gpu]: {e}");
                    return ExitCode::from(1);
                }
            };
            session.scene = returned_scene;
            print!("{}", out.summary);
            let t_png = std::time::Instant::now();
            if let Some(ref p) = out_png {
                let png = encode_png_rgba(session.config.width, session.config.height, &out.rgba8);
                if let Err(e) = std::fs::write(p, png) {
                    eprintln!("ERR: write '{p}': {e}");
                    return ExitCode::from(1);
                }
            }
            let png_ms = t_png.elapsed().as_secs_f64() * 1000.0;
            if let Some(ref p) = out_exr {
                let exr = encode_openexr(&out.buffers, &session.scene);
                if let Err(e) = std::fs::write(p, exr) {
                    eprintln!("ERR: write '{p}': {e}");
                    return ExitCode::from(1);
                }
            }
            if prof {
                eprintln!(
                    "PROFILE[cli]: load={load_ms:.1}ms gpu_open={open_ms:.1}ms render={ren_ms:.1}ms png={png_ms:.1}ms total={:.1}ms",
                    t_all.elapsed().as_secs_f64() * 1000.0
                );
            }
            if cfg.strict && !out.audit.strict_pass {
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        });
    }

    if let Err(code) = load_and_setup(&mut session, &mut film) {
        return code;
    }
    let b = session.scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
    let aspect = cfg.width as f32 / cfg.height.max(1) as f32;

    if let Some(film) = film {
        // A script may render many pictures on one timeline frame; number those from zero instead.
        let mut numbers: Vec<usize> = (0..film.len()).map(|i| film.frame(i).0.max(0.0) as usize).collect();
        if numbers.iter().collect::<std::collections::HashSet<_>>().len() < numbers.len() {
            numbers = (0..film.len()).collect();
        }
        let frames: Vec<_> = (0..film.len()).map(|i| {
            let (index, out) = (numbers[i], film.frame(i).1);
            cameras::CameraFrame {
                camera: session.scene.camera,
                seed: None,
                out_png: match &out_png {
                    Some(template) => Some(cameras::format_frame_path(template, index, film.len())),
                    None => out.map(String::from),
                },
                out_exr: out_exr.as_ref().map(|t| cameras::format_frame_path(t, index, film.len())),
            }
        }).collect();
        if frames.iter().all(|f| f.out_png.is_none() && f.out_exr.is_none()) {
            eprintln!("ERR: no output path: pass --out frame_%05d.png");
            return ExitCode::from(2);
        }
        let shutter = motion_blur.unwrap_or(film.shutter);
        let steps = if shutter > 0.0 { motion_steps.unwrap_or(cfg.spp.min(32)).min(cfg.spp).max(1) } else { 1 };
        return render_camera_sequence(&mut session, &frames, Some((film, shutter, steps)), backend, None, None);
    }

    if let Some(ref cam_file) = cameras_path {
        let frames = match cameras::load_camera_frames(Path::new(cam_file), &session.scene.camera, aspect) {
            Ok(f) => f,
            Err(e) => { eprintln!("ERR: {e}"); return ExitCode::from(2); }
        };
        return render_camera_sequence(
            &mut session,
            &frames,
            None,
            backend,
            out_png.as_deref(),
            out_exr.as_deref(),
        );
    }

    if turntable_bench > 0 {
        use jolteon_bvh::SceneBvh;
        use jolteon_cpu::env::BakedEnv;
        use jolteon_cpu::realtime::TemporalHistory;
        let env = BakedEnv::build(&session.scene.env);

        #[cfg(feature = "gpu")]
        if backend != BackendPref::Cpu {
            match jolteon_gpu::GpuContext::new() {
                Ok(ctx) => {
                    let t_up = std::time::Instant::now();
                    let gpu_scene = match jolteon_gpu::GpuUploadedScene::upload_scene(
                        &ctx,
                        &session.scene,
                        &env,
                        session.config.include_collision_hulls,
                        session.config.lod_level,
                    ) {
                        Ok(s) => s,
                        Err(e) => { eprintln!("ERR [gpu]: {e}"); return ExitCode::from(1); }
                    };
                    let upload_ms = t_up.elapsed().as_secs_f64() * 1000.0;
                    let min_scale = if session.config.denoise == DenoiseMode::Oidn3Temporal {
                        1.0 / 3.0
                    } else {
                        0.5
                    };
                    let scale = session.config.rt_render_scale.clamp(min_scale, 1.0);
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
                        "GPU_RT_TURNTABLE [{}:{}] {}x{} frames={} upload={:.1}ms scale={:.2} cas={:.2} | mean={:.2}ms ({:.1} FPS) p95={:.2}ms ({:.1} FPS)",
                        jolteon_gpu::BACKEND_NAME, ctx.device_name(), session.config.width, session.config.height, turntable_bench, upload_ms,
                        session.config.rt_render_scale, session.config.rt_sharpen,
                        mean, 1000.0 / mean.max(1e-4), p95, 1000.0 / p95.max(1e-4)
                    );
                    if let Some(ref p) = out_png {
                        let _ = std::fs::write(p, encode_png_rgba(session.config.width, session.config.height, &last_rgba));
                    }
                    return ExitCode::SUCCESS;
                }
                Err(e) if backend == BackendPref::Gpu || film.is_some() => {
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

        let bvh = SceneBvh::build(&session.scene, session.config.include_collision_hulls, session.config.lod_level);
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
        && !session.config.denoise.is_oidn3()
        && out_png.is_some()
        && out_exr.is_none()
        && sheet_kind.is_none()
        && (session.config.width as u64 * session.config.height as u64) > 2_000_000
        && session.scene.focus.is_none()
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
            match dispatch_contact_sheet(&session.scene, &session.config, sk, backend) {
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
    let mut skip_audit = false;
    let mut out_png: Option<String> = None;
    let mut out_exr: Option<String> = None;
    let mut sheet_kind: Option<String> = None;
    let mut script_path: Option<String> = None;
    let mut backend = BackendPref::default_for_build();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" if i + 1 < args.len() => {
                i += 1;
                backend = match BackendPref::parse(&args[i]) {
                    Ok(pref) => pref,
                    Err(e) => { eprintln!("ERR: {e}"); return ExitCode::from(2); }
                };
            }
            "--strict" => strict = true,
            "--no-strict" => strict = false,
            "--no-audit" => skip_audit = true,
            "--out" | "-o" if i + 1 < args.len() => { i += 1; out_png = Some(args[i].clone()); }
            "--exr" if i + 1 < args.len() => { i += 1; out_exr = Some(args[i].clone()); }
            "--sheet" if i + 1 < args.len() => { i += 1; sheet_kind = Some(args[i].clone()); }
            "--dump-aov" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_DUMP_AOV", &args[i]); }
            "--rr-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_RR_WEIGHTS", &args[i]); }
            "--sr-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_SR_WEIGHTS", &args[i]); }
            "--oidn3-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_OIDN3_WEIGHTS", &args[i]); }
            "--oidn3-temporal-weights" if i + 1 < args.len() => { i += 1; std::env::set_var("JOLTEON_OIDN3_TEMPORAL_WEIGHTS", &args[i]); }
            other if !other.starts_with('-') => script_path = Some(other.to_string()),
            _ => {}
        }
        i += 1;
    }

    let mut session = Session::new();
    session.config.skip_audit = skip_audit;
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
        return if !res.rendered || (!res.ok && strict) { ExitCode::from(1) } else { ExitCode::SUCCESS };
    }

    // Overlap GPU device + shader library startup with scene loading on all GPU platforms,
    // and write PNG/EXR outputs while the GPU context tears down.
    #[cfg(feature = "gpu")]
    if backend != BackendPref::Cpu {
        return std::thread::scope(|scope| {
            let (job, incoming) = std::sync::mpsc::sync_channel::<(Scene, RenderConfig)>(1);
            let (reply, output) = std::sync::mpsc::sync_channel(1);
            scope.spawn(move || {
                let renderer = FrameRenderer::open(backend);
                if let Ok((scene, cfg)) = incoming.recv() {
                    let result = renderer.as_ref().map_err(Clone::clone)
                        .and_then(|renderer| renderer.render(&scene, &cfg));
                    let _ = reply.send(result);
                }
            });
            let res = session.try_eval_with(&code, strict, |scene, cfg, _| {
                job.send((scene.clone(), *cfg)).map_err(|e| format!("ERR [gpu]: {e}"))?;
                output.recv().map_err(|e| format!("ERR [gpu]: {e}"))?.map_err(|e| format!("ERR [gpu]: {e}"))
            });
            drop(job);
            finish_eval(&mut session, res, strict, out_png.as_deref(), out_exr.as_deref(), sheet_kind.as_deref())
        });
    }

    let res = session.try_eval_with(&code, strict, |scene, cfg, hist| {
        if backend == BackendPref::Cpu {
            Ok(render_scene_with_history(scene, cfg, hist))
        } else {
            dispatch_render_scene(scene, cfg, backend).map_err(|e| format!("ERR [gpu]: {e}"))
        }
    });
    finish_eval(&mut session, res, strict, out_png.as_deref(), out_exr.as_deref(), sheet_kind.as_deref())
}

fn finish_eval(session: &mut Session, res: jolteon_dsl::EvalResult, strict: bool,
               out_png: Option<&str>, out_exr: Option<&str>, sheet_kind: Option<&str>) -> ExitCode {
    if !res.rendered && res.summary.starts_with("ERR [gpu]:") {
        eprintln!("{}", res.summary);
        return ExitCode::from(1);
    }
    print!("{}", res.summary);
    if !res.rendered || (!res.ok && strict) {
        return ExitCode::from(1);
    }

    if let Some(p) = out_png {
        let png = if let Some(sk) = sheet_kind {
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
    if let Some(p) = out_exr {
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

/// Render a multi-camera trajectory against a single resident scene upload (GPU) or BVH/IBL build (CPU).
/// `film` is a recorded animation with its shutter time and motion steps; it needs the GPU.
fn render_camera_sequence(
    session: &mut Session,
    frames: &[cameras::CameraFrame],
    mut film: Option<(jolteon_cpu::film::Film, f32, u32)>,
    backend: BackendPref,
    out_png_tpl: Option<&str>,
    out_exr_tpl: Option<&str>,
) -> ExitCode {
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::realtime::TemporalHistory;

    let total = frames.len();
    let t_all = std::time::Instant::now();
    let base_seed = session.config.seed;
    let strict = session.config.strict;

    let write_outputs = |idx: usize, frame: &cameras::CameraFrame, out: &RenderOutput, scene: &Scene, cfg: &RenderConfig| -> Result<(), String> {
        let png_path = frame
            .out_png
            .clone()
            .or_else(|| out_png_tpl.map(|t| cameras::format_frame_path(t, idx, total)));
        if let Some(ref p) = png_path {
            if let Some(parent) = Path::new(p).parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
            }
            let png = encode_png_rgba(cfg.width, cfg.height, &out.rgba8);
            std::fs::write(p, png).map_err(|e| format!("write '{p}': {e}"))?;
        }
        let exr_path = frame
            .out_exr
            .clone()
            .or_else(|| out_exr_tpl.map(|t| cameras::format_frame_path(t, idx, total)));
        if let Some(ref p) = exr_path {
            if let Some(parent) = Path::new(p).parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
            }
            let exr = encode_openexr(&out.buffers, scene);
            std::fs::write(p, exr).map_err(|e| format!("write '{p}': {e}"))?;
        }
        Ok(())
    };

    #[cfg(feature = "gpu")]
    if backend != BackendPref::Cpu {
        match jolteon_gpu::GpuContext::new() {
            Ok(ctx) => {
                ctx.warm_pipelines(&session.config);
                let t_up = std::time::Instant::now();
                let mut baked_env = BakedEnv::build(&session.scene.env);
                let lod = session.config.lod_level;
                let uploaded = if film.is_some() {
                    jolteon_gpu::GpuUploadedScene::upload_animated(&ctx, &session.scene, &baked_env, lod)
                } else {
                    let hulls = session.config.include_collision_hulls;
                    jolteon_gpu::GpuUploadedScene::upload_scene(&ctx, &session.scene, &baked_env, hulls, lod)
                };
                let mut gpu_scene = match uploaded {
                    Ok(s) => s,
                    Err(e) if backend == BackendPref::Auto && film.is_none() => {
                        eprintln!("WARN [gpu]: {e}; falling back to Tier 1 CPU");
                        return render_camera_sequence(session, frames, None, BackendPref::Cpu, out_png_tpl, out_exr_tpl);
                    }
                    Err(e) => {
                        eprintln!("ERR [gpu]: {e}");
                        return ExitCode::from(1);
                    }
                };
                let upload_ms = t_up.elapsed().as_secs_f64() * 1000.0;
                let mut scratch = jolteon_gpu::GpuPathScratch::new();
                let mut any_strict_fail = false;

                // Pipeline post-FX (bloom/tonemap) + PNG/EXR encoding + disk writes on a background
                // thread so the GPU immediately starts frame N+1 while CPU finishes frame N (bit-identical).
                struct WriteJob {
                    idx: usize,
                    png_path: Option<String>,
                    exr_path: Option<String>,
                    cfg: RenderConfig,
                    rgba8: Vec<u8>,
                    deferred_postfx: bool,
                    buffers: Option<jolteon_cpu::postfx::RenderBuffers>,
                }
                let has_exr = out_exr_tpl.is_some() || frames.iter().any(|f| f.out_exr.is_some());
                let exr_scene = if has_exr { Some(session.scene.clone()) } else { None };
                let batch_res: Result<(), String> = std::thread::scope(|scope| {
                    let (tx, rx) = std::sync::mpsc::sync_channel::<WriteJob>(2);
                    let exr_scene_ref = exr_scene.as_ref();
                    let writer = scope.spawn(move || -> Result<(), String> {
                        while let Ok(mut job) = rx.recv() {
                            if job.deferred_postfx {
                                if let Some(ref mut bufs) = job.buffers {
                                    if job.cfg.bloom_strength > 1e-4 || job.cfg.lens_dispersion > 1e-4 {
                                        jolteon_cpu::postfx::apply_optical_glare_and_dispersion(
                                            &mut bufs.beauty,
                                            job.cfg.width as usize,
                                            job.cfg.height as usize,
                                            job.cfg.bloom_strength,
                                            job.cfg.lens_dirt,
                                            job.cfg.lens_dispersion,
                                        );
                                    }
                                    job.rgba8 = jolteon_cpu::postfx::resolve_slices_to_rgba8(
                                        &bufs.beauty,
                                        &bufs.alpha,
                                        &bufs.obj_id,
                                        job.cfg.width,
                                        job.cfg.height,
                                        job.cfg.tonemap,
                                        job.cfg.exposure_ev,
                                        job.cfg.auto_exposure,
                                        job.cfg.transparent_bg,
                                    );
                                }
                            }
                            if let Some(ref p) = job.png_path {
                                if let Some(parent) = Path::new(p).parent().filter(|d| !d.as_os_str().is_empty()) {
                                    std::fs::create_dir_all(parent)
                                        .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
                                }
                                let png = encode_png_rgba(job.cfg.width, job.cfg.height, &job.rgba8);
                                std::fs::write(p, png)
                                    .map_err(|e| format!("frame {}: write '{p}': {e}", job.idx))?;
                            }
                            if let (Some(ref p), Some(ref bufs), Some(sc)) = (&job.exr_path, &job.buffers, exr_scene_ref) {
                                if let Some(parent) = Path::new(p).parent().filter(|d| !d.as_os_str().is_empty()) {
                                    std::fs::create_dir_all(parent)
                                        .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
                                }
                                let exr = encode_openexr(bufs, sc);
                                std::fs::write(p, exr)
                                    .map_err(|e| format!("frame {}: write '{p}': {e}", job.idx))?;
                            }
                        }
                        Ok(())
                    });

                    for (idx, frame) in frames.iter().enumerate() {
                        if film.is_none() {
                            session.scene.camera = frame.camera;
                        }
                        session.config.seed = frame.seed.unwrap_or(base_seed);
                        let png_path = frame
                            .out_png
                            .clone()
                            .or_else(|| out_png_tpl.map(|t| cameras::format_frame_path(t, idx, total)));
                        let exr_path = frame
                            .out_exr
                            .clone()
                            .or_else(|| out_exr_tpl.map(|t| cameras::format_frame_path(t, idx, total)));
                        let readback_mode = if exr_path.is_some() {
                            jolteon_gpu::GpuReadbackMode::Full
                        } else if session.config.skip_audit {
                            jolteon_gpu::GpuReadbackMode::DeferredPostFx
                        } else {
                            jolteon_gpu::GpuReadbackMode::RgbaOnly
                        };
                        let t_f = std::time::Instant::now();
                        if let Some((film, shutter, steps)) = &mut film {
                            if film.begin(&mut session.scene, idx) {
                                baked_env = BakedEnv::build(&session.scene.env);
                            }
                            let (seed, spp) = (session.config.seed, session.config.spp);
                            for step in 0..*steps {
                                let moment = ((step as f32 + 0.5) / *steps as f32 - 0.5) * *shutter;
                                film.pose(&mut session.scene, idx, moment);
                                gpu_scene.update_animated(&ctx, &session.scene, &baked_env, lod)?;
                                if *steps > 1 {
                                    let mut cfg = session.config;
                                    // Spread the samples evenly; the count is at least one per moment.
                                    cfg.spp = spp * (step + 1) / *steps - spp * step / *steps;
                                    cfg.seed = seed.wrapping_add(step.wrapping_mul(0x9E37_79B1));
                                    jolteon_gpu::trace_shutter_moment(&ctx, &gpu_scene, &session.scene, &cfg, &mut scratch)?;
                                }
                            }
                            film.pose(&mut session.scene, idx, 0.0);
                        }
                        let out = jolteon_gpu::render_uploaded_scene_gpu_with_scratch(
                            &ctx,
                            &gpu_scene,
                            &session.scene,
                            &session.config,
                            &mut scratch,
                            readback_mode,
                        )
                        .map_err(|e| format!("gpu frame {idx}: {e}"))?;
                        if strict && !out.audit.strict_pass {
                            any_strict_fail = true;
                        }
                        println!(
                            "FRAME {}/{total} [{:.1}ms {}:{}] {}",
                            idx + 1,
                            t_f.elapsed().as_secs_f64() * 1000.0,
                            jolteon_gpu::BACKEND_NAME,
                            ctx.device_name(),
                            out.summary.lines().next().unwrap_or("OK"),
                        );
                        let deferred_postfx = out.rgba8.is_empty() && !out.buffers.beauty.is_empty();
                        let need_buffers = exr_path.is_some() || deferred_postfx;
                        tx.send(WriteJob {
                            idx,
                            png_path,
                            exr_path,
                            cfg: session.config,
                            rgba8: out.rgba8,
                            deferred_postfx,
                            buffers: if need_buffers {
                                Some(out.buffers)
                            } else {
                                None
                            },
                        })
                        .map_err(|_| "background frame writer exited early".to_string())?;
                    }
                    drop(tx);
                    writer.join().map_err(|_| "background frame writer panicked".to_string())?
                });
                if let Err(e) = batch_res {
                    eprintln!("ERR [{e}]");
                    return ExitCode::from(1);
                }
                println!(
                    "BATCH_DONE [{}:{}] frames={total} upload={upload_ms:.1}ms total={:.1}ms",
                    jolteon_gpu::BACKEND_NAME,
                    ctx.device_name(),
                    t_all.elapsed().as_secs_f64() * 1000.0,
                );
                return if any_strict_fail { ExitCode::from(1) } else { ExitCode::SUCCESS };
            }
            Err(e) if backend == BackendPref::Gpu => {
                eprintln!("ERR [gpu]: {e}");
                return ExitCode::from(1);
            }
            Err(e) => {
                eprintln!("WARN [gpu]: {e}; falling back to Tier 1 CPU");
            }
        }
    }
    #[cfg(not(feature = "gpu"))]
    if backend == BackendPref::Gpu || film.take().is_some() {
        eprintln!("ERR [gpu]: GPU backend not enabled in this binary. Rebuild with `--features gpu`.");
        return ExitCode::from(2);
    }

    let t_build = std::time::Instant::now();
    let bvh = jolteon_bvh::SceneBvh::build(
        &session.scene,
        session.config.include_collision_hulls,
        session.config.lod_level,
    );
    let baked_env = BakedEnv::build(&session.scene.env);
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let mut history = TemporalHistory::new();
    let mut any_strict_fail = false;
    for (idx, frame) in frames.iter().enumerate() {
        session.scene.camera = frame.camera;
        session.config.seed = frame.seed.unwrap_or(base_seed);
        let t_f = std::time::Instant::now();
        let out = render_scene_with_cache(&session.scene, &bvh, &baked_env, &session.config, &mut history);
        if let Err(e) = write_outputs(idx, frame, &out, &session.scene, &session.config) {
            eprintln!("ERR [frame {idx}]: {e}");
            return ExitCode::from(1);
        }
        if strict && !out.audit.strict_pass {
            any_strict_fail = true;
        }
        println!(
            "FRAME {}/{total} [{:.1}ms cpu] {}",
            idx + 1,
            t_f.elapsed().as_secs_f64() * 1000.0,
            out.summary.lines().next().unwrap_or("OK"),
        );
    }
    println!(
        "BATCH_DONE [cpu] frames={total} bvh_env={build_ms:.1}ms total={:.1}ms",
        t_all.elapsed().as_secs_f64() * 1000.0,
    );
    if any_strict_fail { ExitCode::from(1) } else { ExitCode::SUCCESS }
}
