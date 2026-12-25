//! Stdio worker for independent single-frame jobs. EOF releases the GPU device.
use super::{BackendPref, FrameRenderer};
use jolteon_dsl::{ImportCache, Session};
use std::{
    fs,
    io::{self, BufRead, Write},
    path::Path,
    process::ExitCode,
};

#[cfg(feature = "gpu")]
struct GpuWorkerState {
    cached_scene: Option<(u64, jolteon_gpu::GpuUploadedScene)>,
    scratch: jolteon_gpu::GpuPathScratch,
}

pub(super) fn run(args: &[String]) -> ExitCode {
    let mut backend = BackendPref::default_for_build();
    let mut strict = true;
    let mut skip_audit = false;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--backend" => match args
                .next()
                .ok_or_else(|| "missing backend".to_string())
                .and_then(|s| BackendPref::parse(s))
            {
                Ok(value) => backend = value,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            },
            "--strict" => strict = true,
            "--no-strict" => strict = false,
            "--no-audit" => skip_audit = true,
            _ => {
                eprintln!("unknown eval-worker option '{arg}'");
                return ExitCode::from(2);
            }
        }
    }

    let renderer = match FrameRenderer::open(backend) {
        Ok(renderer) => renderer,
        Err(e) => {
            eprintln!("ERR [worker]: {e}");
            return ExitCode::FAILURE;
        }
    };
    match serve(io::stdin().lock(), io::stdout().lock(), &renderer, strict, skip_audit) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERR [worker]: {e}");
            ExitCode::FAILURE
        }
    }
}

fn serve(
    mut input: impl BufRead,
    mut output: impl Write,
    renderer: &FrameRenderer,
    strict: bool,
    skip_audit: bool,
) -> io::Result<()> {
    output.write_all(b"READY\0")?;
    output.flush()?;
    let mut imports = ImportCache::default();
    #[cfg(feature = "gpu")]
    let mut gpu_state = GpuWorkerState {
        cached_scene: None,
        scratch: jolteon_gpu::GpuPathScratch::new(),
    };
    while let Some(script) = read_path(&mut input)? {
        let out = read_path(&mut input)?
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "missing PNG path"))?;
        let result = (|| {
            let script = std::str::from_utf8(&script).map_err(|e| e.to_string())?;
            let out = std::str::from_utf8(&out).map_err(|e| e.to_string())?;
            #[cfg(feature = "gpu")]
            {
                eval_png(Path::new(script), Path::new(out), renderer, strict, skip_audit, &mut imports, &mut gpu_state)
            }
            #[cfg(not(feature = "gpu"))]
            {
                eval_png(Path::new(script), Path::new(out), renderer, strict, skip_audit, &mut imports)
            }
        })();
        let (status, summary) = match result {
            Ok(s) => ("OK", s),
            Err(e) => ("ERR", e),
        };
        write!(output, "{status}\n{}\0", summary.replace('\0', "\\0"))?;
        output.flush()?;
    }
    Ok(())
}

fn read_path(input: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    let mut path = Vec::new();
    if input.read_until(0, &mut path)? == 0 {
        return Ok(None);
    }
    if path.pop() != Some(0) {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "unterminated path",
        ));
    }
    Ok(Some(path))
}

fn eval_png(
    script: &Path,
    out: &Path,
    renderer: &FrameRenderer,
    strict: bool,
    skip_audit: bool,
    imports: &mut ImportCache,
    #[cfg(feature = "gpu")] gpu_state: &mut GpuWorkerState,
) -> Result<String, String> {
    let code =
        fs::read_to_string(script).map_err(|e| format!("read '{}': {e}", script.display()))?;
    let mut session = Session::new();
    session.base_dir = script.parent().map(Path::to_owned);
    session.config.skip_audit = skip_audit;
    session.import_cache = Some(std::mem::take(imports));
    let result = match renderer {
        FrameRenderer::Cpu => session.eval_to_png_auto(&code, strict, out),
        #[cfg(feature = "gpu")]
        FrameRenderer::Gpu { context, preference } => {
            let result = session.try_eval_with_key(&code, strict, |scene, cfg, _, cache_key| {
                let render_res = if let Some(key) = cache_key {
                    let hit = gpu_state.cached_scene.as_ref().is_some_and(|(k, _)| *k == key);
                    if !hit {
                        // Drop previous scene first to keep peak VRAM bounded.
                        gpu_state.cached_scene = None;
                        let baked_env = jolteon_cpu::env::BakedEnv::build(&scene.env);
                        match jolteon_gpu::GpuUploadedScene::upload_scene(
                            context,
                            scene,
                            &baked_env,
                            cfg.include_collision_hulls,
                            cfg.lod_level,
                        ) {
                            Ok(uploaded) => gpu_state.cached_scene = Some((key, uploaded)),
                            Err(e) => return Err(e),
                        }
                    }
                    let (_, uploaded) = gpu_state.cached_scene.as_ref().expect("gpu_cache populated above");
                    jolteon_gpu::render_uploaded_scene_gpu_with_scratch(
                        context,
                        uploaded,
                        scene,
                        cfg,
                        &mut gpu_state.scratch,
                        jolteon_gpu::GpuReadbackMode::RgbaOnly,
                    )
                } else {
                    gpu_state.cached_scene = None;
                    jolteon_gpu::render_scene_gpu(context, scene, cfg)
                };
                match render_res {
                    Err(error) if *preference == BackendPref::Auto => {
                        eprintln!("WARN [gpu]: {error}; falling back to Tier 1 CPU");
                        Ok(jolteon_cpu::render_scene(scene, cfg))
                    }
                    other => other,
                }
            });
            if result.rendered {
                fs::write(out, session.export_png())
                    .map_err(|e| format!("write '{}': {e}", out.display()))
                    .map(|()| result)
            } else {
                Ok(result)
            }
        }
    };
    *imports = session.import_cache.take().unwrap_or_default();
    let result = result?;
    if result.rendered {
        Ok(result.summary)
    } else {
        Err(result.summary)
    }
}
