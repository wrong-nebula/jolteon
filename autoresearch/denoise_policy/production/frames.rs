// Appended to the shared six-feature integer policy by build_production.py.
fn main() -> Result<()> {
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::{
        env::BakedEnv,
        path_cycles::{render_reference_tiles, MisMode},
        postfx::resolve_to_rgba8,
        realtime::TemporalHistory,
    };
    let args: Vec<_> = env::args().collect();
    let action = &args[1];
    let scene = Path::new(&args[2]).canonicalize()?;
    let root = Path::new(&args[3]);
    let model = fs::read(&args[4])?;
    if model.len() != 140 {
        return Err("expected 140-byte checkpoint".into());
    }
    let mut session = Session::new();
    session.base_dir = scene.parent().map(Path::to_owned);
    let probe = session.eval_probe(&fs::read_to_string(&scene)?, false);
    if probe.summary.starts_with("ERR") {
        return Err(probe.summary.into());
    }
    let mut cfg = session.config;
    cfg.width = args[5].parse()?;
    cfg.height = args[6].parse()?;
    cfg.spp = args[7].parse()?;
    cfg.adaptive_threshold = 0.0;
    cfg.bloom_strength = 0.0;
    cfg.auto_exposure = false;
    cfg.seed = 4137;
    cfg.denoise = DenoiseMode::Atrous5x5;
    assert_eq!(cfg.engine, jolteon_ir::RenderEngineKind::Path);
    let (w, h) = (cfg.width as usize, cfg.height as usize);
    let (nx, ny) = (w.div_ceil(TILE), h.div_ceil(TILE));
    fs::create_dir_all(root)?;
    if action == "reference" {
        let mask: Vec<_> = fs::read(root.join("reference.mask"))?
            .into_iter()
            .map(|b| b != 0)
            .collect();
        assert_eq!(mask.len(), nx * ny);
        cfg.spp = 256;
        cfg.seed = 9721;
        let bvh = session.get_or_build_bvh();
        let lights = session.get_or_build_env();
        let reference =
            render_reference_tiles(&session.scene, &bvh, &lights, &cfg, MisMode::FullMis, &mask);
        let rgba = resolve_to_rgba8(
            &reference,
            cfg.tonemap,
            cfg.exposure_ev,
            false,
            cfg.transparent_bg,
        );
        fs::write(root.join("reference.rgba"), rgba)?;
        return Ok(());
    }
    // AB/BA pairs use matching seeds; reverse the opening method across cases.
    let reverse: usize = args[8].parse()?;
    let pairs: usize = args[9].parse()?;
    for pair in 0..pairs {
        for slot in 0..2 {
            let stock = (pair + slot + reverse) % 2 == 0;
            let name = if stock { "stock" } else { "policy" };
            let mut history = TemporalHistory::new();
            let mut budgets = Vec::new();
            let start = Instant::now();
            let bvh = SceneBvh::build(&session.scene, cfg.include_collision_hulls, cfg.lod_level);
            let lights = BakedEnv::build(&session.scene.env);
            let output = if stock {
                jolteon_cpu::render_scene_with_cache(
                    &session.scene,
                    &bvh,
                    &lights,
                    &cfg,
                    &mut history,
                )
            } else {
                jolteon_cpu::render_with_policy(
                    &session.scene,
                    &bvh,
                    &lights,
                    &cfg,
                    &mut history,
                    |b| {
                        budgets = features::<false>(b)
                            .into_iter()
                            .map(|r| predict(r, &model))
                            .collect();
                        denoise_budgeted(
                            b,
                            cfg.denoise,
                            &budgets,
                            usize::from(*budgets.iter().max().unwrap_or(&5)),
                        );
                    },
                )
            };
            std::hint::black_box(&output.rgba8);
            let elapsed = start.elapsed().as_secs_f64();
            let line = format!("{pair},{slot},{name},{elapsed:.6}\n");
            use std::io::Write;
            fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(root.join("seconds.csv"))?
                .write_all(line.as_bytes())?;
            println!("{} {} {}", scene.display(), w, line.trim());
            if pair == 0 {
                fs::write(root.join(format!("{name}.rgba")), &output.rgba8)?;
                if !stock {
                    fs::write(root.join("budgets.u8"), budgets)?;
                }
            }
        }
    }
    Ok(())
}
