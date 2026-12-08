fn main() -> Result<()> {
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::{
        env::BakedEnv,
        postfx::{denoise_atrous, denoise_smooth},
        realtime::TemporalHistory,
    };
    use std::io::Write;
    let args: Vec<_> = env::args().collect();
    let scene = Path::new(&args[1]).canonicalize()?;
    let root = Path::new(&args[2]);
    let model = fs::read(&args[3])?;
    if model.len() != 140 {
        return Err("expected frozen 140-byte checkpoint".into());
    }
    let mut session = Session::new();
    session.base_dir = scene.parent().map(Path::to_owned);
    let probe = session.eval_probe(&fs::read_to_string(&scene)?, false);
    if probe.summary.starts_with("ERR") {
        return Err(probe.summary.into());
    }
    let mut cfg = session.config;
    cfg.width = args[4].parse()?;
    cfg.height = args[5].parse()?;
    cfg.spp = 4;
    cfg.seed = 4137;
    cfg.denoise = DenoiseMode::Atrous5x5;
    cfg.auto_exposure = false;
    cfg.bloom_strength = 0.0;
    cfg.adaptive_threshold = 0.0;
    let rounds: usize = args[6].parse()?;
    fs::create_dir_all(root)?;
    let mut log = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(root.join("timing.csv"))?;
    writeln!(log, "round,method,frame_s,filter_s")?;
    let order = [["stock", "hard", "smooth"], ["smooth", "hard", "stock"]];
    for round in 0..rounds {
        for method in order[round % 2] {
            let mut hist = TemporalHistory::new();
            let start = Instant::now();
            let bvh = SceneBvh::build(&session.scene, cfg.include_collision_hulls, cfg.lod_level);
            let light = BakedEnv::build(&session.scene.env);
            let mut filter_s = 0.0;
            let out = jolteon_cpu::render_with_policy(
                &session.scene,
                &bvh,
                &light,
                &cfg,
                &mut hist,
                |b| {
                    let timer = Instant::now();
                    if method == "stock" {
                        denoise_atrous(b, cfg.denoise);
                    } else {
                        let budgets: Vec<_> = features::<false>(b)
                            .into_iter()
                            .map(|r| predict(r, &model))
                            .collect();
                        let limit = usize::from(*budgets.iter().max().unwrap_or(&5));
                        if method == "hard" {
                            denoise_budgeted(b, cfg.denoise, &budgets, limit);
                        } else {
                            denoise_smooth(b, cfg.denoise, &budgets, limit);
                        }
                    }
                    filter_s = timer.elapsed().as_secs_f64();
                },
            );
            std::hint::black_box(&out.rgba8);
            let elapsed = start.elapsed().as_secs_f64();
            writeln!(log, "{round},{method},{elapsed:.6},{filter_s:.6}")?;
            log.flush()?;
            if round == 0 {
                fs::write(root.join(format!("{method}.rgba")), out.rgba8)?;
            }
            println!("{} {} {method} {elapsed:.3}s", scene.display(), cfg.width);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolteon_cpu::postfx::{denoise_fixed, denoise_smooth};
    use jolteon_ir::Vec3;

    #[test]
    fn uniform_policy_matches_fixed_passes_pixel_for_pixel() {
        let mut raw = RenderBuffers::new(33, 19, 0);
        for i in 0..raw.beauty.len() {
            let v = ((i * 67) % 101) as f32 / 100.0;
            raw.beauty[i] = Vec3::new(0.2 + v, v * v, 0.3);
            raw.obj_id[i] = if i % 23 == 0 {
                0
            } else {
                1 + (i % 33 > 17) as u32
            };
            raw.bypass_denoise[i] = i % 31 == 0;
            raw.depth[i] = 2.0;
            raw.normal[i] = Vec3::new(0.0, 0.0, 1.0);
            raw.variance[i] = 0.01 + v / 5.0;
        }
        for mode in [DenoiseMode::Atrous5x5, DenoiseMode::Fast3x3] {
            for budget in 1..=5 {
                let mut fixed = raw.clone();
                let mut smooth = raw.clone();
                denoise_fixed(&mut fixed, mode, budget);
                denoise_smooth(&mut smooth, mode, &[budget as u8; 6], budget);
                assert_eq!(
                    fixed.beauty, smooth.beauty,
                    "budget {budget}, mode {mode:?}"
                );
            }
        }
    }
}
