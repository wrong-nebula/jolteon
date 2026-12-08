fn main() -> Result<()> {
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::{
        env::BakedEnv,
        postfx::{boundary_weight_count, denoise_atrous, denoise_boundary, denoise_smooth},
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
    let order = [
        ["stock", "dense", "narrow", "wide"],
        ["dense", "wide", "stock", "narrow"],
        ["wide", "narrow", "dense", "stock"],
        ["narrow", "stock", "wide", "dense"],
    ];
    for round in 0..rounds {
        for method in order[round % 4] {
            let mut hist = TemporalHistory::new();
            let start = Instant::now();
            let bvh = SceneBvh::build(&session.scene, cfg.include_collision_hulls, cfg.lod_level);
            let light = BakedEnv::build(&session.scene.env);
            let mut filter_s = 0.0;
            let mut saved_budgets = Vec::new();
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
                        match method {
                            "dense" => denoise_smooth(b, cfg.denoise, &budgets, limit),
                            "wide" => denoise_boundary(b, cfg.denoise, &budgets, limit, 8),
                            "narrow" => denoise_boundary(b, cfg.denoise, &budgets, limit, 4),
                            _ => unreachable!(),
                        }
                        saved_budgets = budgets;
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
                if method == "wide" || method == "narrow" {
                    let count = boundary_weight_count(
                        cfg.width as usize,
                        cfg.height as usize,
                        &saved_budgets,
                        if method == "wide" { 8 } else { 4 },
                    );
                    fs::write(root.join(format!("{method}.count")), count.to_string())?;
                }
            }
            println!("{} {} {method} {elapsed:.3}s", scene.display(), cfg.width);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolteon_cpu::postfx::{denoise_boundary, denoise_smooth};
    use jolteon_ir::Vec3;
    #[test]
    fn sparse_matches_dense_at_edges_and_corners() {
        let mut raw = RenderBuffers::new(39, 35, 0);
        for i in 0..raw.beauty.len() {
            let v = ((i * 37) % 67) as f32 / 67.0;
            raw.beauty[i] = Vec3::new(v, 0.1 + v * v, 1.0 - v);
            raw.variance[i] = 0.03 + v * 0.2;
            raw.obj_id[i] = if i % 29 == 0 {
                0
            } else {
                1 + (i % 39 > 17) as u32
            };
            raw.normal[i] = Vec3::new(0.0, 0.0, 1.0);
            raw.depth[i] = 2.0;
            raw.bypass_denoise[i] = i % 31 == 0;
        }
        for budgets in [[2, 5, 3, 5, 2, 5, 2, 2, 4], [5; 9], [2; 9]] {
            for mode in [DenoiseMode::Atrous5x5, DenoiseMode::Fast3x3] {
                let mut dense = raw.clone();
                let mut sparse = raw.clone();
                denoise_smooth(&mut dense, mode, &budgets, 5);
                denoise_boundary(&mut sparse, mode, &budgets, 5, 8);
                assert_eq!(dense.beauty, sparse.beauty);
                if budgets.iter().all(|b| *b == budgets[0]) {
                    let mut narrow = raw.clone();
                    denoise_boundary(&mut narrow, mode, &budgets, 5, 4);
                    assert_eq!(dense.beauty, narrow.beauty);
                }
            }
        }
    }
}
