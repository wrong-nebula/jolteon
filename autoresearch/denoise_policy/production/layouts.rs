use jolteon_bvh::SceneBvh;
use jolteon_cpu::{env::BakedEnv, postfx::denoise_layout8, realtime::TemporalHistory};
use std::io::Write;

#[derive(Clone, Copy)]
struct Leaf {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

fn discontinuity(b: &RenderBuffers, i: usize, j: usize) -> bool {
    if b.obj_id[i] != b.obj_id[j] {
        return true;
    }
    if b.obj_id[i] == 0 {
        return false;
    }
    (b.roughness[i] - b.roughness[j]).abs() > 0.15
        || (b.depth[i] - b.depth[j]).abs() > 0.05 * b.depth[i].min(b.depth[j]).max(0.001)
}

// Scan neighbors at four-pixel spacing to choose the axis normal to more edges.
fn split_axis(b: &RenderBuffers, t: Leaf) -> Option<bool> {
    let w = b.width as usize;
    let x1 = (t.x + t.w).min(w);
    let y1 = (t.y + t.h).min(b.height as usize);
    let (mut votes_x, mut votes_y) = (0, 0);
    for y in (t.y..y1).step_by(4) {
        for x in (t.x..x1).step_by(4) {
            let i = y * w + x;
            if t.w > 8 && x + 4 < x1 && discontinuity(b, i, i + 4) {
                votes_x += 1;
            }
            if t.h > 8 && y + 4 < y1 && discontinuity(b, i, i + 4 * w) {
                votes_y += 1;
            }
        }
    }
    if votes_x + votes_y == 0 {
        None
    } else {
        Some(votes_x >= votes_y)
    }
}

fn fill(
    b: &RenderBuffers,
    m: &[u8],
    t: Leaf,
    adaptive: bool,
    map: &mut [u8],
    counts: &mut [[usize; 3]; 3],
) {
    if t.x >= b.width as usize || t.y >= b.height as usize {
        return;
    }
    if adaptive {
        if let Some(split_x) = split_axis(b, t) {
            let half = if split_x {
                Leaf { w: t.w / 2, ..t }
            } else {
                Leaf { h: t.h / 2, ..t }
            };
            let next = if split_x {
                Leaf {
                    x: t.x + half.w,
                    ..half
                }
            } else {
                Leaf {
                    y: t.y + half.h,
                    ..half
                }
            };
            fill(b, m, half, true, map, counts);
            fill(b, m, next, true, map, counts);
            return;
        }
    }
    let budget = predict(leaf_features(b, t), m);
    let nx = (b.width as usize).div_ceil(8);
    let y1 = (t.y + t.h).min(b.height as usize).div_ceil(8);
    let x1 = (t.x + t.w).min(b.width as usize).div_ceil(8);
    for y in t.y / 8..y1 {
        map[y * nx + t.x / 8..y * nx + x1].fill(budget);
    }
    counts[(t.w / 8).ilog2() as usize][(t.h / 8).ilog2() as usize] += 1;
}

fn main() -> Result<()> {
    let a: Vec<_> = env::args().collect();
    let scene = Path::new(&a[1]).canonicalize()?;
    let root = Path::new(&a[2]);
    fs::create_dir_all(root)?;
    let m = fs::read(&a[3])?;
    assert_eq!(m.len(), 140);
    let mut session = Session::new();
    session.base_dir = scene.parent().map(Path::to_owned);
    let probe = session.eval_probe(&fs::read_to_string(scene)?, false);
    if probe.summary.starts_with("ERR") {
        return Err(probe.summary.into());
    }
    let mut cfg = session.config;
    cfg.width = a[4].parse()?;
    cfg.height = a[5].parse()?;
    cfg.spp = a[6].parse()?;
    cfg.denoise = DenoiseMode::Atrous5x5;
    cfg.bloom_strength = 0.0;
    cfg.auto_exposure = false;
    cfg.adaptive_threshold = 0.0;
    cfg.seed = 4137;
    let names = ["square", "wide", "tall", "adaptive"];
    let (w, h) = (cfg.width as usize, cfg.height as usize);
    let rounds: usize = a[7].parse()?;
    for round in 0..rounds {
        for pos in 0..4 {
            let layout = if round % 2 == 0 {
                (round / 2 + pos) % 4
            } else {
                (round / 2 + 3 - pos) % 4
            };
            let mut map = Vec::new();
            let mut counts = [[0; 3]; 3];
            let mut filter_seconds = 0.0;
            let mut history = TemporalHistory::new();
            let start = Instant::now();
            let bvh = SceneBvh::build(&session.scene, cfg.include_collision_hulls, cfg.lod_level);
            let light = BakedEnv::build(&session.scene.env);
            let output = jolteon_cpu::render_with_policy(
                &session.scene,
                &bvh,
                &light,
                &cfg,
                &mut history,
                |b| {
                    let clock = Instant::now();
                    if layout == 0 {
                        map = features::<false>(b)
                            .into_iter()
                            .map(|r| predict(r, &m))
                            .collect();
                        denoise_budgeted(
                            b,
                            cfg.denoise,
                            &map,
                            usize::from(*map.iter().max().unwrap()),
                        );
                    } else {
                        let (tw, th) = [(16, 16), (32, 8), (8, 32), (32, 32)][layout];
                        map = vec![0; w.div_ceil(8) * h.div_ceil(8)];
                        for y in (0..h).step_by(th) {
                            for x in (0..w).step_by(tw) {
                                fill(
                                    b,
                                    &m,
                                    Leaf { x, y, w: tw, h: th },
                                    layout == 3,
                                    &mut map,
                                    &mut counts,
                                );
                            }
                        }
                        denoise_layout8(
                            b,
                            cfg.denoise,
                            &map,
                            usize::from(*map.iter().max().unwrap()),
                        );
                    }
                    filter_seconds = clock.elapsed().as_secs_f64();
                },
            );
            std::hint::black_box(&output.rgba8);
            let seconds = start.elapsed().as_secs_f64();
            let name = names[layout];
            let line = format!("{round},{pos},{name},{seconds:.6},{filter_seconds:.6}\n");
            fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(root.join("timings.csv"))?
                .write_all(line.as_bytes())?;
            println!("{}", line.trim());
            if round == 0 {
                fs::write(root.join(format!("{name}.rgba")), output.rgba8)?;
                fs::write(root.join(format!("{name}.map")), map)?;
                fs::write(root.join(format!("{name}.counts")), format!("{counts:?}"))?;
            }
        }
    }
    Ok(())
}
