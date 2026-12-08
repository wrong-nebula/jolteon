use jolteon_cpu::path_cycles::render_path_cycles;
use jolteon_cpu::postfx::{denoise_atrous, denoise_budgeted, denoise_fixed, RenderBuffers};
use jolteon_dsl::Session;
use jolteon_ir::{DenoiseMode, Vec3};
use std::{env, fs, io, path::Path, time::Instant};

const TILE: usize = 16;
const N: usize = 6;
const H: usize = 8;
const PASSES: usize = 5;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn features<const VAR_ONLY: bool>(b: &RenderBuffers) -> Vec<[u8; N]> {
    let w = b.width as usize;
    let h = b.height as usize;
    let mut rows = Vec::new();
    for y in (0..h).step_by(TILE) {
        for x in (0..w).step_by(TILE) {
            let mut sum = [0.0_f32; N];
            let mut count = 0;
            for yy in y..(y + TILE).min(h) {
                for xx in x..(x + TILE).min(w) {
                    let i = yy * w + xx;
                    count += 1;
                    if b.obj_id[i] == 0 || b.bypass_denoise[i] {
                        continue;
                    }
                    let noise = b.variance[i].max(0.0).sqrt();
                    let lum = b.beauty[i].luminance().max(0.0);
                    let c = lum / (1.0 + lum);
                    sum[0] += noise / (1.0 + noise);
                    sum[1] += 1.0;
                    if VAR_ONLY {
                        continue;
                    }
                    sum[2] += c;
                    sum[3] += c * c;
                    sum[4] += b.roughness[i];
                    if xx > x && b.obj_id[i - 1] != b.obj_id[i] {
                        sum[5] += 1.0;
                    }
                }
            }
            let active = sum[1].max(1.0);
            for k in [0, 2, 3, 4, 5] {
                sum[k] /= active;
            }
            sum[3] = (sum[3] - sum[2] * sum[2]).max(0.0).sqrt();
            sum[1] /= count as f32;
            rows.push(sum.map(|v| (127.0 * v.clamp(0.0, 1.0)).round() as u8));
        }
    }
    rows
}

// Serialized order is hidden int8 weights, little-endian i32 biases, then output weights and biases.
fn layer<const I: usize, const O: usize>(x: [i32; I], bytes: &[u8]) -> [i32; O] {
    std::array::from_fn(|o| {
        let i = I * O + 4 * o;
        let bias = i32::from_le_bytes(bytes[i..i + 4].try_into().expect("four bias bytes"));
        (0..I)
            .map(|j| x[j] * i32::from(bytes[o * I + j] as i8))
            .sum::<i32>()
            + bias
    })
}

fn predict(x: [u8; N], m: &[u8]) -> u8 {
    let h = layer::<N, H>(x.map(i32::from), m).map(|v| v.max(0));
    let scores = layer::<H, PASSES>(h, &m[H * N + H * 4..]);
    let mut best = 0;
    for i in 1..PASSES {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    (best + 1) as u8
}

fn write_rgb(path: &Path, image: &[Vec3]) -> io::Result<()> {
    let bytes: Vec<u8> = image
        .iter()
        .flat_map(|p| [p.x, p.y, p.z])
        .flat_map(f32::to_le_bytes)
        .collect();
    fs::write(path, bytes)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let action = &args[1];
    let scene = Path::new(&args[2]).canonicalize()?;
    let root = Path::new(&args[3]).canonicalize()?;
    let family = scene
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("missing scene name")?;
    let mut session = Session::new();
    session.base_dir = scene.parent().map(Path::to_owned);
    let probe = session.eval_probe(&fs::read_to_string(&scene)?, false);
    if probe.summary.starts_with("ERR") {
        return Err(probe.summary.into());
    }
    let bvh = session.get_or_build_bvh();
    let env = session.get_or_build_env();
    let mut cfg = session.config;
    cfg.width = 160;
    cfg.height = if family.contains("studio") || family.contains("programmable") {
        160
    } else {
        96
    };
    cfg.adaptive_threshold = 0.0;
    let mode = DenoiseMode::Atrous5x5;
    let folder = root.join(family);
    fs::create_dir_all(&folder)?;
    if action == "collect" {
        cfg.spp = 256;
        cfg.seed = 9109;
        let reference = render_path_cycles(&session.scene, &bvh, &env, &cfg);
        write_rgb(&folder.join("reference.rgb"), &reference.beauty)?;
    }
    for spp in [2, 8] {
        cfg.spp = spp;
        cfg.seed = 700 + spp;
        let t = Instant::now();
        let raw = render_path_cycles(&session.scene, &bvh, &env, &cfg);
        let trace_ms = t.elapsed().as_secs_f64() * 1000.0;
        let stem = folder.join(spp.to_string());
        fs::create_dir_all(&stem)?;
        let rows = features::<false>(&raw);
        if action == "collect" {
            fs::write(stem.join("input.u8"), rows.as_flattened())?;
            let max = vec![PASSES as u8; rows.len()];
            let mut stock = raw.clone();
            denoise_atrous(&mut stock, mode);
            for p in 1..=PASSES {
                let mut b = raw.clone();
                denoise_budgeted(&mut b, mode, &max, p);
                if p == PASSES && b.beauty != stock.beauty {
                    return Err("stock parity failure".into());
                }
                write_rgb(&stem.join(format!("p{p}.rgb")), &b.beauty)?;
            }
        } else {
            let model = fs::read(folder.join("model.bin"))?;
            let lookup = fs::read(folder.join("variance.bin"))?;
            let ideal = fs::read(stem.join("hindsight.u8"))?;
            let expected = fs::read(stem.join("predicted.u8"))?;
            if rows.iter().map(|&x| predict(x, &model)).ne(expected) {
                return Err("integer inference parity failure".into());
            }
            let fixed = fs::read(folder.join("fixed.u8"))?[0];
            let mut log = String::from("method,round,trace_ms,filter_ms\n");
            let methods = ["stock", "learned", "variance", "hindsight", "fixed"];
            for round in 0..6 {
                for index in 0..methods.len() {
                    let method = methods[(round + index) % methods.len()];
                    let mut b = raw.clone();
                    let t = Instant::now();
                    if method == "stock" {
                        denoise_atrous(&mut b, mode);
                    } else if method == "fixed" {
                        denoise_fixed(&mut b, mode, fixed as usize);
                    } else {
                        let budgets: Vec<_> = match method {
                            "learned" => features::<false>(&b)
                                .into_iter()
                                .map(|x| predict(x, &model))
                                .collect(),
                            "variance" => features::<true>(&b)
                                .into_iter()
                                .map(|x| lookup[x[0] as usize])
                                .collect(),
                            _ => ideal.clone(),
                        };
                        let limit = *budgets.iter().max().ok_or("empty tile map")? as usize;
                        denoise_budgeted(&mut b, mode, &budgets, limit);
                    }
                    let ms = t.elapsed().as_secs_f64() * 1000.0;
                    if round > 0 {
                        log += &format!("{method},{round},{trace_ms},{ms}\n");
                    }
                    if round == 0 {
                        write_rgb(&stem.join(format!("{method}.rgb")), &b.beauty)?;
                    }
                }
            }
            fs::write(stem.join("timing.csv"), log)?;
            cfg.denoise = mode;
            let mut frame = String::from("method,round,ms\n");
            for round in 0..4 {
                for index in 0..3 {
                    let method = ["stock", "learned", "variance"][(index + round) % 3];
                    let mut history = jolteon_cpu::realtime::TemporalHistory::new();
                    let start = Instant::now();
                    let output = if method == "stock" {
                        jolteon_cpu::render_scene_with_cache(
                            &session.scene,
                            &bvh,
                            &env,
                            &cfg,
                            &mut history,
                        )
                    } else {
                        jolteon_cpu::render_with_policy(
                            &session.scene,
                            &bvh,
                            &env,
                            &cfg,
                            &mut history,
                            |b| {
                                let budgets: Vec<_> = if method == "learned" {
                                    features::<false>(b)
                                        .into_iter()
                                        .map(|x| predict(x, &model))
                                        .collect()
                                } else {
                                    features::<true>(b)
                                        .into_iter()
                                        .map(|x| lookup[x[0] as usize])
                                        .collect()
                                };
                                let limit = *budgets.iter().max().unwrap_or(&5) as usize;
                                denoise_budgeted(b, mode, &budgets, limit);
                            },
                        )
                    };
                    std::hint::black_box(&output.rgba8);
                    let ms = start.elapsed().as_secs_f64() * 1000.0;
                    if round > 0 {
                        frame += &format!("{method},{round},{ms}\n");
                    }
                }
            }
            fs::write(stem.join("frames.csv"), frame)?;
        }
    }
    Ok(())
}
