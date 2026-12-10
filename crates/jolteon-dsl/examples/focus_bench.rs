//! Focused vs uniform path tracing on question regions.
//!
//! ```text
//! cargo run --release -p jolteon-dsl --example focus_bench -- \
//!     scene.jolt out_dir 512 1024 'pin=focus(parts="pin")' 'holes=focus(parts="base", tags="side")'
//! ```
//!
//! `scene.jolt` sets up the scene (import, lights, camera) without a `render(...)` line. For each
//! question the region is the pixels whose camera rays saw the focus (`seen`) and the pixels it
//! lit or shadowed (`lit`), taken from a 16-sample probe. Every method is scored against one
//! uniform `ref_spp` render by relative MSE, before and after the À-Trous denoiser.
//! Uniform renders do not depend on the question, so they run once per scene.
use jolteon_cpu::path_cycles::render_path_cycles;
use jolteon_cpu::postfx::{denoise_atrous, resolve_to_rgba8, RenderBuffers, FOCUS_LIT, FOCUS_SEEN};
use jolteon_dsl::Session;
use jolteon_ir::{DenoiseMode, RenderEngineKind, Vec3};
use std::time::Instant;

const UNIFORM_SPP: &[u32] = &[4, 8, 16, 32, 64, 128, 256];
const FOCUSED_SPP: &[u32] = &[16, 32, 64, 128, 256, 512];
const CONTEXT_SPP: u32 = 4;
const REPEATS: usize = 2;

struct Run {
    method: String,
    spp: u32,
    ms: f64,
    samples: u64,
    buf: RenderBuffers,
    denoised: RenderBuffers,
}

fn rel_mse(a: &[Vec3], r: &[Vec3], region: &[bool]) -> f64 {
    let (mut sum, mut n) = (0.0f64, 0usize);
    for ((x, y), &m) in a.iter().zip(r).zip(region) {
        if !m {
            continue;
        }
        for (xc, yc) in [(x.x, y.x), (x.y, y.y), (x.z, y.z)] {
            let d = (xc - yc) as f64;
            sum += d * d / ((yc as f64).powi(2) + 1e-2);
        }
        n += 3;
    }
    if n == 0 { f64::NAN } else { sum / n as f64 }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 5 {
        eprintln!("usage: focus_bench scene.jolt out_dir res ref_spp name=focus(...) ...");
        std::process::exit(2);
    }
    let script = std::fs::read_to_string(&args[0]).expect("scene script");
    let out = std::path::PathBuf::from(&args[1]);
    std::fs::create_dir_all(&out).expect("out dir");
    let res: u32 = args[2].parse().expect("res");
    let ref_spp: u32 = args[3].parse().expect("ref_spp");

    let mut sess = Session::new();
    let r = sess.eval(&script, false);
    assert!(r.ok, "scene script failed: {}", r.summary);
    sess.config.engine = RenderEngineKind::Path;
    sess.config.width = res;
    sess.config.height = res;
    sess.config.adaptive_threshold = 0.0;
    sess.config.denoise = DenoiseMode::Off;
    let bvh = sess.get_or_build_bvh();
    let env = sess.get_or_build_env();
    let n_px = (res * res) as u64;

    let render = |sess: &Session, spp: u32, adaptive: f32| -> (RenderBuffers, f64) {
        let mut cfg = sess.config;
        cfg.spp = spp;
        cfg.adaptive_threshold = adaptive;
        let mut best = f64::INFINITY;
        let mut last = None;
        for _ in 0..REPEATS {
            let t = Instant::now();
            let b = render_path_cycles(&sess.scene, &bvh, &env, &cfg);
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
            last = Some(b);
        }
        (last.expect("rendered"), best)
    };
    let denoise = |b: &RenderBuffers| {
        let mut d = b.clone();
        denoise_atrous(&mut d, DenoiseMode::Atrous5x5);
        d
    };
    let tone = sess.config;
    let save = |name: &str, b: &RenderBuffers| {
        let c = &tone;
        let rgba = resolve_to_rgba8(b, c.tonemap, c.exposure_ev, c.auto_exposure, false);
        std::fs::write(out.join(format!("{name}.png")), jolteon_cpu::encode::encode_png_rgba(b.width, b.height, &rgba))
            .expect("write png");
    };

    sess.scene.focus = None;
    eprintln!("reference: uniform {ref_spp} spp ...");
    let t = Instant::now();
    let reference = render_path_cycles(&sess.scene, &bvh, &env, &{
        let mut c = sess.config;
        c.spp = ref_spp;
        c
    });
    eprintln!("  {:.1} s", t.elapsed().as_secs_f64());
    save("reference", &reference);

    let mut uniform: Vec<Run> = Vec::new();
    for &spp in UNIFORM_SPP {
        let (buf, ms) = render(&sess, spp, 0.0);
        eprintln!("uniform {spp:>4} spp  {ms:8.1} ms");
        let denoised = denoise(&buf);
        uniform.push(Run { method: "uniform".into(), spp, ms, samples: n_px * spp as u64, buf, denoised });
    }
    // Jolteon's own adaptive sampler at its default threshold: the existing way to save samples.
    for &spp in &[64u32, 256] {
        let (buf, ms) = render(&sess, spp, 0.02);
        eprintln!("adaptive {spp:>3} spp {ms:8.1} ms");
        let denoised = denoise(&buf);
        uniform.push(Run { method: "adaptive0.02".into(), spp, ms, samples: 0, buf, denoised });
    }
    let by_spp = |spp: u32| uniform.iter().find(|r| r.method == "uniform" && r.spp == spp).expect("uniform run");
    save("uniform_16", &by_spp(16).denoised);

    let mut rows: Vec<String> = Vec::new();
    for q in &args[4..] {
        let (name, call) = q.split_once('=').expect("question is name=focus(...)");
        let r = sess.eval(call, false);
        assert!(r.ok, "{call}: {}", r.summary);
        let spec = sess.scene.focus.clone().expect("focus set");

        // Region probe: 16 context samples, no extra samples.
        let mut probe_spec = spec.clone();
        probe_spec.context_spp = 16;
        probe_spec.dilate = 0;
        sess.scene.focus = Some(probe_spec);
        let (probe, _) = render(&sess, 17, 0.0);
        let seen: Vec<bool> = probe.focus_mask.iter().map(|m| m & FOCUS_SEEN != 0).collect();
        let lit: Vec<bool> = probe.focus_mask.iter().map(|m| m & FOCUS_LIT != 0 && m & FOCUS_SEEN == 0).collect();
        let rest: Vec<bool> = probe.focus_mask.iter().map(|&m| m & (FOCUS_SEEN | FOCUS_LIT) == 0).collect();
        let frac = |v: &[bool]| 100.0 * v.iter().filter(|&&b| b).count() as f64 / v.len() as f64;
        eprintln!("[{name}] {call}: seen {:.1}% lit {:.1}% of pixels", frac(&seen), frac(&lit));

        let mut focused: Vec<Run> = Vec::new();
        for &spp in FOCUSED_SPP {
            let mut s = spec.clone();
            s.context_spp = CONTEXT_SPP;
            sess.scene.focus = Some(s);
            let (buf, ms) = render(&sess, spp, 0.0);
            let rep = buf.focus.expect("focused report");
            eprintln!(
                "[{name}] focused {spp:>4} spp {ms:8.1} ms  full-spp px {:.1}%  samples {:.1}% of uniform",
                100.0 * rep.focus_pixels as f64 / rep.total_pixels as f64,
                100.0 * rep.samples as f64 / rep.uniform_samples as f64
            );
            let denoised = denoise(&buf);
            focused.push(Run { method: "focused".into(), spp, ms, samples: rep.samples, buf, denoised });
        }
        sess.scene.focus = None;

        // Pixels a focused run promoted to full spp must equal the uniform run at the same spp, bit for bit.
        // Pixels the 16-spp probe saw but the cheap discovery pass missed stay at context budget: report them.
        for f in &focused {
            if let Some(u) = uniform.iter().find(|u| u.method == "uniform" && u.spp == f.spp) {
                let full = |i: usize| f.buf.focus_mask[i] != 0;
                let same = (0..f.buf.beauty.len()).filter(|&i| full(i)).all(|i| {
                    let (a, b) = (f.buf.beauty[i], u.buf.beauty[i]);
                    a.x.to_bits() == b.x.to_bits() && a.y.to_bits() == b.y.to_bits() && a.z.to_bits() == b.z.to_bits()
                });
                assert!(same, "[{name}] focused {} spp full-spp pixels differ from uniform", f.spp);
            }
            let probe_seen = seen.iter().filter(|&&b| b).count();
            let missed = (0..seen.len()).filter(|&i| seen[i] && f.buf.focus_mask[i] == 0).count();
            eprintln!(
                "[{name}] focused {:>4} spp: {missed} of {probe_seen} probe-seen px ({:.2}%) missed by discovery",
                f.spp,
                100.0 * missed as f64 / probe_seen.max(1) as f64
            );
        }

        let mask_png: Vec<u8> = probe
            .focus_mask
            .iter()
            .flat_map(|&m| match m {
                x if x & FOCUS_SEEN != 0 => [255, 170, 0, 255],
                x if x & FOCUS_LIT != 0 => [0, 160, 255, 255],
                _ => [24, 24, 24, 255],
            })
            .collect();
        std::fs::write(out.join(format!("{name}_mask.png")), jolteon_cpu::encode::encode_png_rgba(res, res, &mask_png))
            .expect("write mask");
        if let Some(f) = focused.iter().find(|f| f.spp == 256) {
            save(&format!("{name}_focused_256"), &f.denoised);
        }

        for run in uniform.iter().chain(&focused) {
            rows.push(format!(
                "{{\"question\":\"{name}\",\"method\":\"{}\",\"spp\":{},\"ms\":{:.2},\"samples\":{},\"seen_raw\":{:.6e},\"seen_dn\":{:.6e},\"lit_raw\":{:.6e},\"lit_dn\":{:.6e},\"rest_raw\":{:.6e},\"rest_dn\":{:.6e},\"seen_pct\":{:.2},\"lit_pct\":{:.2}}}",
                run.method,
                run.spp,
                run.ms,
                run.samples,
                rel_mse(&run.buf.beauty, &reference.beauty, &seen),
                rel_mse(&run.denoised.beauty, &reference.beauty, &seen),
                rel_mse(&run.buf.beauty, &reference.beauty, &lit),
                rel_mse(&run.denoised.beauty, &reference.beauty, &lit),
                rel_mse(&run.buf.beauty, &reference.beauty, &rest),
                rel_mse(&run.denoised.beauty, &reference.beauty, &rest),
                frac(&seen),
                frac(&lit),
            ));
        }
    }
    std::fs::write(out.join("results.jsonl"), rows.join("\n") + "\n").expect("write results");
    eprintln!("wrote {}", out.join("results.jsonl").display());
}
