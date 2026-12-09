//! Stage 0 Radiometric, Sampling, Colorimetric & Adversarial Oracle Verification Suite.
//! Zero external crates: includes pure-Rust chi-square p-value computation, Helmholtz reciprocity,
//! full-domain white-furnace + glass energy tests, Veach 4-light glossy-bar MIS consistency,
//! 10-light Local RIS unbiasedness, ZSobol stratification, Khronos PBR Neutral parity, and
//! adversarial `--strict` negative tests.

use jolteon_bvh::SceneBvh;
use jolteon_cpu::bsdf::{eval_bsdf, eval_bsdf_pdf, sample_bsdf, SurfacePoint};
use jolteon_cpu::env::BakedEnv;
use jolteon_cpu::fixtures::{make_box, make_sphere, make_studio_cyclorama};
use jolteon_cpu::oracle::{audit_render, estimate_light_energy_from_gbuffer};
use jolteon_cpu::path_cycles::{render_path_cycles_with_mode, MisMode};
use jolteon_cpu::postfx::{resolve_to_rgba8, tonemap_pbr_neutral, RenderBuffers};
use jolteon_cpu::render_scene;
use jolteon_cpu::sampler::ZSobolSampler;
use jolteon_ir::{
    kelvin_to_rgb, DenoiseMode, EnvPreset, Light, Mat4, Material, OpenPbrParams, RenderConfig,
    RenderEngineKind, Scene, SceneObject, ToneMapper, Vec2, Vec3, PI, TAU,
};

// ============================================================================
// Pure-Rust Chi-Square Upper-Tail P-Value (Regularized Incomplete Gamma Q(a, x))
// ============================================================================

fn ln_gamma(z: f64) -> f64 {
    // Lanczos approximation (g=7, 9 coefficients), accurate to ~1e-13
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Upper-tail regularized incomplete gamma Q(a, x) = P(chi2 >= 2x) for dof = 2a.
fn chi2_p_value(chi2: f64, dof: usize) -> f64 {
    if dof == 0 || chi2 <= 0.0 {
        return 1.0;
    }
    let a = 0.5 * dof as f64;
    let x = 0.5 * chi2;
    let lg = ln_gamma(a);
    if x < a + 1.0 {
        // Series representation for P(a, x), return 1 - P
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..400 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-13 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - lg).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Continued fraction (Lentz's method) for Q(a, x)
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=400 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 { d = 1e-30; }
            c = b + an / c;
            if c.abs() < 1e-30 { c = 1e-30; }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-13 {
                break;
            }
        }
        (h * (-x + a * x.ln() - lg).exp()).clamp(0.0, 1.0)
    }
}

fn make_sp(pbr: OpenPbrParams) -> SurfacePoint {
    let mut p = pbr;
    p.recompute_flags();
    let mat = Material::from_pbr("test_mat", p);
    SurfacePoint::resolve(&mat, &[], Vec3::ZERO, Vec3::Z, Vec3::Z, [1.0, 0.0, 0.0, 1.0], Vec2::ZERO, true)
}

// ============================================================================
// 1. ZSobol 1D & 2D Exact Stratification Test
// ============================================================================

#[test]
fn test_zsobol_1d_and_2d_exact_stratification() {
    for &(spp, log2_spp, grid) in &[(16u32, 4u32, 4usize), (64, 6, 8), (256, 8, 16)] {
        let mut counts_1d = vec![vec![0u32; spp as usize]; 16];
        let mut counts_2d = vec![vec![0u32; grid * grid]; 8];
        for s in 0..spp {
            let mut sampler = ZSobolSampler::new(13, 29, s, log2_spp, 42);
            for d in 0..16 {
                let u = sampler.next_1d();
                assert!((0.0..1.0).contains(&u), "1D sample out of [0,1): {u}");
                let bin = ((u * spp as f32) as usize).min(spp as usize - 1);
                counts_1d[d][bin] += 1;
            }
            for p in 0..8 {
                let u = sampler.next_2d();
                assert!((0.0..1.0).contains(&u.x) && (0.0..1.0).contains(&u.y));
                let bx = ((u.x * grid as f32) as usize).min(grid - 1);
                let by = ((u.y * grid as f32) as usize).min(grid - 1);
                counts_2d[p][by * grid + bx] += 1;
            }
        }
        for d in 0..16 {
            assert!(
                counts_1d[d].iter().all(|&c| c == 1),
                "ZSobol 1D stratification broken at spp={spp} dim={d}: {:?}",
                &counts_1d[d][..spp.min(16) as usize]
            );
        }
        for p in 0..8 {
            assert!(
                counts_2d[p].iter().all(|&c| c == 1),
                "ZSobol 2D stratification broken at spp={spp} pair={p}"
            );
        }
    }
}

// ============================================================================
// 2. BSDF Chi-Square PDF vs. Sampling Goodness-of-Fit Test (pbrt-v4 / Mitsuba)
// ============================================================================

#[test]
fn test_bsdf_chi2_pdf_matches_sampling() {
    let materials: Vec<(&str, OpenPbrParams)> = vec![
        ("lambert", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.8, 0.6, 0.4];
            p.specular_weight = 0.0;
            p
        }),
        ("glossy_dielectric", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.7, 0.7, 0.7];
            p.specular_weight = 1.0;
            p.specular_roughness = 0.28;
            p.specular_ior = 1.5;
            p
        }),
        ("rough_dielectric", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.5, 0.8, 0.6];
            p.specular_weight = 1.0;
            p.specular_roughness = 0.72;
            p
        }),
        ("aniso_conductor", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.95, 0.75, 0.4];
            p.base_metalness = 1.0;
            p.specular_roughness = 0.35;
            p.specular_anisotropy = 0.6;
            p
        }),
        ("clearcoated_dielectric", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.2, 0.4, 0.8];
            p.specular_weight = 1.0;
            p.specular_roughness = 0.45;
            p.coat_weight = 1.0;
            p.coat_roughness = 0.20;
            p.coat_ior = 1.5;
            p
        }),
    ];

    const N_THETA: usize = 10;
    const N_PHI: usize = 20;
    const N_BINS: usize = N_THETA * N_PHI;
    const N_SAMPLES: usize = 160_000;
    let d_theta = (0.5 * PI) / N_THETA as f32;
    let d_phi = TAU / N_PHI as f32;

    // Non-trivial oblique view direction
    let wo = Vec3::new(0.6, 0.25, (1.0f32 - 0.36 - 0.0625).sqrt()).normalize();

    for (name, pbr) in &materials {
        let sp = make_sp(*pbr);

        // 1. Numerically integrate eval_bsdf_pdf over each spherical cell (16x16 sub-quadrature so
        //    sharp glossy GGX peaks are integrated well below 1/sqrt(N) statistical noise).
        let mut expected = vec![0.0f64; N_BINS + 1];
        let mut total_prob = 0.0f64;
        for it in 0..N_THETA {
            for ip in 0..N_PHI {
                let mut cell_p = 0.0f64;
                const SUB: usize = 16;
                let sdt = d_theta / SUB as f32;
                let sdp = d_phi / SUB as f32;
                for st in 0..SUB {
                    let th = (it as f32) * d_theta + (st as f32 + 0.5) * sdt;
                    let sin_t = th.sin();
                    let cos_t = th.cos();
                    for sp_i in 0..SUB {
                        let ph = (ip as f32) * d_phi + (sp_i as f32 + 0.5) * sdp;
                        let wi = Vec3::new(sin_t * ph.cos(), sin_t * ph.sin(), cos_t);
                        let pdf = eval_bsdf_pdf(&sp, wo, wi) as f64;
                        cell_p += pdf * (sin_t as f64) * (sdt as f64) * (sdp as f64);
                    }
                }
                expected[it * N_PHI + ip] = cell_p * N_SAMPLES as f64;
                total_prob += cell_p;
            }
        }
        // Remaining probability mass goes to lower-hemisphere / rejected VNDF samples (returns None)
        expected[N_BINS] = ((1.0 - total_prob).max(0.0)) * N_SAMPLES as f64;

        // 2. Histogram N_SAMPLES independent draws from sample_bsdf using simple PCG32 (strictly i.i.d. for chi2!)
        let mut observed = vec![0.0f64; N_BINS + 1];
        let mut state = 0x853c_49e6_748f_ea9bu64;
        let mut next_f32 = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let xorshifted = (((state >> 18) ^ state) >> 27) as u32;
            let rot = (state >> 59) as u32;
            let r = xorshifted.rotate_right(rot);
            ((r >> 8) as f32) * (1.0 / 16_777_216.0)
        };
        for _ in 0..N_SAMPLES {
            let u_lobe = next_f32();
            let u = Vec2::new(next_f32(), next_f32());
            match sample_bsdf(&sp, wo, u_lobe, u, true) {
                Some(bs) if bs.wi.z > 0.0 => {
                    let th = bs.wi.z.clamp(0.0, 1.0).acos();
                    let mut ph = bs.wi.y.atan2(bs.wi.x);
                    if ph < 0.0 { ph += TAU; }
                    let it = ((th / d_theta) as usize).min(N_THETA - 1);
                    let ip = ((ph / d_phi) as usize).min(N_PHI - 1);
                    observed[it * N_PHI + ip] += 1.0;
                }
                _ => {
                    observed[N_BINS] += 1.0;
                }
            }
        }

        // 3. Pool low-expectation cells (E < 10.0) and compute Pearson's chi2 statistic
        let mut chi2 = 0.0f64;
        let mut dof = 0usize;
        let mut pool_e = 0.0f64;
        let mut pool_o = 0.0f64;
        for b in 0..=N_BINS {
            let e = expected[b];
            let o = observed[b];
            if e < 10.0 {
                pool_e += e;
                pool_o += o;
            } else {
                chi2 += (o - e) * (o - e) / e;
                dof += 1;
            }
        }
        if pool_e >= 10.0 {
            chi2 += (pool_o - pool_e) * (pool_o - pool_e) / pool_e;
            dof += 1;
        }
        let dof = dof.saturating_sub(1);
        let p_val = chi2_p_value(chi2, dof);
        eprintln!("chi2[{name}]: chi2={chi2:.2} dof={dof} p={p_val:.5} total_pdf={total_prob:.5}");
        // Bonferroni threshold: 0.01 / 5 = 0.002
        assert!(
            p_val > 0.002,
            "BSDF chi2 FAILED for '{name}': chi2={chi2:.2}, dof={dof}, p={p_val:.6}"
        );
    }
}

// ============================================================================
// 3. Helmholtz Reciprocity Sweep Across All OpenPBR Lobes
// ============================================================================

#[test]
fn test_bsdf_helmholtz_reciprocity_all_lobes() {
    let cases: Vec<(&str, OpenPbrParams)> = vec![
        ("lambert", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.7, 0.5, 0.3];
            p.specular_weight = 0.0;
            p
        }),
        ("rough_eon", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.8, 0.4, 0.2];
            p.base_diffuse_roughness = 0.9;
            p.specular_weight = 0.0;
            p
        }),
        ("glossy_dielectric", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.6, 0.8, 0.4];
            p.specular_weight = 1.0;
            p.specular_roughness = 0.35;
            p.specular_ior = 1.65;
            p
        }),
        ("conductor", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.95, 0.65, 0.35];
            p.base_metalness = 1.0;
            p.specular_roughness = 0.65;
            p
        }),
        ("aniso_conductor", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.85, 0.85, 0.9];
            p.base_metalness = 1.0;
            p.specular_roughness = 0.4;
            p.specular_anisotropy = 0.75;
            p
        }),
        ("clearcoat", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.8, 0.2, 0.2];
            p.specular_roughness = 0.5;
            p.coat_weight = 1.0;
            p.coat_roughness = 0.25;
            p.coat_darkening = 0.8;
            p
        }),
        ("cloth_sheen", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.2, 0.05, 0.1];
            p.specular_roughness = 0.8;
            p.fuzz_weight = 1.0;
            p.fuzz_color = [0.9, 0.5, 0.5];
            p.fuzz_roughness = 0.4;
            p
        }),
        ("thin_film", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.8, 0.8, 0.8];
            p.base_metalness = 0.8;
            p.specular_roughness = 0.25;
            p.thin_film_weight = 1.0;
            p.thin_film_thickness_nm = 420.0;
            p.thin_film_ior = 1.45;
            p
        }),
    ];

    let dirs: Vec<Vec3> = [0.08f32, 0.25, 0.55, 0.85, 0.98]
        .iter()
        .enumerate()
        .map(|(k, &cz)| {
            let phi = k as f32 * 1.13 + 0.2;
            let sz = (1.0 - cz * cz).sqrt();
            Vec3::new(sz * phi.cos(), sz * phi.sin(), cz).normalize()
        })
        .collect();

    for (name, pbr) in &cases {
        let sp = make_sp(*pbr);
        for &wo in &dirs {
            for &wi in &dirs {
                let f1 = eval_bsdf(&sp, wo, wi);
                let f2 = eval_bsdf(&sp, wi, wo);
                let diff = (f1 - f2).abs().max_elem();
                let scale = f1.max_elem().max(f2.max_elem()).max(1e-4);
                let rel = diff / scale;
                assert!(
                    rel < 1e-4,
                    "Reciprocity violated on '{name}': f({wo:?},{wi:?})={f1:?} vs f({wi:?},{wo:?})={f2:?} (rel={rel:.6})"
                );
            }
        }
    }
}

// ============================================================================
// 4. Full-Domain White-Furnace & Glass Transmission Energy Conservation
// ============================================================================

#[test]
fn test_bsdf_full_domain_white_furnace_and_transmission() {
    let cos_list = [0.08f32, 0.25, 0.55, 0.90];
    let rough_list = [0.08f32, 0.30, 0.65, 0.95];

    // A. Opaque dielectrics (specular + diffuse) and conductors across all angles & roughnesses
    for &metal in &[0.0f32, 1.0f32] {
        for &rough in &rough_list {
            let mut pbr = OpenPbrParams::default();
            pbr.base_color = [1.0, 1.0, 1.0];
            pbr.base_metalness = metal;
            pbr.specular_weight = 1.0;
            pbr.specular_roughness = rough;
            pbr.specular_ior = 1.5;
            pbr.base_diffuse_roughness = 0.4;
            let sp = make_sp(pbr);
            for &cos_o in &cos_list {
                let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
                const N: u32 = 2048;
                let mut sum = 0.0f32;
                for i in 0..N {
                    let mut s = ZSobolSampler::new(0, 0, i, 11, 999);
                    let u_lobe = s.next_1d();
                    let u = s.next_2d();
                    if let Some(bs) = sample_bsdf(&sp, wo, u_lobe, u, true) {
                        sum += bs.weight.luminance();
                    }
                }
                let e = sum / N as f32;
                assert!(
                    (0.96..=1.015).contains(&e),
                    "White furnace out of [0.96, 1.015] for metal={metal} rough={rough} cos_o={cos_o}: {e:.4}"
                );
            }
        }
    }

    // B. Smooth & thin-walled non-absorbing glass transmission: total reflected + transmitted must be ~1.0 (never >1.02!)
    for &thin_walled in &[false, true] {
        let mut pbr = OpenPbrParams::default();
        pbr.base_color = [1.0, 1.0, 1.0];
        pbr.base_metalness = 0.0;
        pbr.specular_weight = 1.0;
        pbr.specular_roughness = 0.02;
        pbr.specular_ior = 1.5;
        pbr.transmission_weight = 1.0;
        pbr.transmission_color = [1.0, 1.0, 1.0];
        if thin_walled {
            pbr.flags |= jolteon_ir::LOBE_THIN_WALLED;
        }
        let sp = make_sp(pbr);
        for &cos_o in &[0.15f32, 0.5, 0.9] {
            let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
            const N: u32 = 2048;
            let mut sum = 0.0f32;
            for i in 0..N {
                let mut s = ZSobolSampler::new(0, 0, i, 11, 777);
                let u_lobe = s.next_1d();
                let u = s.next_2d();
                if let Some(bs) = sample_bsdf(&sp, wo, u_lobe, u, true) {
                    sum += bs.weight.luminance();
                }
            }
            let e = sum / N as f32;
            assert!(
                (0.95..=1.02).contains(&e),
                "Glass energy conservation violated (thin_walled={thin_walled}, cos_o={cos_o}): {e:.4}"
            );
        }
    }
}

// ============================================================================
// 5. Veach 4-Light Glossy-Bar MIS Consistency + 10-Light Local RIS Unbiasedness
// ============================================================================

fn build_veach_mis_scene(num_lights: usize) -> Scene {
    let mut scene = Scene::default();
    scene.env.preset = EnvPreset::Solid(Vec3::ZERO);

    // 4 glossy horizontal bars of varying roughness reflecting area lights above them
    let roughs = [0.16f32, 0.28, 0.45, 0.68];
    for (idx, &r) in roughs.iter().enumerate() {
        let m = scene.add_mesh(make_box(&format!("bar_{idx}"), 5.0, 0.65, 0.04));
        let mut pbr = OpenPbrParams::default();
        pbr.base_color = [0.85, 0.85, 0.85];
        pbr.base_metalness = 1.0;
        pbr.specular_roughness = r;
        let mat_id = scene.add_material(Material::from_pbr(format!("metal_{idx}"), pbr));
        let mut obj = SceneObject::new(0, format!("bar_{idx}"), m);
        obj.material_override = Some(mat_id);
        let y_pos = -1.35 + idx as f32 * 0.9;
        obj.set_transform(Mat4::from_translation(Vec3::new(0.0, y_pos, 0.0)));
        scene.add_object(obj);
    }

    if num_lights == 4 {
        // Classic Veach 4 area-disk lights with exponentially varied radii and equal power
        let radii = [0.07f32, 0.18, 0.42, 0.90];
        for (i, &rad) in radii.iter().enumerate() {
            let x = -2.1 + i as f32 * 1.4;
            scene.lights.push(Light::area_disk(
                format!("veach_{i}"),
                Vec3::new(x, 2.2, 2.4),
                Vec3::new(x, -0.5, 0.0),
                rad,
                Vec3::ONE,
                250.0,
            ));
        }
    } else {
        // 10-light array exercising Local RIS (m_cand = 4 when lights.len() > 8)
        for i in 0..num_lights {
            let x = -2.5 + (i as f32 / (num_lights - 1) as f32) * 5.0;
            scene.lights.push(Light::area_disk(
                format!("ris_{i}"),
                Vec3::new(x, 2.2, 2.5),
                Vec3::new(x, -0.3, 0.0),
                0.28,
                Vec3::ONE,
                100.0,
            ));
        }
    }

    scene.camera.pos = Vec3::new(0.0, -4.8, 2.6);
    scene.camera.target = Vec3::new(0.0, 0.0, 0.0);
    scene.camera.fov_y_deg = 42.0;
    scene
}

fn mean_and_var_lum(buf: &RenderBuffers) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut sum_var = 0.0f64;
    let n = buf.beauty.len().max(1) as f64;
    for (c, &v) in buf.beauty.iter().zip(buf.variance.iter()) {
        sum += c.luminance() as f64;
        sum_var += v as f64;
    }
    (sum / n, sum_var / n)
}

#[test]
fn test_veach_mis_four_lights_and_ris_unbiasedness() {
    // 1. Classic 4-light Veach glossy-bar MIS consistency (NEE-only vs BSDF-only vs Full MIS)
    let scene4 = build_veach_mis_scene(4);
    let bvh4 = SceneBvh::build(&scene4, false, 0);
    let env4 = BakedEnv::build(&scene4.env);
    let mut cfg = RenderConfig::default();
    cfg.width = 48;
    cfg.height = 36;
    cfg.engine = RenderEngineKind::Path;
    cfg.spp = 256;
    cfg.max_bounces = 2;
    cfg.adaptive_threshold = 0.0;
    cfg.denoise = DenoiseMode::Off;
    cfg.indirect_clamp = 0.0;
    cfg.filter_glossy = false;
    cfg.seed = 101;

    let buf_mis = render_path_cycles_with_mode(&scene4, &bvh4, &env4, &cfg, MisMode::FullMis);
    let buf_nee = render_path_cycles_with_mode(&scene4, &bvh4, &env4, &cfg, MisMode::NeeOnly);
    let buf_bsdf = render_path_cycles_with_mode(&scene4, &bvh4, &env4, &cfg, MisMode::BsdfOnly);

    let (m_mis, v_mis) = mean_and_var_lum(&buf_mis);
    let (m_nee, v_nee) = mean_and_var_lum(&buf_nee);
    let (m_bsdf, v_bsdf) = mean_and_var_lum(&buf_bsdf);

    let rel_nee = ((m_mis - m_nee).abs() / m_mis.max(1e-6)) * 100.0;
    let rel_bsdf = ((m_mis - m_bsdf).abs() / m_mis.max(1e-6)) * 100.0;
    eprintln!(
        "Veach 4-light: MIS={m_mis:.5} (var={v_mis:.6}), NEE={m_nee:.5} (var={v_nee:.6}, d={rel_nee:.2}%), BSDF={m_bsdf:.5} (var={v_bsdf:.6}, d={rel_bsdf:.2}%)"
    );
    assert!(m_mis > 0.05, "Veach scene should have significant reflected energy");
    assert!(rel_nee < 4.0, "MIS vs NEE-only diverged by {rel_nee:.2}%");
    assert!(rel_bsdf < 4.0, "MIS vs BSDF-only diverged by {rel_bsdf:.2}%");
    assert!(
        v_mis < v_nee && v_mis < v_bsdf,
        "Full MIS variance ({v_mis:.6}) must beat both NEE-only ({v_nee:.6}) and BSDF-only ({v_bsdf:.6})"
    );

    // 2. 10-light Local RIS (m_cand=4) unbiasedness: FullMis must agree with BsdfOnly!
    let scene10 = build_veach_mis_scene(10);
    let bvh10 = SceneBvh::build(&scene10, false, 0);
    let env10 = BakedEnv::build(&scene10.env);
    let buf_ris = render_path_cycles_with_mode(&scene10, &bvh10, &env10, &cfg, MisMode::FullMis);
    let buf_ref = render_path_cycles_with_mode(&scene10, &bvh10, &env10, &cfg, MisMode::BsdfOnly);
    let (m_ris, _) = mean_and_var_lum(&buf_ris);
    let (m_ref, _) = mean_and_var_lum(&buf_ref);
    let rel_ris = ((m_ris - m_ref).abs() / m_ref.max(1e-6)) * 100.0;
    eprintln!("10-light RIS MIS={m_ris:.5} vs BSDF-only={m_ref:.5} (d={rel_ris:.2}%)");
    assert!(rel_ris < 4.5, "10-light RIS+MIS biased vs BSDF-only by {rel_ris:.2}%");
}

// ============================================================================
// 6. Khronos PBR Neutral Reference Parity (17^3 HDR Rec.709 Lattice)
// ============================================================================

#[test]
fn test_tonemap_pbr_neutral_matches_khronos_reference() {
    // Exact KhronosGroup/ToneMapping PBR_Neutral/pbrNeutral.glsl reference
    fn khronos_ref(color: [f64; 3]) -> [f64; 3] {
        let start = 0.8 - 0.04;
        let desat = 0.15;
        let c0 = [color[0].max(0.0), color[1].max(0.0), color[2].max(0.0)];
        let x = c0[0].min(c0[1]).min(c0[2]);
        let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
        let c = [c0[0] - offset, c0[1] - offset, c0[2] - offset];
        let peak = c[0].max(c[1]).max(c[2]);
        if peak < start {
            return [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)];
        }
        let d = 1.0 - start;
        let new_peak = 1.0 - d * d / (peak + d - start);
        let scaled = [c[0] * new_peak / peak, c[1] * new_peak / peak, c[2] * new_peak / peak];
        let g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
        [
            (scaled[0] * (1.0 - g) + new_peak * g).clamp(0.0, 1.0),
            (scaled[1] * (1.0 - g) + new_peak * g).clamp(0.0, 1.0),
            (scaled[2] * (1.0 - g) + new_peak * g).clamp(0.0, 1.0),
        ]
    }

    let mut max_err = 0.0f64;
    for ir in 0..17 {
        let r = if ir == 0 { 0.0 } else { 2.0f64.powf(-8.0 + (ir as f64 - 1.0)) };
        for ig in 0..17 {
            let g = if ig == 0 { 0.0 } else { 2.0f64.powf(-8.0 + (ig as f64 - 1.0)) };
            for ib in 0..17 {
                let b = if ib == 0 { 0.0 } else { 2.0f64.powf(-8.0 + (ib as f64 - 1.0)) };
                let got = tonemap_pbr_neutral(Vec3::new(r as f32, g as f32, b as f32));
                let exp = khronos_ref([r, g, b]);
                max_err = max_err
                    .max((got.x as f64 - exp[0]).abs())
                    .max((got.y as f64 - exp[1]).abs())
                    .max((got.z as f64 - exp[2]).abs());
            }
        }
    }
    eprintln!("Khronos PBR Neutral max abs RGB error across 17^3 HDR lattice = {max_err:.2e}");
    assert!(max_err < 1e-5, "PBR Neutral drifted from Khronos spec: max_err={max_err}");
}

// ============================================================================
// 7. Adversarial `--strict` Negative Tests (Oracle Cannot Be Weakened!)
// ============================================================================

fn build_clean_studio() -> Scene {
    let mut scene = Scene::default();
    let cyc_m = scene.add_mesh(make_studio_cyclorama("stage", 18.0));
    let mut cyc = SceneObject::new(0, "stage", cyc_m);
    cyc.is_hero = false;
    let cyc_mat = scene.add_material(Material::preset("clay"));
    cyc.material_override = Some(cyc_mat);
    scene.add_object(cyc);

    let sph_m = scene.add_mesh(make_sphere("hero_orb", 0.55, 24, 16));
    let mut sph = SceneObject::new(0, "hero_orb", sph_m);
    sph.set_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.55)));
    let steel = scene.add_material(Material::preset("brushed_steel"));
    sph.material_override = Some(steel);
    scene.add_object(sph);

    scene.env.preset = EnvPreset::StudioSoft;
    scene.lights.push(Light::area_rect(
        "key",
        Vec3::new(2.5, -2.5, 3.0),
        Vec3::new(0.0, 0.0, 0.55),
        2.0,
        1.5,
        kelvin_to_rgb(5600.0),
        240.0,
    ));
    let b = scene.hero_bounds(false, 0);
    scene.camera.frame_aabb(b, 0.65, 32.0, 22.0, 1.0);
    scene
}

#[test]
fn test_adversarial_strict_oracle_rejects_every_failure_class() {
    let base_scene = build_clean_studio();
    let base_bvh = SceneBvh::build(&base_scene, false, 0);
    let mut cfg = RenderConfig::default();
    cfg.width = 64;
    cfg.height = 64;
    cfg.engine = RenderEngineKind::Fast;
    cfg.tonemap = ToneMapper::Agx;

    let clean = render_scene(&base_scene, &cfg);
    assert!(clean.audit.strict_pass, "baseline studio must pass: {:?}", clean.audit.failures);

    // 1. Injected NaN pixel -> must fail VAR_OK
    {
        let mut buf = clean.buffers.clone();
        buf.beauty[100] = Vec3::new(f32::NAN, 0.5, 0.5);
        let a = audit_render(&base_scene, &base_bvh, &buf, &clean.rgba8, &cfg, 1.0);
        assert!(!a.strict_pass && a.failures.iter().any(|f| f.contains("VAR_OK") && f.contains("NaN")));
    }

    // 2. Flat / blank frame -> must fail VAR_OK
    {
        let mut buf = clean.buffers.clone();
        buf.beauty.fill(Vec3::splat(0.25));
        let rgba = resolve_to_rgba8(&buf, cfg.tonemap, 0.0, false, false);
        let a = audit_render(&base_scene, &base_bvh, &buf, &rgba, &cfg, 1.0);
        assert!(!a.strict_pass && a.failures.iter().any(|f| f.contains("VAR_OK") && f.contains("flat/blank")));
    }

    // 3. Blown-out overexposure -> must fail EXP_OK
    {
        let mut cfg_hot = cfg;
        cfg_hot.exposure_ev = 9.0;
        let out = render_scene(&base_scene, &cfg_hot);
        assert!(!out.audit.strict_pass && out.audit.failures.iter().any(|f| f.contains("EXP_OK")));
    }

    // 4. Pitch-black underexposure -> must fail EXP_OK
    {
        let mut cfg_dark = cfg;
        cfg_dark.exposure_ev = -10.0;
        let out = render_scene(&base_scene, &cfg_dark);
        assert!(!out.audit.strict_pass && out.audit.failures.iter().any(|f| f.contains("EXP_OK")));
    }

    // 5. Hero clipped against frame border -> must fail CLIP=0
    {
        let mut sc = base_scene.clone();
        sc.camera.shift_x = 0.42; // shifts hero_orb directly across the viewport border
        let out = render_scene(&sc, &cfg);
        assert!(!out.audit.strict_pass && out.audit.failures.iter().any(|f| f.contains("CLIP=0")), "failures: {:?}", out.audit.failures);
    }

    // 6. Camera inside closed solid mesh -> must fail CAM_CLEAR
    {
        let mut sc = base_scene.clone();
        let box_m = sc.add_mesh(make_box("enclosure", 0.5, 0.5, 0.5));
        let mut bx = SceneObject::new(0, "enclosure", box_m);
        bx.is_hero = false;
        bx.set_transform(Mat4::from_translation(sc.camera.pos));
        sc.add_object(bx);
        let out = render_scene(&sc, &cfg);
        assert!(!out.audit.strict_pass && out.audit.failures.iter().any(|f| f.contains("CAM_CLEAR")));
    }

    // 7. Preflight error (e.g. unapplied .blend modifier) -> must fail strict
    {
        let mut sc = base_scene.clone();
        sc.preflight_errors.push("BLEND_UNAPPLIED: object 'Cube' has unapplied Subdivision modifier".into());
        let out = render_scene(&sc, &cfg);
        assert!(!out.audit.strict_pass && out.audit.failures.iter().any(|f| f.contains("BLEND_UNAPPLIED")));
    }
}

#[test]
fn test_gbuffer_light_share_estimate_matches_cpu_path_tracer() {
    let scene = build_clean_studio();
    let bvh = SceneBvh::build(&scene, false, 0);
    let env = BakedEnv::build(&scene.env);
    let mut cfg = RenderConfig::default();
    cfg.width = 96;
    cfg.height = 96;
    cfg.engine = RenderEngineKind::Path;
    cfg.spp = 8;
    cfg.tonemap = ToneMapper::Agx;

    let reference = render_scene(&scene, &cfg);
    let key_ref = reference.audit.light_shares[0].1;
    assert!(key_ref > 0.2, "CPU reference key share too small: {key_ref}");

    // 1. G-buffer without per-light energy (GPU backends) -> estimate must match CPU shares
    let mut buf = reference.buffers.clone();
    buf.light_energy.iter_mut().for_each(|e| *e = 0.0);
    buf.env_energy = 0.0;
    let empty = audit_render(&scene, &bvh, &buf, &reference.rgba8, &cfg, 1.0);
    assert_eq!(empty.light_shares[0].1, 0.0);

    estimate_light_energy_from_gbuffer(&scene, &env, &mut buf);
    let est = audit_render(&scene, &bvh, &buf, &reference.rgba8, &cfg, 1.0);
    let key_est = est.light_shares[0].1;
    assert!((key_est - key_ref).abs() < 0.15, "key share {key_est:.3} vs CPU {key_ref:.3}");
    assert!((est.env_share - reference.audit.env_share).abs() < 0.15, "env share {:.3} vs CPU {:.3}", est.env_share, reference.audit.env_share);

    // 2. Buffers already carrying energy -> must be left untouched
    let before = buf.light_energy.clone();
    buf.env_energy *= 2.0;
    estimate_light_energy_from_gbuffer(&scene, &env, &mut buf);
    assert_eq!(buf.light_energy, before);
}
