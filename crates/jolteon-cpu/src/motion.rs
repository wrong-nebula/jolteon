//! Motion blur by averaging moments of the open shutter.
//!
//! Every moment is a complete still: moved geometry, its own BVH, a share of the samples. It is
//! denoised with its own sharp normals, albedo and part IDs before averaging, so blurred edges never
//! reach the denoiser. Any backend that can render a still can use this.

use crate::postfx::{self, RenderBuffers};
use crate::{oracle, RenderOutput};
use jolteon_ir::{RenderConfig, RenderEngineKind, Scene};

/// True when `render_shutter` should replace a plain still. Realtime frames have their own history
/// and stay sharp.
pub fn wants_shutter(scene: &Scene, cfg: &RenderConfig) -> bool {
    cfg.engine != RenderEngineKind::Realtime && scene.motion.as_ref().is_some_and(|m| !m.is_empty())
}

/// Render `cfg.motion_steps` moments through `still`, average them in linear light, then apply lens
/// effects, tone mapping and the audit once. `still` returns denoised linear buffers without glare.
///
/// `cfg.spp` is the total for the frame, shared between the moments; each gets at least one sample.
///
/// # Errors
/// Returns the first error from `still`.
pub fn render_shutter(
    scene: &Scene,
    cfg: &RenderConfig,
    mut still: impl FnMut(&Scene, &RenderConfig) -> Result<RenderBuffers, String>,
) -> Result<RenderOutput, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();
    let steps = cfg.motion_steps.clamp(1, 64);
    let middle = steps / 2;
    let mut sum: Option<RenderBuffers> = None;
    let mut reference = None;
    let mut spp = 0;
    for k in 0..steps {
        let moment = scene.at_shutter((k as f32 + 0.5) / steps as f32);
        let mut c = *cfg;
        c.spp = (cfg.spp / steps + u32::from(k < cfg.spp % steps)).max(1);
        // Backends step their own passes by 0x9E3779B9, so moments must not use a multiple of it.
        c.seed = cfg.seed ^ k.wrapping_mul(0x85EB_CA6B).rotate_left(13);
        spp += c.spp;
        let buf = still(&moment, &c)?;
        match sum.as_mut() {
            None => sum = Some(buf),
            Some(acc) => add(acc, buf, k == middle)?,
        }
        if k == middle {
            reference = Some(moment);
        }
    }
    let (Some(mut buf), Some(moment)) = (sum, reference) else { return Err("motion: no moments rendered".into()) };
    let inv = 1.0 / steps as f32;
    for v in &mut buf.beauty { *v *= inv; }
    for v in &mut buf.alpha { *v *= inv; }
    for v in &mut buf.albedo { *v *= inv; }
    // Variance of a mean of independent estimates.
    for v in &mut buf.variance { *v *= inv * inv; }
    for v in &mut buf.light_energy { *v *= inv; }
    buf.env_energy *= inv;
    buf.converged_pct *= inv;
    buf.noise_p95 *= inv / (steps as f32).sqrt();

    if cfg.bloom_strength > 1e-4 || cfg.lens_dispersion > 1e-4 {
        postfx::apply_optical_glare_and_dispersion(
            &mut buf.beauty, buf.width as usize, buf.height as usize,
            cfg.bloom_strength, cfg.lens_dirt, cfg.lens_dispersion,
        );
    }
    let rgba8 = postfx::resolve_to_rgba8(&buf, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg);
    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0;
    let mut done = *cfg;
    done.spp = spp;
    let audit = oracle::audit_render_no_bvh(&moment, &buf, &rgba8, &done, elapsed_ms);
    let mut summary = audit.format_summary(&moment, &done);
    summary.push_str(&format!("motion: steps={steps}\n"));
    Ok(RenderOutput { buffers: buf, rgba8, audit, summary })
}

/// Add one moment. Values that cannot be averaged (IDs, depth, normals) come from the middle one.
fn add(acc: &mut RenderBuffers, mut b: RenderBuffers, is_middle: bool) -> Result<(), String> {
    if (acc.width, acc.height) != (b.width, b.height) {
        return Err("motion: moments differ in size".into());
    }
    for (a, v) in acc.beauty.iter_mut().zip(&b.beauty) { *a += *v; }
    for (a, v) in acc.alpha.iter_mut().zip(&b.alpha) { *a += *v; }
    for (a, v) in acc.albedo.iter_mut().zip(&b.albedo) { *a += *v; }
    for (a, v) in acc.variance.iter_mut().zip(&b.variance) { *a += *v; }
    for (a, v) in acc.light_energy.iter_mut().zip(&b.light_energy) { *a += *v; }
    acc.env_energy += b.env_energy;
    acc.converged_pct += b.converged_pct;
    acc.noise_p95 += b.noise_p95;
    acc.shadow_hits += b.shadow_hits;
    acc.shadow_tests += b.shadow_tests;
    if is_middle {
        std::mem::swap(&mut acc.normal, &mut b.normal);
        std::mem::swap(&mut acc.depth, &mut b.depth);
        std::mem::swap(&mut acc.obj_id, &mut b.obj_id);
        std::mem::swap(&mut acc.roughness, &mut b.roughness);
        std::mem::swap(&mut acc.bypass_denoise, &mut b.bypass_denoise);
    }
    Ok(())
}
