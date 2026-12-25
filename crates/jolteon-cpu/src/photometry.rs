//! Incident light meter: illuminance in lux at a receptor, broken down per light.
//!
//! A flat cosine-corrected receptor, as in the ISO 2720 incident meter, integrates
//! `E = ∫ L cosθ dω` over its hemisphere. Each analytic light is integrated by stratified
//! quadrature through the path tracer's own light model (`sample_single_light`) with shadow
//! rays, so the meter and the renderer agree on falloff, spot cones and angular profiles.
//! The environment and, optionally, path-traced bounce light are gathered with
//! cosine-weighted rays. Render watts convert to lumens at [`LUMENS_PER_WATT`] times the
//! Rec.709 luminance, the same constant `lumens=`, `cd=` and `lux=` use.

use crate::env::BakedEnv;
use crate::path_cycles::{
    intersect_area_lights, sample_single_light, trace_shadow_transmittance, RadianceProbe,
};
use crate::sampler::sample_cosine_hemisphere;
use jolteon_bvh::SceneBvh;
use jolteon_ir::{LightKind, Onb, Ray, RenderConfig, Scene, Vec2, Vec3, LUMENS_PER_WATT, PI};

/// ISO 2720 calibration constant for a flat (cosine) incident receptor, in lx·s.
pub const ISO2720_C_FLAT: f32 = 250.0;

/// Options for one meter reading.
#[derive(Clone, Copy, Debug)]
pub struct MeterOptions {
    /// Strata per axis for area, sphere-point and sun lights (`n × n` shadowed samples).
    pub light_strata: u32,
    /// Strata per axis for the environment hemisphere.
    pub env_strata: u32,
    /// Path-traced bounce rays (0 = direct light only).
    pub bounce_rays: u32,
}

impl Default for MeterOptions {
    fn default() -> Self {
        Self {
            light_strata: 64,
            env_strata: 32,
            bounce_rays: 0,
        }
    }
}

/// One incident reading. All illuminances are in lux.
#[derive(Clone, Debug)]
pub struct IncidentReading {
    pub pos: Vec3,
    pub normal: Vec3,
    /// `(light name, lux)` for each scene light, in scene order.
    pub per_light: Vec<(String, f32)>,
    pub env_lux: f32,
    /// Path-traced inter-reflected light, `None` when bounce rays were not requested.
    pub bounce_lux: Option<f32>,
}

impl IncidentReading {
    pub fn total_lux(&self) -> f32 {
        self.per_light.iter().map(|(_, e)| e).sum::<f32>()
            + self.env_lux
            + self.bounce_lux.unwrap_or(0.0)
    }

    /// Exposure value at ISO 100 for a flat receptor: `EV100 = log2(E · 100 / C)` (ISO 2720).
    pub fn ev100(&self) -> f32 {
        (self.total_lux().max(1e-9) * 100.0 / ISO2720_C_FLAT).log2()
    }

    /// Render `ev` that places an 18% grey Lambertian card under this illuminance at linear 0.18.
    pub fn ev_hint(&self) -> f32 {
        let e_render = self.total_lux().max(1e-9) / LUMENS_PER_WATT;
        (PI / e_render).log2()
    }

    /// Compact single-line report for the eval summary.
    pub fn format(&self, label: &str) -> String {
        let total = self.total_lux();
        let share = |e: f32| if total > 0.0 { 100.0 * e / total } else { 0.0 };
        let mut parts: Vec<String> = self
            .per_light
            .iter()
            .map(|(n, e)| format!("{n} {e:.3} lx {:.1}%", share(*e)))
            .collect();
        parts.push(format!("env {:.3} lx", self.env_lux));
        if let Some(b) = self.bounce_lux {
            parts.push(format!("bounce {b:.3} lx"));
        }
        format!(
            "incident '{label}' @({:.3},{:.3},{:.3}) n=({:.3},{:.3},{:.3}): E={total:.3} lx | {} | EV100={:.2} (ISO 2720 flat, C=250) ev_hint={:+.2}",
            self.pos.x, self.pos.y, self.pos.z, self.normal.x, self.normal.y, self.normal.z,
            parts.join(", "), self.ev100(), self.ev_hint()
        )
    }
}

#[inline]
fn lux(c: Vec3) -> f32 {
    c.luminance() * LUMENS_PER_WATT
}

/// Measure incident illuminance at `pos` on a receptor facing `normal`.
pub fn incident(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    pos: Vec3,
    normal: Vec3,
    opts: MeterOptions,
) -> IncidentReading {
    let n = normal.normalize();
    let probe = RadianceProbe::new(scene, bvh, env, cfg);
    let (has_tr, has_alpha) = (probe.has_transmissive(), probe.has_alpha_mask());
    // Lift the receptor off any surface it rests on so shadow rays do not self-intersect.
    let origin = pos + n * 1e-4;

    let per_light = scene
        .lights
        .iter()
        .map(|light| {
            let strata = match light.kind {
                LightKind::Point { radius } | LightKind::Spot { radius, .. } if radius <= 1e-4 => 1,
                _ => opts.light_strata.max(1),
            };
            let mut acc = Vec3::ZERO;
            for j in 0..strata {
                for i in 0..strata {
                    let u = Vec2::new(
                        (i as f32 + 0.5) / strata as f32,
                        (j as f32 + 0.5) / strata as f32,
                    );
                    let Some(ls) = sample_single_light(light, &scene.textures, origin, u) else {
                        continue;
                    };
                    let cos = ls.wi.dot(n);
                    if cos <= 0.0 {
                        continue;
                    }
                    let t = trace_shadow_transmittance(
                        scene, bvh, has_tr, has_alpha, None, origin, ls.wi, ls.dist,
                    );
                    acc += ls.radiance * t * (cos / ls.pdf.max(1e-12));
                }
            }
            (
                light.name.clone(),
                lux(acc * (1.0 / (strata * strata) as f32)),
            )
        })
        .collect();

    let onb = Onb::from_normal(n);
    let to_world = |d: Vec3| onb.t * d.x + onb.b * d.y + onb.n * d.z;

    let mut env_lux = 0.0;
    if env.total_weight > 0.0 {
        let strata = opts.env_strata.max(1);
        let mut acc = Vec3::ZERO;
        for j in 0..strata {
            for i in 0..strata {
                let u = Vec2::new(
                    (i as f32 + 0.5) / strata as f32,
                    (j as f32 + 0.5) / strata as f32,
                );
                let wi = to_world(sample_cosine_hemisphere(u)).normalize();
                let t = trace_shadow_transmittance(scene, bvh, has_tr, has_alpha, None, origin, wi, 1e6);
                acc += env.eval_dir(wi) * t;
            }
        }
        // Cosine-weighted estimator: E = π · mean(L).
        env_lux = lux(acc * (PI / (strata * strata) as f32));
    }

    let bounce_lux = (opts.bounce_rays > 0).then(|| {
        // Stratified `side × side` cosine-weighted rays, at least as many as requested.
        let side = (opts.bounce_rays as f32).sqrt().ceil().max(1.0) as u32;
        let count = side * side;
        let log2_n = count.next_power_of_two().trailing_zeros();
        let mut acc = Vec3::ZERO;
        for k in 0..count {
            let u = Vec2::new(
                ((k % side) as f32 + 0.5) / side as f32,
                ((k / side) as f32 + 0.5) / side as f32,
            );
            let wi = to_world(sample_cosine_hemisphere(u)).normalize();
            let ray = Ray::new(origin, wi, 1e-4, 1e6);
            // Light that reaches the receptor straight from an emitter or the sky is already in
            // the direct terms; only rays that land on a surface carry bounce light.
            let Some(hit) = bvh.intersect_closest(&ray) else {
                continue;
            };
            if intersect_area_lights(scene, &ray, hit.t, false).is_some() {
                continue;
            }
            acc += probe.radiance(ray, k, log2_n);
        }
        lux(acc * (PI / count as f32))
    });

    IncidentReading {
        pos,
        normal: n,
        per_light,
        env_lux,
        bounce_lux,
    }
}
