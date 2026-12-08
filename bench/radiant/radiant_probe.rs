//! Benchmark adapter for a single immutable scene. Written into the benchmark build only.
use crate::bsdf::SurfacePoint;
use jolteon_bvh::SceneBvh;
use jolteon_ir::{Aabb, LightKind, Onb, Scene, Vec3, PI};
use std::collections::BTreeMap;
use std::io;
use std::path::Path;

type Group = (u32, u32);

struct Patch {
    pos: Vec3,
    frame: Onb,
    area: f32,
    albedo: Vec3,
    rough: f32,
    metal: f32,
    emit: Vec3,
    sh: [Vec3; 4],
}

impl Patch {
    fn pack(&self, strength: f32, out: &mut Vec<u8>) {
        let mut write = |v: f32| out.extend(v.to_le_bytes());
        for v in [self.pos, self.frame.t, self.frame.b, self.frame.n] {
            v.to_array().into_iter().for_each(&mut write);
        }
        write(self.area);
        self.albedo.to_array().into_iter().for_each(&mut write);
        write(self.rough);
        write(self.metal);
        (self.emit / strength)
            .to_array()
            .into_iter()
            .for_each(write);
    }
}

pub(super) struct Probe {
    patches: Vec<Patch>,
    groups: BTreeMap<Group, std::ops::Range<usize>>,
    origin: Vec3,
    scale: f32,
    direct: bool,
}

impl Probe {
    pub(super) fn prepare(
        scene: &Scene,
        bvh: &SceneBvh,
        dir: &Path,
        mode: &str,
    ) -> io::Result<Self> {
        let mut surfaces = BTreeMap::<Group, Vec<(f64, usize)>>::new();
        let mut bounds = Aabb::EMPTY;
        for (i, tri) in bvh.tris.iter().enumerate() {
            let (a, b, c) = tri.positions(scene);
            let area = f64::from((b - a).cross(c - a).len()) * 0.5;
            if !area.is_finite() || area <= 0. {
                continue;
            }
            for p in [a, b, c] {
                bounds.grow_point(p);
            }
            let entries = surfaces.entry((tri.obj_idx, tri.mat_idx)).or_default();
            entries.push((entries.last().map_or(0., |v| v.0) + area, i));
        }
        let origin = bounds.center();
        let scale = 6. / bounds.extent().max_elem().max(1e-6);
        let mut probe = Self {
            origin,
            scale,
            groups: BTreeMap::new(),
            patches: Vec::new(),
            direct: mode == "direct",
        };
        // Put emitting groups first, then spend the geometry budget on the largest surfaces.
        let mut groups: Vec<_> = surfaces.into_iter().collect();
        groups.sort_by(|((_, ma), a), ((_, mb), b)| {
            let emits = |m: u32| scene.materials[m as usize].pbr.emission_luminance > 0.;
            emits(*mb)
                .cmp(&emits(*ma))
                .then_with(|| b[b.len() - 1].0.total_cmp(&a[a.len() - 1].0))
        });
        let total_groups = groups.len();
        groups.truncate(96);
        let budget = (384 / groups.len().max(1)).clamp(4, 32);
        for (key, entries) in groups {
            let start = probe.patches.len();
            let area = entries[entries.len() - 1].0;
            for k in 0..budget {
                let target = area * ((k as f64 + 0.5) / budget as f64);
                let idx = entries.partition_point(|p| p.0 < target);
                let tri = &bvh.tris[entries[idx].1];
                let (a, b, c) = tri.positions(scene);
                let radial = ((k as f32 + 0.5) * 0.7548777).fract().sqrt();
                let v = radial * ((k as f32 + 0.5) * 0.5698403).fract();
                let u = radial - v;
                let pos = a + (b - a) * u + (c - a) * v;
                let (n, uv, tan) = tri.interp_shading(scene, u, v);
                let sp = SurfacePoint::resolve(
                    &scene.materials[key.1 as usize],
                    &scene.textures,
                    pos,
                    tri.geom_normal(),
                    n,
                    tan,
                    uv,
                    true,
                );
                probe.patches.push(Patch {
                    pos: (pos - origin) * scale,
                    frame: Onb::from_normal(sp.shading_n.normalize()),
                    area: (area / budget as f64) as f32 * scale * scale,
                    albedo: sp.base_color,
                    rough: if sp.specular_weight == 0.0 && sp.metalness == 0.0 {
                        1.0
                    } else {
                        sp.roughness
                    },
                    metal: sp.metalness,
                    emit: sp.emission,
                    sh: [Vec3::ZERO; 4],
                });
            }
            probe.groups.insert(key, start..probe.patches.len());
        }
        let mut area_sources = 0;
        for light in &scene.lights {
            if light.mesh_emitter {
                continue;
            }
            let (right, up, n) = light.area_frame();
            let emission = light.emitted_radiance(n, &scene.textures);
            for k in 0..8 {
                let u = (k as f32 + 0.5) / 8.;
                let v = ((k as f32 + 0.5) * 0.618034).fract();
                let (x, y, area) = match light.kind {
                    LightKind::AreaRect { size_x, size_y, .. } => {
                        ((u - 0.5) * size_x, (v - 0.5) * size_y, size_x * size_y)
                    }
                    LightKind::AreaDisk { radius, .. } => {
                        let (s, c) = (2. * PI * v).sin_cos();
                        (
                            radius * u.sqrt() * c,
                            radius * u.sqrt() * s,
                            PI * radius * radius,
                        )
                    }
                    _ => break,
                };
                if k == 0 {
                    area_sources += 1;
                }
                probe.patches.push(Patch {
                    pos: (light.pos + right * x + up * y - origin) * scale,
                    frame: Onb::from_normal(n),
                    area: area * scale * scale / 8.,
                    albedo: Vec3::ZERO,
                    rough: 1.,
                    metal: 0.,
                    emit: emission,
                    sh: [Vec3::ZERO; 4],
                });
            }
        }
        let peak = probe
            .patches
            .iter()
            .map(|p| p.emit.max_elem())
            .fold(0., f32::max);
        let strength = (peak / 12.).max(1.);
        let mut bytes = Vec::new();
        for p in &probe.patches {
            p.pack(strength, &mut bytes);
        }
        eprintln!(
            "probe tokens={} groups={}/{} area_lights={} peak={} scale={}",
            probe.patches.len(),
            probe.groups.len(),
            total_groups,
            area_sources,
            peak,
            scale
        );
        if mode == "export" {
            std::fs::write(dir.join("tokens.f32"), &bytes)?;
        }
        if mode == "radiant" {
            if bytes != std::fs::read(dir.join("tokens.f32"))? {
                return Err(io::Error::other("Tokens changed since inference"));
            }
            let data = std::fs::read(dir.join("sh.f32"))?;
            if data.len() != probe.patches.len() * 48 {
                return Err(io::Error::other("SH length mismatch"));
            }
            for (patch, row) in probe.patches.iter_mut().zip(data.chunks_exact(48)) {
                for (c, chunk) in patch.sh.iter_mut().zip(row.chunks_exact(12)) {
                    let f = |i| f32::from_le_bytes(chunk[i..i + 4].try_into().unwrap()) * strength;
                    *c = Vec3::new(f(0), f(4), f(8));
                    if !c.is_finite() {
                        return Err(io::Error::other("Non-finite prediction"));
                    }
                }
            }
        }
        Ok(probe)
    }

    pub(super) fn bounce(&self, key: Group, sp: &SurfacePoint) -> Option<Vec3> {
        // Trace glass, metals and smooth specular-only surfaces with Jolteon's normal BSDF.
        if sp.transmission_weight > 0.05
            || sp.metalness > 0.5
            || (sp.roughness < 0.08 && sp.specular_weight > 0.0 && sp.base_color.max_elem() < 0.01)
            || sp.emission.max_elem() > 0.
        {
            return None;
        }
        let range = self.groups.get(&key)?;
        if self.direct {
            return Some(Vec3::ZERO);
        }
        let pos = (sp.pos - self.origin) * self.scale;
        let mut sum = Vec3::ZERO;
        let (mut weight, mut root_y, mut facing) = (0., 0., 0.);
        for p in &self.patches[range.clone()] {
            let d = pos - p.pos;
            let local = p.frame.to_local(sp.shading_n);
            let ndot = local.z.clamp(0., 1.);
            let sigma2 = 3. * (p.area / PI).max(0.16 * 0.16) + 0.06;
            let spatial = (-(d.len_sq() / sigma2 + d.dot(p.frame.n).powi(2) / 0.14)).exp();
            let w = spatial * (ndot * ndot * ndot.sqrt() + 0.025 * smooth(0.02, 0.35, ndot)) + 1e-7;
            let proj = p.sh[1] * local.x + p.sh[2] * local.y + p.sh[3] * local.z;
            let irr = (p.sh[0] * (2. - ndot) + (proj - p.sh[3]) * 1.5).max(Vec3::ZERO);
            sum += irr * w;
            weight += w;
            root_y += irr.luminance().sqrt().sqrt() * w;
            facing += ndot * w;
        }
        let inv = 1. / weight.max(1e-6);
        let mean = sum * inv;
        let gain = ((root_y * inv).powi(4) / mean.luminance().max(1e-8)).min(1.);
        Some(
            sp.base_color
                * mean
                * ((1. + (gain - 1.) * smooth(0.7, 0.95, facing * inv))
                    * (1. - sp.metalness)
                    * (1. - sp.transmission_weight)),
        )
    }
}

fn smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}
