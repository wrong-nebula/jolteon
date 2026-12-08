// Included inside the benchmark probe module to share the precise token order and tangent frames.
impl Probe {
    pub(super) fn install(
        &self,
        ctx: &jolteon_gpu::GpuContext,
        gpu: &mut jolteon_gpu::GpuUploadedScene,
        bvh: &SceneBvh,
    ) -> Result<(), String> {
        let ranges: Vec<_> = bvh
            .tris
            .iter()
            .map(|tri| {
                self.groups
                    .get(&(tri.obj_idx, tri.mat_idx))
                    .map_or([0, 0], |r| [r.start as u32, r.len() as u32])
            })
            .collect();
        let mut packed = Vec::with_capacity(self.patches.len() * 8);
        for p in &self.patches {
            let vec4 = |v: Vec3, w| [v.x, v.y, v.z, w];
            let inv_sigma = 1.0 / (3.0 * (p.area / PI).max(0.16 * 0.16) + 0.06);
            packed.push(vec4(p.pos / self.scale + self.origin, inv_sigma));
            packed.push(vec4(p.frame.n, self.scale));
            packed.push(vec4(p.frame.t, 0.));
            packed.push(vec4(p.frame.b, 0.));
            packed.extend(p.sh.map(|rgb| vec4(rgb, 0.)));
        }
        gpu.install_radiant(ctx, &ranges, &packed)
    }

    /// Cornell diagnostic. Trace from the same 192 sample positions using the scene BVH.
    /// The first segment samples direct light, so only subsequent emitter hits contribute.
    pub(super) fn trace_cornell_patches(
        &mut self,
        scene: &Scene,
        bvh: &SceneBvh,
        path: &Path,
    ) -> io::Result<()> {
        use jolteon_cpu::sampler::{sample_cosine_hemisphere, ZSobolSampler};
        use jolteon_ir::Ray;
        const SAMPLES: u32 = 65536;
        let mut log =
            String::from("patch,nx,ny,nz,pred_r,pred_g,pred_b,traced_r,traced_g,traced_b\n");
        let groups: Vec<_> = self.groups.iter().map(|(k, r)| (*k, r.clone())).collect();
        for (idx, p) in self.patches.iter_mut().enumerate() {
            let point = p.pos / self.scale + self.origin;
            let mut sum = [Vec3::ZERO; 4];
            for i in 0..SAMPLES {
                let mut rng = ZSobolSampler::new(idx as u32, 0, i, 16, 2301);
                let local = sample_cosine_hemisphere(rng.next_2d());
                let mut ray = Ray::new(
                    point + p.frame.n * 0.01,
                    p.frame.to_world(local),
                    0.001,
                    1e7,
                );
                let mut throughput = Vec3::ONE;
                for depth in 0..4 {
                    let Some(hit) = bvh.intersect_closest(&ray) else {
                        break;
                    };
                    let tri = &bvh.tris[hit.tri_idx as usize];
                    let mat = &scene.materials[tri.mat_idx as usize].pbr;
                    if mat.emission_luminance > 0.0 {
                        if depth > 0 {
                            let c = throughput
                                * Vec3::from_array(mat.emission_color)
                                * mat.emission_luminance;
                            for (v, w) in sum.iter_mut().zip([1., local.x, local.y, local.z]) {
                                *v += c * w;
                            }
                        }
                        break;
                    }
                    throughput *= Vec3::from_array(mat.base_color);
                    let mut n = tri.geom_normal();
                    if ray.dir.dot(n) > 0. {
                        n = -n;
                    }
                    ray = Ray::new(
                        ray.at(hit.t) + n * 0.01,
                        Onb::from_normal(n).to_world(sample_cosine_hemisphere(rng.next_2d())),
                        0.001,
                        1e7,
                    );
                }
            }
            let pred = p.sh[0];
            p.sh = sum.map(|v| v / SAMPLES as f32);
            if let Some(((object, _), _)) = groups.iter().find(|(_, r)| r.contains(&idx)) {
                use std::fmt::Write;
                let gt = p.sh[0];
                let n = p.frame.n;
                writeln!(
                    log,
                    "{},{},{},{},{},{},{},{},{},{}",
                    scene.objects[*object as usize].name,
                    n.x,
                    n.y,
                    n.z,
                    pred.x,
                    pred.y,
                    pred.z,
                    gt.x,
                    gt.y,
                    gt.z
                )
                .unwrap();
            }
        }
        std::fs::write(path, log)
    }
}
