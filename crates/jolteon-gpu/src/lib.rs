//! Optional native GPU renderer. Metal and Vulkan share scene packing, shader
//! arithmetic, render passes, neural weights and the CPU image-quality audit.

#[cfg(target_os = "macos")]
mod metal_ffi;
#[cfg(target_os = "macos")]
pub mod oidn3_metal;
#[cfg(any(target_os = "macos", test))]
mod shader_preamble;
pub mod upload;

#[inline]
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn halton(mut idx: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let inv_b = 1.0f32 / base as f32;
    while idx > 0 {
        f *= inv_b;
        r += f * (idx % base) as f32;
        idx /= base;
    }
    r
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod vulkan;

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
mod imp {
    use super::halton;
    #[cfg(target_os = "macos")]
    use crate::metal_ffi::{
        MetalAccelerationStructure as AccelerationStructure, MetalArg as Arg, MetalBuffer as Buffer,
        MetalCommandQueue as CommandQueue, MetalComputePipeline as ComputePipeline,
        MetalDevice as Device, MetalLibrary as Library,
    };
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    use crate::vulkan::{AccelerationStructure, Arg, Buffer, CommandQueue, ComputePipeline, Device, Library};
    #[cfg(target_os = "macos")]
    use crate::upload::{pack_scene_metadata_only, pack_textures_into, plan_texture_heap};
    #[cfg(not(target_os = "macos"))]
    use crate::upload::{pack_scene_non_geometry_only, PackedNonGeometryArrays};
    use crate::upload::{
        build_frame_params, pack_unique_meshes_into, plan_instanced_scene, GpuFrameParams,
        GpuNeuralParams, GpuPixelOut, GpuPostParams, GpuVertex,
    };
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::postfx::RenderBuffers;
    use jolteon_cpu::sampler::parallel_for_chunks;
    use jolteon_cpu::{oracle, postfx, realtime, RenderOutput};
    use jolteon_ir::{Camera, DenoiseMode, RenderConfig, RenderEngineKind, Scene, ToneMapper, Vec3};
    use std::cell::OnceCell;
    use std::time::Instant;

    #[cfg(target_os = "macos")]
    const MSL_SOURCE: &str = include_str!("shaders.metal");
    #[cfg(target_os = "macos")]
    const OIDN3_RT_AOV_MSL: &str = include_str!("oidn3_rt_aov.metal");
    const METAL_SR_WEIGHTS: &[u8] = include_bytes!("../weights/metal_sr_kpcn.bin");
    const METAL_RR_WEIGHTS: &[u8] = include_bytes!("../weights/metal_rr_kpcn.bin");
    const METAL_RR_BANK_BYTES: usize = 1416;
    const METAL_RR_V7_BYTES: usize = METAL_RR_BANK_BYTES * 5;
    const _: () = assert!(METAL_SR_WEIGHTS.len() == 552);
    const _: () = assert!(
        METAL_RR_WEIGHTS.len() == METAL_RR_BANK_BYTES || METAL_RR_WEIGHTS.len() == METAL_RR_V7_BYTES
    );
    const SHARC_SLOTS: usize = 65536;

    /// Promote a legacy 1,416 B v6 `KPCNWeights` bank into an exact-equivalent 7,080 B v7 5-bank table.
    fn expand_v6_rr_weights_to_v7(v6: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; METAL_RR_V7_BYTES];
        // Bank 0 (diffuse step=1): copy v6 bank and zero outputs 9..11 (W2 rows 9..12, B2[9..12])
        out[..METAL_RR_BANK_BYTES].copy_from_slice(v6);
        out[1248..1392].fill(0);
        out[1410..1416].fill(0);
        // Banks 1 & 2 (diffuse step=2, 4): exact v6 3x3 Gaussian logits in B2[0..9]
        const F16_LN_0625: u16 = 0xC18C;
        const F16_LN_125: u16 = 0xC029;
        const F16_LN_25: u16 = 0xBD8C;
        const GAUSS_B2: [u16; 9] = [
            F16_LN_0625, F16_LN_125, F16_LN_0625,
            F16_LN_125,  F16_LN_25,  F16_LN_125,
            F16_LN_0625, F16_LN_125, F16_LN_0625,
        ];
        for bank in [1usize, 2usize] {
            let base = bank * METAL_RR_BANK_BYTES + 1392;
            for (i, bits) in GAUSS_B2.iter().enumerate() {
                let le = bits.to_le_bytes();
                out[base + i * 2] = le[0];
                out[base + i * 2 + 1] = le[1];
            }
        }
        // Banks 3 & 4 (specular step=1, 2): exact v6 center=1.0, neighbors=0.5 logits in B2[0..9]
        const F16_LN_50: u16 = 0xB98C;
        const SPEC_B2: [u16; 9] = [
            F16_LN_50, F16_LN_50, F16_LN_50,
            F16_LN_50, 0x0000,    F16_LN_50,
            F16_LN_50, F16_LN_50, F16_LN_50,
        ];
        for bank in [3usize, 4usize] {
            let base = bank * METAL_RR_BANK_BYTES + 1392;
            for (i, bits) in SPEC_B2.iter().enumerate() {
                let le = bits.to_le_bytes();
                out[base + i * 2] = le[0];
                out[base + i * 2 + 1] = le[1];
            }
        }
        out
    }

    /// Native compute device with ray queries, `MetalSR` v6 (552 B), and `MetalRR` v7 (7,080 B 5-bank KPCN + SHaRC) pipelines.
    /// Compute pipelines are compiled lazily on first use so cold single-mode renders skip unused kernels.
    pub struct GpuContext {
        device: Device,
        queue: CommandQueue,
        lib: Library,
        pso_realtime: OnceCell<ComputePipeline>,
        pso_shadow_denoise: OnceCell<ComputePipeline>,
        pso_pathtrace: OnceCell<ComputePipeline>,
        pso_tonemap_cas: OnceCell<ComputePipeline>,
        pso_sr_analysis: OnceCell<ComputePipeline>,
        pso_sr_resolve: OnceCell<ComputePipeline>,
        pso_copy_prev_nd: OnceCell<ComputePipeline>,
        pso_tonemap_cas_sr: OnceCell<ComputePipeline>,
        pso_rr_sharc_pre: OnceCell<ComputePipeline>,
        pso_rr_kpcn_diffuse: OnceCell<ComputePipeline>,
        pso_rr_spec_filter: OnceCell<ComputePipeline>,
        pso_rr_remod: OnceCell<ComputePipeline>,
        #[cfg(target_os = "macos")]
        pso_realtime_oidn3: OnceCell<ComputePipeline>,
        #[cfg(target_os = "macos")]
        pso_tonemap_cas_f4: OnceCell<ComputePipeline>,
        #[cfg(target_os = "macos")]
        oidn3_pipes: OnceCell<crate::oidn3_metal::Oidn3MetalPipelines>,
        #[cfg(target_os = "macos")]
        oidn3_spatial_weights: OnceCell<crate::oidn3_metal::Oidn3MetalWeights>,
        #[cfg(target_os = "macos")]
        oidn3_temporal_weights: OnceCell<crate::oidn3_metal::Oidn3MetalWeights>,
        #[cfg(target_os = "macos")]
        oidn3_spatial_ws: std::cell::RefCell<Option<crate::oidn3_metal::Oidn3MetalWorkspace>>,
        sr_weights: Buffer,
        rr_weights: Buffer,
        filmic_lut: Buffer,
        device_name: String,
    }

    pub const BACKEND_NAME: &str = if cfg!(target_os = "macos") { "metal" } else { "vulkan" };

    impl GpuContext {
        pub fn new() -> Result<Self, String> {
            let sr_env = std::env::var("JOLTEON_SR_WEIGHTS")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|p| std::fs::read(&p).map_err(|e| format!("read JOLTEON_SR_WEIGHTS '{p}': {e}")))
                .transpose()?;
            let rr_env = std::env::var("JOLTEON_RR_WEIGHTS")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|p| std::fs::read(&p).map_err(|e| format!("read JOLTEON_RR_WEIGHTS '{p}': {e}")))
                .transpose()?;
            Self::new_with_weights(sr_env.as_deref(), rr_env.as_deref())
        }

        pub fn new_with_weights(
            sr_override: Option<&[u8]>,
            rr_override: Option<&[u8]>,
        ) -> Result<Self, String> {
            let sr_bytes = match sr_override {
                Some(b) => {
                    if b.len() != METAL_SR_WEIGHTS.len() {
                        return Err(format!(
                            "MetalSR weights must be {} bytes, got {} bytes",
                            METAL_SR_WEIGHTS.len(),
                            b.len()
                        ));
                    }
                    b
                }
                None => METAL_SR_WEIGHTS,
            };
            let rr_raw = rr_override.unwrap_or(METAL_RR_WEIGHTS);
            let rr_expanded: Vec<u8>;
            let rr_bytes: &[u8] = match rr_raw.len() {
                METAL_RR_V7_BYTES => rr_raw,
                METAL_RR_BANK_BYTES => {
                    rr_expanded = expand_v6_rr_weights_to_v7(rr_raw);
                    &rr_expanded
                }
                other => {
                    return Err(format!(
                        "MetalRR weights must be {} bytes (v7) or {} bytes (v6), got {} bytes",
                        METAL_RR_V7_BYTES, METAL_RR_BANK_BYTES, other
                    ));
                }
            };
            let device = Device::system_default()?;
            let device_name = device.name();
            let queue = device.new_command_queue()?;
            #[cfg(target_os = "macos")]
            let lib = {
                if !device.supports_raytracing() {
                    return Err(format!("Metal device '{}' does not support Metal 3 hardware ray tracing", device.name()));
                }
                let source = crate::shader_preamble::generate() + MSL_SOURCE + OIDN3_RT_AOV_MSL;
                device.new_library_with_source(&source)?
            };
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            let lib = Library;
            let sr_weights = device.new_buffer_from_slice(sr_bytes)?;
            let rr_weights = device.new_buffer_from_slice(rr_bytes)?;
            let filmic_lut = device.new_buffer_from_slice(&postfx::FILMIC_LUT.map(u32::from))?;
            Ok(Self {
                device,
                queue,
                lib,
                pso_realtime: OnceCell::new(),
                pso_shadow_denoise: OnceCell::new(),
                pso_pathtrace: OnceCell::new(),
                pso_tonemap_cas: OnceCell::new(),
                pso_sr_analysis: OnceCell::new(),
                pso_sr_resolve: OnceCell::new(),
                pso_copy_prev_nd: OnceCell::new(),
                pso_tonemap_cas_sr: OnceCell::new(),
                pso_rr_sharc_pre: OnceCell::new(),
                pso_rr_kpcn_diffuse: OnceCell::new(),
                pso_rr_spec_filter: OnceCell::new(),
                pso_rr_remod: OnceCell::new(),
                #[cfg(target_os = "macos")]
                pso_realtime_oidn3: OnceCell::new(),
                #[cfg(target_os = "macos")]
                pso_tonemap_cas_f4: OnceCell::new(),
                #[cfg(target_os = "macos")]
                oidn3_pipes: OnceCell::new(),
                #[cfg(target_os = "macos")]
                oidn3_spatial_weights: OnceCell::new(),
                #[cfg(target_os = "macos")]
                oidn3_temporal_weights: OnceCell::new(),
                #[cfg(target_os = "macos")]
                oidn3_spatial_ws: std::cell::RefCell::new(None),
                sr_weights,
                rr_weights,
                filmic_lut,
                device_name,
            })
        }

        fn pso_for<'a>(
            &'a self,
            slot: &'a OnceCell<ComputePipeline>,
            name: &'static str,
        ) -> Result<&'a ComputePipeline, String> {
            if let Some(p) = slot.get() {
                return Ok(p);
            }
            let built = self.device.new_compute_pipeline(&self.lib, name)?;
            Ok(slot.get_or_init(|| built))
        }

        fn pso_realtime(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_realtime, "kernel_realtime") }
        fn pso_shadow_denoise(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_shadow_denoise, "kernel_shadow_denoise") }
        fn pso_pathtrace(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_pathtrace, "kernel_pathtrace") }
        fn pso_tonemap_cas(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_tonemap_cas, "kernel_tonemap_cas") }
        fn pso_sr_analysis(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_sr_analysis, "kernel_sr_analysis") }
        fn pso_sr_resolve(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_sr_resolve, "kernel_sr_resolve") }
        fn pso_copy_prev_nd(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_copy_prev_nd, "kernel_copy_prev_nd") }
        fn pso_tonemap_cas_sr(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_tonemap_cas_sr, "kernel_tonemap_cas_sr") }
        fn pso_rr_sharc_pre(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_sharc_pre, "kernel_rr_sharc_pre") }
        fn pso_rr_kpcn_diffuse(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_kpcn_diffuse, "kernel_rr_kpcn_diffuse") }
        fn pso_rr_spec_filter(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_spec_filter, "kernel_rr_spec_filter") }
        fn pso_rr_remod(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_remod, "kernel_rr_remod") }

        #[cfg(target_os = "macos")]
        fn pso_realtime_oidn3(&self) -> Result<&ComputePipeline, String> {
            self.pso_for(&self.pso_realtime_oidn3, "kernel_realtime_oidn3")
        }

        #[cfg(target_os = "macos")]
        fn pso_tonemap_cas_f4(&self) -> Result<&ComputePipeline, String> {
            self.pso_for(&self.pso_tonemap_cas_f4, "kernel_tonemap_cas_f4")
        }

        #[cfg(target_os = "macos")]
        fn oidn3_pipes(&self) -> Result<&crate::oidn3_metal::Oidn3MetalPipelines, String> {
            if let Some(p) = self.oidn3_pipes.get() {
                return Ok(p);
            }
            let built = crate::oidn3_metal::Oidn3MetalPipelines::compile(&self.device)?;
            Ok(self.oidn3_pipes.get_or_init(|| built))
        }

        #[cfg(target_os = "macos")]
        fn oidn3_spatial_weights(&self) -> Result<&crate::oidn3_metal::Oidn3MetalWeights, String> {
            if let Some(w) = self.oidn3_spatial_weights.get() {
                return Ok(w);
            }
            let path = jolteon_cpu::oidn3::resolve_weights_path(jolteon_cpu::oidn3::Oidn3ModelKind::Spatial)?;
            let parsed = jolteon_cpu::oidn3::Oidn3Weights::from_file(&path).map_err(|e| format!("{e}"))?;
            let uploaded = crate::oidn3_metal::Oidn3MetalWeights::upload(&self.device, &self.queue, &parsed)?;
            Ok(self.oidn3_spatial_weights.get_or_init(|| uploaded))
        }

        #[cfg(target_os = "macos")]
        fn oidn3_temporal_weights(&self) -> Result<&crate::oidn3_metal::Oidn3MetalWeights, String> {
            if let Some(w) = self.oidn3_temporal_weights.get() {
                return Ok(w);
            }
            let path = jolteon_cpu::oidn3::resolve_weights_path(jolteon_cpu::oidn3::Oidn3ModelKind::Temporal)?;
            let parsed = jolteon_cpu::oidn3::Oidn3Weights::from_file(&path).map_err(|e| format!("{e}"))?;
            let uploaded = crate::oidn3_metal::Oidn3MetalWeights::upload(&self.device, &self.queue, &parsed)?;
            Ok(self.oidn3_temporal_weights.get_or_init(|| uploaded))
        }

        #[cfg(target_os = "macos")]
        fn run_oidn3_spatial_pixel_out<'a>(
            &'a self,
            pixel_out_buf: &'a Buffer,
            width: usize,
            height: usize,
            preamble: &[crate::metal_ffi::MetalDispatch<'a>],
        ) -> Result<(), String> {
            if width == 0 || height == 0 {
                return Ok(());
            }
            let pipes = self.oidn3_pipes()?;
            let weights = self.oidn3_spatial_weights()?;
            let mut slot = self.oidn3_spatial_ws.borrow_mut();
            let needs_init = match slot.as_ref() {
                Some(ws) => !ws.matches(width, height, width, height, false),
                None => true,
            };
            if needs_init {
                *slot = Some(crate::oidn3_metal::Oidn3MetalWorkspace::new(
                    &self.device,
                    &self.queue,
                    width,
                    height,
                    width,
                    height,
                    false,
                )?);
            }
            let ws = slot.as_mut().expect("just initialized");
            crate::oidn3_metal::execute_spatial_pixel_out_with_ws(
                &self.queue,
                pipes,
                weights,
                ws,
                pixel_out_buf,
                None,
                preamble,
            )
        }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        /// Pre-warm the exact compute pipelines needed for `cfg` (safe to call on the background
        /// startup thread while scene loading runs on the main thread).
        pub fn warm_pipelines(&self, cfg: &RenderConfig) {
            match cfg.engine {
                RenderEngineKind::Path => {
                    let _ = self.pso_pathtrace();
                    if cfg.denoise.is_oidn3() {
                        #[cfg(target_os = "macos")]
                        {
                            let _ = self.oidn3_pipes();
                            let _ = self.oidn3_spatial_weights();
                        }
                    } else if cfg.denoise != DenoiseMode::Off {
                        let _ = self.pso_rr_sharc_pre();
                        let _ = self.pso_rr_kpcn_diffuse();
                        let _ = self.pso_rr_spec_filter();
                        let _ = self.pso_rr_remod();
                    }
                }
                RenderEngineKind::Realtime => {
                    if cfg.denoise == DenoiseMode::Oidn3Temporal {
                        #[cfg(target_os = "macos")]
                        {
                            let _ = self.pso_realtime_oidn3();
                            let _ = self.pso_tonemap_cas_f4();
                            let _ = self.oidn3_pipes();
                            let _ = self.oidn3_temporal_weights();
                        }
                        return;
                    }
                    let _ = self.pso_realtime();
                    if cfg.denoise == DenoiseMode::Oidn3 {
                        #[cfg(target_os = "macos")]
                        {
                            let _ = self.oidn3_pipes();
                            let _ = self.oidn3_spatial_weights();
                        }
                    } else if cfg.denoise != DenoiseMode::Off {
                        let _ = self.pso_shadow_denoise();
                    }
                    let scale = cfg.rt_render_scale.clamp(0.5, 1.0);
                    let rw = scaled_extent(cfg.width, scale);
                    let rh = scaled_extent(cfg.height, scale);
                    if rw != cfg.width || rh != cfg.height {
                        let _ = self.pso_sr_analysis();
                        let _ = self.pso_sr_resolve();
                        let _ = self.pso_copy_prev_nd();
                        let _ = self.pso_tonemap_cas_sr();
                    }
                }
                RenderEngineKind::Fast => {
                    let _ = self.pso_realtime();
                    if cfg.denoise.is_oidn3() {
                        #[cfg(target_os = "macos")]
                        {
                            let _ = self.oidn3_pipes();
                            let _ = self.oidn3_spatial_weights();
                        }
                    } else if cfg.denoise != DenoiseMode::Off {
                        let _ = self.pso_shadow_denoise();
                    }
                }
            }
        }
    }

    /// Scene geometry (2-level BLAS/TLAS + compact indexed vertices/instances), materials,
    /// mipmapped RGBA8 textures, power-CDF lights, and environment buffers.
    /// Reused across turntable / interactive camera frames with 0 ms re-upload.
    pub struct GpuUploadedScene {
        pub accel: AccelerationStructure,
        pub verts: Buffer,
        pub tri_indices: Buffer,
        pub tri_mats: Buffer,
        pub instances: Buffer,
        pub materials: Buffer,
        pub shader_ops: Buffer,
        pub tex_descs: Buffer,
        pub tex_pixels: Buffer,
        pub lights: Buffer,
        pub env_header: Buffer,
        pub env_pixels: Buffer,
        pub env_row_cdf: Buffer,
        pub env_cond_cdf: Buffer,
        pub root_node: u32,
        pub num_lights: u32,
        pub has_transmissive: bool,
        pub has_alpha_mask: bool,
        pub has_area_lights: bool,
    }

    impl GpuUploadedScene {
        /// Upload geometry via 2-level BLAS/TLAS instancing and compact indexed vertex attributes
        /// directly from `Scene` without building a CPU `SceneBvh`.
        pub fn upload_scene(
            ctx: &GpuContext,
            scene: &Scene,
            env: &BakedEnv,
            include_hulls: bool,
            lod_level: u8,
        ) -> Result<Self, String> {
            let plan = plan_instanced_scene(scene, include_hulls, lod_level);
            if plan.total_tris == 0 || plan.total_verts == 0 || plan.tlas_instances.is_empty() {
                return Err("GPU HW-BVH: empty scene geometry".into());
            }

            #[cfg(target_os = "macos")]
            {
                // Zero-copy Apple Silicon Unified Memory path: pack unique local-space vertices
                // and indices directly into shared MTLBuffers and build unique BLASes + 1 TLAS
                // while overlapping zero-copy texture + material/light/env upload on CPU.
                let mut verts = ctx
                    .device
                    .new_buffer_empty(plan.total_verts * std::mem::size_of::<GpuVertex>())?;
                let mut tri_indices = ctx
                    .device
                    .new_buffer_empty(plan.total_tris * 3 * std::mem::size_of::<u32>())?;
                let mut tri_mats = ctx
                    .device
                    .new_buffer_empty(plan.total_tris * std::mem::size_of::<u32>())?;
                pack_unique_meshes_into(
                    scene,
                    &plan,
                    verts.as_mut_slice::<GpuVertex>(plan.total_verts),
                    tri_indices.as_mut_slice::<u32>(plan.total_tris * 3),
                    tri_mats.as_mut_slice::<u32>(plan.total_tris),
                );
                let (accel, rest) = ctx.device.build_instanced_acceleration_structure_with_overlap(
                    &ctx.queue,
                    &verts,
                    &tri_indices,
                    &plan.meshes,
                    &plan.tlas_instances,
                    || {
                        let instances = ctx.device.new_buffer_from_slice(&plan.gpu_instances)?;
                        let tex_plan = plan_texture_heap(scene);
                        let mut tex_pixels = ctx.device.new_buffer_empty(tex_plan.total_bytes)?;
                        pack_textures_into(
                            scene,
                            &tex_plan,
                            tex_pixels.as_mut_slice::<u8>(tex_plan.total_bytes),
                        );
                        let tex_descs = ctx.device.new_buffer_from_slice(&tex_plan.descs)?;
                        let meta = pack_scene_metadata_only(
                            scene,
                            env,
                            plan.has_transmissive,
                            plan.has_alpha_mask,
                        );
                        let materials = ctx.device.new_buffer_from_slice(&meta.materials)?;
                        let shader_ops = ctx.device.new_buffer_from_slice(&meta.shader_ops)?;
                        let lights = ctx.device.new_buffer_from_slice(&meta.lights)?;
                        let env_header = ctx.device.new_buffer_from_slice(&[meta.env_header])?;
                        let env_pixels = ctx.device.new_buffer_from_slice(&meta.env_pixels)?;
                        let env_row_cdf = ctx.device.new_buffer_from_slice(&meta.env_row_cdf)?;
                        let env_cond_cdf = ctx.device.new_buffer_from_slice(&meta.env_cond_cdf)?;
                        Ok((
                            instances,
                            materials,
                            shader_ops,
                            tex_descs,
                            tex_pixels,
                            lights,
                            env_header,
                            env_pixels,
                            env_row_cdf,
                            env_cond_cdf,
                            meta.has_transmissive,
                            meta.has_alpha_mask,
                            meta.has_area_lights,
                        ))
                    },
                )?;
                let (
                    instances,
                    materials,
                    shader_ops,
                    tex_descs,
                    tex_pixels,
                    lights,
                    env_header,
                    env_pixels,
                    env_row_cdf,
                    env_cond_cdf,
                    has_transmissive,
                    has_alpha_mask,
                    has_area_lights,
                ) = rest;
                Ok(Self {
                    accel,
                    verts,
                    tri_indices,
                    tri_mats,
                    instances,
                    materials,
                    shader_ops,
                    tex_descs,
                    tex_pixels,
                    lights,
                    env_header,
                    env_pixels,
                    env_row_cdf,
                    env_cond_cdf,
                    root_node: 0,
                    num_lights: scene.lights.len() as u32,
                    has_transmissive,
                    has_alpha_mask,
                    has_area_lights,
                })
            }

            #[cfg(not(target_os = "macos"))]
            {
                let mut v_vec = vec![GpuVertex::default(); plan.total_verts];
                let mut i_vec = vec![0u32; plan.total_tris * 3];
                let mut m_vec = vec![0u32; plan.total_tris];
                pack_unique_meshes_into(scene, &plan, &mut v_vec, &mut i_vec, &mut m_vec);
                let accel = ctx.device.build_instanced_acceleration_structure(
                    &ctx.queue,
                    &v_vec,
                    &i_vec,
                    &plan.meshes,
                    &plan.tlas_instances,
                )?;
                let verts = ctx.device.new_buffer_from_slice(&v_vec)?;
                let tri_indices = ctx.device.new_buffer_from_slice(&i_vec)?;
                let tri_mats = ctx.device.new_buffer_from_slice(&m_vec)?;
                let instances = ctx.device.new_buffer_from_slice(&plan.gpu_instances)?;
                let packed = pack_scene_non_geometry_only(
                    scene,
                    env,
                    plan.has_transmissive,
                    plan.has_alpha_mask,
                );
                Self::upload_non_geometry(
                    ctx,
                    scene,
                    accel,
                    verts,
                    tri_indices,
                    tri_mats,
                    instances,
                    packed,
                )
            }
        }

        pub fn upload(
            ctx: &GpuContext,
            scene: &Scene,
            _bvh: &SceneBvh,
            env: &BakedEnv,
        ) -> Result<Self, String> {
            Self::upload_scene(ctx, scene, env, false, 0)
        }

        #[cfg(not(target_os = "macos"))]
        #[allow(clippy::too_many_arguments)]
        fn upload_non_geometry(
            ctx: &GpuContext,
            scene: &Scene,
            accel: AccelerationStructure,
            verts: Buffer,
            tri_indices: Buffer,
            tri_mats: Buffer,
            instances: Buffer,
            packed: PackedNonGeometryArrays,
        ) -> Result<Self, String> {
            let materials = ctx.device.new_buffer_from_slice(&packed.materials)?;
            let tex_descs = ctx.device.new_buffer_from_slice(&packed.tex_descs)?;
            let tex_pixels = ctx.device.new_buffer_from_slice(&packed.tex_pixels)?;
            let lights = ctx.device.new_buffer_from_slice(&packed.lights)?;
            let env_header = ctx.device.new_buffer_from_slice(&[packed.env_header])?;
            let env_pixels = ctx.device.new_buffer_from_slice(&packed.env_pixels)?;
            let env_row_cdf = ctx.device.new_buffer_from_slice(&packed.env_row_cdf)?;
            let env_cond_cdf = ctx.device.new_buffer_from_slice(&packed.env_cond_cdf)?;
            Ok(Self {
                accel,
                verts,
                tri_indices,
                tri_mats,
                instances,
                materials,
                shader_ops: ctx.device.new_buffer_from_slice(&packed.shader_ops)?,
                tex_descs,
                tex_pixels,
                lights,
                env_header,
                env_pixels,
                env_row_cdf,
                env_cond_cdf,
                root_node: 0,
                num_lights: scene.lights.len() as u32,
                has_transmissive: packed.has_transmissive,
                has_alpha_mask: packed.has_alpha_mask,
                has_area_lights: packed.has_area_lights,
            })
        }
    }

    /// Lazily allocated Metal AOV + recurrent workspace buffers for `DenoiseMode::Oidn3Temporal`.
    #[cfg(target_os = "macos")]
    struct Oidn3TemporalGpuBuffers {
        dalb_buf: Buffer,
        salb_buf: Buffer,
        nrm_rgh_buf: Buffer,
        depth_buf: Buffer,
        mv3_buf: Buffer,
        out_f4_buf: Buffer,
        ws: crate::oidn3_metal::Oidn3MetalWorkspace,
    }

    #[cfg(target_os = "macos")]
    impl Oidn3TemporalGpuBuffers {
        fn new(ctx: &GpuContext, rw: u32, rh: u32, ow: u32, oh: u32) -> Result<Self, String> {
            let n = pixel_count(rw, rh)?;
            let n_out = pixel_count(ow, oh)?;
            Ok(Self {
                dalb_buf: ctx.device.new_private_buffer_empty(n * 16)?,
                salb_buf: ctx.device.new_private_buffer_empty(n * 16)?,
                nrm_rgh_buf: ctx.device.new_private_buffer_empty(n * 16)?,
                depth_buf: ctx.device.new_private_buffer_empty(n * 4)?,
                mv3_buf: ctx.device.new_private_buffer_empty(n * 16)?,
                out_f4_buf: ctx.device.new_buffer_empty(n_out * 16)?,
                ws: crate::oidn3_metal::Oidn3MetalWorkspace::new(
                    &ctx.device,
                    &ctx.queue,
                    rw as usize,
                    rh as usize,
                    ow as usize,
                    oh as usize,
                    true,
                )?,
            })
        }
    }

    /// Reusable per-resolution Unified Memory ping-pong buffers for zero-alloc GPU real-time + `MetalSR` v6 frames.
    pub struct GpuRealtimeSession {
        out_buf: Buffer,
        history_buf: Buffer,
        mv_buf: Buffer,
        prev_nd_buf: Buffer,
        shadow_vis_a: Buffer,
        shadow_vis_b: Buffer,
        direct_unocc: Buffer,
        sd_np1: Buffer,
        sd_np2: Buffer,
        sr_ctrl0: Buffer,
        sr_ctrl1: Buffer,
        sr_ycc_m1: Buffer,
        sr_ycc_sig: Buffer,
        sr_hist_a: Buffer,
        sr_hist_b: Buffer,
        fp_buf: Buffer,
        np_buf: Buffer,
        pp_buf: Buffer,
        rgba8_buf: Buffer,
        #[cfg(target_os = "macos")]
        oidn3_temporal: Option<Oidn3TemporalGpuBuffers>,
        render_w: u32,
        render_h: u32,
        out_w: u32,
        out_h: u32,
        frame_idx: u32,
        ping_pong: bool,
        prev_cam: Option<Camera>,
    }

    fn pixel_count(width: u32, height: u32) -> Result<usize, String> {
        let count = width.checked_mul(height).filter(|&n| n > 0)
            .ok_or("GPU image dimensions must fit a nonempty 32-bit pixel grid")? as usize;
        if count > isize::MAX as usize / std::mem::size_of::<GpuPixelOut>() {
            return Err("GPU image buffers exceed the address space".into());
        }
        Ok(count)
    }

    fn scaled_extent(full: u32, scale: f32) -> u32 {
        if scale >= 1.0 { return full; }
        let rounded = (full as f32 * scale).round() as u32;
        (rounded.saturating_add(1) & !1).max(32).min(full)
    }

    impl GpuRealtimeSession {
        pub fn new(ctx: &GpuContext, render_w: u32, render_h: u32, _num_lights: usize) -> Result<Self, String> {
            Self::new_with_out(ctx, render_w, render_h, render_w, render_h)
        }

        fn new_with_out(ctx: &GpuContext, render_w: u32, render_h: u32, out_w: u32, out_h: u32) -> Result<Self, String> {
            let n = pixel_count(render_w, render_h)?;
            let n_out = pixel_count(out_w, out_h)?;
            let out_buf = ctx.device.new_readback_buffer(n * std::mem::size_of::<GpuPixelOut>())?;
            let history_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
            let mv_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 2]>())?;
            let prev_nd_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
            let shadow_vis_a = ctx.device.new_buffer_empty(n * 8)?; // half4
            let shadow_vis_b = ctx.device.new_buffer_empty(n * 8)?; // half4
            let direct_unocc = ctx.device.new_buffer_empty(n * 8)?; // half4
            let sd_np1 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                dims: [render_w, render_h, 1, 0],
                jit_flags: [0.0; 4],
            }])?;
            let sd_np2 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                dims: [render_w, render_h, 2, 1],
                jit_flags: [0.0; 4],
            }])?;
            let sr_ctrl0 = ctx.device.new_buffer_empty(n * 8)?;    // half4
            let sr_ctrl1 = ctx.device.new_buffer_empty(n * 8)?;    // half4
            let sr_ycc_m1 = ctx.device.new_buffer_empty(n * 8)?;   // half4
            let sr_ycc_sig = ctx.device.new_buffer_empty(n * 8)?;  // half4
            let sr_hist_a = ctx.device.new_buffer_empty(n_out * 8)?; // half4
            let sr_hist_b = ctx.device.new_buffer_empty(n_out * 8)?; // half4
            let fp_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuFrameParams>())?;
            let np_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuNeuralParams>())?;
            let pp_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuPostParams>())?;
            let rgba8_buf = ctx.device.new_readback_buffer(n_out * 4)?;
            Ok(Self {
                out_buf,
                history_buf,
                mv_buf,
                prev_nd_buf,
                shadow_vis_a,
                shadow_vis_b,
                direct_unocc,
                sd_np1,
                sd_np2,
                sr_ctrl0,
                sr_ctrl1,
                sr_ycc_m1,
                sr_ycc_sig,
                sr_hist_a,
                sr_hist_b,
                fp_buf,
                np_buf,
                pp_buf,
                rgba8_buf,
                #[cfg(target_os = "macos")]
                oidn3_temporal: None,
                render_w,
                render_h,
                out_w,
                out_h,
                frame_idx: 0,
                ping_pong: false,
                prev_cam: None,
            })
        }

        fn ensure_size(&mut self, ctx: &GpuContext, rw: u32, rh: u32, ow: u32, oh: u32) -> Result<(), String> {
            if self.render_w == rw && self.render_h == rh && self.out_w == ow && self.out_h == oh {
                return Ok(());
            }
            *self = Self::new_with_out(ctx, rw, rh, ow, oh)?;
            Ok(())
        }

        #[cfg(target_os = "macos")]
        fn ensure_oidn3_temporal(
            &mut self,
            ctx: &GpuContext,
            rw: u32,
            rh: u32,
            ow: u32,
            oh: u32,
        ) -> Result<(), String> {
            let needs_init = match &self.oidn3_temporal {
                Some(b) => !b.ws.matches(rw as usize, rh as usize, ow as usize, oh as usize, true),
                None => true,
            };
            if needs_init {
                self.oidn3_temporal = Some(Oidn3TemporalGpuBuffers::new(ctx, rw, rh, ow, oh)?);
            }
            Ok(())
        }
    }

    fn tonemap_to_u32(t: ToneMapper) -> f32 {
        match t {
            ToneMapper::Agx => 0.0,
            ToneMapper::AgxPunchy => 1.0,
            ToneMapper::AgxHighContrast => 2.0,
            ToneMapper::PbrNeutral => 3.0,
            ToneMapper::AcesFitted => 4.0,
            ToneMapper::Standard => 5.0,
            ToneMapper::Filmic => 6.0,
        }
    }

    fn unpack_gpu_pixels(raw: &[GpuPixelOut], buf: &mut RenderBuffers, width: u32, height: u32, num_lights: usize) {
        let w = width as usize;
        let h = height as usize;
        let n = w * h;
        if buf.width != width || buf.height != height || buf.beauty.len() != n {
            *buf = RenderBuffers::new(width, height, num_lights);
        }

        let beauty_ptr = buf.beauty.as_mut_ptr() as usize;
        let alpha_ptr = buf.alpha.as_mut_ptr() as usize;
        let albedo_ptr = buf.albedo.as_mut_ptr() as usize;
        let rough_ptr = buf.roughness.as_mut_ptr() as usize;
        let normal_ptr = buf.normal.as_mut_ptr() as usize;
        let depth_ptr = buf.depth.as_mut_ptr() as usize;
        let var_ptr = buf.variance.as_mut_ptr() as usize;
        let oid_ptr = buf.obj_id.as_mut_ptr() as usize;
        let bypass_ptr = buf.bypass_denoise.as_mut_ptr() as usize;

        let mut row_stats: Vec<(u64, u64, usize)> = vec![(0, 0, 0); h];
        let stats_ptr = row_stats.as_mut_ptr() as usize;
        let mut vars: Vec<f32> = vec![0.0; (n + 3) / 4];
        let vars_ptr = vars.as_mut_ptr() as usize;

        parallel_for_chunks(h, |y| {
            let row_off = y * w;
            let mut sh_hits = 0u64;
            let mut sh_tests = 0u64;
            let mut conv_cnt = 0usize;

            // SAFETY: Each row `y` accesses disjoint pixel ranges `[y*w .. (y+1)*w)`, `row_stats[y]`,
            // and disjoint `vars[i / 4]` indices (`i & 3 == 0` maps uniquely across all rows).
            unsafe {
                let beauty = std::slice::from_raw_parts_mut((beauty_ptr as *mut Vec3).add(row_off), w);
                let alpha = std::slice::from_raw_parts_mut((alpha_ptr as *mut f32).add(row_off), w);
                let albedo = std::slice::from_raw_parts_mut((albedo_ptr as *mut Vec3).add(row_off), w);
                let rough = std::slice::from_raw_parts_mut((rough_ptr as *mut f32).add(row_off), w);
                let normal = std::slice::from_raw_parts_mut((normal_ptr as *mut Vec3).add(row_off), w);
                let depth = std::slice::from_raw_parts_mut((depth_ptr as *mut f32).add(row_off), w);
                let variance = std::slice::from_raw_parts_mut((var_ptr as *mut f32).add(row_off), w);
                let obj_id = std::slice::from_raw_parts_mut((oid_ptr as *mut u32).add(row_off), w);
                let bypass = std::slice::from_raw_parts_mut((bypass_ptr as *mut bool).add(row_off), w);

                for x in 0..w {
                    let i = row_off + x;
                    let p = &raw[i];
                    beauty[x] = Vec3::new(p.beauty_alpha[0], p.beauty_alpha[1], p.beauty_alpha[2]);
                    alpha[x] = p.beauty_alpha[3];
                    albedo[x] = Vec3::new(p.albedo_rough[0], p.albedo_rough[1], p.albedo_rough[2]);
                    rough[x] = p.albedo_rough[3];
                    normal[x] = Vec3::new(p.normal_depth[0], p.normal_depth[1], p.normal_depth[2]);
                    let d = if p.normal_depth[3] >= 1e20 { f32::INFINITY } else { p.normal_depth[3] };
                    depth[x] = d;
                    variance[x] = p.meta[0];
                    obj_id[x] = p.meta[1].to_bits();
                    bypass[x] = p.meta[2].to_bits() != 0;

                    if d.is_finite() {
                        sh_tests += 1;
                        if p.meta[3] > 0.25 {
                            sh_hits += 1;
                        }
                    }
                    if i & 3 == 0 {
                        let sd = p.meta[0].max(0.0).sqrt();
                        *(vars_ptr as *mut f32).add(i >> 2) = sd;
                        if sd < 0.03 {
                            conv_cnt += 1;
                        }
                    }
                }
                *(stats_ptr as *mut (u64, u64, usize)).add(y) = (sh_hits, sh_tests, conv_cnt);
            }
        });

        let mut sh_hits = 0u64;
        let mut sh_tests = 0u64;
        let mut conv_cnt = 0usize;
        for (h_cnt, t_cnt, c_cnt) in row_stats {
            sh_hits += h_cnt;
            sh_tests += t_cnt;
            conv_cnt += c_cnt;
        }
        buf.shadow_hits = sh_hits;
        buf.shadow_tests = sh_tests;
        if !vars.is_empty() {
            let p95_idx = ((vars.len() - 1) as f32 * 0.95) as usize;
            let (_, &mut p95, _) = vars.select_nth_unstable_by(p95_idx, |a, b| a.total_cmp(b));
            buf.noise_p95 = p95;
            buf.converged_pct = 100.0 * conv_cnt as f32 / vars.len() as f32;
        }
    }

    fn cameras_match(a: &Camera, b: &Camera) -> bool {
        (a.pos - b.pos).len_sq() < 1e-8
            && (a.target - b.target).len_sq() < 1e-8
            && (a.fov_y_deg - b.fov_y_deg).abs() < 1e-4
    }

    /// Render a path-traced, fast, or realtime frame on the selected native GPU.
    pub fn render_scene_gpu(
        ctx: &GpuContext,
        scene: &Scene,
        cfg: &RenderConfig,
    ) -> Result<RenderOutput, String> {
        let pixel_count = pixel_count(cfg.width, cfg.height)?;
        let prof = std::env::var_os("JOLTEON_PROFILE").is_some();
        let t0 = Instant::now();
        let baked_env = BakedEnv::build(&scene.env);
        let t_env = t0.elapsed().as_secs_f64() * 1000.0;
        let t_up0 = Instant::now();
        let gpu_scene = GpuUploadedScene::upload_scene(
            ctx,
            scene,
            &baked_env,
            cfg.include_collision_hulls,
            cfg.lod_level,
        )?;
        let t_upload = t_up0.elapsed().as_secs_f64() * 1000.0;
        let t_kern0 = Instant::now();

        let mut gpu_rr_applied = false;
        let mut gpu_oidn3_applied = false;
        let mut gpu_sr_applied = false;
        let mut buffers = match cfg.engine {
            RenderEngineKind::Path => {
                let n = pixel_count;
                let w = cfg.width as usize;
                let h = cfg.height as usize;
                let out_buf = ctx.device.new_readback_buffer(n * std::mem::size_of::<GpuPixelOut>())?;
                let rr_diff_a = ctx.device.new_buffer_empty(n * 8)?;
                let rr_diff_b = ctx.device.new_buffer_empty(n * 8)?;
                let rr_spec_a = ctx.device.new_buffer_empty(n * 8)?;
                let rr_spec_b = ctx.device.new_buffer_empty(n * 8)?;
                let rr_diff_alb = ctx.device.new_buffer_empty(n * 8)?;
                let rr_spec_alb = ctx.device.new_buffer_empty(n * 8)?;
                let rr_wpos = ctx.device.new_buffer_empty(n * 16)?;
                let rr_emit = ctx.device.new_buffer_empty(n * 8)?;
                let mut sharc_buf = ctx.device.new_buffer_empty(SHARC_SLOTS * 8)?;
                sharc_buf.as_mut_slice::<u64>(SHARC_SLOTS).fill(0);

                let mut fp = build_frame_params(
                    &scene.camera,
                    cfg,
                    gpu_scene.root_node,
                    gpu_scene.num_lights,
                    gpu_scene.has_transmissive,
                    gpu_scene.has_alpha_mask,
                    gpu_scene.has_area_lights,
                    0,
                    (0.0, 0.0),
                    None,
                    0.0,
                    true,
                );
                if let Some(s) = scene.cycles_sampling {
                    fp.dims_spp_bounces[3] = s.max_bounces;
                    fp.path_clamp = [s.direct_clamp, s.indirect_clamp, 1.0, fp.path_clamp[3]];
                }
                let fp_buf = ctx.device.new_buffer_from_slice(&[fp])?;
                let pt_args: [Arg<'_>; 22] = [
                    Arg::Accel(&gpu_scene.accel),
                    Arg::Buffer(&gpu_scene.verts),
                    Arg::Buffer(&gpu_scene.tri_indices),
                    Arg::Buffer(&gpu_scene.tri_mats),
                    Arg::Buffer(&gpu_scene.instances),
                    Arg::Buffer(&gpu_scene.materials),
                    Arg::Buffer(&gpu_scene.tex_descs),
                    Arg::Buffer(&gpu_scene.tex_pixels),
                    Arg::Buffer(&gpu_scene.lights),
                    Arg::Buffer(&gpu_scene.env_header),
                    Arg::Buffer(&gpu_scene.env_pixels),
                    Arg::Buffer(&gpu_scene.env_row_cdf),
                    Arg::Buffer(&gpu_scene.env_cond_cdf),
                    Arg::Buffer(&fp_buf),
                    Arg::Buffer(&out_buf),
                    Arg::Buffer(&rr_diff_a),
                    Arg::Buffer(&rr_spec_a),
                    Arg::Buffer(&rr_diff_alb),
                    Arg::Buffer(&rr_spec_alb),
                    Arg::Buffer(&rr_wpos),
                    Arg::Buffer(&rr_emit),
                    Arg::Buffer(&gpu_scene.shader_ops),
                ];

                let dump_aov_dir = std::env::var("JOLTEON_DUMP_AOV")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(std::path::PathBuf::from);

                let dump_raw_aovs = |dir: &std::path::Path| -> Result<(), String> {
                    std::fs::create_dir_all(dir)
                        .map_err(|e| format!("create dump dir '{}': {e}", dir.display()))?;
                    let write_buf = |name: &str, buf: &Buffer, bytes: usize| -> Result<(), String> {
                        std::fs::write(dir.join(name), buf.as_slice::<u8>(bytes))
                            .map_err(|e| format!("write {name}: {e}"))
                    };
                    write_buf("pixel_out.f32", &out_buf, n * std::mem::size_of::<GpuPixelOut>())?;
                    write_buf("rr_diff.f16", &rr_diff_a, n * 8)?;
                    write_buf("rr_spec.f16", &rr_spec_a, n * 8)?;
                    write_buf("rr_diff_alb.f16", &rr_diff_alb, n * 8)?;
                    write_buf("rr_spec_alb.f16", &rr_spec_alb, n * 8)?;
                    write_buf("rr_wpos.f32", &rr_wpos, n * 16)?;
                    write_buf("rr_emit.f16", &rr_emit, n * 8)?;
                    let meta = format!(
                        "{{\"width\":{},\"height\":{},\"spp\":{},\"seed\":{},\"exposure_ev\":{},\"max_bounces\":{},\"denoise\":\"{:?}\"}}\n",
                        cfg.width, cfg.height, cfg.spp, cfg.seed, cfg.exposure_ev, cfg.max_bounces, cfg.denoise
                    );
                    std::fs::write(dir.join("meta.json"), meta)
                        .map_err(|e| format!("write meta.json: {e}"))?;
                    Ok(())
                };

                let pso_pt = ctx.pso_pathtrace()?;
                // Limit work per command buffer for high-sample stills. Each pixel
                // keeps its full sample sequence and the denoiser sees the complete frame.
                let rows = (500_000 / w.max(1) / cfg.spp.max(1) as usize).clamp(1, h);
                let tiled = rows < h && cfg.spp > 128;
                if tiled {
                    for y in (0..h).step_by(rows) {
                        let mut tile = fp;
                        tile.flags_seed[3] = y as u32;
                        let uniforms = ctx.device.new_buffer_from_slice(&[tile])?;
                        let mut args = pt_args;
                        args[13] = Arg::Buffer(&uniforms);
                        ctx.queue.dispatch_2d_args_sync(pso_pt, &args, w, rows.min(h - y))?;
                    }
                }
                if cfg.denoise.is_oidn3() {
                    #[cfg(target_os = "macos")]
                    {
                        if tiled || dump_aov_dir.is_some() {
                            if !tiled {
                                ctx.queue.dispatch_2d_args_sync(pso_pt, &pt_args, w, h)?;
                            }
                            if let Some(ref dir) = dump_aov_dir {
                                dump_raw_aovs(dir)?;
                            }
                            ctx.run_oidn3_spatial_pixel_out(&out_buf, w, h, &[])?;
                        } else {
                            // Chain Path Trace + OIDN 3 Spatial into ONE Metal command buffer!
                            let tg_w = 8usize.min(pso_pt.max_threads.max(1));
                            let tg_h = 8usize.min((pso_pt.max_threads / tg_w).max(1));
                            let pre = [crate::metal_ffi::MetalDispatch {
                                pso: pso_pt,
                                args: &pt_args,
                                grid: crate::metal_ffi::MTLSize { width: w, height: h, depth: 1 },
                                threadgroup: crate::metal_ffi::MTLSize { width: tg_w, height: tg_h, depth: 1 },
                                by_threadgroups: false,
                            }];
                            ctx.run_oidn3_spatial_pixel_out(&out_buf, w, h, &pre)?;
                        }
                        gpu_oidn3_applied = true;
                        if let Some(ref dir) = dump_aov_dir {
                            std::fs::write(
                                dir.join("gpu_denoised_pixel_out.f32"),
                                out_buf.as_slice::<u8>(n * std::mem::size_of::<GpuPixelOut>()),
                            )
                            .map_err(|e| format!("write gpu_denoised_pixel_out.f32: {e}"))?;
                        }
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        if !tiled {
                            ctx.queue.dispatch_2d_args_sync(pso_pt, &pt_args, w, h)?;
                        }
                        if let Some(ref dir) = dump_aov_dir {
                            dump_raw_aovs(dir)?;
                        }
                    }
                } else if cfg.denoise != DenoiseMode::Off {
                    let pso_rr_sharc_pre = ctx.pso_rr_sharc_pre()?;
                    let pso_rr_kpcn_diffuse = ctx.pso_rr_kpcn_diffuse()?;
                    let pso_rr_spec_filter = ctx.pso_rr_spec_filter()?;
                    let pso_rr_remod = ctx.pso_rr_remod()?;
                    // Run Path Trace + full 7-pass MetalRR v6 (SHaRC + 1,416 B KPCN 1->2->4 + Specular 1->2 + Remod)
                    let np1 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                        dims: [cfg.width, cfg.height, cfg.width, cfg.height],
                        jit_flags: [0.0, 0.0, 1.0, 1.0], // reset=1 for single-still-frame (avoids concurrent SHaRC race)
                    }])?;
                    let np2 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                        dims: [cfg.width, cfg.height, cfg.width, cfg.height],
                        jit_flags: [0.0, 0.0, 0.0, 2.0],
                    }])?;
                    let np4 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                        dims: [cfg.width, cfg.height, cfg.width, cfg.height],
                        jit_flags: [0.0, 0.0, 0.0, 4.0],
                    }])?;

                    let pre_args: [Arg<'_>; 8] = [
                        Arg::Buffer(&np1),
                        Arg::Buffer(&sharc_buf),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_diff_a),
                        Arg::Buffer(&rr_spec_a),
                        Arg::Buffer(&rr_wpos),
                        Arg::Buffer(&rr_diff_b),
                        Arg::Buffer(&rr_spec_b),
                    ];
                    let d1_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&np1),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_diff_b),
                        Arg::Buffer(&rr_diff_a),
                    ];
                    let d2_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&np2),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_diff_a),
                        Arg::Buffer(&rr_diff_b),
                    ];
                    let d4_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&np4),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_diff_b),
                        Arg::Buffer(&rr_diff_a),
                    ];
                    let s1_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&np1),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_spec_b),
                        Arg::Buffer(&rr_spec_a),
                    ];
                    let s2_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&np2),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_spec_a),
                        Arg::Buffer(&rr_spec_b),
                    ];
                    let rem_args: [Arg<'_>; 7] = [
                        Arg::Buffer(&np1),
                        Arg::Buffer(&rr_diff_a),
                        Arg::Buffer(&rr_spec_b),
                        Arg::Buffer(&rr_diff_alb),
                        Arg::Buffer(&rr_spec_alb),
                        Arg::Buffer(&rr_emit),
                        Arg::Buffer(&out_buf),
                    ];
                    let fast_rem_args: [Arg<'_>; 7] = [
                        Arg::Buffer(&np1),
                        Arg::Buffer(&rr_diff_a),
                        Arg::Buffer(&rr_spec_a),
                        Arg::Buffer(&rr_diff_alb),
                        Arg::Buffer(&rr_spec_alb),
                        Arg::Buffer(&rr_emit),
                        Arg::Buffer(&out_buf),
                    ];

                    if tiled || dump_aov_dir.is_some() {
                        if !tiled {
                            ctx.queue.dispatch_2d_args_sync(pso_pt, &pt_args, w, h)?;
                        }
                        if let Some(ref dir) = dump_aov_dir { dump_raw_aovs(dir)?; }
                        if cfg.denoise == DenoiseMode::Fast3x3 {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (pso_rr_sharc_pre, &pre_args, w, h),
                                (pso_rr_kpcn_diffuse, &d1_args, w, h),
                                (pso_rr_spec_filter, &s1_args, w, h),
                                (pso_rr_remod, &fast_rem_args, w, h),
                            ])?;
                        } else {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (pso_rr_sharc_pre, &pre_args, w, h),
                                (pso_rr_kpcn_diffuse, &d1_args, w, h),
                                (pso_rr_kpcn_diffuse, &d2_args, w, h),
                                (pso_rr_kpcn_diffuse, &d4_args, w, h),
                                (pso_rr_spec_filter, &s1_args, w, h),
                                (pso_rr_spec_filter, &s2_args, w, h),
                                (pso_rr_remod, &rem_args, w, h),
                            ])?;
                        }
                        if let Some(ref dir) = dump_aov_dir {
                            std::fs::write(
                                dir.join("gpu_denoised_pixel_out.f32"),
                                out_buf.as_slice::<u8>(n * std::mem::size_of::<GpuPixelOut>()),
                            ).map_err(|e| format!("write gpu_denoised_pixel_out.f32: {e}"))?;
                        }
                    } else if cfg.denoise == DenoiseMode::Fast3x3 {
                        ctx.queue.dispatch_2d_chain_sync(&[
                            (pso_pt, &pt_args, w, h),
                            (pso_rr_sharc_pre, &pre_args, w, h),
                            (pso_rr_kpcn_diffuse, &d1_args, w, h),
                            (pso_rr_spec_filter, &s1_args, w, h),
                            (pso_rr_remod, &fast_rem_args, w, h),
                        ])?;
                    } else {
                        ctx.queue.dispatch_2d_chain_sync(&[
                            (pso_pt, &pt_args, w, h),
                            (pso_rr_sharc_pre, &pre_args, w, h),
                            (pso_rr_kpcn_diffuse, &d1_args, w, h),
                            (pso_rr_kpcn_diffuse, &d2_args, w, h),
                            (pso_rr_kpcn_diffuse, &d4_args, w, h),
                            (pso_rr_spec_filter, &s1_args, w, h),
                            (pso_rr_spec_filter, &s2_args, w, h),
                            (pso_rr_remod, &rem_args, w, h),
                        ])?;
                    }
                    gpu_rr_applied = true;
                } else {
                    if !tiled {
                        ctx.queue.dispatch_2d_args_sync(pso_pt, &pt_args, w, h)?;
                    }
                    if let Some(ref dir) = dump_aov_dir {
                        dump_raw_aovs(dir)?;
                    }
                }

                let mut rb = RenderBuffers::new(cfg.width, cfg.height, scene.lights.len());
                unpack_gpu_pixels(out_buf.as_slice::<GpuPixelOut>(n), &mut rb, cfg.width, cfg.height, scene.lights.len());
                rb
            }
            RenderEngineKind::Realtime | RenderEngineKind::Fast => {
                let min_scale = if cfg.engine == RenderEngineKind::Realtime
                    && cfg.denoise == DenoiseMode::Oidn3Temporal
                {
                    1.0 / 3.0
                } else {
                    0.5
                };
                let scale = if cfg.engine == RenderEngineKind::Realtime {
                    cfg.rt_render_scale.clamp(min_scale, 1.0)
                } else {
                    1.0
                };
                let rw = scaled_extent(cfg.width, scale);
                let rh = scaled_extent(cfg.height, scale);
                let mut rt_cfg = *cfg;
                rt_cfg.width = rw;
                rt_cfg.height = rh;

                let frames = if cfg.engine == RenderEngineKind::Fast {
                    cfg.taa_frames.max(4)
                } else {
                    cfg.taa_frames.max(1)
                };
                let n = (rw * rh) as usize;

                // OIDN 3 Temporal Denoise + Upscale (1x..3x) on Metal GPU
                if cfg.engine == RenderEngineKind::Realtime && cfg.denoise == DenoiseMode::Oidn3Temporal {
                    #[cfg(target_os = "macos")]
                    {
                        let pso_rt_oidn3 = ctx.pso_realtime_oidn3()?;
                        let pso_tm_f4 = ctx.pso_tonemap_cas_f4()?;
                        let pipes = ctx.oidn3_pipes()?;
                        let weights = ctx.oidn3_temporal_weights()?;
                        let mut sess = GpuRealtimeSession::new_with_out(ctx, rw, rh, cfg.width, cfg.height)?;
                        sess.ensure_oidn3_temporal(ctx, rw, rh, cfg.width, cfg.height)?;
                        let tb = sess.oidn3_temporal.as_mut().expect("just initialized");
                        sess.pp_buf.as_mut_slice::<GpuPostParams>(1)[0] = GpuPostParams {
                            dims: [rw, rh, cfg.width, cfg.height],
                            tone_opts: [
                                2.0f32.powf(cfg.exposure_ev),
                                cfg.rt_sharpen,
                                if cfg.transparent_bg { 1.0 } else { 0.0 },
                                tonemap_to_u32(cfg.tonemap),
                            ],
                        };
                        let tm_args: [Arg<'_>; 4] = [
                            Arg::Buffer(&tb.out_f4_buf),
                            Arg::Buffer(&sess.pp_buf),
                            Arg::Buffer(&sess.rgba8_buf),
                            Arg::Buffer(&ctx.filmic_lut),
                        ];
                        let rt_tg_w = 8usize.min(pso_rt_oidn3.max_threads.max(1));
                        let rt_tg_h = 8usize.min((pso_rt_oidn3.max_threads / rt_tg_w).max(1));
                        let tm_tg_w = 8usize.min(pso_tm_f4.max_threads.max(1));
                        let tm_tg_h = 8usize.min((pso_tm_f4.max_threads / tm_tg_w).max(1));
                        for f in 0..frames {
                            let jit = if frames > 1 {
                                let phase = (f % 16) + 1;
                                (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
                            } else {
                                (0.0, 0.0)
                            };
                            let fp = build_frame_params(
                                &scene.camera,
                                &rt_cfg,
                                gpu_scene.root_node,
                                gpu_scene.num_lights,
                                gpu_scene.has_transmissive,
                                gpu_scene.has_alpha_mask,
                                gpu_scene.has_area_lights,
                                f,
                                jit,
                                Some(&scene.camera),
                                0.0,
                                true,
                            );
                            sess.fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;
                            let rt_args: [Arg<'_>; 19] = [
                                Arg::Accel(&gpu_scene.accel),
                                Arg::Buffer(&gpu_scene.verts),
                                Arg::Buffer(&gpu_scene.tri_indices),
                                Arg::Buffer(&gpu_scene.tri_mats),
                                Arg::Buffer(&gpu_scene.instances),
                                Arg::Buffer(&gpu_scene.materials),
                                Arg::Buffer(&gpu_scene.tex_descs),
                                Arg::Buffer(&gpu_scene.tex_pixels),
                                Arg::Buffer(&gpu_scene.lights),
                                Arg::Buffer(&gpu_scene.env_header),
                                Arg::Buffer(&gpu_scene.env_pixels),
                                Arg::Buffer(&sess.fp_buf),
                                Arg::Buffer(&sess.out_buf),
                                Arg::Buffer(&tb.dalb_buf),
                                Arg::Buffer(&tb.salb_buf),
                                Arg::Buffer(&tb.nrm_rgh_buf),
                                Arg::Buffer(&tb.depth_buf),
                                Arg::Buffer(&tb.mv3_buf),
                                Arg::Buffer(&gpu_scene.shader_ops),
                            ];
                            let pre = [crate::metal_ffi::MetalDispatch {
                                pso: pso_rt_oidn3,
                                args: &rt_args,
                                grid: crate::metal_ffi::MTLSize { width: rw as usize, height: rh as usize, depth: 1 },
                                threadgroup: crate::metal_ffi::MTLSize { width: rt_tg_w, height: rt_tg_h, depth: 1 },
                                by_threadgroups: false,
                            }];
                            let epi_one = [crate::metal_ffi::MetalDispatch {
                                pso: pso_tm_f4,
                                args: &tm_args,
                                grid: crate::metal_ffi::MTLSize { width: cfg.width as usize, height: cfg.height as usize, depth: 1 },
                                threadgroup: crate::metal_ffi::MTLSize { width: tm_tg_w, height: tm_tg_h, depth: 1 },
                                by_threadgroups: false,
                            }];
                            let epi: &[crate::metal_ffi::MetalDispatch<'_>] = if f + 1 == frames { &epi_one } else { &[] };
                            crate::oidn3_metal::execute_temporal_with_workspace_chained(
                                &ctx.queue,
                                pipes,
                                weights,
                                &mut tb.ws,
                                &sess.out_buf,
                                &tb.dalb_buf,
                                &tb.salb_buf,
                                &tb.nrm_rgh_buf,
                                &tb.depth_buf,
                                &tb.mv3_buf,
                                &tb.out_f4_buf,
                                4,
                                1,
                                [-jit.0, -jit.1],
                                None,
                                f == 0,
                                &pre,
                                epi,
                            )?;
                        }
                        let oidn_rgba8 = sess.rgba8_buf.as_slice::<u8>((cfg.width * cfg.height * 4) as usize).to_vec();
                        let mut rb = RenderBuffers::new(rw, rh, scene.lights.len());
                        unpack_gpu_pixels(sess.out_buf.as_slice::<GpuPixelOut>(n), &mut rb, rw, rh, scene.lights.len());
                        if rw == cfg.width && rh == cfg.height {
                            let denoised_f4 = tb.out_f4_buf.as_slice::<[f32; 4]>(n);
                            for (dst, src) in rb.beauty.iter_mut().zip(denoised_f4.iter()) {
                                *dst = Vec3::new(src[0], src[1], src[2]);
                            }
                        }
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let mut audit_cfg = *cfg;
                        audit_cfg.width = rw;
                        audit_cfg.height = rh;
                        let audit_rgba = if rw == cfg.width && rh == cfg.height {
                            oidn_rgba8.clone()
                        } else {
                            postfx::resolve_to_rgba8(&rb, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg)
                        };
                        let audit = oracle::audit_render_no_bvh(scene, &rb, &audit_rgba, &audit_cfg, elapsed_ms);
                        let mut summary = audit.format_summary(scene, cfg);
                        let backend_tag = format!(" {BACKEND_NAME}({}+oidn3t):", ctx.device_name());
                        summary = summary.replacen(" cpu:", &backend_tag, 1);
                        return Ok(RenderOutput { buffers: rb, rgba8: oidn_rgba8, audit, summary });
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        return Err("OIDN 3 temporal GPU path requires macOS Metal; use --backend cpu for CPU temporal OIDN 3".into());
                    }
                }

                let out_buf = ctx.device.new_readback_buffer(n * std::mem::size_of::<GpuPixelOut>())?;
                let history_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
                let mv_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 2]>())?;

                let pso_rt = ctx.pso_realtime()?;
                let run_shadow_denoise = gpu_scene.num_lights > 0
                    && cfg.denoise != DenoiseMode::Off
                    && !cfg.denoise.is_oidn3();
                let pso_sd = if run_shadow_denoise { Some(ctx.pso_shadow_denoise()?) } else { None };
                let use_metal_sr = cfg.engine == RenderEngineKind::Realtime
                    && (rw != cfg.width || rh != cfg.height)
                    && !cfg.denoise.is_oidn3();
                if use_metal_sr {
                    let pso_sr_analysis = ctx.pso_sr_analysis()?;
                    let pso_sr_resolve = ctx.pso_sr_resolve()?;
                    let pso_copy_prev_nd = ctx.pso_copy_prev_nd()?;
                    let pso_tonemap_cas_sr = ctx.pso_tonemap_cas_sr()?;
                    let mut sess = GpuRealtimeSession::new_with_out(ctx, rw, rh, cfg.width, cfg.height)?;
                    for f in 0..frames {
                        let jit = if frames > 1 {
                            let phase = (f % 16) + 1;
                            (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
                        } else {
                            (0.0, 0.0)
                        };
                        let fp = build_frame_params(
                            &scene.camera, &rt_cfg, gpu_scene.root_node, gpu_scene.num_lights,
                            gpu_scene.has_transmissive, gpu_scene.has_alpha_mask, gpu_scene.has_area_lights,
                            f, jit, Some(&scene.camera), 0.0, true,
                        );
                        sess.fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;
                        sess.np_buf.as_mut_slice::<GpuNeuralParams>(1)[0] = GpuNeuralParams {
                            dims: [rw, rh, cfg.width, cfg.height],
                            jit_flags: [jit.0, jit.1, if f == 0 { 1.0 } else { 0.0 }, 0.0],
                        };
                        let (prev_h, curr_h) = if sess.ping_pong {
                            (&sess.sr_hist_b, &sess.sr_hist_a)
                        } else {
                            (&sess.sr_hist_a, &sess.sr_hist_b)
                        };
                        let rt_args: [Arg<'_>; 18] = [
                            Arg::Accel(&gpu_scene.accel),
                            Arg::Buffer(&gpu_scene.verts),
                            Arg::Buffer(&gpu_scene.tri_indices),
                            Arg::Buffer(&gpu_scene.tri_mats),
                            Arg::Buffer(&gpu_scene.instances),
                            Arg::Buffer(&gpu_scene.materials),
                            Arg::Buffer(&gpu_scene.tex_descs),
                            Arg::Buffer(&gpu_scene.tex_pixels),
                            Arg::Buffer(&gpu_scene.lights),
                            Arg::Buffer(&gpu_scene.env_header),
                            Arg::Buffer(&gpu_scene.env_pixels),
                            Arg::Buffer(&sess.fp_buf),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.history_buf),
                            Arg::Buffer(&sess.mv_buf),
                            Arg::Buffer(&gpu_scene.shader_ops),
                            Arg::Buffer(&sess.shadow_vis_a),
                            Arg::Buffer(&sess.direct_unocc),
                        ];
                        let sd1_args: [Arg<'_>; 7] = [
                            Arg::Buffer(&sess.sd_np1),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.shadow_vis_a),
                            Arg::Buffer(&sess.shadow_vis_b),
                            Arg::Buffer(&sess.direct_unocc),
                            Arg::Buffer(&sess.shadow_vis_a),
                            Arg::Buffer(&sess.history_buf),
                        ];
                        let sd2_args: [Arg<'_>; 7] = [
                            Arg::Buffer(&sess.sd_np2),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.shadow_vis_b),
                            Arg::Buffer(&sess.shadow_vis_a),
                            Arg::Buffer(&sess.direct_unocc),
                            Arg::Buffer(&sess.shadow_vis_a),
                            Arg::Buffer(&sess.history_buf),
                        ];
                        let sr1_args: [Arg<'_>; 10] = [
                            Arg::Buffer(&sess.np_buf),
                            Arg::Buffer(&ctx.sr_weights),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.mv_buf),
                            Arg::Buffer(prev_h),
                            Arg::Buffer(&sess.prev_nd_buf),
                            Arg::Buffer(&sess.sr_ctrl0),
                            Arg::Buffer(&sess.sr_ctrl1),
                            Arg::Buffer(&sess.sr_ycc_m1),
                            Arg::Buffer(&sess.sr_ycc_sig),
                        ];
                        let sr2_args: [Arg<'_>; 10] = [
                            Arg::Buffer(&sess.np_buf),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.mv_buf),
                            Arg::Buffer(&sess.sr_ctrl0),
                            Arg::Buffer(&sess.sr_ctrl1),
                            Arg::Buffer(&sess.sr_ycc_m1),
                            Arg::Buffer(&sess.sr_ycc_sig),
                            Arg::Buffer(prev_h),
                            Arg::Buffer(&sess.prev_nd_buf),
                            Arg::Buffer(curr_h),
                        ];
                        let cp_args: [Arg<'_>; 3] = [
                            Arg::Buffer(&sess.np_buf),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.prev_nd_buf),
                        ];
                        if let Some(sd) = pso_sd {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (pso_rt, &rt_args, rw as usize, rh as usize),
                                (sd, &sd1_args, rw as usize, rh as usize),
                                (sd, &sd2_args, rw as usize, rh as usize),
                                (pso_sr_analysis, &sr1_args, rw as usize, rh as usize),
                                (pso_sr_resolve, &sr2_args, cfg.width as usize, cfg.height as usize),
                                (pso_copy_prev_nd, &cp_args, rw as usize, rh as usize),
                            ])?;
                        } else {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (pso_rt, &rt_args, rw as usize, rh as usize),
                                (pso_sr_analysis, &sr1_args, rw as usize, rh as usize),
                                (pso_sr_resolve, &sr2_args, cfg.width as usize, cfg.height as usize),
                                (pso_copy_prev_nd, &cp_args, rw as usize, rh as usize),
                            ])?;
                        }
                        sess.ping_pong = !sess.ping_pong;
                    }
                    // Unpack low-res AOVs for audit, and overwrite beauty with MetalSR output!
                    let mut rb = RenderBuffers::new(rw, rh, scene.lights.len());
                    unpack_gpu_pixels(sess.out_buf.as_slice::<GpuPixelOut>(n), &mut rb, rw, rh, scene.lights.len());
                    // Also resolve full-res SR RGBA8 directly via GPU MetalSR tonemap!
                    let final_h = if sess.ping_pong { &sess.sr_hist_b } else { &sess.sr_hist_a };
                    sess.pp_buf.as_mut_slice::<GpuPostParams>(1)[0] = GpuPostParams {
                        dims: [rw, rh, cfg.width, cfg.height],
                        tone_opts: [
                            2.0f32.powf(cfg.exposure_ev),
                            cfg.rt_sharpen,
                            if cfg.transparent_bg { 1.0 } else { 0.0 },
                            tonemap_to_u32(cfg.tonemap),
                        ],
                    };
                    ctx.queue.dispatch_2d_args_sync(
                        pso_tonemap_cas_sr,
                        &[
                            Arg::Buffer(final_h),
                            Arg::Buffer(&sess.pp_buf),
                            Arg::Buffer(&sess.rgba8_buf),
                            Arg::Buffer(&ctx.filmic_lut),
                        ],
                        cfg.width as usize,
                        cfg.height as usize,
                    )?;
                    let sr_rgba8 = sess.rgba8_buf.as_slice::<u8>((cfg.width * cfg.height * 4) as usize).to_vec();
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let mut audit_cfg = *cfg;
                    audit_cfg.width = rw;
                    audit_cfg.height = rh;
                    let t_aud0 = Instant::now();
                    let audit_rgba = postfx::resolve_to_rgba8(&rb, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg);
                    let audit = oracle::audit_render_no_bvh(scene, &rb, &audit_rgba, &audit_cfg, elapsed_ms);
                    if prof {
                        eprintln!(
                            "PROFILE[gpu_sr]: env={t_env:.1}ms upload={t_upload:.1}ms kern+sr={:.1}ms audit={:.1}ms total={elapsed_ms:.1}ms",
                            t_aud0.duration_since(t_kern0).as_secs_f64() * 1000.0,
                            t_aud0.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    let mut summary = audit.format_summary(scene, cfg);
                    let backend_tag = format!(" {BACKEND_NAME}({}+sr):", ctx.device_name());
                    summary = summary.replacen(" cpu:", &backend_tag, 1);
                    return Ok(RenderOutput { buffers: rb, rgba8: sr_rgba8, audit, summary });
                }

                // Chain all TAA/Fast + penumbra-adaptive shadow-denoise passes into ONE GPU command buffer.
                let shadow_vis_a = ctx.device.new_buffer_empty(n * 8)?;
                let shadow_vis_b = ctx.device.new_buffer_empty(n * 8)?;
                let direct_unocc = ctx.device.new_buffer_empty(n * 8)?;
                let sd_np1 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                    dims: [rw, rh, 1, 0],
                    jit_flags: [0.0; 4],
                }])?;
                let sd_np2 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                    dims: [rw, rh, 2, 1],
                    jit_flags: [0.0; 4],
                }])?;
                let mut fp_bufs: Vec<Buffer> = Vec::with_capacity(frames as usize);
                for f in 0..frames {
                    let jit = if frames > 1 {
                        let phase = (f % 16) + 1;
                        (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
                    } else {
                        (0.0, 0.0)
                    };
                    let taa_alpha = if f == 0 { 0.0 } else { 1.0 / (f + 1) as f32 };
                    let fp = build_frame_params(
                        &scene.camera,
                        &rt_cfg,
                        gpu_scene.root_node,
                        gpu_scene.num_lights,
                        gpu_scene.has_transmissive,
                        gpu_scene.has_alpha_mask,
                        gpu_scene.has_area_lights,
                        f,
                        jit,
                        Some(&scene.camera),
                        taa_alpha,
                        true,
                    );
                    fp_bufs.push(ctx.device.new_buffer_from_slice(&[fp])?);
                }
                let arg_sets: Vec<[Arg<'_>; 18]> = fp_bufs
                    .iter()
                    .map(|fb| {
                        [
                            Arg::Accel(&gpu_scene.accel),
                            Arg::Buffer(&gpu_scene.verts),
                            Arg::Buffer(&gpu_scene.tri_indices),
                            Arg::Buffer(&gpu_scene.tri_mats),
                            Arg::Buffer(&gpu_scene.instances),
                            Arg::Buffer(&gpu_scene.materials),
                            Arg::Buffer(&gpu_scene.tex_descs),
                            Arg::Buffer(&gpu_scene.tex_pixels),
                            Arg::Buffer(&gpu_scene.lights),
                            Arg::Buffer(&gpu_scene.env_header),
                            Arg::Buffer(&gpu_scene.env_pixels),
                            Arg::Buffer(fb),
                            Arg::Buffer(&out_buf),
                            Arg::Buffer(&history_buf),
                            Arg::Buffer(&mv_buf),
                            Arg::Buffer(&gpu_scene.shader_ops),
                            Arg::Buffer(&shadow_vis_a),
                            Arg::Buffer(&direct_unocc),
                        ]
                    })
                    .collect();
                let sd1_args: [Arg<'_>; 7] = [
                    Arg::Buffer(&sd_np1),
                    Arg::Buffer(&out_buf),
                    Arg::Buffer(&shadow_vis_a),
                    Arg::Buffer(&shadow_vis_b),
                    Arg::Buffer(&direct_unocc),
                    Arg::Buffer(&shadow_vis_a),
                    Arg::Buffer(&history_buf),
                ];
                let sd2_args: [Arg<'_>; 7] = [
                    Arg::Buffer(&sd_np2),
                    Arg::Buffer(&out_buf),
                    Arg::Buffer(&shadow_vis_b),
                    Arg::Buffer(&shadow_vis_a),
                    Arg::Buffer(&direct_unocc),
                    Arg::Buffer(&shadow_vis_a),
                    Arg::Buffer(&history_buf),
                ];
                let mut passes: Vec<(&ComputePipeline, &[Arg<'_>], usize, usize)> =
                    Vec::with_capacity(arg_sets.len() * if pso_sd.is_some() { 3 } else { 1 });
                for a in &arg_sets {
                    passes.push((pso_rt, a.as_slice(), rw as usize, rh as usize));
                    if let Some(sd) = pso_sd {
                        passes.push((sd, &sd1_args, rw as usize, rh as usize));
                        passes.push((sd, &sd2_args, rw as usize, rh as usize));
                    }
                }
                ctx.queue.dispatch_2d_chain_sync(&passes)?;
                #[cfg(target_os = "macos")]
                if cfg.denoise.is_oidn3() {
                    ctx.run_oidn3_spatial_pixel_out(&out_buf, rw as usize, rh as usize, &[])?;
                    gpu_oidn3_applied = true;
                }
                let mut rb = RenderBuffers::new(rw, rh, scene.lights.len());
                unpack_gpu_pixels(out_buf.as_slice::<GpuPixelOut>(n), &mut rb, rw, rh, scene.lights.len());
                let _ = &mut gpu_sr_applied;
                rb
            }
        };

        let t_kern = t_kern0.elapsed().as_secs_f64() * 1000.0;
        let t_post0 = Instant::now();
        if (cfg.engine == RenderEngineKind::Path && !gpu_rr_applied && !gpu_oidn3_applied)
            || (cfg.denoise.is_oidn3() && !gpu_oidn3_applied)
        {
            postfx::denoise_atrous(&mut buffers, cfg.denoise);
        }
        if cfg.bloom_strength > 1e-4 && cfg.engine != RenderEngineKind::Realtime {
            postfx::apply_dual_kawase_bloom(
                &mut buffers.beauty,
                buffers.width as usize,
                buffers.height as usize,
                cfg.bloom_strength,
            );
        }

        let mut rgba8 = postfx::resolve_to_rgba8(
            &buffers,
            cfg.tonemap,
            cfg.exposure_ev,
            cfg.auto_exposure,
            cfg.transparent_bg,
        );

        if cfg.engine == RenderEngineKind::Realtime {
            if cfg.fxaa_enabled && cfg.taa_frames <= 1 {
                realtime::apply_fxaa_rgba8(&mut rgba8, buffers.width, buffers.height);
            }
            if buffers.width != cfg.width || buffers.height != cfg.height {
                rgba8 = realtime::upscale_rgba8(&rgba8, buffers.width, buffers.height, cfg.width, cfg.height);
            }
            if cfg.rt_sharpen > 1e-3 {
                realtime::apply_cas_rgba8(&mut rgba8, cfg.width, cfg.height, cfg.rt_sharpen);
            }
        }

        let t_post = t_post0.elapsed().as_secs_f64() * 1000.0;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_aud0 = Instant::now();
        let mut audit_cfg = *cfg;
        let resized_audit: Option<Vec<u8>> = if buffers.width != cfg.width || buffers.height != cfg.height {
            audit_cfg.width = buffers.width;
            audit_cfg.height = buffers.height;
            Some(postfx::resolve_to_rgba8(&buffers, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg))
        } else {
            None
        };
        let audit_slice = resized_audit.as_deref().unwrap_or(&rgba8);
        let audit = oracle::audit_render_no_bvh(scene, &buffers, audit_slice, &audit_cfg, elapsed_ms);
        if prof {
            eprintln!(
                "PROFILE[gpu]: env={t_env:.1}ms upload={t_upload:.1}ms kern+unpack={t_kern:.1}ms postfx={t_post:.1}ms audit={:.1}ms total={:.1}ms",
                t_aud0.elapsed().as_secs_f64() * 1000.0,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        let mut summary = audit.format_summary(scene, cfg);
        let suffix = if gpu_oidn3_applied {
            "+oidn3"
        } else if gpu_rr_applied {
            "+rr"
        } else {
            ""
        };
        let backend_tag = format!(" {BACKEND_NAME}({}{suffix}):", ctx.device_name());
        summary = summary.replacen(" cpu:", &backend_tag, 1);

        Ok(RenderOutput { buffers, rgba8, audit, summary })
    }

    /// Render one realtime GPU frame using the resident scene and temporal history.
    pub fn render_realtime_step_gpu(
        ctx: &GpuContext,
        gpu_scene: &GpuUploadedScene,
        scene: &Scene,
        cfg: &RenderConfig,
        session: &mut GpuRealtimeSession,
    ) -> Result<Vec<u8>, String> {
        let min_scale = if cfg.denoise == DenoiseMode::Oidn3Temporal {
            1.0 / 3.0
        } else {
            0.5
        };
        let scale = cfg.rt_render_scale.clamp(min_scale, 1.0);
        let rw = scaled_extent(cfg.width, scale);
        let rh = scaled_extent(cfg.height, scale);
        let ow = cfg.width;
        let oh = cfg.height;
        session.ensure_size(ctx, rw, rh, ow, oh)?;

        let mut rt_cfg = *cfg;
        rt_cfg.width = rw;
        rt_cfg.height = rh;

        if cfg.denoise == DenoiseMode::Oidn3Temporal {
            #[cfg(target_os = "macos")]
            {
                let pso_rt_oidn3 = ctx.pso_realtime_oidn3()?;
                let pso_tm_f4 = ctx.pso_tonemap_cas_f4()?;
                let pipes = ctx.oidn3_pipes()?;
                let weights = ctx.oidn3_temporal_weights()?;
                let is_still = session.prev_cam.as_ref().map(|pc| cameras_match(pc, &scene.camera)).unwrap_or(false);
                let phase = (session.frame_idx % 16) + 1;
                let jit = (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5);
                let fp = build_frame_params(
                    &scene.camera,
                    &rt_cfg,
                    gpu_scene.root_node,
                    gpu_scene.num_lights,
                    gpu_scene.has_transmissive,
                    gpu_scene.has_alpha_mask,
                    gpu_scene.has_area_lights,
                    session.frame_idx,
                    jit,
                    session.prev_cam.as_ref(),
                    0.0,
                    is_still,
                );
                session.fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;
                session.pp_buf.as_mut_slice::<GpuPostParams>(1)[0] = GpuPostParams {
                    dims: [rw, rh, ow, oh],
                    tone_opts: [
                        2.0f32.powf(cfg.exposure_ev),
                        cfg.rt_sharpen,
                        if cfg.transparent_bg { 1.0 } else { 0.0 },
                        tonemap_to_u32(cfg.tonemap),
                    ],
                };
                let reset_history = session.frame_idx == 0;
                session.ensure_oidn3_temporal(ctx, rw, rh, ow, oh)?;
                let tb = session.oidn3_temporal.as_mut().expect("just initialized");
                let rt_args: [Arg<'_>; 19] = [
                    Arg::Accel(&gpu_scene.accel),
                    Arg::Buffer(&gpu_scene.verts),
                    Arg::Buffer(&gpu_scene.tri_indices),
                    Arg::Buffer(&gpu_scene.tri_mats),
                    Arg::Buffer(&gpu_scene.instances),
                    Arg::Buffer(&gpu_scene.materials),
                    Arg::Buffer(&gpu_scene.tex_descs),
                    Arg::Buffer(&gpu_scene.tex_pixels),
                    Arg::Buffer(&gpu_scene.lights),
                    Arg::Buffer(&gpu_scene.env_header),
                    Arg::Buffer(&gpu_scene.env_pixels),
                    Arg::Buffer(&session.fp_buf),
                    Arg::Buffer(&session.out_buf),
                    Arg::Buffer(&tb.dalb_buf),
                    Arg::Buffer(&tb.salb_buf),
                    Arg::Buffer(&tb.nrm_rgh_buf),
                    Arg::Buffer(&tb.depth_buf),
                    Arg::Buffer(&tb.mv3_buf),
                    Arg::Buffer(&gpu_scene.shader_ops),
                ];
                let tm_args: [Arg<'_>; 4] = [
                    Arg::Buffer(&tb.out_f4_buf),
                    Arg::Buffer(&session.pp_buf),
                    Arg::Buffer(&session.rgba8_buf),
                    Arg::Buffer(&ctx.filmic_lut),
                ];
                let rt_tg_w = 8usize.min(pso_rt_oidn3.max_threads.max(1));
                let rt_tg_h = 8usize.min((pso_rt_oidn3.max_threads / rt_tg_w).max(1));
                let tm_tg_w = 8usize.min(pso_tm_f4.max_threads.max(1));
                let tm_tg_h = 8usize.min((pso_tm_f4.max_threads / tm_tg_w).max(1));
                let pre = [crate::metal_ffi::MetalDispatch {
                    pso: pso_rt_oidn3,
                    args: &rt_args,
                    grid: crate::metal_ffi::MTLSize { width: rw as usize, height: rh as usize, depth: 1 },
                    threadgroup: crate::metal_ffi::MTLSize { width: rt_tg_w, height: rt_tg_h, depth: 1 },
                    by_threadgroups: false,
                }];
                let epi = [crate::metal_ffi::MetalDispatch {
                    pso: pso_tm_f4,
                    args: &tm_args,
                    grid: crate::metal_ffi::MTLSize { width: ow as usize, height: oh as usize, depth: 1 },
                    threadgroup: crate::metal_ffi::MTLSize { width: tm_tg_w, height: tm_tg_h, depth: 1 },
                    by_threadgroups: false,
                }];
                crate::oidn3_metal::execute_temporal_with_workspace_chained(
                    &ctx.queue,
                    pipes,
                    weights,
                    &mut tb.ws,
                    &session.out_buf,
                    &tb.dalb_buf,
                    &tb.salb_buf,
                    &tb.nrm_rgh_buf,
                    &tb.depth_buf,
                    &tb.mv3_buf,
                    &tb.out_f4_buf,
                    4,
                    1,
                    [-jit.0, -jit.1],
                    None,
                    reset_history,
                    &pre,
                    &epi,
                )?;
                let rgba8 = session.rgba8_buf.as_slice::<u8>((ow * oh * 4) as usize).to_vec();
                session.prev_cam = Some(scene.camera.clone());
                session.frame_idx = session.frame_idx.wrapping_add(1);
                return Ok(rgba8);
            }
            #[cfg(not(target_os = "macos"))]
            {
                return Err("OIDN 3 temporal GPU path requires macOS Metal; use --backend cpu for CPU temporal OIDN 3".into());
            }
        }

        let use_metal_sr = rw != ow || rh != oh || cfg.taa_frames > 1;
        let is_still = session.prev_cam.as_ref().map(|pc| cameras_match(pc, &scene.camera)).unwrap_or(false);
        let jit = if use_metal_sr {
            let phase = (session.frame_idx % 16) + 1;
            (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
        } else {
            (0.0, 0.0)
        };
        let taa_alpha = if !use_metal_sr && is_still && session.frame_idx > 0 { 0.12 } else { 0.0 };
        let fp = build_frame_params(
            &scene.camera,
            &rt_cfg,
            gpu_scene.root_node,
            gpu_scene.num_lights,
            gpu_scene.has_transmissive,
            gpu_scene.has_alpha_mask,
            gpu_scene.has_area_lights,
            session.frame_idx,
            jit,
            session.prev_cam.as_ref(),
            taa_alpha,
            is_still,
        );
        session.fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;

        let pp = GpuPostParams {
            dims: [rw, rh, ow, oh],
            tone_opts: [
                2.0f32.powf(cfg.exposure_ev),
                cfg.rt_sharpen,
                if cfg.transparent_bg { 1.0 } else { 0.0 },
                tonemap_to_u32(cfg.tonemap),
            ],
        };
        session.pp_buf.as_mut_slice::<GpuPostParams>(1)[0] = pp;

        let args1: [Arg<'_>; 18] = [
            Arg::Accel(&gpu_scene.accel),
            Arg::Buffer(&gpu_scene.verts),
            Arg::Buffer(&gpu_scene.tri_indices),
            Arg::Buffer(&gpu_scene.tri_mats),
            Arg::Buffer(&gpu_scene.instances),
            Arg::Buffer(&gpu_scene.materials),
            Arg::Buffer(&gpu_scene.tex_descs),
            Arg::Buffer(&gpu_scene.tex_pixels),
            Arg::Buffer(&gpu_scene.lights),
            Arg::Buffer(&gpu_scene.env_header),
            Arg::Buffer(&gpu_scene.env_pixels),
            Arg::Buffer(&session.fp_buf),
            Arg::Buffer(&session.out_buf),
            Arg::Buffer(&session.history_buf),
            Arg::Buffer(&session.mv_buf),
            Arg::Buffer(&gpu_scene.shader_ops),
            Arg::Buffer(&session.shadow_vis_a),
            Arg::Buffer(&session.direct_unocc),
        ];
        let sd1_args: [Arg<'_>; 7] = [
            Arg::Buffer(&session.sd_np1),
            Arg::Buffer(&session.out_buf),
            Arg::Buffer(&session.shadow_vis_a),
            Arg::Buffer(&session.shadow_vis_b),
            Arg::Buffer(&session.direct_unocc),
            Arg::Buffer(&session.shadow_vis_a),
            Arg::Buffer(&session.history_buf),
        ];
        let sd2_args: [Arg<'_>; 7] = [
            Arg::Buffer(&session.sd_np2),
            Arg::Buffer(&session.out_buf),
            Arg::Buffer(&session.shadow_vis_b),
            Arg::Buffer(&session.shadow_vis_a),
            Arg::Buffer(&session.direct_unocc),
            Arg::Buffer(&session.shadow_vis_a),
            Arg::Buffer(&session.history_buf),
        ];

        let pso_rt = ctx.pso_realtime()?;
        let pso_sd = if gpu_scene.num_lights > 0 && cfg.denoise != DenoiseMode::Off {
            Some(ctx.pso_shadow_denoise()?)
        } else {
            None
        };
        if use_metal_sr {
            let pso_sr_analysis = ctx.pso_sr_analysis()?;
            let pso_sr_resolve = ctx.pso_sr_resolve()?;
            let pso_copy_prev_nd = ctx.pso_copy_prev_nd()?;
            let pso_tonemap_cas_sr = ctx.pso_tonemap_cas_sr()?;
            session.np_buf.as_mut_slice::<GpuNeuralParams>(1)[0] = GpuNeuralParams {
                dims: [rw, rh, ow, oh],
                jit_flags: [jit.0, jit.1, if session.frame_idx == 0 { 1.0 } else { 0.0 }, 0.0],
            };
            let (prev_h, curr_h) = if session.ping_pong {
                (&session.sr_hist_b, &session.sr_hist_a)
            } else {
                (&session.sr_hist_a, &session.sr_hist_b)
            };
            let sr1: [Arg<'_>; 10] = [
                Arg::Buffer(&session.np_buf),
                Arg::Buffer(&ctx.sr_weights),
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.mv_buf),
                Arg::Buffer(prev_h),
                Arg::Buffer(&session.prev_nd_buf),
                Arg::Buffer(&session.sr_ctrl0),
                Arg::Buffer(&session.sr_ctrl1),
                Arg::Buffer(&session.sr_ycc_m1),
                Arg::Buffer(&session.sr_ycc_sig),
            ];
            let sr2: [Arg<'_>; 10] = [
                Arg::Buffer(&session.np_buf),
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.mv_buf),
                Arg::Buffer(&session.sr_ctrl0),
                Arg::Buffer(&session.sr_ctrl1),
                Arg::Buffer(&session.sr_ycc_m1),
                Arg::Buffer(&session.sr_ycc_sig),
                Arg::Buffer(prev_h),
                Arg::Buffer(&session.prev_nd_buf),
                Arg::Buffer(curr_h),
            ];
            let cp: [Arg<'_>; 3] = [
                Arg::Buffer(&session.np_buf),
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.prev_nd_buf),
            ];
            let tm: [Arg<'_>; 4] = [
                Arg::Buffer(curr_h),
                Arg::Buffer(&session.pp_buf),
                Arg::Buffer(&session.rgba8_buf),
                Arg::Buffer(&ctx.filmic_lut),
            ];
            if let Some(sd) = pso_sd {
                ctx.queue.dispatch_2d_chain_sync(&[
                    (pso_rt, &args1, rw as usize, rh as usize),
                    (sd, &sd1_args, rw as usize, rh as usize),
                    (sd, &sd2_args, rw as usize, rh as usize),
                    (pso_sr_analysis, &sr1, rw as usize, rh as usize),
                    (pso_sr_resolve, &sr2, ow as usize, oh as usize),
                    (pso_copy_prev_nd, &cp, rw as usize, rh as usize),
                    (pso_tonemap_cas_sr, &tm, ow as usize, oh as usize),
                ])?;
            } else {
                ctx.queue.dispatch_2d_chain_sync(&[
                    (pso_rt, &args1, rw as usize, rh as usize),
                    (pso_sr_analysis, &sr1, rw as usize, rh as usize),
                    (pso_sr_resolve, &sr2, ow as usize, oh as usize),
                    (pso_copy_prev_nd, &cp, rw as usize, rh as usize),
                    (pso_tonemap_cas_sr, &tm, ow as usize, oh as usize),
                ])?;
            }
            session.ping_pong = !session.ping_pong;
        } else {
            let pso_tonemap_cas = ctx.pso_tonemap_cas()?;
            let args2: [Arg<'_>; 4] = [
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.pp_buf),
                Arg::Buffer(&session.rgba8_buf),
                Arg::Buffer(&ctx.filmic_lut),
            ];
            if let Some(sd) = pso_sd {
                ctx.queue.dispatch_2d_chain_sync(&[
                    (pso_rt, &args1, rw as usize, rh as usize),
                    (sd, &sd1_args, rw as usize, rh as usize),
                    (sd, &sd2_args, rw as usize, rh as usize),
                    (pso_tonemap_cas, &args2, ow as usize, oh as usize),
                ])?;
            } else {
                ctx.queue.dispatch_2d_chain_sync(&[
                    (pso_rt, &args1, rw as usize, rh as usize),
                    (pso_tonemap_cas, &args2, ow as usize, oh as usize),
                ])?;
            }
        }

        let rgba8 = session.rgba8_buf.as_slice::<u8>((ow * oh * 4) as usize).to_vec();
        session.prev_cam = Some(scene.camera.clone());
        session.frame_idx = session.frame_idx.wrapping_add(1);
        Ok(rgba8)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
mod imp {
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::RenderOutput;
    use jolteon_ir::{RenderConfig, Scene};

    pub const BACKEND_NAME: &str = "unavailable";
    pub struct GpuContext;
    impl GpuContext {
        pub fn new() -> Result<Self, String> {
            Err("No GPU backend for this operating system (falling back to Tier 1 CPU)".into())
        }
        pub fn new_with_weights(_sr: Option<&[u8]>, _rr: Option<&[u8]>) -> Result<Self, String> {
            Err("No GPU backend for this operating system (falling back to Tier 1 CPU)".into())
        }
        pub fn device_name(&self) -> &str { "none" }
    }

    pub struct GpuUploadedScene;
    impl GpuUploadedScene {
        pub fn upload_scene(
            _ctx: &GpuContext,
            _scene: &Scene,
            _env: &BakedEnv,
            _include_hulls: bool,
            _lod_level: u8,
        ) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }

        pub fn upload(_ctx: &GpuContext, _scene: &Scene, _bvh: &SceneBvh, _env: &BakedEnv) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }
    }

    pub struct GpuRealtimeSession;
    impl GpuRealtimeSession {
        pub fn new(_ctx: &GpuContext, _w: u32, _h: u32, _nl: usize) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }
    }

    pub fn render_scene_gpu(_ctx: &GpuContext, _scene: &Scene, _cfg: &RenderConfig) -> Result<RenderOutput, String> {
        Err("No GPU backend for this operating system".into())
    }

    pub fn render_realtime_step_gpu(
        _ctx: &GpuContext,
        _gpu_scene: &GpuUploadedScene,
        _scene: &Scene,
        _cfg: &RenderConfig,
        _session: &mut GpuRealtimeSession,
    ) -> Result<Vec<u8>, String> {
        Err("No GPU backend for this operating system".into())
    }
}

pub use imp::{
    render_realtime_step_gpu, render_scene_gpu, GpuContext, GpuRealtimeSession, GpuUploadedScene, BACKEND_NAME,
};

#[cfg(test)]
mod tests {
    use super::*;
    use jolteon_bvh::{Bvh4Node, SceneBvh, Tri4SoA};
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::fixtures::{make_sphere, make_studio_cyclorama};
    use jolteon_ir::{kelvin_to_rgb, Light, Material, OpenPbrParams, RenderConfig, RenderEngineKind, Scene, SceneObject, Vec3};

    fn make_test_scene() -> Scene {
        let mut scene = Scene::default();
        let mat_cyc = scene.materials.len() as u32;
        let mut p_cyc = OpenPbrParams::default();
        p_cyc.base_color = [0.22, 0.23, 0.25];
        p_cyc.specular_roughness = 0.85;
        scene.materials.push(Material::from_pbr("cyc", p_cyc));

        let mat_gold = scene.materials.len() as u32;
        let mut p_gold = OpenPbrParams::default();
        p_gold.base_color = [0.95, 0.72, 0.25];
        p_gold.base_metalness = 1.0;
        p_gold.specular_roughness = 0.22;
        scene.materials.push(Material::from_pbr("gold", p_gold));

        let m_cyc = scene.add_mesh(make_studio_cyclorama("cyc", 16.0));
        let mut cyc = SceneObject::new(1, "cyc", m_cyc);
        cyc.material_override = Some(mat_cyc);
        cyc.is_hero = false;
        scene.objects.push(cyc);

        let m_sph = scene.add_mesh(make_sphere("hero_sphere", 0.6, 24, 16));
        let mut sph = SceneObject::new(2, "hero_sphere", m_sph);
        sph.material_override = Some(mat_gold);
        scene.objects.push(sph);

        let b = scene.hero_bounds(false, 0);
        scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, 1.0);
        scene.lights.push(Light::area_rect(
            "key", Vec3::new(2.5, -2.0, 3.0), Vec3::new(0.0, 0.0, 0.6), 1.8, 1.4, kelvin_to_rgb(5600.0), 120.0,
        ));
        scene
    }

    #[test]
    fn embedded_vulkan_kernels_match_shader_inputs() {
        let preamble = crate::shader_preamble::generate();
        let inputs = [include_str!("shaders.metal"), include_str!("../vulkan/ray_query.slang"),
            include_str!("../vulkan/compile.py"), &preamble];
        let mut hash = 0xcbf29ce484222325u64;
        for input in inputs {
            for byte in input.replace("\r\n", "\n").bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(format!("{hash:016x}"), include_str!("../vulkan/spv/inputs.fnv").trim(),
            "shader inputs changed; rebuild the Vulkan modules with vulkan/compile.py");
    }

    #[test]
    fn alpha_mask_controls_gpu_primary_visibility() {
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = make_test_scene();
        let sphere = scene.objects[1].id;
        let mat = scene.objects[1].material_override.unwrap() as usize;
        let cfg = RenderConfig { width: 37, height: 45, engine: RenderEngineKind::Path,
            spp: 1, denoise: jolteon_ir::DenoiseMode::Off, ..RenderConfig::default() };
        scene.materials[mat].pbr.flags |= jolteon_ir::LOBE_ALPHA_MASK;
        scene.materials[mat].pbr.alpha_cutoff = 0.5;
        let render = |s: &Scene| render_scene_gpu(&ctx, s, &cfg).unwrap().buffers.obj_id;
        assert!(render(&scene).contains(&sphere));
        scene.materials[mat].pbr.opacity = 0.0;
        let ids = render(&scene);
        assert!(!ids.contains(&sphere));
        assert!(ids.contains(&scene.objects[0].id));
    }

    #[test]
    fn scaled_realtime_resolves_filmic_and_preserves_output_size() {
        let Some(ctx) = test_gpu_context() else { return };
        let scene = make_test_scene();
        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let uploaded = GpuUploadedScene::upload(&ctx, &scene, &bvh, &env).unwrap();
        let mut session = GpuRealtimeSession::new(&ctx, 32, 32, scene.lights.len()).unwrap();
        let cfg = RenderConfig {
            engine: RenderEngineKind::Realtime, width: 65, height: 53, rt_render_scale: 0.5,
            tonemap: jolteon_ir::ToneMapper::Filmic, ..RenderConfig::default()
        };
        for _ in 0..2 {
            let rgba = render_realtime_step_gpu(&ctx, &uploaded, &scene, &cfg, &mut session).unwrap();
            assert_eq!(rgba.len(), 65 * 53 * 4);
            assert!(rgba.chunks_exact(4).any(|pixel| pixel[0] > 10 && pixel[0] < 245));
        }
        let fast = RenderConfig { engine: RenderEngineKind::Fast, ..cfg };
        let frame = render_scene_gpu(&ctx, &scene, &fast).unwrap();
        assert_eq!((frame.buffers.width, frame.buffers.height), (65, 53));
        assert_eq!(frame.rgba8.len(), 65 * 53 * 4);
    }

    #[test]
    fn gpu_struct_layouts_match_shaders() {
        assert_eq!(std::mem::size_of::<Bvh4Node>(), 128);
        assert_eq!(std::mem::size_of::<Tri4SoA>(), 160);
        assert_eq!(std::mem::size_of::<upload::GpuVertex>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuInstance>(), 112);
        assert_eq!(std::mem::size_of::<upload::GpuMaterial>(), 176);
        assert_eq!(std::mem::size_of::<upload::GpuTexDesc>(), 16);
        assert_eq!(std::mem::size_of::<upload::GpuLight>(), 112);
        assert_eq!(std::mem::size_of::<upload::GpuEnvHeader>(), 240);
        assert_eq!(std::mem::size_of::<upload::GpuFrameParams>(), 240);
        assert_eq!(std::mem::size_of::<upload::GpuNeuralParams>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuPostParams>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuPixelOut>(), 64);
    }

    fn test_gpu_context() -> Option<GpuContext> {
        // If JOLTEON_REQUIRE_GPU=1 is set (host GPU gate), a GPU must be available (never silently skip!).
        let require_gpu = std::env::var("JOLTEON_REQUIRE_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        match GpuContext::new() {
            Ok(c) => Some(c),
            Err(e) => {
                if require_gpu {
                    panic!("JOLTEON_REQUIRE_GPU=1 set, but GpuContext::new() failed: {e}");
                }
                None
            }
        }
    }

    /// A matte floor under a studio HDRI, path traced on the GPU, must match the CPU path tracer
    /// using BSDF sampling only, which evaluates the environment along traced rays and never uses
    /// its importance-sampling pdf. A wrong pdf in `sample_env`/`env_pdf_dir` once made this 18%
    /// too dark.
    #[test]
    fn gpu_environment_sampling_matches_cpu_bsdf_sampling() {
        use jolteon_cpu::fixtures::make_plane;
        use jolteon_cpu::path_cycles::{render_path_cycles_with_mode, MisMode};
        use jolteon_ir::{DenoiseMode, EnvPreset};
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = Scene::default();
        scene.env.preset = EnvPreset::StudioSoft;
        let m = scene.add_mesh(make_plane("floor", 6.0));
        let mut p = OpenPbrParams::default();
        p.base_color = [0.6; 3];
        p.specular_weight = 0.0;
        p.base_diffuse_roughness = 0.0;
        p.recompute_flags();
        let mat = scene.add_material(Material::from_pbr("floor", p));
        let mut obj = SceneObject::new(0, "floor", m);
        obj.material_override = Some(mat);
        scene.add_object(obj);
        scene.camera.pos = Vec3::new(0.0, -0.4, 1.6);
        scene.camera.target = Vec3::ZERO;
        scene.camera.fov_y_deg = 25.0;

        let mut cfg = RenderConfig::default();
        cfg.width = 16;
        cfg.height = 16;
        cfg.engine = RenderEngineKind::Path;
        cfg.spp = 1024;
        cfg.max_bounces = 1;
        cfg.adaptive_threshold = 0.0;
        cfg.denoise = DenoiseMode::Off;
        cfg.indirect_clamp = 0.0;
        cfg.filter_glossy = false;
        cfg.seed = 5;
        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let cpu = render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, MisMode::BsdfOnly);
        let gpu = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU path trace");
        let mean = |b: &[Vec3]| b.iter().map(|c| ((c.x + c.y + c.z) / 3.0) as f64).sum::<f64>() / b.len() as f64;
        let (m_cpu, m_gpu) = (mean(&cpu.beauty), mean(&gpu.buffers.beauty));
        let rel = m_gpu / m_cpu - 1.0;
        assert!(rel.abs() < 0.01, "GPU environment lighting {m_gpu:.5} vs CPU BSDF-only {m_cpu:.5} ({:+.2}%)", rel * 100.0);
    }

    /// Near-mirror reflection (`roughness < 0.04`) uses the same continuous GGX lobe as
    /// `roughness >= 0.04` (`a = max(r*r, 0.004)`), so `roughness = 0.039` and `0.041` must produce
    /// identical radiance. Flagging `< 0.04` as delta double-counts small reflected area lights.
    #[test]
    fn gpu_near_mirror_reflection_has_no_mis_double_counting() {
        use jolteon_cpu::fixtures::make_plane;
        use jolteon_ir::{DenoiseMode, EnvPreset, Light};
        let Some(ctx) = test_gpu_context() else { return };
        let render_at = |roughness: f32| {
            let mut scene = Scene::default();
            scene.env.preset = EnvPreset::Solid(Vec3::ZERO);
            let m = scene.add_mesh(make_plane("mirror", 6.0));
            let mut p = OpenPbrParams::default();
            p.base_color = [0.9; 3];
            p.base_metalness = 1.0;
            p.specular_roughness = roughness;
            p.recompute_flags();
            let mat = scene.add_material(Material::from_pbr("mirror", p));
            let mut obj = SceneObject::new(0, "mirror", m);
            obj.material_override = Some(mat);
            scene.add_object(obj);
            scene.lights.push(Light::area_rect(
                "small_lamp",
                Vec3::new(0.0, 5.0, 5.0),
                Vec3::ZERO,
                0.06,
                0.06,
                Vec3::ONE,
                2000.0,
            ));
            scene.camera.pos = Vec3::new(0.0, -1.5, 1.5);
            scene.camera.target = Vec3::ZERO;
            scene.camera.fov_y_deg = 0.25;
            let mut cfg = RenderConfig::default();
            cfg.width = 16;
            cfg.height = 16;
            cfg.engine = RenderEngineKind::Path;
            cfg.spp = 512;
            cfg.max_bounces = 2;
            cfg.adaptive_threshold = 0.0;
            cfg.denoise = DenoiseMode::Off;
            cfg.bloom_strength = 0.0;
            cfg.indirect_clamp = 0.0;
            cfg.filter_glossy = false;
            cfg.seed = 9;
            let out = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU path trace");
            out.buffers.beauty.iter().map(|c| ((c.x + c.y + c.z) / 3.0) as f64).sum::<f64>()
                / out.buffers.beauty.len() as f64
        };
        let m_below = render_at(0.039);
        let m_above = render_at(0.041);
        assert!(m_above > 1.0, "expected visible reflection of area light, got {m_above:.4}");
        let rel = (m_below - m_above) / m_above;
        println!("GPU near-mirror (r=0.039 vs 0.041): {m_below:.3} vs {m_above:.3} ({:+.2}%)", rel * 100.0);
        assert!(
            rel.abs() < 0.01,
            "GPU near-mirror double-counting across 0.04 boundary: r=0.039 ({m_below:.3}) vs r=0.041 ({m_above:.3}) ({:+.2}%)",
            rel * 100.0
        );
    }

    /// Light behind rough glass (both thin-walled sheet and solid slab) must match the CPU MIS
    /// path tracer and benefit from GPU rough-transmission NEE/MIS.
    #[test]
    fn gpu_rough_glass_transmission_matches_cpu() {
        use jolteon_cpu::fixtures::{make_box, make_plane};
        use jolteon_cpu::path_cycles::{render_path_cycles_with_mode, MisMode};
        use jolteon_ir::{DenoiseMode, EnvPreset, Light};
        let Some(ctx) = test_gpu_context() else { return };
        for &(name, thin_walled) in &[("thin_sheet", true), ("solid_slab", false)] {
            let mut scene = Scene::default();
            scene.env.preset = EnvPreset::Solid(Vec3::ZERO);
            let mut p = OpenPbrParams::default();
            p.base_color = [1.0; 3];
            p.specular_roughness = 0.5;
            p.specular_ior = 1.5;
            p.transmission_weight = 1.0;
            p.transmission_color = [1.0; 3];
            if thin_walled {
                p.flags |= jolteon_ir::LOBE_THIN_WALLED;
            }
            p.recompute_flags();
            let mesh = if thin_walled { make_plane("glass", 6.0) } else { make_box("glass", 6.0, 6.0, 0.3) };
            let m = scene.add_mesh(mesh);
            let mat = scene.add_material(Material::from_pbr("rough_glass", p));
            let mut obj = SceneObject::new(0, "glass", m);
            obj.material_override = Some(mat);
            scene.add_object(obj);
            scene.lights.push(Light::area_rect(
                "under",
                Vec3::new(0.0, 0.0, -1.0),
                Vec3::ZERO,
                1.5,
                1.5,
                Vec3::ONE,
                60.0,
            ));
            scene.camera.pos = Vec3::new(0.0, -0.4, 1.6);
            scene.camera.target = Vec3::ZERO;
            scene.camera.fov_y_deg = 25.0;

            let mut cfg = RenderConfig::default();
            cfg.width = 16;
            cfg.height = 16;
            cfg.engine = RenderEngineKind::Path;
            cfg.spp = 512;
            cfg.max_bounces = 8;
            cfg.adaptive_threshold = 0.0;
            cfg.denoise = DenoiseMode::Off;
            cfg.bloom_strength = 0.0;
            cfg.indirect_clamp = 0.0;
            cfg.filter_glossy = false;
            cfg.seed = 17;
            let bvh = SceneBvh::build(&scene, false, 0);
            let env = BakedEnv::build(&scene.env);
            let cpu = render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, MisMode::FullMis);
            let gpu = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU path trace");
            let stats = |b: &[Vec3]| {
                let vals: Vec<f64> = b.iter().map(|c| ((c.x + c.y + c.z) / 3.0) as f64).collect();
                let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (vals.len() - 1) as f64;
                (mean, var.sqrt())
            };
            let (m_cpu, s_cpu) = stats(&cpu.beauty);
            let (m_gpu, s_gpu) = stats(&gpu.buffers.beauty);
            let rel = (m_gpu - m_cpu) / m_cpu;
            println!(
                "GPU rough glass [{name}]: gpu={m_gpu:.4} (sd={s_gpu:.4}) vs cpu={m_cpu:.4} (sd={s_cpu:.4}) ({:+.2}%)",
                rel * 100.0
            );
            assert!(
                rel.abs() < 0.015,
                "GPU rough glass [{name}] {m_gpu:.4} disagrees with CPU {m_cpu:.4} ({:+.2}%)",
                rel * 100.0
            );
        }
    }

    #[test]
    fn gpu_surface_program_and_path_optics_affect_rendered_hits() {
        use jolteon_ir::{shader::op, DenoiseMode, SvmOp};
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = make_test_scene();
        let material = scene.objects[1].material_override.unwrap() as usize;
        scene.materials[material] = Material::preset("glass");
        scene.materials[material].svm = vec![
            SvmOp { op: op::CONSTANT, a: 0.25f32.to_bits(), b: 0, c: 0 },
            SvmOp { op: op::SET_BASE, a: 0, b: 0, c: 0 },
        ];
        let cfg = RenderConfig { width: 64, height: 64, engine: RenderEngineKind::Path,
            spp: 16, denoise: DenoiseMode::Off, ..RenderConfig::default() };
        let render = |scene: &Scene| render_scene_gpu(&ctx, scene, &cfg).unwrap().buffers;
        let pinhole = render(&scene);
        let id = scene.objects[1].id;
        let hit = pinhole.obj_id.iter().position(|oid| *oid == id).unwrap();
        assert_eq!(pinhole.albedo[hit], Vec3::splat(0.25));
        // Keep the RNG consumption identical on either side of each comparison.
        scene.camera.f_stop = 0.5;
        scene.camera.focus_distance = 0.2;
        let near_focus = render(&scene);
        scene.camera.aperture_blades = 3;
        let triangular = render(&scene);
        assert_ne!(near_focus.beauty, triangular.beauty, "blade count must affect defocus");
        scene.camera.aperture_rotation = 0.5;
        assert_ne!(triangular.beauty, render(&scene).beauty, "blade rotation must rotate bokeh");
        scene.camera.aperture_blades = 0;
        scene.camera.focus_distance = 3.0;
        let far_focus = render(&scene);
        assert_ne!(near_focus.obj_id, far_focus.obj_id, "focus must move primary rays");
        scene.camera.f_stop = 0.0;
        assert_eq!(pinhole.beauty, render(&scene).beauty, "pinhole ignores focus");
        scene.materials[material].pbr.transmission_dispersion = 1e-8;
        let weak = render(&scene);
        assert_eq!(pinhole.beauty, weak.beauty, "equal RGB indices reproduce ordinary glass");
        scene.materials[material].pbr.transmission_dispersion = 4.0;
        let strong = render(&scene);
        assert_eq!(strong.obj_id, weak.obj_id, "dispersion preserves primary visibility");
        assert!(weak.beauty.iter().zip(strong.beauty).any(|(a, b)| (*a - b).abs().max_elem() > 0.02),
            "dispersion strength must affect refracted radiance");
    }

    #[test]
    fn gpu_scene_packing_and_render_parity() {
        let scene = make_test_scene();
        let env = BakedEnv::build(&scene.env);
        let plan = upload::plan_instanced_scene(&scene, false, 0);
        assert_eq!(plan.meshes.len(), scene.meshes.len());
        assert_eq!(plan.gpu_instances.len(), scene.objects.len());
        let packed = upload::pack_scene_non_geometry_only(
            &scene,
            &env,
            plan.has_transmissive,
            plan.has_alpha_mask,
        );
        assert_eq!(packed.materials.len(), scene.materials.len());
        assert!(!packed.env_pixels.is_empty());

        let Some(ctx) = test_gpu_context() else { return };

        let mut cfg = RenderConfig::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.engine = RenderEngineKind::Realtime;
        let rt_out = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU realtime render");
        assert!(rt_out.audit.strict_pass, "GPU realtime strict failed: {:?}", rt_out.audit.failures);

        cfg.engine = RenderEngineKind::Path;
        cfg.spp = 16;
        let pt_out = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU path render");
        assert!(pt_out.audit.strict_pass, "GPU path strict failed: {:?}", pt_out.audit.failures);

        // CPU <-> GPU GPU pixel parity measurement (mean sRGB L1)
        let cpu_pt = jolteon_cpu::render_scene(&scene, &cfg);
        let mut l1_sum = 0.0f64;
        let px_n = (cfg.width * cfg.height) as usize;
        for i in 0..px_n {
            for c in 0..3 {
                let a = pt_out.rgba8[i * 4 + c] as f64 / 255.0;
                let b = cpu_pt.rgba8[i * 4 + c] as f64 / 255.0;
                l1_sum += (a - b).abs();
            }
        }
        let mean_l1 = l1_sum / (px_n * 3) as f64;
        eprintln!("CPU <-> GPU PT parity (128x128, 16spp): mean_L1={mean_l1:.4}");
        assert!(
            mean_l1 < 0.12,
            "CPU vs GPU PT diverged severely: mean_L1={mean_l1:.4}"
        );
    }

    #[test]
    fn gpu_two_level_instancing_shares_blas_with_distinct_transforms_and_materials() {
        use jolteon_ir::{Mat4, OpenPbrParams};
        let mut scene = make_test_scene();
        let red = scene.materials.len() as u32;
        scene.materials.push(Material::from_pbr(
            "red",
            OpenPbrParams { base_color: [0.85, 0.12, 0.10], specular_roughness: 0.35, ..OpenPbrParams::default() },
        ));
        let blue = scene.materials.len() as u32;
        scene.materials.push(Material::from_pbr(
            "blue",
            OpenPbrParams { base_color: [0.10, 0.20, 0.85], specular_roughness: 0.35, ..OpenPbrParams::default() },
        ));

        // Reuse sphere mesh (mesh_idx = 1) for two distinct transformed instances with different materials.
        let mut left = scene.objects[1].clone();
        left.id = 101;
        left.name = "sphere_left".into();
        left.set_transform(Mat4::from_translation(Vec3::new(-0.9, 0.0, 0.7)));
        left.material_override = Some(red);

        let mut right = scene.objects[1].clone();
        right.id = 102;
        right.name = "sphere_right".into();
        right.set_transform(Mat4::from_translation(Vec3::new(0.9, 0.0, 0.7)));
        right.material_override = Some(blue);

        scene.objects.truncate(1); // keep floor (mesh 0)
        scene.objects.push(left);
        scene.objects.push(right);
        let b = scene.hero_bounds(false, 0);
        scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, 1.0);

        let plan = upload::plan_instanced_scene(&scene, false, 0);
        assert_eq!(plan.meshes.len(), 2, "2 unique meshes (floor + 1 shared sphere BLAS)");
        assert_eq!(plan.tlas_instances.len(), 3, "3 TLAS instances (floor + 2 spheres)");
        assert_eq!(plan.tlas_instances[1].blas_index, plan.tlas_instances[2].blas_index);

        let Some(ctx) = test_gpu_context() else { return };
        for engine in [RenderEngineKind::Realtime, RenderEngineKind::Path] {
            let cfg = RenderConfig {
                width: 96,
                height: 96,
                engine,
                spp: 4,
                denoise: jolteon_ir::DenoiseMode::Off,
                ..RenderConfig::default()
            };
            let out = render_scene_gpu(&ctx, &scene, &cfg).expect("instanced GPU render");
            let left_px = out.buffers.obj_id.iter().position(|&id| id == 101).expect("left instance visible");
            let right_px = out.buffers.obj_id.iter().position(|&id| id == 102).expect("right instance visible");
            let left_alb = out.buffers.albedo[left_px];
            let right_alb = out.buffers.albedo[right_px];
            assert!(left_alb.x > 0.7 && left_alb.z < 0.2, "left instance must be red, got {left_alb:?}");
            assert!(right_alb.z > 0.7 && right_alb.x < 0.2, "right instance must be blue, got {right_alb:?}");
        }
    }

    #[test]
    fn gpu_custom_env_spec_mips_and_bg_blur_affect_render() {
        let Some(ctx) = test_gpu_context() else { return };
        // Build a synthetic high-contrast HDRI (bright warm hotspot in +Y, dark cool sky elsewhere)
        let (ew, eh) = (128u32, 64u32);
        let mut rgba32f = vec![0.0f32; (ew * eh * 4) as usize];
        for y in 0..eh {
            for x in 0..ew {
                let i = ((y * ew + x) * 4) as usize;
                // Place bright sun spot around u=0.25 (+Y), v=0.5 (equator)
                let dx = (x as i32 - 32).abs();
                let dy = (y as i32 - 32).abs();
                let hot = dx <= 3 && dy <= 3;
                rgba32f[i] = if hot { 24.0 } else { 0.08 };
                rgba32f[i + 1] = if hot { 18.0 } else { 0.12 };
                rgba32f[i + 2] = if hot { 8.0 } else { 0.22 };
                rgba32f[i + 3] = 1.0;
            }
        }
        let tex = jolteon_ir::Texture2D::from_rgba32f("custom_hdr", ew, eh, rgba32f);

        let mut scene = make_test_scene();
        scene.lights.clear();
        let mat_idx = scene.add_material(Material::from_pbr(
            "brushed_metal",
            jolteon_ir::OpenPbrParams {
                base_color: [0.9, 0.85, 0.8],
                base_metalness: 1.0,
                specular_roughness: 0.45,
                ..jolteon_ir::OpenPbrParams::default()
            },
        ));
        // Keep only the sphere (objects[1]) centered at origin so the sky surrounds it
        let mut sphere = scene.objects[1].clone();
        sphere.id = 1;
        sphere.set_transform(jolteon_ir::Mat4::from_translation(Vec3::ZERO));
        sphere.material_override = Some(mat_idx);
        scene.objects = vec![sphere];
        // Camera looks along +Y straight toward the sphere & the +Y sky hotspot behind/around it
        scene.camera.pos = Vec3::new(0.0, -3.2, 0.0);
        scene.camera.target = Vec3::ZERO;
        scene.camera.fov_y_deg = 45.0;

        let cfg = RenderConfig {
            width: 64,
            height: 64,
            engine: RenderEngineKind::Realtime,
            denoise: jolteon_ir::DenoiseMode::Off,
            strict: false,
            ..RenderConfig::default()
        };

        scene.env = jolteon_ir::EnvConfig {
            preset: jolteon_ir::EnvPreset::Hdri(tex.clone()),
            exposure_ev: 0.0,
            rotation_deg: 0.0,
            bg_blur: 0.0,
            bg_exposure_ev: 0.0,
        };
        let sharp = render_scene_gpu(&ctx, &scene, &cfg).expect("sharp custom env GPU render");

        scene.env.bg_blur = 1.0;
        scene.env.bg_exposure_ev = -2.0;
        let blurred_dim = render_scene_gpu(&ctx, &scene, &cfg).expect("blurred/dimmed custom env GPU render");

        // Compare mean sky luminance (obj_id == 0) vs hero sphere luminance (obj_id == 1)
        let mut sky_sharp = 0.0f64;
        let mut sky_blur = 0.0f64;
        let mut sky_cnt = 0usize;
        let mut obj_sharp = 0.0f64;
        let mut obj_blur = 0.0f64;
        let mut obj_cnt = 0usize;
        for i in 0..sharp.buffers.obj_id.len() {
            if sharp.buffers.obj_id[i] == 0 {
                sky_sharp += sharp.buffers.beauty[i].luminance() as f64;
                sky_blur += blurred_dim.buffers.beauty[i].luminance() as f64;
                sky_cnt += 1;
            } else {
                obj_sharp += sharp.buffers.beauty[i].luminance() as f64;
                obj_blur += blurred_dim.buffers.beauty[i].luminance() as f64;
                obj_cnt += 1;
            }
        }
        assert!(sky_cnt > 100 && obj_cnt > 100);
        let obj_mean_sharp = obj_sharp / obj_cnt as f64;
        let obj_mean_blur = obj_blur / obj_cnt as f64;
        assert!(obj_mean_sharp > 0.05 && obj_mean_sharp.is_finite());
        // Hero sphere lighting must be invariant to bg_blur / bg_exposure_ev!
        assert!(
            (obj_mean_sharp - obj_mean_blur).abs() / obj_mean_sharp < 0.05,
            "bg_blur/bg_ev must not alter object lighting: sharp={obj_mean_sharp:.4} blur={obj_mean_blur:.4}"
        );
        // Sky background must be significantly dimmed (~4x at -2 EV)
        assert!(
            sky_blur < sky_sharp * 0.4,
            "expected dimmed/blurred sky ({sky_blur:.3}) << sharp sky ({sky_sharp:.3})"
        );
    }

    #[test]
    fn gpu_realtime_soft_shadows_and_denoiser_reduce_penumbra_noise() {
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = make_test_scene();
        scene.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::splat(0.02));
        // Raise sphere above floor so a wide overhead area light casts a soft penumbra
        scene.objects[1].set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.0, 0.0, 1.35)));
        scene.lights = vec![jolteon_ir::Light::area_rect(
            "soft_overhead",
            Vec3::new(0.5, -0.5, 3.6),
            Vec3::new(0.0, 0.0, 0.0),
            2.4,
            2.4,
            Vec3::ONE,
            90.0,
        )];
        scene.camera.pos = Vec3::new(0.0, -4.5, 2.8);
        scene.camera.target = Vec3::new(0.0, 0.0, 0.35);
        scene.camera.fov_y_deg = 42.0;

        let base_cfg = RenderConfig {
            width: 96,
            height: 96,
            engine: RenderEngineKind::Realtime,
            strict: false,
            ..RenderConfig::default()
        };
        let noisy_1 = render_scene_gpu(
            &ctx,
            &scene,
            &RenderConfig { denoise: jolteon_ir::DenoiseMode::Off, shadow_samples: 1, ..base_cfg },
        )
        .expect("1spp noisy soft shadow render");
        let denoised_1 = render_scene_gpu(
            &ctx,
            &scene,
            &RenderConfig { denoise: jolteon_ir::DenoiseMode::Atrous5x5, shadow_samples: 1, ..base_cfg },
        )
        .expect("1spp denoised soft shadow render");
        let ref_16 = render_scene_gpu(
            &ctx,
            &scene,
            &RenderConfig { denoise: jolteon_ir::DenoiseMode::Off, shadow_samples: 16, ..base_cfg },
        )
        .expect("16spp stratified soft shadow ref");

        // Compare floor pixel error (obj_id == floor) against 16-tap ground truth
        let floor_id = scene.objects[0].id;
        let mut err_noisy = 0.0f64;
        let mut err_denoised = 0.0f64;
        let mut n_floor = 0usize;
        for i in 0..ref_16.buffers.obj_id.len() {
            if ref_16.buffers.obj_id[i] == floor_id {
                let r = ref_16.buffers.beauty[i].luminance() as f64;
                let a = noisy_1.buffers.beauty[i].luminance() as f64;
                let b = denoised_1.buffers.beauty[i].luminance() as f64;
                err_noisy += (a - r).abs();
                err_denoised += (b - r).abs();
                n_floor += 1;
            }
        }
        assert!(n_floor > 500);
        let mae_noisy = err_noisy / n_floor as f64;
        let mae_denoised = err_denoised / n_floor as f64;
        eprintln!("Soft shadow floor MAE vs 16-tap ref: raw_1spp={mae_noisy:.4} denoised_1spp={mae_denoised:.4}");
        assert!(
            mae_denoised < mae_noisy * 0.75,
            "penumbra-adaptive shadow denoiser should cut floor MAE by >25%: raw={mae_noisy:.4} denoised={mae_denoised:.4}"
        );
    }

    #[test]
    fn gpu_volumetric_fog_creates_god_rays_and_distance_haze() {
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = Scene::default();
        scene.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);

        // Dark matte occluder blocking the left half of a strong directional beam so the right half
        // produces a crisp volumetric shaft (god ray) in empty air across both RT and PT engines.
        let mut p_wall = OpenPbrParams::default();
        p_wall.base_color = [0.04, 0.04, 0.05];
        p_wall.specular_roughness = 0.9;
        let mat_wall = scene.add_material(Material::from_pbr("wall", p_wall));
        let m_wall = scene.add_mesh(jolteon_cpu::fixtures::make_box("blocker", 3.0, 0.25, 4.0));
        let mut wall = SceneObject::new(1, "blocker", m_wall);
        wall.material_override = Some(mat_wall);
        // Blocker sits between light (at +Y) and camera ray on the left half (x in [-3.0, 0.0])
        wall.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(-1.5, 1.8, 0.0)));
        scene.objects.push(wall);

        // Strong directional sun in +Y/+Z shining down toward the camera (-Y/-Z)
        let sun = jolteon_ir::Light::sun("sun", Vec3::new(0.0, 0.95, 0.3).normalize(), Vec3::new(1.0, 0.92, 0.8), 16.0, 1.0);
        scene.lights.push(sun);

        scene.camera.pos = Vec3::new(0.0, -5.0, 0.0);
        scene.camera.target = Vec3::new(0.0, 0.0, 0.0);
        scene.camera.fov_y_deg = 45.0;

        let rt_cfg = RenderConfig {
            width: 64,
            height: 64,
            engine: RenderEngineKind::Realtime,
            denoise: jolteon_ir::DenoiseMode::Off,
            strict: false,
            ..RenderConfig::default()
        };
        let pt_cfg = RenderConfig {
            width: 64,
            height: 64,
            engine: RenderEngineKind::Path,
            spp: 16,
            denoise: jolteon_ir::DenoiseMode::Off,
            strict: false,
            ..RenderConfig::default()
        };

        // 1. With density == 0.0, right-side sky rays have zero radiance
        let clear_rt = render_scene_gpu(&ctx, &scene, &rt_cfg).expect("clear RT");
        let mid_y = 32usize;
        let clear_right = clear_rt.buffers.beauty[mid_y * 64 + 50].luminance();
        assert!(clear_right < 1e-4, "expected zero sky without fog, got {clear_right}");

        // 2. Enable volumetric fog with forward-scattering Henyey-Greenstein anisotropy
        scene.volume = jolteon_ir::WorldVolume {
            density: 0.08,
            color: Vec3::new(0.9, 0.92, 0.96),
            anisotropy: 0.72,
            height_falloff: 0.0,
            height_base: 0.0,
            max_distance: 14.0,
            emission: Vec3::ZERO,
        };

        let fog_rt = render_scene_gpu(&ctx, &scene, &rt_cfg).expect("fog RT");
        let fog_pt = render_scene_gpu(&ctx, &scene, &pt_cfg).expect("fog PT");

        let avg_band = |buf: &[Vec3], x0: usize, x1: usize| -> f32 {
            let mut sum = 0.0f32;
            let mut n = 0usize;
            for y in 24..40 {
                for x in x0..x1 {
                    sum += buf[y * 64 + x].luminance();
                    n += 1;
                }
            }
            sum / n.max(1) as f32
        };

        let rt_shadowed = avg_band(&fog_rt.buffers.beauty, 8, 22);
        let rt_shaft = avg_band(&fog_rt.buffers.beauty, 42, 56);
        let pt_shadowed = avg_band(&fog_pt.buffers.beauty, 8, 22);
        let pt_shaft = avg_band(&fog_pt.buffers.beauty, 42, 56);
        eprintln!(
            "Volumetric god-ray contrast: RT shaft={rt_shaft:.3} shadowed={rt_shadowed:.3} | PT shaft={pt_shaft:.3} shadowed={pt_shadowed:.3}"
        );
        assert!(
            rt_shaft > 0.15 && rt_shaft > rt_shadowed * 2.0,
            "RT volumetric shaft ({rt_shaft:.3}) should shine clearly above shadowed fog ({rt_shadowed:.3})"
        );
        assert!(
            pt_shaft > 0.15 && pt_shaft > pt_shadowed * 2.0,
            "PT volumetric shaft ({pt_shaft:.3}) should shine clearly above shadowed fog ({pt_shadowed:.3})"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_oidn3_spatial_and_temporal_end_to_end() {
        use jolteon_ir::DenoiseMode;
        if let Ok(dir) = std::env::var("JOLTEON_OIDN3_TEST_WEIGHTS_DIR") {
            if !dir.is_empty() && std::env::var_os("JOLTEON_OIDN3_WEIGHTS_DIR").is_none() {
                std::env::set_var("JOLTEON_OIDN3_WEIGHTS_DIR", dir);
            }
        }
        if jolteon_cpu::oidn3::resolve_weights_path(jolteon_cpu::oidn3::Oidn3ModelKind::Spatial).is_err()
            || jolteon_cpu::oidn3::resolve_weights_path(jolteon_cpu::oidn3::Oidn3ModelKind::Temporal).is_err()
        {
            return;
        }
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = make_test_scene();

        // 1. Path Tracer + Metal OIDN 3 Spatial
        let pt_raw = render_scene_gpu(
            &ctx,
            &scene,
            &RenderConfig {
                width: 128,
                height: 128,
                engine: RenderEngineKind::Path,
                spp: 4,
                denoise: DenoiseMode::Off,
                ..RenderConfig::default()
            },
        )
        .expect("GPU raw 4spp PT");
        let pt_oidn = render_scene_gpu(
            &ctx,
            &scene,
            &RenderConfig {
                width: 128,
                height: 128,
                engine: RenderEngineKind::Path,
                spp: 4,
                denoise: DenoiseMode::Oidn3,
                ..RenderConfig::default()
            },
        )
        .expect("GPU OIDN 3 Spatial PT");
        assert!(pt_oidn.summary.contains("+oidn3"), "expected +oidn3 tag, got: {}", pt_oidn.summary);
        assert!(pt_oidn.audit.strict_pass, "OIDN 3 PT strict failed: {:?}", pt_oidn.audit.failures);
        assert!(pt_oidn.buffers.beauty.iter().all(|c| c.x.is_finite() && c.y.is_finite() && c.z.is_finite()));
        assert_ne!(pt_raw.rgba8, pt_oidn.rgba8, "OIDN 3 spatial should denoise the raw 4spp render");

        // 2. Realtime + Metal OIDN 3 Temporal 2x Upscale (single render_scene_gpu call, 3 jittered frames)
        let rt_oidn = render_scene_gpu(
            &ctx,
            &scene,
            &RenderConfig {
                width: 128,
                height: 128,
                engine: RenderEngineKind::Realtime,
                taa_frames: 3,
                rt_render_scale: 0.5,
                denoise: DenoiseMode::Oidn3Temporal,
                ..RenderConfig::default()
            },
        )
        .expect("GPU OIDN 3 Temporal 2x upscale");
        assert!(rt_oidn.summary.contains("+oidn3t"), "expected +oidn3t tag, got: {}", rt_oidn.summary);
        assert_eq!(rt_oidn.rgba8.len(), 128 * 128 * 4);
        assert!(rt_oidn.audit.strict_pass, "OIDN 3 Temporal strict failed: {:?}", rt_oidn.audit.failures);

        // 3. Interactive / turntable multi-frame render_realtime_step_gpu at 2x and 3x upscale
        let env = BakedEnv::build(&scene.env);
        let uploaded = GpuUploadedScene::upload_scene(&ctx, &scene, &env, false, 0).expect("upload");
        let mut sess = GpuRealtimeSession::new(&ctx, 64, 64, scene.lights.len()).expect("session");
        let bounds = scene.hero_bounds(false, 0);
        for &(scale, expected_w, expected_h) in &[(0.5f32, 128u32, 128u32), (1.0 / 3.0, 128u32, 128u32)] {
            let cfg = RenderConfig {
                width: expected_w,
                height: expected_h,
                engine: RenderEngineKind::Realtime,
                rt_render_scale: scale,
                denoise: DenoiseMode::Oidn3Temporal,
                ..RenderConfig::default()
            };
            for f in 0..4u32 {
                let az = 32.0 + (f as f32) * 5.0;
                scene.camera.frame_aabb(bounds, 0.72, az, 22.0, 1.0);
                let rgba = render_realtime_step_gpu(&ctx, &uploaded, &scene, &cfg, &mut sess)
                    .expect("OIDN 3 temporal step");
                assert_eq!(rgba.len(), (expected_w * expected_h * 4) as usize);
                assert!(
                    rgba.chunks_exact(4).any(|px| px[0] > 15 && px[0] < 245),
                    "frame {f} scale={scale:.2} produced degenerate output"
                );
            }
        }
    }
}
