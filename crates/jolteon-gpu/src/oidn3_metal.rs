//! Native Apple Silicon Metal GPU runner for Intel Open Image Denoise 3 (`KPUNet`).
//!
//! Compiles `oidn3_shaders.metal` lazily on first OIDN 3 request and executes all U-Net,
//! pyramid, disocclusion, and kernel-prediction passes in a single Metal command buffer.

#![cfg(target_os = "macos")]

use crate::metal_ffi::{
    MTLSize, MetalArg, MetalBuffer, MetalCommandQueue, MetalComputePipeline, MetalDevice,
    MetalDispatch, MetalLibrary,
};
use jolteon_cpu::oidn3::math::padded_size;
use jolteon_cpu::oidn3::tza::{
    BottleneckOutWeights, DecoderBlockWeights, DecoderFinestWeights, EmbedConvWeights,
    EncoderBlockWeights, Oidn3ModelKind, Oidn3Weights, QConvWeights,
};

const OIDN3_MSL_SOURCE: &str = include_str!("oidn3_shaders.metal");

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Oidn3AutoExpParams {
    width: u32,
    height: u32,
    num_bins_w: u32,
    num_bins_h: u32,
    smoothing_weight: f32,
    manual_exposure: f32,
    color_stride_f4: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Oidn3DisoccParams {
    in_w: u32,
    in_h: u32,
    jitter_x: f32,
    jitter_y: f32,
    prev_jitter_x: f32,
    prev_jitter_y: f32,
    motion_scale: f32,
    disocc_threshold: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Oidn3EmbedParams {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    pad_w: u32,
    pad_h: u32,
    jitter_x: f32,
    jitter_y: f32,
    inv_scale_x: f32,
    inv_scale_y: f32,
    upscale_x: f32,
    upscale_y: f32,
    motion_scale: f32,
    in_c: u32,
    color_stride_f4: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Oidn3ConvParams {
    h: u32,
    w: u32,
    in_c: u32,
    out_c: u32,
    out_c_pad: u32,
    flags: u32,
    res_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Oidn3PoolParams {
    in_h: u32,
    in_w: u32,
    channels: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Oidn3PyrL0Params {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    pad_w: u32,
    pad_h: u32,
    jitter_x: f32,
    jitter_y: f32,
    inv_scale_x: f32,
    inv_scale_y: f32,
    accum_scale: f32,
    feat_c: u32,
    color_stride_f4: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Oidn3PyrDownParams {
    prev_w: u32,
    prev_h: u32,
    next_w: u32,
    next_h: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Oidn3OutFilterParams {
    fine_w: u32,
    fine_h: u32,
    coarse_w: u32,
    coarse_h: u32,
    out_w: u32,
    out_h: u32,
    feat_c: u32,
    filter_k: u32,
    flags: u32,
    dst_stride_f4: u32,
    _pad0: u32,
    _pad1: u32,
}

struct MetalEmbedWeights {
    weight: MetalBuffer,
    bias: MetalBuffer,
}

struct MetalQConv {
    in_c: u32,
    out_c: u32,
    out_c_pad: u32,
    weight_tiled: MetalBuffer,
    scale: MetalBuffer,
    bias: MetalBuffer,
}

struct MetalEncBlock {
    spat: MetalQConv,
    expd: MetalQConv,
    proj: MetalQConv,
    residual_scale: f32,
}

struct MetalBottleneckOut {
    spat: MetalQConv,
    fe: MetalQConv,
}

struct MetalDecBlock {
    spat: MetalQConv,
    expd: MetalQConv,
    proj: MetalQConv,
    residual_scale: f32,
    fe: MetalQConv,
}

struct MetalDec0 {
    spat: MetalQConv,
    expd: MetalQConv,
    fe: MetalQConv,
}

/// GPU-resident tiled weights for one OIDN 3 model (`Spatial` or `Temporal`).
pub struct Oidn3MetalWeights {
    pub kind: Oidn3ModelKind,
    pub accum_scale: f32,
    pub disocclusion_threshold: f32,
    embed_a: MetalEmbedWeights,
    embed_b: MetalEmbedWeights,
    enc: [MetalEncBlock; 4],
    enc4a: MetalQConv,
    enc4b: MetalBottleneckOut,
    dec: [MetalDecBlock; 3],
    dec0: MetalDec0,
}

struct PrivateUploader<'a> {
    device: &'a MetalDevice,
    staging: Vec<(MetalBuffer, usize)>,
}

impl<'a> PrivateUploader<'a> {
    fn new(device: &'a MetalDevice) -> Self {
        Self { device, staging: Vec::with_capacity(112) }
    }

    fn stage<T: Copy>(&mut self, data: &[T]) -> Result<MetalBuffer, String> {
        let bytes = std::mem::size_of_val(data);
        let shared = self.device.new_buffer_from_slice(data)?;
        let private = self.device.new_private_buffer_empty(bytes)?;
        self.staging.push((shared, bytes));
        Ok(private)
    }

    fn flush(self, queue: &MetalCommandQueue, dsts: &[&MetalBuffer]) -> Result<(), String> {
        debug_assert_eq!(self.staging.len(), dsts.len());
        let copies: Vec<(&MetalBuffer, &MetalBuffer, usize)> = self
            .staging
            .iter()
            .zip(dsts.iter())
            .map(|((src, len), dst)| (src, *dst, *len))
            .collect();
        queue.blit_copy_batch_sync(&copies)
    }
}

fn upload_embed(up: &mut PrivateUploader<'_>, e: &EmbedConvWeights) -> Result<MetalEmbedWeights, String> {
    Ok(MetalEmbedWeights {
        weight: up.stage(&e.weight_f16)?,
        bias: up.stage(&e.bias)?,
    })
}

/// Pack `[out_c, in_c, kh, kw]` i8 weights into tiled `[kh*kw][in_c/32][out_c_pad/32][32][32]`.
fn upload_qconv(up: &mut PrivateUploader<'_>, q: &QConvWeights) -> Result<MetalQConv, String> {
    assert_eq!(q.in_c % 32, 0, "oidn3 qconv in_c must be multiple of 32");
    let out_c_pad = q.out_c.div_ceil(32) * 32;
    let k_tiles = q.in_c / 32;
    let o_tiles = out_c_pad / 32;
    let taps = q.kh * q.kw;
    let mut tiled = vec![0i8; taps * k_tiles * o_tiles * 1024];

    for ky in 0..q.kh {
        for kx in 0..q.kw {
            let tap = ky * q.kw + kx;
            for kt in 0..k_tiles {
                for ot in 0..o_tiles {
                    let tile_base = ((tap * k_tiles + kt) * o_tiles + ot) * 1024;
                    for kl in 0..32 {
                        let ic = kt * 32 + kl;
                        for ol in 0..32 {
                            let oc = ot * 32 + ol;
                            if oc < q.out_c {
                                let src = ((oc * q.in_c + ic) * q.kh + ky) * q.kw + kx;
                                tiled[tile_base + kl * 32 + ol] = q.weight_i8[src];
                            }
                        }
                    }
                }
            }
        }
    }

    let mut scale_pad = vec![0.0f32; out_c_pad];
    scale_pad[..q.out_c].copy_from_slice(&q.scale);
    let mut bias_pad = vec![0.0f32; out_c_pad];
    bias_pad[..q.out_c].copy_from_slice(&q.bias);

    Ok(MetalQConv {
        in_c: q.in_c as u32,
        out_c: q.out_c as u32,
        out_c_pad: out_c_pad as u32,
        weight_tiled: up.stage(&tiled)?,
        scale: up.stage(&scale_pad)?,
        bias: up.stage(&bias_pad)?,
    })
}

fn upload_enc(up: &mut PrivateUploader<'_>, b: &EncoderBlockWeights) -> Result<MetalEncBlock, String> {
    Ok(MetalEncBlock {
        spat: upload_qconv(up, &b.spat)?,
        expd: upload_qconv(up, &b.expd)?,
        proj: upload_qconv(up, &b.proj)?,
        residual_scale: b.residual_scale,
    })
}

fn upload_bottleneck_out(
    up: &mut PrivateUploader<'_>,
    b: &BottleneckOutWeights,
) -> Result<MetalBottleneckOut, String> {
    Ok(MetalBottleneckOut {
        spat: upload_qconv(up, &b.spat)?,
        fe: upload_qconv(up, &b.fe)?,
    })
}

fn upload_dec(up: &mut PrivateUploader<'_>, b: &DecoderBlockWeights) -> Result<MetalDecBlock, String> {
    Ok(MetalDecBlock {
        spat: upload_qconv(up, &b.spat)?,
        expd: upload_qconv(up, &b.expd)?,
        proj: upload_qconv(up, &b.proj)?,
        residual_scale: b.residual_scale,
        fe: upload_qconv(up, &b.fe)?,
    })
}

fn upload_dec0(up: &mut PrivateUploader<'_>, b: &DecoderFinestWeights) -> Result<MetalDec0, String> {
    Ok(MetalDec0 {
        spat: upload_qconv(up, &b.spat)?,
        expd: upload_qconv(up, &b.expd)?,
        fe: upload_qconv(up, &b.fe)?,
    })
}

impl Oidn3MetalWeights {
    pub fn upload(
        device: &MetalDevice,
        queue: &MetalCommandQueue,
        w: &Oidn3Weights,
    ) -> Result<Self, String> {
        let mut up = PrivateUploader::new(device);
        let me = Self {
            kind: w.kind,
            accum_scale: w.accum_scale,
            disocclusion_threshold: w.disocclusion_threshold,
            embed_a: upload_embed(&mut up, &w.embed_a)?,
            embed_b: upload_embed(&mut up, &w.embed_b)?,
            enc: [
                upload_enc(&mut up, &w.enc[0])?,
                upload_enc(&mut up, &w.enc[1])?,
                upload_enc(&mut up, &w.enc[2])?,
                upload_enc(&mut up, &w.enc[3])?,
            ],
            enc4a: upload_qconv(&mut up, &w.enc4a)?,
            enc4b: upload_bottleneck_out(&mut up, &w.enc4b)?,
            dec: [
                upload_dec(&mut up, &w.dec[0])?,
                upload_dec(&mut up, &w.dec[1])?,
                upload_dec(&mut up, &w.dec[2])?,
            ],
            dec0: upload_dec0(&mut up, &w.dec0)?,
        };
        let mut dsts: Vec<&MetalBuffer> = Vec::with_capacity(up.staging.len());
        let push_emb = |v: &mut Vec<&'static MetalBuffer>, _: &MetalEmbedWeights| { let _ = v; };
        let _ = push_emb;
        fn push_q<'a>(v: &mut Vec<&'a MetalBuffer>, q: &'a MetalQConv) {
            v.push(&q.weight_tiled);
            v.push(&q.scale);
            v.push(&q.bias);
        }
        dsts.push(&me.embed_a.weight);
        dsts.push(&me.embed_a.bias);
        dsts.push(&me.embed_b.weight);
        dsts.push(&me.embed_b.bias);
        for b in &me.enc {
            push_q(&mut dsts, &b.spat);
            push_q(&mut dsts, &b.expd);
            push_q(&mut dsts, &b.proj);
        }
        push_q(&mut dsts, &me.enc4a);
        push_q(&mut dsts, &me.enc4b.spat);
        push_q(&mut dsts, &me.enc4b.fe);
        for b in &me.dec {
            push_q(&mut dsts, &b.spat);
            push_q(&mut dsts, &b.expd);
            push_q(&mut dsts, &b.proj);
            push_q(&mut dsts, &b.fe);
        }
        push_q(&mut dsts, &me.dec0.spat);
        push_q(&mut dsts, &me.dec0.expd);
        push_q(&mut dsts, &me.dec0.fe);
        up.flush(queue, &dsts)?;
        Ok(me)
    }
}

/// Lazily compiled Metal compute pipelines for OIDN 3.
pub struct Oidn3MetalPipelines {
    _lib: MetalLibrary,
    autoexp_bins: MetalComputePipeline,
    autoexp_reduce: MetalComputePipeline,
    disocclusion: MetalComputePipeline,
    embed_spatial: MetalComputePipeline,
    embed_temporal: MetalComputePipeline,
    conv3x3_u8_8x8x64: MetalComputePipeline,
    conv3x3_u8_16x8x32: MetalComputePipeline,
    conv1x1_u8_64x64: MetalComputePipeline,
    conv1x1_u8_64x32: MetalComputePipeline,
    conv1x1_fe_e3m4_64x64: MetalComputePipeline,
    conv1x1_fe_e3m4_64x32: MetalComputePipeline,
    max_pool2d_u8: MetalComputePipeline,
    pyr_l0_spatial: MetalComputePipeline,
    pyr_l0_temporal: MetalComputePipeline,
    pyr_down: MetalComputePipeline,
    output_filter: MetalComputePipeline,
    pub pad_border: MetalComputePipeline,
    pub crop_border: MetalComputePipeline,
}

impl Oidn3MetalPipelines {
    pub fn compile(device: &MetalDevice) -> Result<Self, String> {
        let lib = device.new_library_with_source(OIDN3_MSL_SOURCE)?;
        let p = |name: &str| device.new_compute_pipeline(&lib, name);
        Ok(Self {
            autoexp_bins: p("oidn3_autoexposure_bins")?,
            autoexp_reduce: p("oidn3_autoexposure_reduce")?,
            disocclusion: p("oidn3_disocclusion")?,
            embed_spatial: p("oidn3_embed_spatial")?,
            embed_temporal: p("oidn3_embed_temporal")?,
            conv3x3_u8_8x8x64: p("oidn3_conv3x3_u8_8x8x64")?,
            conv3x3_u8_16x8x32: p("oidn3_conv3x3_u8_16x8x32")?,
            conv1x1_u8_64x64: p("oidn3_conv1x1_u8_64x64")?,
            conv1x1_u8_64x32: p("oidn3_conv1x1_u8_64x32")?,
            conv1x1_fe_e3m4_64x64: p("oidn3_conv1x1_fe_e3m4_64x64")?,
            conv1x1_fe_e3m4_64x32: p("oidn3_conv1x1_fe_e3m4_64x32")?,
            max_pool2d_u8: p("oidn3_max_pool2d_u8")?,
            pyr_l0_spatial: p("oidn3_pyramid_l0_spatial")?,
            pyr_l0_temporal: p("oidn3_pyramid_l0_temporal")?,
            pyr_down: p("oidn3_pyramid_downsample")?,
            output_filter: p("oidn3_output_filter")?,
            pad_border: p("oidn3_pad_border")?,
            crop_border: p("oidn3_crop_border")?,
            _lib: lib,
        })
    }
}

/// Reusable GPU activation & history workspace for OIDN 3 execution.
pub struct Oidn3MetalWorkspace {
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    pad_w: usize,
    pad_h: usize,
    temporal: bool,

    // Autoexposure
    autoexp_bins: MetalBuffer,
    exposure_buf: MetalBuffer,

    // U-Net skip tensors (u8 HWC)
    skip0: MetalBuffer, // [pad_h/2, pad_w/2, 128]
    skip1: MetalBuffer, // [pad_h/4, pad_w/4, 96]
    skip2: MetalBuffer, // [pad_h/8, pad_w/8, 96]
    skip3: MetalBuffer, // [pad_h/16, pad_w/16, 128]

    // Scratch u8 activation buffers (sized for max level = dec0 expd 256 ch at pad_h/2 x pad_w/2)
    act_a: MetalBuffer,
    act_b: MetalBuffer,
    act_c: MetalBuffer,

    // E3M4 predicted feature tensors [L0..L4]
    fe: [MetalBuffer; 5],

    // 5-level half4 input pyramid + 4-level half4 filtered output pyramid (L1..L4)
    pyr: [MetalBuffer; 5],
    filt: [MetalBuffer; 4], // index 0=L1, 1=L2, 2=L3, 3=L4

    // Temporal recurrence buffers (allocated only when `temporal == true`, else dummy 16-byte)
    disocc_pack: MetalBuffer,
    ddepth_a: MetalBuffer,
    ddepth_b: MetalBuffer,
    warped_out: MetalBuffer,
    warped_hid: MetalBuffer,
    hist_out: MetalBuffer,
    hist_hid: MetalBuffer,

    // Uniform parameter buffers (persistent for single-command-buffer chain)
    u_autoexp: MetalBuffer,
    u_disocc: MetalBuffer,
    u_embed: MetalBuffer,
    u_convs: Vec<MetalBuffer>,
    u_pools: [MetalBuffer; 4],
    u_pyr_l0: MetalBuffer,
    u_pyr_down: [MetalBuffer; 4],
    u_out_filt: [MetalBuffer; 5],

    // Temporal state tracking
    pub frame_index: u64,
    pub prev_jitter: [f32; 2],
    pub prev_auto_exp: bool,
}

impl Oidn3MetalWorkspace {
    pub fn new(
        device: &MetalDevice,
        queue: &MetalCommandQueue,
        in_w: usize,
        in_h: usize,
        out_w: usize,
        out_h: usize,
        temporal: bool,
    ) -> Result<Self, String> {
        let (pad_h, pad_w) = padded_size(out_h, out_w);
        let h0 = pad_h / 2;
        let w0 = pad_w / 2;
        let h1 = h0 / 2;
        let w1 = w0 / 2;
        let h2 = h1 / 2;
        let w2 = w1 / 2;
        let h3 = h2 / 2;
        let w3 = w2 / 2;

        let nb_h = in_h.div_ceil(16);
        let nb_w = in_w.div_ceil(16);
        let autoexp_bins = device.new_private_buffer_empty((nb_h * nb_w * 4).max(16))?;
        let exposure_buf = device.new_buffer_from_slice(&[1.0f32])?;

        let skip0 = device.new_private_buffer_empty(h0 * w0 * 128)?;
        let skip1 = device.new_private_buffer_empty(h1 * w1 * 96)?;
        let skip2 = device.new_private_buffer_empty(h2 * w2 * 96)?;
        let skip3 = device.new_private_buffer_empty(h3 * w3 * 128)?;

        // Max u8 scratch: dec0 expd = 256 ch at h0 x w0; spat/proj = 128 ch at h0 x w0
        let act_a = device.new_private_buffer_empty(h0 * w0 * 192)?;
        let act_b = device.new_private_buffer_empty(h0 * w0 * 256)?;
        let act_c = device.new_private_buffer_empty(h0 * w0 * 128)?;

        let fe_ch: [usize; 5] = if temporal {
            [30, 14, 14, 14, 9]
        } else {
            [30, 30, 30, 30, 25]
        };
        let fe = [
            device.new_private_buffer_empty(pad_h * pad_w * fe_ch[0])?,
            device.new_private_buffer_empty((pad_h >> 1) * (pad_w >> 1) * fe_ch[1])?,
            device.new_private_buffer_empty((pad_h >> 2) * (pad_w >> 2) * fe_ch[2])?,
            device.new_private_buffer_empty((pad_h >> 3) * (pad_w >> 3) * fe_ch[3])?,
            device.new_private_buffer_empty((pad_h >> 4) * (pad_w >> 4) * fe_ch[4])?,
        ];

        // half4 = 8 bytes per pixel
        let pyr = [
            device.new_private_buffer_empty(pad_h * pad_w * 8)?,
            device.new_private_buffer_empty((pad_h >> 1) * (pad_w >> 1) * 8)?,
            device.new_private_buffer_empty((pad_h >> 2) * (pad_w >> 2) * 8)?,
            device.new_private_buffer_empty((pad_h >> 3) * (pad_w >> 3) * 8)?,
            device.new_private_buffer_empty((pad_h >> 4) * (pad_w >> 4) * 8)?,
        ];
        let filt = [
            device.new_private_buffer_empty((pad_h >> 1) * (pad_w >> 1) * 8)?,
            device.new_private_buffer_empty((pad_h >> 2) * (pad_w >> 2) * 8)?,
            device.new_private_buffer_empty((pad_h >> 3) * (pad_w >> 3) * 8)?,
            device.new_private_buffer_empty((pad_h >> 4) * (pad_w >> 4) * 8)?,
        ];

        let (disocc_pack, ddepth_a, ddepth_b, warped_out, warped_hid, hist_out, hist_hid) =
            if temporal {
                (
                    device.new_private_buffer_empty(in_h * in_w * 8)?,
                    device.new_private_buffer_empty(in_h * in_w * 4)?,
                    device.new_private_buffer_empty(in_h * in_w * 4)?,
                    device.new_private_buffer_empty(out_h * out_w * 8)?,
                    device.new_private_buffer_empty(out_h * out_w * 8)?,
                    device.new_private_buffer_empty(out_h * out_w * 8)?,
                    device.new_private_buffer_empty(out_h * out_w * 8)?,
                )
            } else {
                (
                    device.new_private_buffer_empty(16)?,
                    device.new_private_buffer_empty(16)?,
                    device.new_private_buffer_empty(16)?,
                    device.new_private_buffer_empty(16)?,
                    device.new_private_buffer_empty(16)?,
                    device.new_private_buffer_empty(16)?,
                    device.new_private_buffer_empty(16)?,
                )
            };
        if temporal {
            let in_bytes = in_h * in_w * 4;
            let out_bytes = out_h * out_w * 8;
            queue.blit_zero_batch_sync(&[
                (&ddepth_a, in_bytes),
                (&ddepth_b, in_bytes),
                (&hist_out, out_bytes),
                (&hist_hid, out_bytes),
            ])?;
        }

        // Allocate uniform slots: 29 conv passes total across the U-Net
        // enc0..3 (3*4=12) + enc4a (1) + enc4b (2) + dec3..1 (4*3=12) + dec0 (3) = 30 conv passes
        let mut u_convs = Vec::with_capacity(30);
        for _ in 0..30 {
            u_convs.push(device.new_buffer_from_slice(&[Oidn3ConvParams::default()])?);
        }

        Ok(Self {
            in_w,
            in_h,
            out_w,
            out_h,
            pad_w,
            pad_h,
            temporal,
            autoexp_bins,
            exposure_buf,
            skip0,
            skip1,
            skip2,
            skip3,
            act_a,
            act_b,
            act_c,
            fe,
            pyr,
            filt,
            disocc_pack,
            ddepth_a,
            ddepth_b,
            warped_out,
            warped_hid,
            hist_out,
            hist_hid,
            u_autoexp: device.new_buffer_from_slice(&[Oidn3AutoExpParams::default()])?,
            u_disocc: device.new_buffer_from_slice(&[Oidn3DisoccParams::default()])?,
            u_embed: device.new_buffer_from_slice(&[Oidn3EmbedParams::default()])?,
            u_convs,
            u_pools: [
                device.new_buffer_from_slice(&[Oidn3PoolParams::default()])?,
                device.new_buffer_from_slice(&[Oidn3PoolParams::default()])?,
                device.new_buffer_from_slice(&[Oidn3PoolParams::default()])?,
                device.new_buffer_from_slice(&[Oidn3PoolParams::default()])?,
            ],
            u_pyr_l0: device.new_buffer_from_slice(&[Oidn3PyrL0Params::default()])?,
            u_pyr_down: [
                device.new_buffer_from_slice(&[Oidn3PyrDownParams::default()])?,
                device.new_buffer_from_slice(&[Oidn3PyrDownParams::default()])?,
                device.new_buffer_from_slice(&[Oidn3PyrDownParams::default()])?,
                device.new_buffer_from_slice(&[Oidn3PyrDownParams::default()])?,
            ],
            u_out_filt: [
                device.new_buffer_from_slice(&[Oidn3OutFilterParams::default()])?,
                device.new_buffer_from_slice(&[Oidn3OutFilterParams::default()])?,
                device.new_buffer_from_slice(&[Oidn3OutFilterParams::default()])?,
                device.new_buffer_from_slice(&[Oidn3OutFilterParams::default()])?,
                device.new_buffer_from_slice(&[Oidn3OutFilterParams::default()])?,
            ],
            frame_index: 0,
            prev_jitter: [0.0, 0.0],
            prev_auto_exp: false,
        })
    }

    pub fn matches(&self, in_w: usize, in_h: usize, out_w: usize, out_h: usize, temporal: bool) -> bool {
        self.in_w == in_w
            && self.in_h == in_h
            && self.out_w == out_w
            && self.out_h == out_h
            && self.temporal == temporal
    }

    pub fn history_output_buf(&self) -> &MetalBuffer {
        &self.hist_out
    }

    pub fn reset_history(&mut self, queue: &MetalCommandQueue) -> Result<(), String> {
        self.frame_index = 0;
        self.prev_jitter = [0.0, 0.0];
        self.prev_auto_exp = false;
        if self.temporal {
            let in_bytes = self.in_h * self.in_w * 4;
            let out_bytes = self.out_h * self.out_w * 8;
            queue.blit_zero_batch_sync(&[
                (&self.ddepth_a, in_bytes),
                (&self.ddepth_b, in_bytes),
                (&self.hist_out, out_bytes),
                (&self.hist_hid, out_bytes),
            ])?;
        }
        Ok(())
    }
}

#[inline]
fn tg_2d(w: usize, h: usize) -> (MTLSize, MTLSize) {
    (
        MTLSize { width: w, height: h, depth: 1 },
        MTLSize { width: 8, height: 8, depth: 1 },
    )
}

/// Populate the 30 U-Net conv + 4 pool + 4 pyramid downsample + 5 output filter uniforms.
fn prepare_backbone_uniforms(
    ws: &mut Oidn3MetalWorkspace,
    w: &Oidn3MetalWeights,
    dst_stride_f4: u32,
) {
    let pad_h = ws.pad_h;
    let pad_w = ws.pad_w;
    let h0 = pad_h / 2;
    let w0 = pad_w / 2;
    let h1 = h0 / 2;
    let w1 = w0 / 2;
    let h2 = h1 / 2;
    let w2 = w1 / 2;
    let h3 = h2 / 2;
    let w3 = w2 / 2;
    let h4 = h3 / 2;
    let w4 = w3 / 2;

    let set_c = |buf: &mut MetalBuffer, h: usize, w_dim: usize, q: &MetalQConv, flags: u32, res_scale: f32| {
        buf.as_mut_slice::<Oidn3ConvParams>(1)[0] = Oidn3ConvParams {
            h: h as u32,
            w: w_dim as u32,
            in_c: q.in_c,
            out_c: q.out_c,
            out_c_pad: q.out_c_pad,
            flags,
            res_scale,
            _pad: 0,
        };
    };

    let enc_dims = [(h0, w0), (h1, w1), (h2, w2), (h3, w3)];
    let mut ci = 0usize;
    for (ei, &(eh, ew)) in enc_dims.iter().enumerate() {
        let blk = &w.enc[ei];
        set_c(&mut ws.u_convs[ci], eh, ew, &blk.spat, 0, 0.0);
        ci += 1;
        set_c(&mut ws.u_convs[ci], eh, ew, &blk.expd, 0, 0.0);
        ci += 1;
        set_c(&mut ws.u_convs[ci], eh, ew, &blk.proj, 2, blk.residual_scale);
        ci += 1;
        ws.u_pools[ei].as_mut_slice::<Oidn3PoolParams>(1)[0] = Oidn3PoolParams {
            in_h: eh as u32,
            in_w: ew as u32,
            channels: blk.proj.out_c,
            _pad: 0,
        };
    }

    // Bottleneck: enc4a, enc4b.spat, enc4b.fe
    set_c(&mut ws.u_convs[ci], h4, w4, &w.enc4a, 0, 0.0);
    ci += 1;
    set_c(&mut ws.u_convs[ci], h4, w4, &w.enc4b.spat, 0, 0.0);
    ci += 1;
    set_c(&mut ws.u_convs[ci], h4, w4, &w.enc4b.fe, 0, 0.0);
    ci += 1;

    // Decoder dec3, dec2, dec1 (flags=1 for fused up_add on spat_conv)
    let dec_dims = [(h3, w3), (h2, w2), (h1, w1)];
    for (di, &(dh, dw)) in dec_dims.iter().enumerate() {
        let blk = &w.dec[di];
        set_c(&mut ws.u_convs[ci], dh, dw, &blk.spat, 1, 0.0);
        ci += 1;
        set_c(&mut ws.u_convs[ci], dh, dw, &blk.expd, 0, 0.0);
        ci += 1;
        set_c(&mut ws.u_convs[ci], dh, dw, &blk.proj, 2, blk.residual_scale);
        ci += 1;
        set_c(&mut ws.u_convs[ci], dh, dw, &blk.fe, 0, 0.0);
        ci += 1;
    }

    // dec0 (spat w/ up_add, expd, fe)
    set_c(&mut ws.u_convs[ci], h0, w0, &w.dec0.spat, 1, 0.0);
    ci += 1;
    set_c(&mut ws.u_convs[ci], h0, w0, &w.dec0.expd, 0, 0.0);
    ci += 1;
    set_c(&mut ws.u_convs[ci], h0, w0, &w.dec0.fe, 0, 0.0);
    ci += 1;
    debug_assert_eq!(ci, 30);

    // Pyramid downsamples (L0->L1, L1->L2, L2->L3, L3->L4)
    for (l, slot) in ws.u_pyr_down.iter_mut().enumerate() {
        slot.as_mut_slice::<Oidn3PyrDownParams>(1)[0] = Oidn3PyrDownParams {
            prev_w: (pad_w >> l) as u32,
            prev_h: (pad_h >> l) as u32,
            next_w: (pad_w >> (l + 1)) as u32,
            next_h: (pad_h >> (l + 1)) as u32,
        };
    }

    // Output filters (index 4=L4 coarsest, 3..1=middle, 0=L0 finest)
    let k = w.kind.filter_k() as u32;
    let fe_ch = [
        w.dec0.fe.out_c / 4,
        w.dec[2].fe.out_c / 4,
        w.dec[1].fe.out_c / 4,
        w.dec[0].fe.out_c / 4,
        w.enc4b.fe.out_c / 4,
    ];
    ws.u_out_filt[4].as_mut_slice::<Oidn3OutFilterParams>(1)[0] = Oidn3OutFilterParams {
        fine_w: (pad_w >> 4) as u32,
        fine_h: (pad_h >> 4) as u32,
        coarse_w: 0,
        coarse_h: 0,
        out_w: (pad_w >> 4) as u32,
        out_h: (pad_h >> 4) as u32,
        feat_c: fe_ch[4],
        filter_k: k,
        flags: 0,
        dst_stride_f4: 1,
        _pad0: 0,
        _pad1: 0,
    };
    for lvl in (1..=3usize).rev() {
        ws.u_out_filt[lvl].as_mut_slice::<Oidn3OutFilterParams>(1)[0] = Oidn3OutFilterParams {
            fine_w: (pad_w >> lvl) as u32,
            fine_h: (pad_h >> lvl) as u32,
            coarse_w: (pad_w >> (lvl + 1)) as u32,
            coarse_h: (pad_h >> (lvl + 1)) as u32,
            out_w: (pad_w >> lvl) as u32,
            out_h: (pad_h >> lvl) as u32,
            feat_c: fe_ch[lvl],
            filter_k: k,
            flags: 1, // blend_coarse
            dst_stride_f4: 1,
            _pad0: 0,
            _pad1: 0,
        };
    }
    let l0_flags = 1u32 | 2u32 | 8u32 | if ws.temporal { 4u32 } else { 0u32 };
    ws.u_out_filt[0].as_mut_slice::<Oidn3OutFilterParams>(1)[0] = Oidn3OutFilterParams {
        fine_w: pad_w as u32,
        fine_h: pad_h as u32,
        coarse_w: (pad_w >> 1) as u32,
        coarse_h: (pad_h >> 1) as u32,
        out_w: ws.out_w as u32,
        out_h: ws.out_h as u32,
        feat_c: fe_ch[0],
        filter_k: k,
        flags: l0_flags,
        dst_stride_f4,
        _pad0: 0,
        _pad1: 0,
    };
}

/// Dispatch the shared U-Net + Pyramid Downsample + OutputFilter passes along with caller's
/// preamble (autoexposure + disocclusion + embed) and pyramid L0 pass in ONE command buffer.
#[allow(clippy::too_many_arguments)]
fn execute_full_graph<'a>(
    queue: &MetalCommandQueue,
    pipes: &'a Oidn3MetalPipelines,
    weights: &'a Oidn3MetalWeights,
    ws: &'a Oidn3MetalWorkspace,
    color_buf: &'a MetalBuffer,
    albedo_or_dalb: &'a MetalBuffer,
    normal_or_salb: &'a MetalBuffer,
    nrm_rgh_buf: Option<&'a MetalBuffer>,
    depth_buf: Option<&'a MetalBuffer>,
    motion_buf: Option<&'a MetalBuffer>,
    dst_f4_buf: &'a MetalBuffer,
    preamble: &[MetalDispatch<'a>],
    epilogue: &[MetalDispatch<'a>],
) -> Result<(), String> {
    let pad_h = ws.pad_h;
    let pad_w = ws.pad_w;
    let h0 = pad_h / 2;
    let w0 = pad_w / 2;
    let h1 = h0 / 2;
    let w1 = w0 / 2;
    let h2 = h1 / 2;
    let w2 = w1 / 2;
    let h3 = h2 / 2;
    let w3 = w2 / 2;
    let h4 = h3 / 2;
    let w4 = w3 / 2;
    let nb_h = ws.in_h.div_ceil(16);
    let nb_w = ws.in_w.div_ceil(16);

    // Pre-build argument arrays on the stack so references stay valid for the single chain dispatch.
    let a_autoexp_bins = [
        MetalArg::Buffer(&ws.u_autoexp),
        MetalArg::Buffer(color_buf),
        MetalArg::Buffer(&ws.autoexp_bins),
    ];
    let a_autoexp_red = [
        MetalArg::Buffer(&ws.u_autoexp),
        MetalArg::Buffer(&ws.autoexp_bins),
        MetalArg::Buffer(&ws.exposure_buf),
    ];

    let even = ws.frame_index.is_multiple_of(2);
    let (prev_dd, cur_dd) = if even {
        (&ws.ddepth_a, &ws.ddepth_b)
    } else {
        (&ws.ddepth_b, &ws.ddepth_a)
    };
    let a_disocc = [
        MetalArg::Buffer(&ws.u_disocc),
        MetalArg::Buffer(depth_buf.unwrap_or(&ws.ddepth_a)),
        MetalArg::Buffer(motion_buf.unwrap_or(&ws.ddepth_a)),
        MetalArg::Buffer(prev_dd),
        MetalArg::Buffer(&ws.disocc_pack),
        MetalArg::Buffer(cur_dd),
    ];

    let a_embed_sp = [
        MetalArg::Buffer(&ws.u_embed),
        MetalArg::Buffer(color_buf),
        MetalArg::Buffer(albedo_or_dalb),
        MetalArg::Buffer(normal_or_salb),
        MetalArg::Buffer(&ws.exposure_buf),
        MetalArg::Buffer(&weights.embed_a.weight),
        MetalArg::Buffer(&weights.embed_a.bias),
        MetalArg::Buffer(&weights.embed_b.weight),
        MetalArg::Buffer(&weights.embed_b.bias),
        MetalArg::Buffer(&ws.skip0),
    ];
    let a_embed_tmp = [
        MetalArg::Buffer(&ws.u_embed),
        MetalArg::Buffer(color_buf),
        MetalArg::Buffer(albedo_or_dalb),
        MetalArg::Buffer(normal_or_salb),
        MetalArg::Buffer(nrm_rgh_buf.unwrap_or(normal_or_salb)),
        MetalArg::Buffer(motion_buf.unwrap_or(normal_or_salb)),
        MetalArg::Buffer(&ws.disocc_pack),
        MetalArg::Buffer(&ws.hist_out),
        MetalArg::Buffer(&ws.hist_hid),
        MetalArg::Buffer(&ws.warped_out),
        MetalArg::Buffer(&ws.warped_hid),
        MetalArg::Buffer(&ws.exposure_buf),
        MetalArg::Buffer(&weights.embed_a.weight),
        MetalArg::Buffer(&weights.embed_a.bias),
        MetalArg::Buffer(&weights.embed_b.weight),
        MetalArg::Buffer(&weights.embed_b.bias),
        MetalArg::Buffer(&ws.skip0),
    ];

    // Helper functions with explicit lifetimes for stack-allocated argument arrays
    fn conv3_args<'a>(
        u: &'a MetalBuffer,
        src: &'a MetalBuffer,
        up: &'a MetalBuffer,
        q: &'a MetalQConv,
        dst: &'a MetalBuffer,
    ) -> [MetalArg<'a>; 7] {
        [
            MetalArg::Buffer(u),
            MetalArg::Buffer(src),
            MetalArg::Buffer(up),
            MetalArg::Buffer(&q.weight_tiled),
            MetalArg::Buffer(&q.scale),
            MetalArg::Buffer(&q.bias),
            MetalArg::Buffer(dst),
        ]
    }
    fn conv1_args<'a>(
        u: &'a MetalBuffer,
        src: &'a MetalBuffer,
        res: &'a MetalBuffer,
        q: &'a MetalQConv,
        dst: &'a MetalBuffer,
    ) -> [MetalArg<'a>; 7] {
        [
            MetalArg::Buffer(u),
            MetalArg::Buffer(src),
            MetalArg::Buffer(res),
            MetalArg::Buffer(&q.weight_tiled),
            MetalArg::Buffer(&q.scale),
            MetalArg::Buffer(&q.bias),
            MetalArg::Buffer(dst),
        ]
    }
    fn fe_args<'a>(
        u: &'a MetalBuffer,
        src: &'a MetalBuffer,
        q: &'a MetalQConv,
        dst: &'a MetalBuffer,
    ) -> [MetalArg<'a>; 6] {
        [
            MetalArg::Buffer(u),
            MetalArg::Buffer(src),
            MetalArg::Buffer(&q.weight_tiled),
            MetalArg::Buffer(&q.scale),
            MetalArg::Buffer(&q.bias),
            MetalArg::Buffer(dst),
        ]
    }
    fn pool_args<'a>(
        u: &'a MetalBuffer,
        src: &'a MetalBuffer,
        dst: &'a MetalBuffer,
    ) -> [MetalArg<'a>; 3] {
        [
            MetalArg::Buffer(u),
            MetalArg::Buffer(src),
            MetalArg::Buffer(dst),
        ]
    }

    // enc0: skip0 -> act_a -> act_b -> act_c -> pool -> skip1
    let a_e0_s = conv3_args(&ws.u_convs[0], &ws.skip0, &ws.skip0, &weights.enc[0].spat, &ws.act_a);
    let a_e0_e = conv1_args(&ws.u_convs[1], &ws.act_a, &ws.act_a, &weights.enc[0].expd, &ws.act_b);
    let a_e0_p = conv1_args(&ws.u_convs[2], &ws.act_b, &ws.act_a, &weights.enc[0].proj, &ws.act_c);
    let a_e0_pool = pool_args(&ws.u_pools[0], &ws.act_c, &ws.skip1);

    // enc1: skip1 -> act_a -> act_b -> act_c -> pool -> skip2
    let a_e1_s = conv3_args(&ws.u_convs[3], &ws.skip1, &ws.skip1, &weights.enc[1].spat, &ws.act_a);
    let a_e1_e = conv1_args(&ws.u_convs[4], &ws.act_a, &ws.act_a, &weights.enc[1].expd, &ws.act_b);
    let a_e1_p = conv1_args(&ws.u_convs[5], &ws.act_b, &ws.act_a, &weights.enc[1].proj, &ws.act_c);
    let a_e1_pool = pool_args(&ws.u_pools[1], &ws.act_c, &ws.skip2);

    // enc2: skip2 -> act_a -> act_b -> act_c -> pool -> skip3
    let a_e2_s = conv3_args(&ws.u_convs[6], &ws.skip2, &ws.skip2, &weights.enc[2].spat, &ws.act_a);
    let a_e2_e = conv1_args(&ws.u_convs[7], &ws.act_a, &ws.act_a, &weights.enc[2].expd, &ws.act_b);
    let a_e2_p = conv1_args(&ws.u_convs[8], &ws.act_b, &ws.act_a, &weights.enc[2].proj, &ws.act_c);
    let a_e2_pool = pool_args(&ws.u_pools[2], &ws.act_c, &ws.skip3);

    // enc3: skip3 -> act_a -> act_b -> act_c -> pool -> act_a (reuse act_a for x4_in)
    let a_e3_s = conv3_args(&ws.u_convs[9], &ws.skip3, &ws.skip3, &weights.enc[3].spat, &ws.act_a);
    let a_e3_e = conv1_args(&ws.u_convs[10], &ws.act_a, &ws.act_a, &weights.enc[3].expd, &ws.act_b);
    let a_e3_p = conv1_args(&ws.u_convs[11], &ws.act_b, &ws.act_a, &weights.enc[3].proj, &ws.act_c);
    let a_e3_pool = pool_args(&ws.u_pools[3], &ws.act_c, &ws.act_a);

    // Bottleneck: act_a -> enc4a -> act_b -> enc4b.spat -> act_c; enc4b.fe -> fe[4]
    let a_e4a = conv3_args(&ws.u_convs[12], &ws.act_a, &ws.act_a, &weights.enc4a, &ws.act_b);
    let a_e4b_s = conv3_args(&ws.u_convs[13], &ws.act_b, &ws.act_b, &weights.enc4b.spat, &ws.act_c);
    let a_e4b_fe = fe_args(&ws.u_convs[14], &ws.act_c, &weights.enc4b.fe, &ws.fe[4]);

    // dec3: up(act_c)+skip3 -> act_a -> act_b -> act_c; fe -> fe[3]
    let a_d3_s = conv3_args(&ws.u_convs[15], &ws.skip3, &ws.act_c, &weights.dec[0].spat, &ws.act_a);
    let a_d3_e = conv1_args(&ws.u_convs[16], &ws.act_a, &ws.act_a, &weights.dec[0].expd, &ws.act_b);
    let a_d3_p = conv1_args(&ws.u_convs[17], &ws.act_b, &ws.act_a, &weights.dec[0].proj, &ws.act_c);
    let a_d3_fe = fe_args(&ws.u_convs[18], &ws.act_c, &weights.dec[0].fe, &ws.fe[3]);

    // dec2: up(act_c)+skip2 -> act_a -> act_b -> act_c; fe -> fe[2]
    let a_d2_s = conv3_args(&ws.u_convs[19], &ws.skip2, &ws.act_c, &weights.dec[1].spat, &ws.act_a);
    let a_d2_e = conv1_args(&ws.u_convs[20], &ws.act_a, &ws.act_a, &weights.dec[1].expd, &ws.act_b);
    let a_d2_p = conv1_args(&ws.u_convs[21], &ws.act_b, &ws.act_a, &weights.dec[1].proj, &ws.act_c);
    let a_d2_fe = fe_args(&ws.u_convs[22], &ws.act_c, &weights.dec[1].fe, &ws.fe[2]);

    // dec1: up(act_c)+skip1 -> act_a -> act_b -> act_c; fe -> fe[1]
    let a_d1_s = conv3_args(&ws.u_convs[23], &ws.skip1, &ws.act_c, &weights.dec[2].spat, &ws.act_a);
    let a_d1_e = conv1_args(&ws.u_convs[24], &ws.act_a, &ws.act_a, &weights.dec[2].expd, &ws.act_b);
    let a_d1_p = conv1_args(&ws.u_convs[25], &ws.act_b, &ws.act_a, &weights.dec[2].proj, &ws.act_c);
    let a_d1_fe = fe_args(&ws.u_convs[26], &ws.act_c, &weights.dec[2].fe, &ws.fe[1]);

    // dec0: up(act_c)+skip0 -> act_a -> act_b; fe -> fe[0]
    let a_d0_s = conv3_args(&ws.u_convs[27], &ws.skip0, &ws.act_c, &weights.dec0.spat, &ws.act_a);
    let a_d0_e = conv1_args(&ws.u_convs[28], &ws.act_a, &ws.act_a, &weights.dec0.expd, &ws.act_b);
    let a_d0_fe = fe_args(&ws.u_convs[29], &ws.act_b, &weights.dec0.fe, &ws.fe[0]);

    // Pyramid L0 + 4 downsamples
    let a_pyr_l0_sp = [
        MetalArg::Buffer(&ws.u_pyr_l0),
        MetalArg::Buffer(color_buf),
        MetalArg::Buffer(&ws.pyr[0]),
    ];
    let a_pyr_l0_tmp = [
        MetalArg::Buffer(&ws.u_pyr_l0),
        MetalArg::Buffer(color_buf),
        MetalArg::Buffer(&ws.fe[0]),
        MetalArg::Buffer(&ws.warped_out),
        MetalArg::Buffer(&ws.warped_hid),
        MetalArg::Buffer(&ws.hist_hid),
        MetalArg::Buffer(&ws.pyr[0]),
    ];
    let a_pd0 = [MetalArg::Buffer(&ws.u_pyr_down[0]), MetalArg::Buffer(&ws.pyr[0]), MetalArg::Buffer(&ws.pyr[1])];
    let a_pd1 = [MetalArg::Buffer(&ws.u_pyr_down[1]), MetalArg::Buffer(&ws.pyr[1]), MetalArg::Buffer(&ws.pyr[2])];
    let a_pd2 = [MetalArg::Buffer(&ws.u_pyr_down[2]), MetalArg::Buffer(&ws.pyr[2]), MetalArg::Buffer(&ws.pyr[3])];
    let a_pd3 = [MetalArg::Buffer(&ws.u_pyr_down[3]), MetalArg::Buffer(&ws.pyr[3]), MetalArg::Buffer(&ws.pyr[4])];

    // Output filters L4 -> L3 -> L2 -> L1 -> L0
    let a_of4 = [
        MetalArg::Buffer(&ws.u_out_filt[4]),
        MetalArg::Buffer(&ws.pyr[4]),
        MetalArg::Buffer(&ws.fe[4]),
        MetalArg::Buffer(&ws.pyr[4]),
        MetalArg::Buffer(&ws.filt[3]),
        MetalArg::Buffer(dst_f4_buf),
        MetalArg::Buffer(&ws.hist_out),
    ];
    let a_of3 = [
        MetalArg::Buffer(&ws.u_out_filt[3]),
        MetalArg::Buffer(&ws.pyr[3]),
        MetalArg::Buffer(&ws.fe[3]),
        MetalArg::Buffer(&ws.filt[3]),
        MetalArg::Buffer(&ws.filt[2]),
        MetalArg::Buffer(dst_f4_buf),
        MetalArg::Buffer(&ws.hist_out),
    ];
    let a_of2 = [
        MetalArg::Buffer(&ws.u_out_filt[2]),
        MetalArg::Buffer(&ws.pyr[2]),
        MetalArg::Buffer(&ws.fe[2]),
        MetalArg::Buffer(&ws.filt[2]),
        MetalArg::Buffer(&ws.filt[1]),
        MetalArg::Buffer(dst_f4_buf),
        MetalArg::Buffer(&ws.hist_out),
    ];
    let a_of1 = [
        MetalArg::Buffer(&ws.u_out_filt[1]),
        MetalArg::Buffer(&ws.pyr[1]),
        MetalArg::Buffer(&ws.fe[1]),
        MetalArg::Buffer(&ws.filt[1]),
        MetalArg::Buffer(&ws.filt[0]),
        MetalArg::Buffer(dst_f4_buf),
        MetalArg::Buffer(&ws.hist_out),
    ];
    let a_of0 = [
        MetalArg::Buffer(&ws.u_out_filt[0]),
        MetalArg::Buffer(&ws.pyr[0]),
        MetalArg::Buffer(&ws.fe[0]),
        MetalArg::Buffer(&ws.filt[0]),
        MetalArg::Buffer(&ws.filt[0]),
        MetalArg::Buffer(dst_f4_buf),
        MetalArg::Buffer(&ws.hist_out),
    ];

    let mut passes: Vec<MetalDispatch<'_>> = Vec::with_capacity(48);

    fn d2d<'a>(
        pso: &'a MetalComputePipeline,
        args: &'a [MetalArg<'a>],
        w: usize,
        h: usize,
    ) -> MetalDispatch<'a> {
        let (grid, threadgroup) = tg_2d(w, h);
        MetalDispatch { pso, args, grid, threadgroup, by_threadgroups: false }
    }
    fn dembed<'a>(
        pso: &'a MetalComputePipeline,
        args: &'a [MetalArg<'a>],
        pad_w: usize,
        pad_h: usize,
    ) -> MetalDispatch<'a> {
        MetalDispatch {
            pso,
            args,
            grid: MTLSize { width: pad_w / 8, height: pad_h / 8, depth: 1 },
            threadgroup: MTLSize { width: 64, height: 1, depth: 1 },
            by_threadgroups: true,
        }
    }
    fn dconv3<'a>(
        pipes: &'a Oidn3MetalPipelines,
        args: &'a [MetalArg<'a>],
        h: usize,
        w: usize,
        ocp: u32,
    ) -> MetalDispatch<'a> {
        if ocp.is_multiple_of(64) {
            MetalDispatch {
                pso: &pipes.conv3x3_u8_8x8x64,
                args,
                grid: MTLSize { width: w.div_ceil(8), height: h.div_ceil(8), depth: (ocp as usize) / 64 },
                threadgroup: MTLSize { width: 256, height: 1, depth: 1 },
                by_threadgroups: true,
            }
        } else {
            MetalDispatch {
                pso: &pipes.conv3x3_u8_16x8x32,
                args,
                grid: MTLSize { width: w.div_ceil(16), height: h.div_ceil(8), depth: (ocp as usize) / 32 },
                threadgroup: MTLSize { width: 256, height: 1, depth: 1 },
                by_threadgroups: true,
            }
        }
    }
    fn dconv1<'a>(
        pipes: &'a Oidn3MetalPipelines,
        args: &'a [MetalArg<'a>],
        h: usize,
        w: usize,
        ocp: u32,
    ) -> MetalDispatch<'a> {
        if ocp.is_multiple_of(64) {
            MetalDispatch {
                pso: &pipes.conv1x1_u8_64x64,
                args,
                grid: MTLSize { width: (h * w).div_ceil(64), height: (ocp as usize) / 64, depth: 1 },
                threadgroup: MTLSize { width: 256, height: 1, depth: 1 },
                by_threadgroups: true,
            }
        } else {
            MetalDispatch {
                pso: &pipes.conv1x1_u8_64x32,
                args,
                grid: MTLSize { width: (h * w).div_ceil(64), height: (ocp as usize) / 32, depth: 1 },
                threadgroup: MTLSize { width: 128, height: 1, depth: 1 },
                by_threadgroups: true,
            }
        }
    }
    fn dconvfe<'a>(
        pipes: &'a Oidn3MetalPipelines,
        args: &'a [MetalArg<'a>],
        h: usize,
        w: usize,
        ocp: u32,
    ) -> MetalDispatch<'a> {
        if ocp.is_multiple_of(64) {
            MetalDispatch {
                pso: &pipes.conv1x1_fe_e3m4_64x64,
                args,
                grid: MTLSize { width: (h * w).div_ceil(64), height: (ocp as usize) / 64, depth: 1 },
                threadgroup: MTLSize { width: 256, height: 1, depth: 1 },
                by_threadgroups: true,
            }
        } else {
            MetalDispatch {
                pso: &pipes.conv1x1_fe_e3m4_64x32,
                args,
                grid: MTLSize { width: (h * w).div_ceil(64), height: (ocp as usize) / 32, depth: 1 },
                threadgroup: MTLSize { width: 128, height: 1, depth: 1 },
                by_threadgroups: true,
            }
        }
    }
    fn doutfilt<'a>(
        pso: &'a MetalComputePipeline,
        args: &'a [MetalArg<'a>],
        w: usize,
        h: usize,
    ) -> MetalDispatch<'a> {
        MetalDispatch {
            pso,
            args,
            grid: MTLSize { width: w.div_ceil(8), height: h.div_ceil(8), depth: 1 },
            threadgroup: MTLSize { width: 8, height: 8, depth: 1 },
            by_threadgroups: true,
        }
    }

    for p in preamble {
        passes.push(MetalDispatch {
            pso: p.pso,
            args: p.args,
            grid: p.grid,
            threadgroup: p.threadgroup,
            by_threadgroups: p.by_threadgroups,
        });
    }

    // 1. Autoexposure
    passes.push(d2d(&pipes.autoexp_bins, &a_autoexp_bins, nb_w, nb_h));
    passes.push(MetalDispatch {
        pso: &pipes.autoexp_reduce,
        args: &a_autoexp_red,
        grid: MTLSize { width: 1, height: 1, depth: 1 },
        threadgroup: MTLSize { width: 256, height: 1, depth: 1 },
        by_threadgroups: true,
    });

    // 2. Disocclusion (temporal) + Embed
    if ws.temporal {
        passes.push(d2d(&pipes.disocclusion, &a_disocc, ws.in_w, ws.in_h));
        passes.push(dembed(&pipes.embed_temporal, &a_embed_tmp, pad_w, pad_h));
    } else {
        passes.push(dembed(&pipes.embed_spatial, &a_embed_sp, pad_w, pad_h));
    }

    // 3. Encoder
    passes.push(dconv3(pipes, &a_e0_s, h0, w0, weights.enc[0].spat.out_c_pad));
    passes.push(dconv1(pipes, &a_e0_e, h0, w0, weights.enc[0].expd.out_c_pad));
    passes.push(dconv1(pipes, &a_e0_p, h0, w0, weights.enc[0].proj.out_c_pad));
    passes.push(d2d(&pipes.max_pool2d_u8, &a_e0_pool, w1, h1));

    passes.push(dconv3(pipes, &a_e1_s, h1, w1, weights.enc[1].spat.out_c_pad));
    passes.push(dconv1(pipes, &a_e1_e, h1, w1, weights.enc[1].expd.out_c_pad));
    passes.push(dconv1(pipes, &a_e1_p, h1, w1, weights.enc[1].proj.out_c_pad));
    passes.push(d2d(&pipes.max_pool2d_u8, &a_e1_pool, w2, h2));

    passes.push(dconv3(pipes, &a_e2_s, h2, w2, weights.enc[2].spat.out_c_pad));
    passes.push(dconv1(pipes, &a_e2_e, h2, w2, weights.enc[2].expd.out_c_pad));
    passes.push(dconv1(pipes, &a_e2_p, h2, w2, weights.enc[2].proj.out_c_pad));
    passes.push(d2d(&pipes.max_pool2d_u8, &a_e2_pool, w3, h3));

    passes.push(dconv3(pipes, &a_e3_s, h3, w3, weights.enc[3].spat.out_c_pad));
    passes.push(dconv1(pipes, &a_e3_e, h3, w3, weights.enc[3].expd.out_c_pad));
    passes.push(dconv1(pipes, &a_e3_p, h3, w3, weights.enc[3].proj.out_c_pad));
    passes.push(d2d(&pipes.max_pool2d_u8, &a_e3_pool, w4, h4));

    // 4. Bottleneck
    passes.push(dconv3(pipes, &a_e4a, h4, w4, weights.enc4a.out_c_pad));
    passes.push(dconv3(pipes, &a_e4b_s, h4, w4, weights.enc4b.spat.out_c_pad));
    passes.push(dconvfe(pipes, &a_e4b_fe, h4, w4, weights.enc4b.fe.out_c_pad));

    // 5. Decoder
    passes.push(dconv3(pipes, &a_d3_s, h3, w3, weights.dec[0].spat.out_c_pad));
    passes.push(dconv1(pipes, &a_d3_e, h3, w3, weights.dec[0].expd.out_c_pad));
    passes.push(dconv1(pipes, &a_d3_p, h3, w3, weights.dec[0].proj.out_c_pad));
    passes.push(dconvfe(pipes, &a_d3_fe, h3, w3, weights.dec[0].fe.out_c_pad));

    passes.push(dconv3(pipes, &a_d2_s, h2, w2, weights.dec[1].spat.out_c_pad));
    passes.push(dconv1(pipes, &a_d2_e, h2, w2, weights.dec[1].expd.out_c_pad));
    passes.push(dconv1(pipes, &a_d2_p, h2, w2, weights.dec[1].proj.out_c_pad));
    passes.push(dconvfe(pipes, &a_d2_fe, h2, w2, weights.dec[1].fe.out_c_pad));

    passes.push(dconv3(pipes, &a_d1_s, h1, w1, weights.dec[2].spat.out_c_pad));
    passes.push(dconv1(pipes, &a_d1_e, h1, w1, weights.dec[2].expd.out_c_pad));
    passes.push(dconv1(pipes, &a_d1_p, h1, w1, weights.dec[2].proj.out_c_pad));
    passes.push(dconvfe(pipes, &a_d1_fe, h1, w1, weights.dec[2].fe.out_c_pad));

    passes.push(dconv3(pipes, &a_d0_s, h0, w0, weights.dec0.spat.out_c_pad));
    passes.push(dconv1(pipes, &a_d0_e, h0, w0, weights.dec0.expd.out_c_pad));
    passes.push(dconvfe(pipes, &a_d0_fe, h0, w0, weights.dec0.fe.out_c_pad));

    // 6. Input Pyramid
    if ws.temporal {
        passes.push(d2d(&pipes.pyr_l0_temporal, &a_pyr_l0_tmp, pad_w, pad_h));
    } else {
        passes.push(d2d(&pipes.pyr_l0_spatial, &a_pyr_l0_sp, pad_w, pad_h));
    }
    passes.push(d2d(&pipes.pyr_down, &a_pd0, pad_w >> 1, pad_h >> 1));
    passes.push(d2d(&pipes.pyr_down, &a_pd1, pad_w >> 2, pad_h >> 2));
    passes.push(d2d(&pipes.pyr_down, &a_pd2, pad_w >> 3, pad_h >> 3));
    passes.push(d2d(&pipes.pyr_down, &a_pd3, pad_w >> 4, pad_h >> 4));

    // 7. Coarse-to-fine kernel-predicting output filter
    passes.push(doutfilt(&pipes.output_filter, &a_of4, pad_w >> 4, pad_h >> 4));
    passes.push(doutfilt(&pipes.output_filter, &a_of3, pad_w >> 3, pad_h >> 3));
    passes.push(doutfilt(&pipes.output_filter, &a_of2, pad_w >> 2, pad_h >> 2));
    passes.push(doutfilt(&pipes.output_filter, &a_of1, pad_w >> 1, pad_h >> 1));
    passes.push(doutfilt(&pipes.output_filter, &a_of0, ws.out_w, ws.out_h));

    for p in epilogue {
        passes.push(MetalDispatch {
            pso: p.pso,
            args: p.args,
            grid: p.grid,
            threadgroup: p.threadgroup,
            by_threadgroups: p.by_threadgroups,
        });
    }

    queue.dispatch_custom_chain_sync(&passes)
}

/// Run OIDN 3 `RTViewportSpatialDenoise` directly on a `GpuPixelOut` buffer in-place (`stride = 4` float4s),
/// optionally preceded by `preamble` passes (e.g. `kernel_pathtrace`) in the SAME Metal command buffer.
#[allow(clippy::too_many_arguments)]
pub fn execute_spatial_pixel_out_with_ws<'a>(
    queue: &MetalCommandQueue,
    pipes: &'a Oidn3MetalPipelines,
    weights: &'a Oidn3MetalWeights,
    ws: &'a mut Oidn3MetalWorkspace,
    pixel_out_buf: &'a MetalBuffer,
    exposure: Option<f32>,
    preamble: &[MetalDispatch<'a>],
    epilogue: &[MetalDispatch<'a>],
) -> Result<(), String> {
    execute_spatial_with_workspace_chained(
        queue,
        pipes,
        weights,
        ws,
        pixel_out_buf,
        pixel_out_buf,
        pixel_out_buf,
        pixel_out_buf,
        4,
        4,
        exposure,
        preamble,
        epilogue,
    )
}

/// Run OIDN 3 `RTViewportSpatialDenoise` on arbitrary `float4`-strided Metal buffers.
#[allow(clippy::too_many_arguments)]
pub fn execute_spatial_with_workspace(
    queue: &MetalCommandQueue,
    pipes: &Oidn3MetalPipelines,
    weights: &Oidn3MetalWeights,
    ws: &mut Oidn3MetalWorkspace,
    color_buf: &MetalBuffer,
    albedo_buf: &MetalBuffer,
    normal_buf: &MetalBuffer,
    dst_f4_buf: &MetalBuffer,
    src_stride_f4: u32,
    dst_stride_f4: u32,
    exposure: Option<f32>,
) -> Result<(), String> {
    execute_spatial_with_workspace_chained(
        queue,
        pipes,
        weights,
        ws,
        color_buf,
        albedo_buf,
        normal_buf,
        dst_f4_buf,
        src_stride_f4,
        dst_stride_f4,
        exposure,
        &[],
        &[],
    )
}

/// Run OIDN 3 `RTViewportSpatialDenoise` chained with optional preamble/epilogue passes in ONE command buffer.
#[allow(clippy::too_many_arguments)]
pub fn execute_spatial_with_workspace_chained<'a>(
    queue: &MetalCommandQueue,
    pipes: &'a Oidn3MetalPipelines,
    weights: &'a Oidn3MetalWeights,
    ws: &'a mut Oidn3MetalWorkspace,
    color_buf: &'a MetalBuffer,
    albedo_buf: &'a MetalBuffer,
    normal_buf: &'a MetalBuffer,
    dst_f4_buf: &'a MetalBuffer,
    src_stride_f4: u32,
    dst_stride_f4: u32,
    exposure: Option<f32>,
    preamble: &[MetalDispatch<'a>],
    epilogue: &[MetalDispatch<'a>],
) -> Result<(), String> {
    if weights.kind != Oidn3ModelKind::Spatial {
        return Err("expected spatial oidn3 weights".into());
    }
    let nb_w = ws.in_w.div_ceil(16) as u32;
    let nb_h = ws.in_h.div_ceil(16) as u32;
    ws.u_autoexp.as_mut_slice::<Oidn3AutoExpParams>(1)[0] = Oidn3AutoExpParams {
        width: ws.in_w as u32,
        height: ws.in_h as u32,
        num_bins_w: nb_w,
        num_bins_h: nb_h,
        smoothing_weight: 1.0,
        manual_exposure: exposure.filter(|e| e.is_finite() && *e > 0.0).unwrap_or(0.0),
        color_stride_f4: src_stride_f4,
        _pad: 0,
    };
    ws.u_embed.as_mut_slice::<Oidn3EmbedParams>(1)[0] = Oidn3EmbedParams {
        in_w: ws.in_w as u32,
        in_h: ws.in_h as u32,
        out_w: ws.out_w as u32,
        out_h: ws.out_h as u32,
        pad_w: ws.pad_w as u32,
        pad_h: ws.pad_h as u32,
        jitter_x: 0.0,
        jitter_y: 0.0,
        inv_scale_x: 1.0,
        inv_scale_y: 1.0,
        upscale_x: 1.0,
        upscale_y: 1.0,
        motion_scale: 0.0,
        in_c: 9,
        color_stride_f4: src_stride_f4,
        _pad: 0,
    };
    ws.u_pyr_l0.as_mut_slice::<Oidn3PyrL0Params>(1)[0] = Oidn3PyrL0Params {
        in_w: ws.in_w as u32,
        in_h: ws.in_h as u32,
        out_w: ws.out_w as u32,
        out_h: ws.out_h as u32,
        pad_w: ws.pad_w as u32,
        pad_h: ws.pad_h as u32,
        jitter_x: 0.0,
        jitter_y: 0.0,
        inv_scale_x: 1.0,
        inv_scale_y: 1.0,
        accum_scale: 0.0,
        feat_c: 30,
        color_stride_f4: src_stride_f4,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    prepare_backbone_uniforms(ws, weights, dst_stride_f4);
    execute_full_graph(
        queue,
        pipes,
        weights,
        ws,
        color_buf,
        albedo_buf,
        normal_buf,
        None,
        None,
        None,
        dst_f4_buf,
        preamble,
        epilogue,
    )
}

/// Run one frame of OIDN 3 `RTViewportTemporalDenoiseUpscale` on Metal buffers, updating `ws`.
#[allow(clippy::too_many_arguments)]
pub fn execute_temporal_with_workspace(
    queue: &MetalCommandQueue,
    pipes: &Oidn3MetalPipelines,
    weights: &Oidn3MetalWeights,
    ws: &mut Oidn3MetalWorkspace,
    color_buf: &MetalBuffer,
    dalb_buf: &MetalBuffer,
    salb_buf: &MetalBuffer,
    nrm_rgh_buf: &MetalBuffer,
    depth_buf: &MetalBuffer,
    motion_buf: &MetalBuffer,
    dst_f4_buf: &MetalBuffer,
    src_stride_f4: u32,
    dst_stride_f4: u32,
    jitter_offset: [f32; 2],
    exposure: Option<f32>,
    reset_history: bool,
) -> Result<(), String> {
    execute_temporal_with_workspace_chained(
        queue,
        pipes,
        weights,
        ws,
        color_buf,
        dalb_buf,
        salb_buf,
        nrm_rgh_buf,
        depth_buf,
        motion_buf,
        dst_f4_buf,
        src_stride_f4,
        dst_stride_f4,
        jitter_offset,
        exposure,
        reset_history,
        &[],
        &[],
    )
}

/// Run one frame of OIDN 3 `RTViewportTemporalDenoiseUpscale` chained with optional preamble/epilogue passes.
#[allow(clippy::too_many_arguments)]
pub fn execute_temporal_with_workspace_chained<'a>(
    queue: &MetalCommandQueue,
    pipes: &'a Oidn3MetalPipelines,
    weights: &'a Oidn3MetalWeights,
    ws: &'a mut Oidn3MetalWorkspace,
    color_buf: &'a MetalBuffer,
    dalb_buf: &'a MetalBuffer,
    salb_buf: &'a MetalBuffer,
    nrm_rgh_buf: &'a MetalBuffer,
    depth_buf: &'a MetalBuffer,
    motion_buf: &'a MetalBuffer,
    dst_f4_buf: &'a MetalBuffer,
    src_stride_f4: u32,
    dst_stride_f4: u32,
    jitter_offset: [f32; 2],
    exposure: Option<f32>,
    reset_history: bool,
    preamble: &[MetalDispatch<'a>],
    epilogue: &[MetalDispatch<'a>],
) -> Result<(), String> {
    if weights.kind != Oidn3ModelKind::Temporal {
        return Err("expected temporal oidn3 weights".into());
    }
    if reset_history {
        ws.reset_history(queue)?;
    }

    let has_history = ws.frame_index > 0;
    let jx = if jitter_offset[0].is_nan() { 0.0 } else { jitter_offset[0].clamp(-0.5, 0.5) };
    let jy = if jitter_offset[1].is_nan() { 0.0 } else { jitter_offset[1].clamp(-0.5, 0.5) };
    let motion_scale = if has_history { 1.0f32 } else { 0.0f32 };
    let frame_accum = if has_history { weights.accum_scale } else { 0.0f32 };
    let frame_disocc = if has_history { weights.disocclusion_threshold } else { 0.0f32 };

    let manual_exp = exposure.filter(|e| e.is_finite() && *e > 0.0).unwrap_or(0.0);
    let smoothing_w = if manual_exp > 0.0 || !ws.prev_auto_exp {
        1.0f32
    } else {
        0.05f32
    };

    let nb_w = ws.in_w.div_ceil(16) as u32;
    let nb_h = ws.in_h.div_ceil(16) as u32;
    ws.u_autoexp.as_mut_slice::<Oidn3AutoExpParams>(1)[0] = Oidn3AutoExpParams {
        width: ws.in_w as u32,
        height: ws.in_h as u32,
        num_bins_w: nb_w,
        num_bins_h: nb_h,
        smoothing_weight: smoothing_w,
        manual_exposure: manual_exp,
        color_stride_f4: src_stride_f4,
        _pad: 0,
    };
    ws.u_disocc.as_mut_slice::<Oidn3DisoccParams>(1)[0] = Oidn3DisoccParams {
        in_w: ws.in_w as u32,
        in_h: ws.in_h as u32,
        jitter_x: jx,
        jitter_y: jy,
        prev_jitter_x: ws.prev_jitter[0],
        prev_jitter_y: ws.prev_jitter[1],
        motion_scale,
        disocc_threshold: frame_disocc,
    };

    let inv_sx = ws.in_w as f32 / ws.out_w as f32;
    let inv_sy = ws.in_h as f32 / ws.out_h as f32;
    let up_sx = ws.out_w as f32 / ws.in_w as f32;
    let up_sy = ws.out_h as f32 / ws.in_h as f32;

    ws.u_embed.as_mut_slice::<Oidn3EmbedParams>(1)[0] = Oidn3EmbedParams {
        in_w: ws.in_w as u32,
        in_h: ws.in_h as u32,
        out_w: ws.out_w as u32,
        out_h: ws.out_h as u32,
        pad_w: ws.pad_w as u32,
        pad_h: ws.pad_h as u32,
        jitter_x: jx,
        jitter_y: jy,
        inv_scale_x: inv_sx,
        inv_scale_y: inv_sy,
        upscale_x: up_sx,
        upscale_y: up_sy,
        motion_scale,
        in_c: 26,
        color_stride_f4: src_stride_f4,
        _pad: 0,
    };
    ws.u_pyr_l0.as_mut_slice::<Oidn3PyrL0Params>(1)[0] = Oidn3PyrL0Params {
        in_w: ws.in_w as u32,
        in_h: ws.in_h as u32,
        out_w: ws.out_w as u32,
        out_h: ws.out_h as u32,
        pad_w: ws.pad_w as u32,
        pad_h: ws.pad_h as u32,
        jitter_x: jx,
        jitter_y: jy,
        inv_scale_x: inv_sx,
        inv_scale_y: inv_sy,
        accum_scale: frame_accum,
        feat_c: 30,
        color_stride_f4: src_stride_f4,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };

    prepare_backbone_uniforms(ws, weights, dst_stride_f4);
    execute_full_graph(
        queue,
        pipes,
        weights,
        ws,
        color_buf,
        dalb_buf,
        salb_buf,
        Some(nrm_rgh_buf),
        Some(depth_buf),
        Some(motion_buf),
        dst_f4_buf,
        preamble,
        epilogue,
    )?;

    ws.prev_jitter = [jx, jy];
    ws.prev_auto_exp = manual_exp <= 0.0;
    ws.frame_index += 1;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::time::Instant;

    fn read_f32_vec(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read fixture f32");
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn pack_rgb_to_f4(rgb: &[f32]) -> Vec<[f32; 4]> {
        rgb.chunks_exact(3)
            .map(|c| [c[0], c[1], c[2], 1.0])
            .collect()
    }

    #[test]
    fn metal_oidn3_spatial_and_temporal_match_pytorch_reference() {
        let Ok(weights_dir) = std::env::var("JOLTEON_OIDN3_TEST_WEIGHTS_DIR") else {
            return;
        };
        let Ok(ref_dir) = std::env::var("JOLTEON_OIDN3_TEST_REF_DIR") else {
            return;
        };
        let wdir = Path::new(&weights_dir);
        let rdir = Path::new(&ref_dir);

        let require_gpu = std::env::var("JOLTEON_REQUIRE_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let device = match MetalDevice::system_default() {
            Ok(d) => d,
            Err(e) => {
                if require_gpu {
                    panic!("JOLTEON_REQUIRE_GPU=1 set, but MetalDevice::system_default() failed: {e}");
                }
                return;
            }
        };
        let queue = device.new_command_queue().expect("Metal queue");
        let pipes = Oidn3MetalPipelines::compile(&device).expect("compile oidn3 Metal shaders");

        // 1. Spatial 52x48 Metal vs PyTorch
        let sp_w = Oidn3Weights::from_file(wdir.join("rtvsd_col_alb_nrm_i8.tza")).expect("spatial tza");
        let sp_mw = Oidn3MetalWeights::upload(&device, &queue, &sp_w).expect("upload spatial weights");
        let mut sp_ws = Oidn3MetalWorkspace::new(&device, &queue, 52, 48, 52, 48, false).expect("spatial ws");

        let col_f4 = pack_rgb_to_f4(&read_f32_vec(&rdir.join("spatial_col.f32")));
        let alb_f4 = pack_rgb_to_f4(&read_f32_vec(&rdir.join("spatial_alb.f32")));
        let nrm_f4 = pack_rgb_to_f4(&read_f32_vec(&rdir.join("spatial_nrm.f32")));
        let ref_rgb = read_f32_vec(&rdir.join("spatial_ref.f32"));

        let col_b = device.new_buffer_from_slice(&col_f4).unwrap();
        let alb_b = device.new_buffer_from_slice(&alb_f4).unwrap();
        let nrm_b = device.new_buffer_from_slice(&nrm_f4).unwrap();
        let dst_b = device.new_buffer_from_slice(&col_f4).unwrap();

        let t0 = Instant::now();
        execute_spatial_with_workspace(
            &queue, &pipes, &sp_mw, &mut sp_ws, &col_b, &alb_b, &nrm_b, &dst_b, 1, 1, None,
        )
        .expect("execute Metal spatial");
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let got = dst_b.as_slice::<[f32; 4]>(52 * 48);
        let mut max_err = 0.0f32;
        let mut sum_err = 0.0f64;
        for (i, g) in got.iter().enumerate() {
            for c in 0..3 {
                let e = (g[c] - ref_rgb[i * 3 + c]).abs();
                max_err = max_err.max(e);
                sum_err += f64::from(e);
            }
        }
        let mae = sum_err / (52 * 48 * 3) as f64;
        eprintln!("Metal OIDN3 Spatial 52x48: {dt_ms:.2} ms, mae={mae:.6}, max_err={max_err:.6}");
        assert!(
            mae < 5e-4 && max_err < 1e-2,
            "Metal spatial vs PyTorch mismatch: mae={mae:.6} max_err={max_err:.6}"
        );

        // 2. Temporal 36x32 -> 72x64 (2x upscale, 2 frames) Metal vs PyTorch
        let tp_w = Oidn3Weights::from_file(wdir.join("rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza"))
            .expect("temporal tza");
        let tp_mw = Oidn3MetalWeights::upload(&device, &queue, &tp_w).expect("upload temporal weights");
        let mut tp_ws = Oidn3MetalWorkspace::new(&device, &queue, 36, 32, 72, 64, true).expect("temporal ws");
        let dst_t = device.new_buffer_empty(72 * 64 * 16).unwrap();

        let jitters = [[0.125f32, -0.25], [-0.25, 0.1666667]];
        for (fi, &jit) in jitters.iter().enumerate() {
            let col = pack_rgb_to_f4(&read_f32_vec(&rdir.join(format!("temp_f{fi}_col.f32"))));
            let dalb = pack_rgb_to_f4(&read_f32_vec(&rdir.join(format!("temp_f{fi}_dalb.f32"))));
            let salb = pack_rgb_to_f4(&read_f32_vec(&rdir.join(format!("temp_f{fi}_salb.f32"))));
            let nrm = read_f32_vec(&rdir.join(format!("temp_f{fi}_nrm.f32")));
            let rgh = read_f32_vec(&rdir.join(format!("temp_f{fi}_rgh.f32")));
            let nrm_rgh: Vec<[f32; 4]> = nrm
                .chunks_exact(3)
                .zip(rgh.iter())
                .map(|(n, &r)| [n[0], n[1], n[2], r])
                .collect();
            let depth = read_f32_vec(&rdir.join(format!("temp_f{fi}_depth.f32")));
            let mv = pack_rgb_to_f4(&read_f32_vec(&rdir.join(format!("temp_f{fi}_mv.f32"))));
            let ref_t = read_f32_vec(&rdir.join(format!("temp_f{fi}_ref.f32")));

            let b_col = device.new_buffer_from_slice(&col).unwrap();
            let b_dalb = device.new_buffer_from_slice(&dalb).unwrap();
            let b_salb = device.new_buffer_from_slice(&salb).unwrap();
            let b_nr = device.new_buffer_from_slice(&nrm_rgh).unwrap();
            let b_z = device.new_buffer_from_slice(&depth).unwrap();
            let b_mv = device.new_buffer_from_slice(&mv).unwrap();

            let tf0 = Instant::now();
            execute_temporal_with_workspace(
                &queue, &pipes, &tp_mw, &mut tp_ws, &b_col, &b_dalb, &b_salb, &b_nr, &b_z, &b_mv,
                &dst_t, 1, 1, jit, None, false,
            )
            .expect("execute Metal temporal");
            let dtf = tf0.elapsed().as_secs_f64() * 1000.0;

            let got_t = dst_t.as_slice::<[f32; 4]>(72 * 64);
            let mut t_max = 0.0f32;
            let mut t_sum = 0.0f64;
            for (i, g) in got_t.iter().enumerate() {
                for c in 0..3 {
                    let e = (g[c] - ref_t[i * 3 + c]).abs();
                    t_max = t_max.max(e);
                    t_sum += f64::from(e);
                }
            }
            let t_mae = t_sum / (72 * 64 * 3) as f64;
            eprintln!("Metal OIDN3 Temporal f{fi} 36x32->72x64: {dtf:.2} ms, mae={t_mae:.6}, max_err={t_max:.6}");
            assert!(
                t_mae < 5e-4 && t_max < 1e-2,
                "Metal temporal f{fi} vs PyTorch mismatch: mae={t_mae:.6} max_err={t_max:.6}"
            );
        }

        // 3. Benchmark 512x512 Metal Spatial latency on Apple Silicon!
        let mut bench_ws = Oidn3MetalWorkspace::new(&device, &queue, 512, 512, 512, 512, false).unwrap();
        let b512_c = device.new_buffer_from_slice(&vec![[0.5f32, 0.4, 0.3, 1.0]; 512 * 512]).unwrap();
        let b512_a = device.new_buffer_from_slice(&vec![[0.6f32, 0.6, 0.6, 1.0]; 512 * 512]).unwrap();
        let b512_n = device.new_buffer_from_slice(&vec![[0.0f32, 0.0, 1.0, 1.0]; 512 * 512]).unwrap();
        let b512_o = device.new_buffer_empty(512 * 512 * 16).unwrap();
        // Warmup + 3 timed runs
        execute_spatial_with_workspace(
            &queue, &pipes, &sp_mw, &mut bench_ws, &b512_c, &b512_a, &b512_n, &b512_o, 1, 1, None,
        )
        .unwrap();
        let mut times = [0.0f64; 3];
        for slot in &mut times {
            let tb = Instant::now();
            execute_spatial_with_workspace(
                &queue, &pipes, &sp_mw, &mut bench_ws, &b512_c, &b512_a, &b512_n, &b512_o, 1, 1, None,
            )
            .unwrap();
            *slot = tb.elapsed().as_secs_f64() * 1000.0;
        }
        eprintln!("Metal OIDN3 Spatial 512x512 latency: {:.2} ms, {:.2} ms, {:.2} ms", times[0], times[1], times[2]);

        // 4. Benchmark 256x256 -> 512x512 Metal Temporal 2x latency
        let mut tbench_ws = Oidn3MetalWorkspace::new(&device, &queue, 256, 256, 512, 512, true).unwrap();
        let t256_c = device.new_buffer_from_slice(&vec![[0.5f32, 0.4, 0.3, 1.0]; 256 * 256]).unwrap();
        let t256_a = device.new_buffer_from_slice(&vec![[0.6f32, 0.6, 0.6, 1.0]; 256 * 256]).unwrap();
        let t256_s = device.new_buffer_from_slice(&vec![[0.04f32, 0.04, 0.04, 1.0]; 256 * 256]).unwrap();
        let t256_n = device.new_buffer_from_slice(&vec![[0.0f32, 0.0, 1.0, 0.5]; 256 * 256]).unwrap();
        let t256_z = device.new_buffer_from_slice(&vec![2.0f32; 256 * 256]).unwrap();
        let t256_m = device.new_buffer_from_slice(&vec![[0.0f32, 0.0, 0.0, 0.0]; 256 * 256]).unwrap();
        execute_temporal_with_workspace(
            &queue, &pipes, &tp_mw, &mut tbench_ws, &t256_c, &t256_a, &t256_s, &t256_n, &t256_z, &t256_m,
            &b512_o, 1, 1, [0.0, 0.0], None, false,
        )
        .unwrap();
        let mut ttimes = [0.0f64; 3];
        for slot in &mut ttimes {
            let tb = Instant::now();
            execute_temporal_with_workspace(
                &queue, &pipes, &tp_mw, &mut tbench_ws, &t256_c, &t256_a, &t256_s, &t256_n, &t256_z, &t256_m,
                &b512_o, 1, 1, [0.25, -0.25], None, false,
            )
            .unwrap();
            *slot = tb.elapsed().as_secs_f64() * 1000.0;
        }
        eprintln!("Metal OIDN3 Temporal 256x256->512x512 latency: {:.2} ms, {:.2} ms, {:.2} ms", ttimes[0], ttimes[1], ttimes[2]);
    }
}
