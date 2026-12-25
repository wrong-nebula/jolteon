//! Pure-Rust multi-threaded CPU execution engine for OIDN 3 `KPUNet`
//! (`RTViewportSpatialDenoise` and `RTViewportTemporalDenoiseUpscale`).

use crate::oidn3::math::{
    catmull_rom_weights, compute_autoexposure, e3m4_to_f32, encode_albedo_scalar, encode_hdr_color,
    encode_normal_scalar, f16_to_f32, float_to_e3m4, nan_to_zero, padded_size, rnde_u8, round_f16,
    sanitize_pyramid_color, sigmoid, smooth_autoexposure, softmax_inplace, HLF_MAX,
};
use crate::oidn3::tza::{
    BottleneckOutWeights, DecoderBlockWeights, DecoderFinestWeights, EmbedConvWeights,
    EncoderBlockWeights, Oidn3ModelKind, Oidn3Weights, QConvWeights,
};
use crate::sampler::{parallel_for_chunks, PixelPlane};

/// Packed `[O][KH][KW][I]` INT8 convolution weights for cache-friendly HWC dot products on CPU.
struct PackedQConv {
    out_c: usize,
    in_c: usize,
    /// Layout: `((o * kh + ky) * kw + kx) * in_c + ic`
    w_ohwi: Vec<i8>,
    /// Precomputed `128 * sum_ic(w)` per `(o, tap)` for exact XOR-shifted `sdot` (`u8 * i8 -> i32`).
    tap_sum_128: Vec<i32>,
    /// Precomputed `128 * sum_{tap, ic}(w)` per output channel `o`.
    total_sum_128: Vec<i32>,
    scale: Vec<f32>,
    bias: Vec<f32>,
}

impl PackedQConv {
    fn from_weights(q: &QConvWeights) -> Self {
        let taps = q.kh * q.kw;
        let mut w_ohwi = vec![0i8; q.out_c * taps * q.in_c];
        let mut tap_sum_128 = vec![0i32; q.out_c * taps];
        let mut total_sum_128 = vec![0i32; q.out_c];
        for o in 0..q.out_c {
            let mut tot = 0i32;
            for ky in 0..q.kh {
                for kx in 0..q.kw {
                    let tap = ky * q.kw + kx;
                    let mut tsum = 0i32;
                    for ic in 0..q.in_c {
                        let src_idx = ((o * q.in_c + ic) * q.kh + ky) * q.kw + kx;
                        let dst_idx = (o * taps + tap) * q.in_c + ic;
                        let w = q.weight_i8[src_idx];
                        w_ohwi[dst_idx] = w;
                        tsum += i32::from(w);
                    }
                    tap_sum_128[o * taps + tap] = tsum * 128;
                    tot += tsum * 128;
                }
            }
            total_sum_128[o] = tot;
        }
        Self {
            out_c: q.out_c,
            in_c: q.in_c,
            w_ohwi,
            tap_sum_128,
            total_sum_128,
            scale: q.scale.clone(),
            bias: q.bias.clone(),
        }
    }
}

struct PackedEmbedConv {
    out_c: usize,
    in_c: usize,
    /// Pre-decoded to `f32` (exact from binary16) in transposed `[in_c, out_c]` order for SIMD outer-product.
    w_io: Vec<f32>,
    bias: Vec<f32>,
}

impl PackedEmbedConv {
    fn from_weights(e: &EmbedConvWeights) -> Self {
        let mut w_io = vec![0.0f32; e.in_c * e.out_c];
        for o in 0..e.out_c {
            for c in 0..e.in_c {
                w_io[c * e.out_c + o] = f16_to_f32(e.weight_f16[o * e.in_c + c]);
            }
        }
        Self {
            out_c: e.out_c,
            in_c: e.in_c,
            w_io,
            bias: e.bias.clone(),
        }
    }
}

struct PackedEncBlock {
    spat: PackedQConv,
    expd: PackedQConv,
    proj: PackedQConv,
    residual_scale: f32,
}

impl PackedEncBlock {
    fn from_weights(b: &EncoderBlockWeights) -> Self {
        Self {
            spat: PackedQConv::from_weights(&b.spat),
            expd: PackedQConv::from_weights(&b.expd),
            proj: PackedQConv::from_weights(&b.proj),
            residual_scale: b.residual_scale,
        }
    }
}

struct PackedBottleneckOut {
    spat: PackedQConv,
    fe: PackedQConv,
}

impl PackedBottleneckOut {
    fn from_weights(b: &BottleneckOutWeights) -> Self {
        Self {
            spat: PackedQConv::from_weights(&b.spat),
            fe: PackedQConv::from_weights(&b.fe),
        }
    }
}

struct PackedDecBlock {
    spat: PackedQConv,
    expd: PackedQConv,
    proj: PackedQConv,
    residual_scale: f32,
    fe: PackedQConv,
}

impl PackedDecBlock {
    fn from_weights(b: &DecoderBlockWeights) -> Self {
        Self {
            spat: PackedQConv::from_weights(&b.spat),
            expd: PackedQConv::from_weights(&b.expd),
            proj: PackedQConv::from_weights(&b.proj),
            residual_scale: b.residual_scale,
            fe: PackedQConv::from_weights(&b.fe),
        }
    }
}

struct PackedDec0 {
    spat: PackedQConv,
    expd: PackedQConv,
    fe: PackedQConv,
}

impl PackedDec0 {
    fn from_weights(b: &DecoderFinestWeights) -> Self {
        Self {
            spat: PackedQConv::from_weights(&b.spat),
            expd: PackedQConv::from_weights(&b.expd),
            fe: PackedQConv::from_weights(&b.fe),
        }
    }
}

/// Pre-packed CPU execution model for OIDN 3 `KPUNet`.
pub struct CpuKpuNet {
    kind: Oidn3ModelKind,
    accum_scale: f32,
    disocclusion_threshold: f32,
    embed_a: PackedEmbedConv,
    embed_b: PackedEmbedConv,
    enc: [PackedEncBlock; 4],
    enc4a: PackedQConv,
    enc4b: PackedBottleneckOut,
    dec: [PackedDecBlock; 3],
    dec0: PackedDec0,
}

/// Persistent cross-frame state for CPU `RTViewportTemporalDenoiseUpscale`.
#[derive(Clone, Debug, Default)]
pub struct CpuTemporalState {
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    frame_index: u64,
    prev_jitter: [f32; 2],
    prev_exposure: Option<f32>,
    /// Previous denoised output (pre-clamp, FP16-rounded f32) at `(out_h, out_w)`.
    history_output: Vec<[f32; 3]>,
    /// Previous 4-channel hidden state (FP16-rounded f32) at `(out_h, out_w)`.
    history_hidden: Vec<[f32; 4]>,
    /// Previous 3×3 min-dilated linear depth at `(in_h, in_w)`.
    prev_dilated_depth: Vec<f32>,
}

impl CpuTemporalState {
    /// Create a fresh empty temporal state (next execute runs as frame 0).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Discard temporal history so the next frame starts a new sequence.
    pub fn reset(&mut self) {
        self.frame_index = 0;
        self.prev_jitter = [0.0, 0.0];
        self.prev_exposure = None;
        self.history_output.fill([0.0; 3]);
        self.history_hidden.fill([0.0; 4]);
        self.prev_dilated_depth.fill(0.0);
    }

    fn ensure_dims(&mut self, in_w: usize, in_h: usize, out_w: usize, out_h: usize) {
        if self.in_w != in_w || self.in_h != in_h || self.out_w != out_w || self.out_h != out_h {
            self.in_w = in_w;
            self.in_h = in_h;
            self.out_w = out_w;
            self.out_h = out_h;
            self.frame_index = 0;
            self.prev_jitter = [0.0, 0.0];
            self.prev_exposure = None;
            self.history_output = vec![[0.0; 3]; out_w * out_h];
            self.history_hidden = vec![[0.0; 4]; out_w * out_h];
            self.prev_dilated_depth = vec![0.0; in_w * in_h];
        }
    }
}

/// Inputs for one frame of `RTViewportSpatialDenoise`.
pub struct SpatialInputs<'a> {
    pub width: usize,
    pub height: usize,
    pub color: &'a [[f32; 3]],
    pub albedo: &'a [[f32; 3]],
    pub normal: &'a [[f32; 3]],
    /// Optional manual exposure override (`None` computes OIDN 3 autoexposure).
    pub exposure: Option<f32>,
}

/// Inputs for one frame of `RTViewportTemporalDenoiseUpscale`.
pub struct TemporalInputs<'a> {
    pub in_width: usize,
    pub in_height: usize,
    pub out_width: usize,
    pub out_height: usize,
    pub color: &'a [[f32; 3]],
    pub diffuse_albedo: &'a [[f32; 3]],
    pub specular_albedo: &'a [[f32; 3]],
    pub normal: &'a [[f32; 3]],
    pub roughness: &'a [f32],
    /// Linear view-plane depth in `(0, +inf]` (non-positive / NaN / Inf treated as `FLT_MAX`).
    pub depth: &'a [f32],
    /// Backward 2.5D motion `(dx_px, dy_px, prev_z - curr_z)` in unjittered input pixels.
    pub motion: &'a [[f32; 3]],
    /// OIDN 3 `jitterOffset` in `[-0.5, 0.5]` input pixels.
    pub jitter_offset: [f32; 2],
    /// Optional manual exposure override (`None` computes temporally smoothed autoexposure).
    pub exposure: Option<f32>,
    /// Discard previous history before filtering this frame.
    pub reset_history: bool,
}

#[cfg(target_arch = "aarch64")]
mod aarch64_simd {
    use super::{float_to_e3m4, parallel_for_chunks, rnde_u8, PackedQConv, PixelPlane};
    use std::arch::aarch64::{
        vaddvq_s32, vdotq_s32, vdupq_n_s32, vdupq_n_u8, veorq_u8, vld1q_s8, vld1q_u8,
        vreinterpretq_s8_u8, vst1q_s8,
    };

    #[inline]
    pub fn has_dotprod() -> bool {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }

    /// Shift `u8` activations in `[0..255]` to exact signed `i8` `(a - 128) = (a ^ 0x80)` via NEON.
    #[target_feature(enable = "neon")]
    pub unsafe fn xor_u8_to_s8(src: &[u8]) -> Vec<i8> {
        let n = src.len();
        let mut dst = vec![0i8; n];
        let v128 = vdupq_n_u8(0x80);
        let mut i = 0usize;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 64 <= n {
            // SAFETY: `i + 64 <= n` keeps all four 16-byte loads/stores in bounds.
            vst1q_s8(dp.add(i), vreinterpretq_s8_u8(veorq_u8(vld1q_u8(sp.add(i)), v128)));
            vst1q_s8(dp.add(i + 16), vreinterpretq_s8_u8(veorq_u8(vld1q_u8(sp.add(i + 16)), v128)));
            vst1q_s8(dp.add(i + 32), vreinterpretq_s8_u8(veorq_u8(vld1q_u8(sp.add(i + 32)), v128)));
            vst1q_s8(dp.add(i + 48), vreinterpretq_s8_u8(veorq_u8(vld1q_u8(sp.add(i + 48)), v128)));
            i += 64;
        }
        while i + 16 <= n {
            vst1q_s8(dp.add(i), vreinterpretq_s8_u8(veorq_u8(vld1q_u8(sp.add(i)), v128)));
            i += 16;
        }
        while i < n {
            *dp.add(i) = (*sp.add(i) ^ 0x80) as i8;
            i += 1;
        }
        dst
    }

    /// 1-pixel × 4-channel `sdot` kernel (`ic` must be a multiple of 16).
    #[target_feature(enable = "dotprod")]
    #[inline]
    unsafe fn dot_s8_1x4(
        a0: *const i8,
        b0: *const i8,
        b1: *const i8,
        b2: *const i8,
        b3: *const i8,
        ic: usize,
        acc: &mut [std::arch::aarch64::int32x4_t; 4],
    ) {
        let mut k = 0usize;
        while k < ic {
            let va0 = vld1q_s8(a0.add(k));
            acc[0] = vdotq_s32(acc[0], va0, vld1q_s8(b0.add(k)));
            acc[1] = vdotq_s32(acc[1], va0, vld1q_s8(b1.add(k)));
            acc[2] = vdotq_s32(acc[2], va0, vld1q_s8(b2.add(k)));
            acc[3] = vdotq_s32(acc[3], va0, vld1q_s8(b3.add(k)));
            k += 16;
        }
    }

    /// 4-pixel × 4-channel `sdot` micro-kernel: 8 vector loads -> 16 `sdot` (256 MACs).
    #[target_feature(enable = "dotprod")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn dot_s8_4x4(
        a0: *const i8,
        a1: *const i8,
        a2: *const i8,
        a3: *const i8,
        b0: *const i8,
        b1: *const i8,
        b2: *const i8,
        b3: *const i8,
        ic: usize,
        acc: &mut [[std::arch::aarch64::int32x4_t; 4]; 4],
    ) {
        let mut k = 0usize;
        while k < ic {
            let va0 = vld1q_s8(a0.add(k));
            let va1 = vld1q_s8(a1.add(k));
            let va2 = vld1q_s8(a2.add(k));
            let va3 = vld1q_s8(a3.add(k));
            let vb0 = vld1q_s8(b0.add(k));
            let vb1 = vld1q_s8(b1.add(k));
            let vb2 = vld1q_s8(b2.add(k));
            let vb3 = vld1q_s8(b3.add(k));

            acc[0][0] = vdotq_s32(acc[0][0], va0, vb0);
            acc[0][1] = vdotq_s32(acc[0][1], va0, vb1);
            acc[0][2] = vdotq_s32(acc[0][2], va0, vb2);
            acc[0][3] = vdotq_s32(acc[0][3], va0, vb3);

            acc[1][0] = vdotq_s32(acc[1][0], va1, vb0);
            acc[1][1] = vdotq_s32(acc[1][1], va1, vb1);
            acc[1][2] = vdotq_s32(acc[1][2], va1, vb2);
            acc[1][3] = vdotq_s32(acc[1][3], va1, vb3);

            acc[2][0] = vdotq_s32(acc[2][0], va2, vb0);
            acc[2][1] = vdotq_s32(acc[2][1], va2, vb1);
            acc[2][2] = vdotq_s32(acc[2][2], va2, vb2);
            acc[2][3] = vdotq_s32(acc[2][3], va2, vb3);

            acc[3][0] = vdotq_s32(acc[3][0], va3, vb0);
            acc[3][1] = vdotq_s32(acc[3][1], va3, vb1);
            acc[3][2] = vdotq_s32(acc[3][2], va3, vb2);
            acc[3][3] = vdotq_s32(acc[3][3], va3, vb3);
            k += 16;
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn conv3x3_row_dotprod(
        y: usize,
        h: usize,
        w: usize,
        input_s8: &[i8],
        conv: &PackedQConv,
        out_row: &mut [u8],
    ) {
        let ic = conv.in_c;
        let oc = conv.out_c;
        let o_stride = 9 * ic;
        let in_ptr = input_s8.as_ptr();
        let w_ptr = conv.w_ohwi.as_ptr();
        let interior_row = y > 0 && y + 1 < h;

        let mut x = 0usize;
        while x < w {
            if interior_row && x >= 1 && x + 4 < w {
                let mut o = 0usize;
                while o < oc {
                    let z = vdupq_n_s32(0);
                    let mut acc = [[z; 4]; 4];
                    let wb0 = w_ptr.add(o * o_stride);
                    let wb1 = w_ptr.add((o + 1) * o_stride);
                    let wb2 = w_ptr.add((o + 2) * o_stride);
                    let wb3 = w_ptr.add((o + 3) * o_stride);

                    for ky in 0..3usize {
                        let iy = y + ky - 1;
                        let row_in_base = iy * w * ic;
                        for kx in 0..3usize {
                            let ix0 = x + kx - 1;
                            let a_base = in_ptr.add(row_in_base + ix0 * ic);
                            let tap_off = (ky * 3 + kx) * ic;
                            dot_s8_4x4(
                                a_base,
                                a_base.add(ic),
                                a_base.add(2 * ic),
                                a_base.add(3 * ic),
                                wb0.add(tap_off),
                                wb1.add(tap_off),
                                wb2.add(tap_off),
                                wb3.add(tap_off),
                                ic,
                                &mut acc,
                            );
                        }
                    }
                    for j in 0..4usize {
                        let ch = o + j;
                        let sum128 = conv.total_sum_128[ch];
                        let sc = conv.scale[ch];
                        let bi = conv.bias[ch];
                        for p in 0..4usize {
                            let s = vaddvq_s32(acc[p][j]) + sum128;
                            out_row[(x + p) * oc + ch] = rnde_u8(s as f32 * sc + bi);
                        }
                    }
                    o += 4;
                }
                x += 4;
            } else {
                let mut o = 0usize;
                while o < oc {
                    let z = vdupq_n_s32(0);
                    let mut acc = [z; 4];
                    let mut bias128 = [0i32; 4];
                    let wb0 = w_ptr.add(o * o_stride);
                    let wb1 = w_ptr.add((o + 1) * o_stride);
                    let wb2 = w_ptr.add((o + 2) * o_stride);
                    let wb3 = w_ptr.add((o + 3) * o_stride);

                    for ky in 0..3usize {
                        let iy = y as isize + ky as isize - 1;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        let iy = iy as usize;
                        for kx in 0..3usize {
                            let ix = x as isize + kx as isize - 1;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let ix = ix as usize;
                            let tap = ky * 3 + kx;
                            let tap_off = tap * ic;
                            let a0 = in_ptr.add((iy * w + ix) * ic);
                            dot_s8_1x4(
                                a0,
                                wb0.add(tap_off),
                                wb1.add(tap_off),
                                wb2.add(tap_off),
                                wb3.add(tap_off),
                                ic,
                                &mut acc,
                            );
                            for j in 0..4usize {
                                bias128[j] += conv.tap_sum_128[(o + j) * 9 + tap];
                            }
                        }
                    }
                    for j in 0..4usize {
                        let ch = o + j;
                        let s = vaddvq_s32(acc[j]) + bias128[j];
                        out_row[x * oc + ch] = rnde_u8(s as f32 * conv.scale[ch] + conv.bias[ch]);
                    }
                    o += 4;
                }
                x += 1;
            }
        }
    }

    pub unsafe fn conv3x3_u8_dotprod(input: &[u8], h: usize, w: usize, conv: &PackedQConv) -> Vec<u8> {
        let oc = conv.out_c;
        let input_s8 = xor_u8_to_s8(input);
        let mut output = vec![0u8; h * w * oc];
        let out_plane = PixelPlane::new(&mut output);

        parallel_for_chunks(h, |y| {
            let row_start = y * w * oc;
            // SAFETY: Disjoint rows are owned by each `y` iteration; `has_dotprod()` was checked by caller.
            unsafe {
                let out_row = out_plane.span(row_start, w * oc);
                conv3x3_row_dotprod(y, h, w, &input_s8, conv, out_row);
            }
        });
        output
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn conv1x1_row_dotprod(
        y: usize,
        w: usize,
        input_s8: &[i8],
        conv: &PackedQConv,
        residual: Option<(&[u8], f32)>,
        out_row: &mut [u8],
    ) {
        let ic = conv.in_c;
        let oc = conv.out_c;
        let in_ptr = input_s8.as_ptr();
        let w_ptr = conv.w_ohwi.as_ptr();
        let mut x = 0usize;
        while x + 4 <= w {
            let px0 = y * w + x;
            let a0 = in_ptr.add(px0 * ic);
            let a1 = a0.add(ic);
            let a2 = a0.add(2 * ic);
            let a3 = a0.add(3 * ic);
            let mut o = 0usize;
            while o < oc {
                let z = vdupq_n_s32(0);
                let mut acc = [[z; 4]; 4];
                dot_s8_4x4(
                    a0,
                    a1,
                    a2,
                    a3,
                    w_ptr.add(o * ic),
                    w_ptr.add((o + 1) * ic),
                    w_ptr.add((o + 2) * ic),
                    w_ptr.add((o + 3) * ic),
                    ic,
                    &mut acc,
                );
                match residual {
                    Some((res, res_scale)) => {
                        for j in 0..4usize {
                            let ch = o + j;
                            let sum128 = conv.total_sum_128[ch];
                            let sc = conv.scale[ch];
                            let bi = conv.bias[ch];
                            for p in 0..4usize {
                                let s = vaddvq_s32(acc[p][j]) + sum128;
                                let rv = f32::from(res[(px0 + p) * oc + ch]) * res_scale;
                                out_row[(x + p) * oc + ch] = rnde_u8(s as f32 * sc + bi + rv);
                            }
                        }
                    }
                    None => {
                        for j in 0..4usize {
                            let ch = o + j;
                            let sum128 = conv.total_sum_128[ch];
                            let sc = conv.scale[ch];
                            let bi = conv.bias[ch];
                            for p in 0..4usize {
                                let s = vaddvq_s32(acc[p][j]) + sum128;
                                out_row[(x + p) * oc + ch] = rnde_u8(s as f32 * sc + bi);
                            }
                        }
                    }
                }
                o += 4;
            }
            x += 4;
        }
        while x < w {
            let px0 = y * w + x;
            let a0 = in_ptr.add(px0 * ic);
            let mut o = 0usize;
            while o < oc {
                let z = vdupq_n_s32(0);
                let mut acc = [z; 4];
                dot_s8_1x4(
                    a0,
                    w_ptr.add(o * ic),
                    w_ptr.add((o + 1) * ic),
                    w_ptr.add((o + 2) * ic),
                    w_ptr.add((o + 3) * ic),
                    ic,
                    &mut acc,
                );
                for j in 0..4usize {
                    let ch = o + j;
                    let s = vaddvq_s32(acc[j]) + conv.total_sum_128[ch];
                    let mut val = s as f32 * conv.scale[ch] + conv.bias[ch];
                    if let Some((res, res_scale)) = residual {
                        val += f32::from(res[px0 * oc + ch]) * res_scale;
                    }
                    out_row[x * oc + ch] = rnde_u8(val);
                }
                o += 4;
            }
            x += 1;
        }
    }

    pub unsafe fn conv1x1_u8_dotprod(
        input: &[u8],
        h: usize,
        w: usize,
        conv: &PackedQConv,
        residual: Option<(&[u8], f32)>,
    ) -> Vec<u8> {
        let oc = conv.out_c;
        let input_s8 = xor_u8_to_s8(input);
        let mut output = vec![0u8; h * w * oc];
        let out_plane = PixelPlane::new(&mut output);

        parallel_for_chunks(h, |y| {
            let row_start = y * w * oc;
            // SAFETY: Disjoint rows are owned by each `y` iteration; `has_dotprod()` was checked by caller.
            unsafe {
                let out_row = out_plane.span(row_start, w * oc);
                conv1x1_row_dotprod(y, w, &input_s8, conv, residual, out_row);
            }
        });
        output
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn conv1x1_fe_row_dotprod(
        y: usize,
        w: usize,
        input_s8: &[i8],
        conv: &PackedQConv,
        row0: &mut [i8],
        row1: &mut [i8],
    ) {
        let ic = conv.in_c;
        let feat_c = conv.out_c / 4;
        let in_ptr = input_s8.as_ptr();
        let w_ptr = conv.w_ohwi.as_ptr();

        let mut x = 0usize;
        while x + 4 <= w {
            let px0 = y * w + x;
            let a0 = in_ptr.add(px0 * ic);
            let a1 = a0.add(ic);
            let a2 = a0.add(2 * ic);
            let a3 = a0.add(3 * ic);
            for f in 0..feat_c {
                let o = f * 4;
                let z = vdupq_n_s32(0);
                let mut acc = [[z; 4]; 4];
                dot_s8_4x4(
                    a0,
                    a1,
                    a2,
                    a3,
                    w_ptr.add(o * ic),
                    w_ptr.add((o + 1) * ic),
                    w_ptr.add((o + 2) * ic),
                    w_ptr.add((o + 3) * ic),
                    ic,
                    &mut acc,
                );
                for p in 0..4usize {
                    let xp = x + p;
                    let s0 = vaddvq_s32(acc[p][0]) + conv.total_sum_128[o];
                    let s1 = vaddvq_s32(acc[p][1]) + conv.total_sum_128[o + 1];
                    let s2 = vaddvq_s32(acc[p][2]) + conv.total_sum_128[o + 2];
                    let s3 = vaddvq_s32(acc[p][3]) + conv.total_sum_128[o + 3];
                    row0[(2 * xp) * feat_c + f] = float_to_e3m4(s0 as f32 * conv.scale[o] + conv.bias[o]);
                    row0[(2 * xp + 1) * feat_c + f] =
                        float_to_e3m4(s1 as f32 * conv.scale[o + 1] + conv.bias[o + 1]);
                    row1[(2 * xp) * feat_c + f] =
                        float_to_e3m4(s2 as f32 * conv.scale[o + 2] + conv.bias[o + 2]);
                    row1[(2 * xp + 1) * feat_c + f] =
                        float_to_e3m4(s3 as f32 * conv.scale[o + 3] + conv.bias[o + 3]);
                }
            }
            x += 4;
        }
        while x < w {
            let px0 = y * w + x;
            let a0 = in_ptr.add(px0 * ic);
            for f in 0..feat_c {
                let o = f * 4;
                let z = vdupq_n_s32(0);
                let mut acc = [z; 4];
                dot_s8_1x4(
                    a0,
                    w_ptr.add(o * ic),
                    w_ptr.add((o + 1) * ic),
                    w_ptr.add((o + 2) * ic),
                    w_ptr.add((o + 3) * ic),
                    ic,
                    &mut acc,
                );
                let s0 = vaddvq_s32(acc[0]) + conv.total_sum_128[o];
                let s1 = vaddvq_s32(acc[1]) + conv.total_sum_128[o + 1];
                let s2 = vaddvq_s32(acc[2]) + conv.total_sum_128[o + 2];
                let s3 = vaddvq_s32(acc[3]) + conv.total_sum_128[o + 3];
                row0[(2 * x) * feat_c + f] = float_to_e3m4(s0 as f32 * conv.scale[o] + conv.bias[o]);
                row0[(2 * x + 1) * feat_c + f] =
                    float_to_e3m4(s1 as f32 * conv.scale[o + 1] + conv.bias[o + 1]);
                row1[(2 * x) * feat_c + f] =
                    float_to_e3m4(s2 as f32 * conv.scale[o + 2] + conv.bias[o + 2]);
                row1[(2 * x + 1) * feat_c + f] =
                    float_to_e3m4(s3 as f32 * conv.scale[o + 3] + conv.bias[o + 3]);
            }
            x += 1;
        }
    }

    pub unsafe fn conv1x1_fe_shuffle_e3m4_dotprod(
        input: &[u8],
        h: usize,
        w: usize,
        conv: &PackedQConv,
    ) -> Vec<i8> {
        let raw_oc = conv.out_c;
        debug_assert_eq!(raw_oc % 4, 0);
        let feat_c = raw_oc / 4;
        let out_h = h * 2;
        let out_w = w * 2;
        let input_s8 = xor_u8_to_s8(input);
        let mut output = vec![0i8; out_h * out_w * feat_c];
        let out_plane = PixelPlane::new(&mut output);

        parallel_for_chunks(h, |y| {
            let row0_start = (2 * y) * out_w * feat_c;
            // SAFETY: Disjoint 2-row spans owned by each `y`; `has_dotprod()` was checked by caller.
            unsafe {
                let out_two_rows = out_plane.span(row0_start, 2 * out_w * feat_c);
                let (row0, row1) = out_two_rows.split_at_mut(out_w * feat_c);
                conv1x1_fe_row_dotprod(y, w, &input_s8, conv, row0, row1);
            }
        });
        output
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_simd {
    use std::arch::x86_64::{
        __m128i, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepi8_epi16,
        _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_madd_epi16, _mm256_setzero_si256,
        _mm_add_epi32, _mm_cvtsi128_si32, _mm_hadd_epi32, _mm_loadu_si128,
    };

    #[inline]
    pub fn has_avx2() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn dot_u8_i8_avx2(a: &[u8], b: &[i8]) -> i32 {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc = _mm256_setzero_si256();
        let mut k = 0usize;
        while k + 16 <= n {
            let va = _mm256_cvtepu8_epi16(_mm_loadu_si128(ap.add(k) as *const __m128i));
            let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(k) as *const __m128i));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
            k += 16;
        }
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256::<1>(acc);
        let sum4 = _mm_add_epi32(lo, hi);
        let sum2 = _mm_hadd_epi32(sum4, sum4);
        let sum1 = _mm_hadd_epi32(sum2, sum2);
        let mut total = _mm_cvtsi128_si32(sum1);
        while k < n {
            total += i32::from(*ap.add(k)) * i32::from(*bp.add(k));
            k += 1;
        }
        total
    }
}

#[inline(always)]
fn dot_u8_i8(a: &[u8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if x86_simd::has_avx2() {
        // SAFETY: `has_avx2()` checked runtime AVX2 support and slices have equal length.
        return unsafe { x86_simd::dot_u8_i8_avx2(a, b) };
    }
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    let mut s4 = 0i32;
    let mut s5 = 0i32;
    let mut s6 = 0i32;
    let mut s7 = 0i32;

    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += i32::from(ac[0]) * i32::from(bc[0]);
        s1 += i32::from(ac[1]) * i32::from(bc[1]);
        s2 += i32::from(ac[2]) * i32::from(bc[2]);
        s3 += i32::from(ac[3]) * i32::from(bc[3]);
        s4 += i32::from(ac[4]) * i32::from(bc[4]);
        s5 += i32::from(ac[5]) * i32::from(bc[5]);
        s6 += i32::from(ac[6]) * i32::from(bc[6]);
        s7 += i32::from(ac[7]) * i32::from(bc[7]);
    }
    let mut total = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        total += i32::from(av) * i32::from(bv);
    }
    total
}

/// Run a 3×3 zero-padded quantized spatial convolution (`u8 HWC -> u8 HWC`) with ReLU.
fn conv3x3_u8(input: &[u8], h: usize, w: usize, conv: &PackedQConv) -> Vec<u8> {
    #[cfg(target_arch = "aarch64")]
    if conv.in_c.is_multiple_of(16) && conv.out_c.is_multiple_of(4) && aarch64_simd::has_dotprod() {
        // SAFETY: `has_dotprod()` checked runtime support; `in_c % 16 == 0` and `out_c % 4 == 0`.
        return unsafe { aarch64_simd::conv3x3_u8_dotprod(input, h, w, conv) };
    }
    let ic = conv.in_c;
    let oc = conv.out_c;
    let mut output = vec![0u8; h * w * oc];
    let out_plane = PixelPlane::new(&mut output);

    parallel_for_chunks(h, |y| {
        let row_start = y * w * oc;
        // SAFETY: Disjoint rows are owned by each `y` iteration.
        let out_row = unsafe { out_plane.span(row_start, w * oc) };
        let mut acc = vec![0i32; oc];

        for x in 0..w {
            acc.fill(0);
            for ky in 0..3usize {
                let iy = y as isize + ky as isize - 1;
                if iy < 0 || iy >= h as isize {
                    continue;
                }
                let iy = iy as usize;
                for kx in 0..3usize {
                    let ix = x as isize + kx as isize - 1;
                    if ix < 0 || ix >= w as isize {
                        continue;
                    }
                    let ix = ix as usize;
                    let in_px = &input[(iy * w + ix) * ic..(iy * w + ix + 1) * ic];
                    let tap_off = (ky * 3 + kx) * ic;
                    let o_stride = 9 * ic;
                    for (o, acc_o) in acc.iter_mut().enumerate() {
                        let w_off = o * o_stride + tap_off;
                        *acc_o += dot_u8_i8(in_px, &conv.w_ohwi[w_off..w_off + ic]);
                    }
                }
            }
            let px_out = &mut out_row[x * oc..(x + 1) * oc];
            for o in 0..oc {
                px_out[o] = rnde_u8(acc[o] as f32 * conv.scale[o] + conv.bias[o]);
            }
        }
    });
    output
}

/// Run a 1×1 quantized convolution (`u8 HWC -> u8 HWC`) with optional scaled residual + ReLU.
fn conv1x1_u8(
    input: &[u8],
    h: usize,
    w: usize,
    conv: &PackedQConv,
    residual: Option<(&[u8], f32)>,
) -> Vec<u8> {
    #[cfg(target_arch = "aarch64")]
    if conv.in_c.is_multiple_of(16) && conv.out_c.is_multiple_of(4) && aarch64_simd::has_dotprod() {
        // SAFETY: `has_dotprod()` checked runtime support; `in_c % 16 == 0` and `out_c % 4 == 0`.
        return unsafe { aarch64_simd::conv1x1_u8_dotprod(input, h, w, conv, residual) };
    }
    let ic = conv.in_c;
    let oc = conv.out_c;
    let mut output = vec![0u8; h * w * oc];
    let out_plane = PixelPlane::new(&mut output);

    parallel_for_chunks(h, |y| {
        let row_start = y * w * oc;
        // SAFETY: Disjoint rows are owned by each `y` iteration.
        let out_row = unsafe { out_plane.span(row_start, w * oc) };

        for x in 0..w {
            let px_idx = y * w + x;
            let in_px = &input[px_idx * ic..(px_idx + 1) * ic];
            let px_out = &mut out_row[x * oc..(x + 1) * oc];
            match residual {
                Some((res, res_scale)) => {
                    let res_px = &res[px_idx * oc..(px_idx + 1) * oc];
                    for o in 0..oc {
                        let w_off = o * ic;
                        let acc = dot_u8_i8(in_px, &conv.w_ohwi[w_off..w_off + ic]);
                        let val = acc as f32 * conv.scale[o]
                            + conv.bias[o]
                            + f32::from(res_px[o]) * res_scale;
                        px_out[o] = rnde_u8(val);
                    }
                }
                None => {
                    for o in 0..oc {
                        let w_off = o * ic;
                        let acc = dot_u8_i8(in_px, &conv.w_ohwi[w_off..w_off + ic]);
                        let val = acc as f32 * conv.scale[o] + conv.bias[o];
                        px_out[o] = rnde_u8(val);
                    }
                }
            }
        }
    });
    output
}

/// Run `fe_conv` (1×1 -> E3M4 quantization -> 2×2 `pixel_shuffle`) producing `[2*h, 2*w, feat_c]` `i8` HWC.
fn conv1x1_fe_shuffle_e3m4(input: &[u8], h: usize, w: usize, conv: &PackedQConv) -> Vec<i8> {
    #[cfg(target_arch = "aarch64")]
    if conv.in_c.is_multiple_of(16) && conv.out_c.is_multiple_of(4) && aarch64_simd::has_dotprod() {
        // SAFETY: `has_dotprod()` checked runtime support; `in_c % 16 == 0` and `out_c % 4 == 0`.
        return unsafe { aarch64_simd::conv1x1_fe_shuffle_e3m4_dotprod(input, h, w, conv) };
    }
    let ic = conv.in_c;
    let raw_oc = conv.out_c;
    debug_assert_eq!(raw_oc % 4, 0);
    let feat_c = raw_oc / 4;
    let out_h = h * 2;
    let out_w = w * 2;
    let mut output = vec![0i8; out_h * out_w * feat_c];
    let out_plane = PixelPlane::new(&mut output);

    parallel_for_chunks(h, |y| {
        let row0_start = (2 * y) * out_w * feat_c;
        // SAFETY: Each `y` owns two contiguous output rows `[2*y, 2*y+1]`.
        let out_two_rows = unsafe { out_plane.span(row0_start, 2 * out_w * feat_c) };
        let (row0, row1) = out_two_rows.split_at_mut(out_w * feat_c);

        for x in 0..w {
            let in_px = &input[(y * w + x) * ic..(y * w + x + 1) * ic];
            let (p00, p01) = row0[(2 * x) * feat_c..(2 * x + 2) * feat_c].split_at_mut(feat_c);
            let (p10, p11) = row1[(2 * x) * feat_c..(2 * x + 2) * feat_c].split_at_mut(feat_c);

            for f in 0..feat_c {
                for g in 0..4usize {
                    let o = f * 4 + g;
                    let w_off = o * ic;
                    let acc = dot_u8_i8(in_px, &conv.w_ohwi[w_off..w_off + ic]);
                    let val = acc as f32 * conv.scale[o] + conv.bias[o];
                    let code = float_to_e3m4(val);
                    match g {
                        0 => p00[f] = code,
                        1 => p01[f] = code,
                        2 => p10[f] = code,
                        _ => p11[f] = code,
                    }
                }
            }
        }
    });
    output
}

/// 2×2 max pool on `u8` HWC tensor (`[h, w, c] -> [h/2, w/2, c]`).
fn max_pool2d_u8(input: &[u8], h: usize, w: usize, c: usize) -> Vec<u8> {
    let oh = h / 2;
    let ow = w / 2;
    let mut output = vec![0u8; oh * ow * c];
    let out_plane = PixelPlane::new(&mut output);

    parallel_for_chunks(oh, |y| {
        // SAFETY: Disjoint rows are owned by each `y` iteration.
        let out_row = unsafe { out_plane.span(y * ow * c, ow * c) };
        let y0 = 2 * y;
        let y1 = y0 + 1;
        for x in 0..ow {
            let x0 = 2 * x;
            let x1 = x0 + 1;
            let a = &input[(y0 * w + x0) * c..(y0 * w + x0 + 1) * c];
            let b = &input[(y0 * w + x1) * c..(y0 * w + x1 + 1) * c];
            let d = &input[(y1 * w + x0) * c..(y1 * w + x0 + 1) * c];
            let e = &input[(y1 * w + x1) * c..(y1 * w + x1 + 1) * c];
            let dst = &mut out_row[x * c..(x + 1) * c];
            for ch in 0..c {
                dst[ch] = a[ch].max(b[ch]).max(d[ch]).max(e[ch]);
            }
        }
    });
    output
}

/// Nearest 2× upsample of `coarse` (`[h/2, w/2, c]`) added with saturation to `skip` (`[h, w, c]`).
fn upsample_add_u8(coarse: &[u8], skip: &[u8], h: usize, w: usize, c: usize) -> Vec<u8> {
    let cw = w / 2;
    let mut output = vec![0u8; h * w * c];
    let out_plane = PixelPlane::new(&mut output);

    parallel_for_chunks(h, |y| {
        // SAFETY: Disjoint rows are owned by each `y` iteration.
        let out_row = unsafe { out_plane.span(y * w * c, w * c) };
        let cy = y / 2;
        for x in 0..w {
            let cx = x / 2;
            let up = &coarse[(cy * cw + cx) * c..(cy * cw + cx + 1) * c];
            let sk = &skip[(y * w + x) * c..(y * w + x + 1) * c];
            let dst = &mut out_row[x * c..(x + 1) * c];
            for ch in 0..c {
                dst[ch] = up[ch].saturating_add(sk[ch]);
            }
        }
    });
    output
}

/// Embed MLP + 2×2 pixel-unshuffle on an HWC `fe_input` tensor (`[pad_h, pad_w, ic] -> [pad_h/2, pad_w/2, 128]`).
fn run_embed_mlp(
    fe_input: &[f32],
    pad_h: usize,
    pad_w: usize,
    conv_a: &PackedEmbedConv,
    conv_b: &PackedEmbedConv,
) -> Vec<u8> {
    let ic = conv_a.in_c;
    let mc = conv_a.out_c; // 64
    let oc = conv_b.out_c; // 32
    let out_h = pad_h / 2;
    let out_w = pad_w / 2;
    let unshuf_c = oc * 4; // 128

    let mut dst = vec![0u8; out_h * out_w * unshuf_c];
    let dst_plane = PixelPlane::new(&mut dst);

    parallel_for_chunks(out_h, |hy| {
        // SAFETY: Disjoint destination rows owned by each `hy`.
        let out_row = unsafe { dst_plane.span(hy * out_w * unshuf_c, out_w * unshuf_c) };
        let mut mid = vec![0.0f32; mc];
        let mut out_acc = vec![0.0f32; oc];

        for hx in 0..out_w {
            let out_px = &mut out_row[hx * unshuf_c..(hx + 1) * unshuf_c];
            for sub_y in 0..2usize {
                let y = 2 * hy + sub_y;
                for sub_x in 0..2usize {
                    let x = 2 * hx + sub_x;
                    let sub_idx = 2 * sub_y + sub_x;
                    let in_px = &fe_input[(y * pad_w + x) * ic..(y * pad_w + x + 1) * ic];

                    // conv_a + ReLU: outer-product over c with hoisted round_f16 (exact sequential order per m)
                    mid.copy_from_slice(&conv_a.bias);
                    for (c, &raw_v) in in_px.iter().enumerate() {
                        let v = round_f16(raw_v);
                        if v != 0.0 {
                            let w_row = &conv_a.w_io[c * mc..(c + 1) * mc];
                            for (acc, &w) in mid.iter_mut().zip(w_row.iter()) {
                                *acc += v * w;
                            }
                        }
                    }
                    for v in &mut mid {
                        *v = if *v > 0.0 { round_f16(*v) } else { 0.0 };
                    }

                    // conv_b + ReLU + rnde_u8 + pixel_unshuffle(2): skips ReLU-zeroed mid channels (~50% sparse)
                    out_acc.copy_from_slice(&conv_b.bias);
                    for (m, &mv) in mid.iter().enumerate() {
                        if mv != 0.0 {
                            let w_row = &conv_b.w_io[m * oc..(m + 1) * oc];
                            for (acc, &w) in out_acc.iter_mut().zip(w_row.iter()) {
                                *acc += mv * w;
                            }
                        }
                    }
                    for (o, &acc) in out_acc.iter().enumerate() {
                        out_px[o * 4 + sub_idx] = rnde_u8(acc);
                    }
                }
            }
        }
    });
    dst
}

/// Build the 5-level `avg_pool2d` pyramid from an FP16-rounded level-0 RGB buffer `[pad_h, pad_w]`.
fn build_pyramid_5(level0: Vec<[f32; 3]>, pad_h: usize, pad_w: usize) -> [Vec<[f32; 3]>; 5] {
    let mut levels: Vec<Vec<[f32; 3]>> = Vec::with_capacity(5);
    levels.push(level0);
    let mut cur_h = pad_h;
    let mut cur_w = pad_w;
    for _ in 1..5 {
        let next_h = cur_h / 2;
        let next_w = cur_w / 2;
        let prev = levels.last().expect("pyramid level 0 exists");
        let mut next = vec![[0.0f32; 3]; next_h * next_w];
        let next_plane = PixelPlane::new(&mut next);
        let cw = cur_w;
        parallel_for_chunks(next_h, |y| {
            // SAFETY: Disjoint rows owned by each `y`.
            let row = unsafe { next_plane.span(y * next_w, next_w) };
            let r0 = (2 * y) * cw;
            let r1 = (2 * y + 1) * cw;
            for x in 0..next_w {
                let p00 = prev[r0 + 2 * x];
                let p01 = prev[r0 + 2 * x + 1];
                let p10 = prev[r1 + 2 * x];
                let p11 = prev[r1 + 2 * x + 1];
                row[x] = [
                    round_f16((p00[0] + p01[0] + p10[0] + p11[0]) * 0.25),
                    round_f16((p00[1] + p01[1] + p10[1] + p11[1]) * 0.25),
                    round_f16((p00[2] + p01[2] + p10[2] + p11[2]) * 0.25),
                ];
            }
        });
        levels.push(next);
        cur_h = next_h;
        cur_w = next_w;
    }
    levels
        .try_into()
        .expect("pyramid always has exactly 5 levels")
}

/// Apply one pyramid level's kernel-predicting filter + optional learned 2×2 upsample & blend.
///
/// Matches `sycl_output_filter.h` and `training/filtering.py`.
#[allow(clippy::too_many_arguments)]
fn output_filter_level(
    fine: &[[f32; 3]],
    fine_h: usize,
    fine_w: usize,
    features: &[i8],
    feat_c: usize,
    coarse: Option<(&[[f32; 3]], usize, usize)>,
    k: usize,
    out_h: usize,
    out_w: usize,
    clamp_nonneg: bool,
    store_history: bool,
) -> (Vec<[f32; 3]>, Option<Vec<[f32; 3]>>) {
    let halo = (k / 2) as isize;
    let k2 = k * k;
    let mut dst = vec![[0.0f32; 3]; out_h * out_w];
    let mut raw_hist = if store_history {
        Some(vec![[0.0f32; 3]; out_h * out_w])
    } else {
        None
    };

    let dst_plane = PixelPlane::new(&mut dst);
    let hist_plane = raw_hist.as_mut().map(|v| PixelPlane::new(v));

    parallel_for_chunks(out_h, |y| {
        // SAFETY: Disjoint rows owned by each `y`.
        let out_row = unsafe { dst_plane.span(y * out_w, out_w) };
        let mut hist_row = hist_plane
            .as_ref()
            .map(|p| unsafe { p.span(y * out_w, out_w) });

        let mut tap_logits = [0.0f32; 25];
        let mut up_logits = [0.0f32; 4];

        for x in 0..out_w {
            let f_off = (y * fine_w + x) * feat_c;
            for n in 0..k2 {
                tap_logits[n] = e3m4_to_f32(features[f_off + n]);
            }
            softmax_inplace(&mut tap_logits[..k2]);

            let mut acc = [0.0f32; 3];
            for ky in 0..k {
                let sy = (y as isize + ky as isize - halo).clamp(0, fine_h as isize - 1) as usize;
                let row_off = sy * fine_w;
                for kx in 0..k {
                    let sx =
                        (x as isize + kx as isize - halo).clamp(0, fine_w as isize - 1) as usize;
                    let w_tap = tap_logits[ky * k + kx];
                    let p = fine[row_off + sx];
                    acc[0] += p[0] * w_tap;
                    acc[1] += p[1] * w_tap;
                    acc[2] += p[2] * w_tap;
                }
            }

            if let Some((coarse_buf, ch, cw)) = coarse {
                for u in 0..4 {
                    up_logits[u] = e3m4_to_f32(features[f_off + k2 + u]);
                }
                softmax_inplace(&mut up_logits);
                let blend_w = sigmoid(e3m4_to_f32(features[f_off + k2 + 4]));

                let cy0 = (y as isize - 1).div_euclid(2);
                let cx0 = (x as isize - 1).div_euclid(2);
                let mut up = [0.0f32; 3];
                for j in 0..2isize {
                    let cy = (cy0 + j).clamp(0, ch as isize - 1) as usize;
                    for i in 0..2isize {
                        let cx = (cx0 + i).clamp(0, cw as isize - 1) as usize;
                        let uw = up_logits[(j * 2 + i) as usize];
                        let cp = coarse_buf[cy * cw + cx];
                        up[0] += cp[0] * uw;
                        up[1] += cp[1] * uw;
                        up[2] += cp[2] * uw;
                    }
                }
                acc[0] += blend_w * (up[0] - acc[0]);
                acc[1] += blend_w * (up[1] - acc[1]);
                acc[2] += blend_w * (up[2] - acc[2]);
            }

            if let Some(ref mut h_row) = hist_row {
                h_row[x] = [round_f16(acc[0]), round_f16(acc[1]), round_f16(acc[2])];
            }

            if clamp_nonneg {
                out_row[x] = [
                    round_f16(acc[0].max(0.0)),
                    round_f16(acc[1].max(0.0)),
                    round_f16(acc[2].max(0.0)),
                ];
            } else {
                out_row[x] = [round_f16(acc[0]), round_f16(acc[1]), round_f16(acc[2])];
            }
        }
    });

    (dst, raw_hist)
}

/// Output of `UNetFE`: 5 E3M4 feature tensors at `[L0, L1, L2, L3, L4]`.
struct UnetFeatures {
    /// `[L0, L1, L2, L3, L4]` in HWC `i8` E3M4 layout.
    levels: [Vec<i8>; 5],
    /// Channel count at each level (`[30, 30, 30, 30, 25]` spatial; `[30, 14, 14, 14, 9]` temporal).
    ch: [usize; 5],
}

impl CpuKpuNet {
    /// Pack parsed `.tza` weights into a CPU-ready `KPUNet` runner.
    #[must_use]
    pub fn from_weights(weights: &Oidn3Weights) -> Self {
        Self {
            kind: weights.kind,
            accum_scale: weights.accum_scale,
            disocclusion_threshold: weights.disocclusion_threshold,
            embed_a: PackedEmbedConv::from_weights(&weights.embed_a),
            embed_b: PackedEmbedConv::from_weights(&weights.embed_b),
            enc: [
                PackedEncBlock::from_weights(&weights.enc[0]),
                PackedEncBlock::from_weights(&weights.enc[1]),
                PackedEncBlock::from_weights(&weights.enc[2]),
                PackedEncBlock::from_weights(&weights.enc[3]),
            ],
            enc4a: PackedQConv::from_weights(&weights.enc4a),
            enc4b: PackedBottleneckOut::from_weights(&weights.enc4b),
            dec: [
                PackedDecBlock::from_weights(&weights.dec[0]),
                PackedDecBlock::from_weights(&weights.dec[1]),
                PackedDecBlock::from_weights(&weights.dec[2]),
            ],
            dec0: PackedDec0::from_weights(&weights.dec0),
        }
    }

    /// Model kind (`Spatial` or `Temporal`).
    #[must_use]
    pub const fn kind(&self) -> Oidn3ModelKind {
        self.kind
    }

    fn run_unet_backbone(&self, skip0: Vec<u8>, pad_h: usize, pad_w: usize) -> UnetFeatures {
        let h0 = pad_h / 2;
        let w0 = pad_w / 2;

        // Encoder
        let run_enc = |x: &[u8], h: usize, w: usize, blk: &PackedEncBlock| -> Vec<u8> {
            let s = conv3x3_u8(x, h, w, &blk.spat);
            let e = conv1x1_u8(&s, h, w, &blk.expd, None);
            let p = conv1x1_u8(&e, h, w, &blk.proj, Some((&s, blk.residual_scale)));
            max_pool2d_u8(&p, h, w, blk.proj.out_c)
        };

        let skip1 = run_enc(&skip0, h0, w0, &self.enc[0]);
        let (h1, w1) = (h0 / 2, w0 / 2);
        let skip2 = run_enc(&skip1, h1, w1, &self.enc[1]);
        let (h2, w2) = (h1 / 2, w1 / 2);
        let skip3 = run_enc(&skip2, h2, w2, &self.enc[2]);
        let (h3, w3) = (h2 / 2, w2 / 2);
        let x4_in = run_enc(&skip3, h3, w3, &self.enc[3]);
        let (h4, w4) = (h3 / 2, w3 / 2);

        // Bottleneck
        let x4a = conv3x3_u8(&x4_in, h4, w4, &self.enc4a);
        let x4b = conv3x3_u8(&x4a, h4, w4, &self.enc4b.spat);
        let fe4 = conv1x1_fe_shuffle_e3m4(&x4b, h4, w4, &self.enc4b.fe);

        // Decoder levels 3, 2, 1
        let run_dec = |up_src: &[u8],
                       skip: &[u8],
                       h: usize,
                       w: usize,
                       blk: &PackedDecBlock|
         -> (Vec<u8>, Vec<i8>) {
            let added = upsample_add_u8(up_src, skip, h, w, blk.spat.in_c);
            let s = conv3x3_u8(&added, h, w, &blk.spat);
            let e = conv1x1_u8(&s, h, w, &blk.expd, None);
            let p = conv1x1_u8(&e, h, w, &blk.proj, Some((&s, blk.residual_scale)));
            let fe = conv1x1_fe_shuffle_e3m4(&p, h, w, &blk.fe);
            (p, fe)
        };

        let (d3, fe3) = run_dec(&x4b, &skip3, h3, w3, &self.dec[0]);
        let (d2, fe2) = run_dec(&d3, &skip2, h2, w2, &self.dec[1]);
        let (d1, fe1) = run_dec(&d2, &skip1, h1, w1, &self.dec[2]);

        // Finest decoder level 0 (no proj_conv; fe_conv reads expd_conv directly)
        let added0 = upsample_add_u8(&d1, &skip0, h0, w0, self.dec0.spat.in_c);
        let s0 = conv3x3_u8(&added0, h0, w0, &self.dec0.spat);
        let e0 = conv1x1_u8(&s0, h0, w0, &self.dec0.expd, None);
        let fe0 = conv1x1_fe_shuffle_e3m4(&e0, h0, w0, &self.dec0.fe);

        UnetFeatures {
            ch: [
                self.dec0.fe.out_c / 4,
                self.dec[2].fe.out_c / 4,
                self.dec[1].fe.out_c / 4,
                self.dec[0].fe.out_c / 4,
                self.enc4b.fe.out_c / 4,
            ],
            levels: [fe0, fe1, fe2, fe3, fe4],
        }
    }

    /// Execute `RTViewportSpatialDenoise` on CPU and return denoised linear RGB `[height * width]`.
    ///
    /// # Errors
    /// Returns an error if this model is not `Spatial` or buffer sizes do not match `width * height`.
    pub fn execute_spatial(&self, input: &SpatialInputs<'_>) -> Result<Vec<[f32; 3]>, String> {
        if self.kind != Oidn3ModelKind::Spatial {
            return Err("expected spatial oidn3 weights for execute_spatial".into());
        }
        let w = input.width;
        let h = input.height;
        let n = w * h;
        if n == 0 {
            return Ok(Vec::new());
        }
        if input.color.len() != n || input.albedo.len() != n || input.normal.len() != n {
            return Err(format!(
                "oidn3 spatial buffer size mismatch for {w}x{h} (expected {n} pixels)"
            ));
        }

        let exposure = input
            .exposure
            .filter(|e| e.is_finite() && *e > 0.0)
            .unwrap_or_else(|| compute_autoexposure(input.color, w, h));

        let (pad_h, pad_w) = padded_size(h, w);

        // 1. Assemble 9-channel fe_input (zero in padding)
        let mut fe_input = vec![0.0f32; pad_h * pad_w * 9];
        let fe_plane = PixelPlane::new(&mut fe_input);
        parallel_for_chunks(h, |y| {
            // SAFETY: Disjoint rows owned by each `y`.
            let dst_row = unsafe { fe_plane.span(y * pad_w * 9, w * 9) };
            let src_off = y * w;
            for x in 0..w {
                let c = encode_hdr_color(input.color[src_off + x], exposure);
                let a = input.albedo[src_off + x];
                let nrm = input.normal[src_off + x];
                let o = x * 9;
                dst_row[o] = c[0];
                dst_row[o + 1] = c[1];
                dst_row[o + 2] = c[2];
                dst_row[o + 3] = encode_albedo_scalar(a[0]);
                dst_row[o + 4] = encode_albedo_scalar(a[1]);
                dst_row[o + 5] = encode_albedo_scalar(a[2]);
                dst_row[o + 6] = encode_normal_scalar(nrm[0]);
                dst_row[o + 7] = encode_normal_scalar(nrm[1]);
                dst_row[o + 8] = encode_normal_scalar(nrm[2]);
            }
        });

        // 2. Embed MLP + U-Net backbone
        let skip0 = run_embed_mlp(&fe_input, pad_h, pad_w, &self.embed_a, &self.embed_b);
        let feats = self.run_unet_backbone(skip0, pad_h, pad_w);

        // 3. Replicate-padded 5-level FP16 color pyramid
        let mut level0 = vec![[0.0f32; 3]; pad_h * pad_w];
        for y in 0..pad_h {
            let sy = y.min(h - 1);
            for x in 0..pad_w {
                let sx = x.min(w - 1);
                let c = input.color[sy * w + sx];
                level0[y * pad_w + x] = [
                    round_f16(sanitize_pyramid_color(c[0])),
                    round_f16(sanitize_pyramid_color(c[1])),
                    round_f16(sanitize_pyramid_color(c[2])),
                ];
            }
        }
        let pyramid = build_pyramid_5(level0, pad_h, pad_w);

        // 4. Coarse-to-fine 5×5 kernel-predicting pyramid filter
        let k = 5usize;
        let (h4, w4) = (pad_h >> 4, pad_w >> 4);
        let (h3, w3) = (pad_h >> 3, pad_w >> 3);
        let (h2, w2) = (pad_h >> 2, pad_w >> 2);
        let (h1, w1) = (pad_h >> 1, pad_w >> 1);

        let (f4, _) = output_filter_level(
            &pyramid[4], h4, w4, &feats.levels[4], feats.ch[4], None, k, h4, w4, false, false,
        );
        let (f3, _) = output_filter_level(
            &pyramid[3], h3, w3, &feats.levels[3], feats.ch[3], Some((&f4, h4, w4)), k, h3, w3,
            false, false,
        );
        let (f2, _) = output_filter_level(
            &pyramid[2], h2, w2, &feats.levels[2], feats.ch[2], Some((&f3, h3, w3)), k, h2, w2,
            false, false,
        );
        let (f1, _) = output_filter_level(
            &pyramid[1], h1, w1, &feats.levels[1], feats.ch[1], Some((&f2, h2, w2)), k, h1, w1,
            false, false,
        );
        let (out, _) = output_filter_level(
            &pyramid[0], pad_h, pad_w, &feats.levels[0], feats.ch[0], Some((&f1, h1, w1)), k, h, w,
            true, false,
        );
        Ok(out)
    }

    /// Execute one frame of `RTViewportTemporalDenoiseUpscale` on CPU and update `state`.
    ///
    /// Supports 1× to 3× upscaling (`out_width / in_width <= 3`, `out_height / in_height <= 3`).
    ///
    /// # Errors
    /// Returns an error if this model is not `Temporal`, upscale ratios are invalid, or buffer sizes mismatch.
    pub fn execute_temporal(
        &self,
        input: &TemporalInputs<'_>,
        state: &mut CpuTemporalState,
    ) -> Result<Vec<[f32; 3]>, String> {
        if self.kind != Oidn3ModelKind::Temporal {
            return Err("expected temporal oidn3 weights for execute_temporal".into());
        }
        let iw = input.in_width;
        let ih = input.in_height;
        let ow = input.out_width;
        let oh = input.out_height;
        if iw == 0 || ih == 0 || ow == 0 || oh == 0 {
            return Ok(Vec::new());
        }
        if ow < iw || oh < ih || ow / 3 > iw || oh / 3 > ih {
            return Err(format!(
                "oidn3 temporal output {ow}x{oh} outside supported 1x..3x upscale of {iw}x{ih}"
            ));
        }
        let in_n = iw * ih;
        if input.color.len() != in_n
            || input.diffuse_albedo.len() != in_n
            || input.specular_albedo.len() != in_n
            || input.normal.len() != in_n
            || input.roughness.len() != in_n
            || input.depth.len() != in_n
            || input.motion.len() != in_n
        {
            return Err(format!(
                "oidn3 temporal input buffer size mismatch for {iw}x{ih}"
            ));
        }

        state.ensure_dims(iw, ih, ow, oh);
        if input.reset_history {
            state.reset();
        }

        let has_history = state.frame_index > 0;
        let jitter_x = nan_to_zero(input.jitter_offset[0]).clamp(-0.5, 0.5);
        let jitter_y = nan_to_zero(input.jitter_offset[1]).clamp(-0.5, 0.5);
        let prev_jitter_x = state.prev_jitter[0];
        let prev_jitter_y = state.prev_jitter[1];
        let motion_scale = if has_history { 1.0f32 } else { 0.0f32 };
        let frame_accum_scale = if has_history { self.accum_scale } else { 0.0 };
        let frame_disocc_thresh = if has_history {
            self.disocclusion_threshold
        } else {
            0.0
        };

        // Exposure (user override or temporally smoothed autoexposure)
        let (exposure, used_auto_exp) = match input.exposure.filter(|e| e.is_finite() && *e > 0.0) {
            Some(e) => (e, false),
            None => {
                let raw = compute_autoexposure(input.color, iw, ih);
                let smoothed = smooth_autoexposure(raw, state.prev_exposure);
                (smoothed, true)
            }
        };

        // 1. Disocclusion + 3×3 min-depth dilation at input resolution (matches `sycl_disocclusion.h`)
        let sanitize_linear_depth = |d: f32| -> f32 {
            if d > 0.0 && d < f32::MAX {
                d
            } else {
                f32::MAX
            }
        };

        // Packed per input pixel: [dilated_mx, dilated_my, disocc, depth_slope] (FP16-rounded like SYCL)
        let mut disocc_pack = vec![[0.0f32; 4]; in_n];
        let mut cur_dilated_depth = vec![0.0f32; in_n];

        let disocc_plane = PixelPlane::new(&mut disocc_pack);
        let ddepth_plane = PixelPlane::new(&mut cur_dilated_depth);
        let prev_ddepth = &state.prev_dilated_depth;

        const NEIGHBORS: [(isize, isize); 9] = [
            (0, 0),
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ];

        parallel_for_chunks(ih, |y| {
            // SAFETY: Disjoint rows owned by each `y`.
            let dp_row = unsafe { disocc_plane.span(y * iw, iw) };
            let dd_row = unsafe { ddepth_plane.span(y * iw, iw) };

            for x in 0..iw {
                let mut raw_depth = 0.0f32;
                let mut dilated_depth = 0.0f32;
                let mut dilated_depth_cur = 0.0f32;
                let mut mx = 0.0f32;
                let mut my = 0.0f32;

                for (k_idx, &(dy, dx)) in NEIGHBORS.iter().enumerate() {
                    let ny = (y as isize + dy).clamp(0, ih as isize - 1) as usize;
                    let nx = (x as isize + dx).clamp(0, iw as isize - 1) as usize;
                    let ni = ny * iw + nx;
                    let d = sanitize_linear_depth(input.depth[ni]);
                    let mv = input.motion[ni];
                    let mxk = nan_to_zero(mv[0] * motion_scale).clamp(-HLF_MAX, HLF_MAX);
                    let myk = nan_to_zero(mv[1] * motion_scale).clamp(-HLF_MAX, HLF_MAX);
                    let mzk = nan_to_zero(mv[2]).clamp(-f32::MAX, f32::MAX);
                    let d_cur = d + mzk;

                    if k_idx == 0 {
                        raw_depth = d;
                        dilated_depth = d;
                        dilated_depth_cur = d_cur;
                        mx = mxk;
                        my = myk;
                    } else {
                        if d < dilated_depth {
                            dilated_depth = d;
                            mx = mxk;
                            my = myk;
                        }
                        if d_cur < dilated_depth_cur {
                            dilated_depth_cur = d_cur;
                        }
                    }
                }
                dilated_depth_cur = dilated_depth_cur.min(f32::MAX);
                let depth_slope = (raw_depth - dilated_depth) / raw_depth.max(f32::MIN_POSITIVE);

                // Bilinear warp of previous dilated depth with per-tap relative-depth resolve
                let wx_pos = x as f32 + (mx + (prev_jitter_x - jitter_x));
                let wy_pos = y as f32 + (my + (prev_jitter_y - jitter_y));
                let x_floor = wx_pos.floor();
                let y_floor = wy_pos.floor();
                let fx = wx_pos - x_floor;
                let fy = wy_pos - y_floor;
                let x0 = x_floor as isize;
                let y0 = y_floor as isize;
                let w_x = [1.0 - fx, fx];
                let w_y = [1.0 - fy, fy];

                let mut disocc = 0.0f32;
                for iy in 0..2isize {
                    for ix in 0..2isize {
                        let tx = x0 + ix;
                        let ty = y0 + iy;
                        if tx >= 0 && tx < iw as isize && ty >= 0 && ty < ih as isize {
                            let prev_d = prev_ddepth[ty as usize * iw + tx as usize];
                            let rel_diff = (dilated_depth_cur - prev_d).abs() / prev_d.max(1e-7);
                            if rel_diff < frame_disocc_thresh {
                                disocc += w_x[ix as usize] * w_y[iy as usize];
                            }
                        }
                    }
                }
                disocc = disocc.max(0.0);

                dp_row[x] = [
                    round_f16(mx),
                    round_f16(my),
                    round_f16(disocc),
                    round_f16(depth_slope),
                ];
                dd_row[x] = dilated_depth;
            }
        });

        // 2. Assemble 26-channel `fe_input` at output resolution + Catmull-Rom clamped history warp
        let (pad_h, pad_w) = padded_size(oh, ow);
        let inv_scale_x = iw as f32 / ow as f32;
        let inv_scale_y = ih as f32 / oh as f32;
        let upscale_x = ow as f32 / iw as f32;
        let upscale_y = oh as f32 / ih as f32;

        let mut fe_input = vec![0.0f32; pad_h * pad_w * 26];
        let mut warped_prev_output = vec![[0.0f32; 3]; oh * ow];
        let mut warped_prev_hidden = vec![[0.0f32; 4]; oh * ow];

        let fe_plane = PixelPlane::new(&mut fe_input);
        let wout_plane = PixelPlane::new(&mut warped_prev_output);
        let whid_plane = PixelPlane::new(&mut warped_prev_hidden);
        let hist_out = &state.history_output;
        let hist_hid = &state.history_hidden;

        parallel_for_chunks(oh, |y| {
            // SAFETY: Disjoint rows owned by each `y`.
            let fe_row = unsafe { fe_plane.span(y * pad_w * 26, ow * 26) };
            let wout_row = unsafe { wout_plane.span(y * ow, ow) };
            let whid_row = unsafe { whid_plane.span(y * ow, ow) };

            let h_src_f = (y as f32 + 0.5) * inv_scale_y + jitter_y;
            let h_src_floor = h_src_f.floor();
            let fy_res = h_src_f - h_src_floor;
            let h_src = (h_src_floor as isize).clamp(0, ih as isize - 1) as usize;

            for x in 0..ow {
                let w_src_f = (x as f32 + 0.5) * inv_scale_x + jitter_x;
                let w_src_floor = w_src_f.floor();
                let fx_res = w_src_f - w_src_floor;
                let w_src = (w_src_floor as isize).clamp(0, iw as isize - 1) as usize;
                let si = h_src * iw + w_src;

                let col = encode_hdr_color(input.color[si], exposure);
                let dalb = input.diffuse_albedo[si];
                let salb = input.specular_albedo[si];
                let nrm = input.normal[si];
                let rgh = encode_albedo_scalar(input.roughness[si]);
                let dp = disocc_pack[si]; // [dil_mx, dil_my, disocc, depth_slope]

                let raw_mv = input.motion[si];
                let raw_mx = nan_to_zero(raw_mv[0] * motion_scale).clamp(-HLF_MAX, HLF_MAX);
                let raw_my = nan_to_zero(raw_mv[1] * motion_scale).clamp(-HLF_MAX, HLF_MAX);
                let sp_x = raw_mx * upscale_x;
                let sp_y = raw_my * upscale_y;
                let speed = (sp_x * sp_x + sp_y * sp_y).sqrt();

                // 4×4 Catmull-Rom clamped warp of history_output (3ch) and history_hidden (4ch)
                let w_prev = x as f32 + dp[0] * upscale_x;
                let h_prev = y as f32 + dp[1] * upscale_y;
                let wf = w_prev.floor();
                let hf = h_prev.floor();
                let w0 = wf as isize;
                let h0 = hf as isize;
                let w_w = catmull_rom_weights(w_prev - wf);
                let h_w = catmull_rom_weights(h_prev - hf);

                let mut sum_out = [0.0f32; 3];
                let mut min_out = [f32::INFINITY; 3];
                let mut max_out = [f32::NEG_INFINITY; 3];
                let mut sum_hid = [0.0f32; 4];
                let mut min_hid = [f32::INFINITY; 4];
                let mut max_hid = [f32::NEG_INFINITY; 4];

                for (kh, &hw) in h_w.iter().enumerate() {
                    let ty = h0 + kh as isize - 1;
                    let y_in = ty >= 0 && ty < oh as isize;
                    for (kw, &ww) in w_w.iter().enumerate() {
                        let tx = w0 + kw as isize - 1;
                        let inside = y_in && tx >= 0 && tx < ow as isize;
                        let wt = if inside { ww * hw } else { 0.0 };
                        let (vo, vh) = if inside {
                            let idx = ty as usize * ow + tx as usize;
                            (hist_out[idx], hist_hid[idx])
                        } else {
                            ([0.0; 3], [0.0; 4])
                        };
                        for c in 0..3 {
                            sum_out[c] += vo[c] * wt;
                        }
                        for c in 0..4 {
                            sum_hid[c] += vh[c] * wt;
                        }
                        let inner = (kh == 1 || kh == 2) && (kw == 1 || kw == 2);
                        if inner {
                            for c in 0..3 {
                                min_out[c] = min_out[c].min(vo[c]);
                                max_out[c] = max_out[c].max(vo[c]);
                            }
                            for c in 0..4 {
                                min_hid[c] = min_hid[c].min(vh[c]);
                                max_hid[c] = max_hid[c].max(vh[c]);
                            }
                        }
                    }
                }
                for c in 0..3 {
                    sum_out[c] = sum_out[c].clamp(min_out[c], max_out[c]);
                }
                for c in 0..4 {
                    sum_hid[c] = sum_hid[c].clamp(min_hid[c], max_hid[c]);
                }

                wout_row[x] = [
                    round_f16(sum_out[0]),
                    round_f16(sum_out[1]),
                    round_f16(sum_out[2]),
                ];
                whid_row[x] = [
                    round_f16(sum_hid[0]),
                    round_f16(sum_hid[1]),
                    round_f16(sum_hid[2]),
                    round_f16(sum_hid[3]),
                ];

                let prev_col_enc = encode_hdr_color(sum_out, exposure);

                let o = x * 26;
                fe_row[o] = col[0];
                fe_row[o + 1] = col[1];
                fe_row[o + 2] = col[2];
                fe_row[o + 3] = encode_albedo_scalar(dalb[0]);
                fe_row[o + 4] = encode_albedo_scalar(dalb[1]);
                fe_row[o + 5] = encode_albedo_scalar(dalb[2]);
                fe_row[o + 6] = encode_albedo_scalar(salb[0]);
                fe_row[o + 7] = encode_albedo_scalar(salb[1]);
                fe_row[o + 8] = encode_albedo_scalar(salb[2]);
                fe_row[o + 9] = encode_normal_scalar(nrm[0]);
                fe_row[o + 10] = encode_normal_scalar(nrm[1]);
                fe_row[o + 11] = encode_normal_scalar(nrm[2]);
                fe_row[o + 12] = rgh;
                fe_row[o + 13] = dp[2]; // disocclusion
                fe_row[o + 14] = dp[3]; // depth_slope
                fe_row[o + 15] = fx_res;
                fe_row[o + 16] = fy_res;
                fe_row[o + 17] = speed.clamp(0.0, 1.0);
                fe_row[o + 18] = (speed * (1.0 / 64.0)).clamp(0.0, 1.0);
                fe_row[o + 19] = prev_col_enc[0];
                fe_row[o + 20] = prev_col_enc[1];
                fe_row[o + 21] = prev_col_enc[2];
                fe_row[o + 22] = sum_hid[0];
                fe_row[o + 23] = sum_hid[1];
                fe_row[o + 24] = sum_hid[2];
                fe_row[o + 25] = sum_hid[3];
            }
        });

        // 3. Embed MLP + U-Net backbone (K=3)
        let skip0 = run_embed_mlp(&fe_input, pad_h, pad_w, &self.embed_a, &self.embed_b);
        let feats = self.run_unet_backbone(skip0, pad_h, pad_w);

        // 4. Temporal InputPyramid: learned 3×3 color resample + history blend + hidden update
        // `dec0` features have 30 channels:
        //   Group A [0..14]: filter(9), upsample(4), blend(1)
        //   Group B [14..30]: hidden(4) at 14..18, hidden_blend(1) at 18, hist_gate(1) at 19,
        //                     resample(9) at 20..29, hist_blend(1) at 29
        let feat0 = &feats.levels[0];
        let feat0_c = feats.ch[0]; // 30
        let mut level0 = vec![[0.0f32; 3]; pad_h * pad_w];
        let mut next_hidden = vec![[0.0f32; 4]; oh * ow];

        let l0_plane = PixelPlane::new(&mut level0);
        let nhid_plane = PixelPlane::new(&mut next_hidden);

        parallel_for_chunks(pad_h, |y| {
            // SAFETY: Disjoint rows owned by each `y`.
            let l0_row = unsafe { l0_plane.span(y * pad_w, pad_w) };
            let mut nhid_row = if y < oh {
                Some(unsafe { nhid_plane.span(y * ow, ow) })
            } else {
                None
            };

            let y_clamp = y.min(oh - 1);
            let h_src = (y_clamp as f32 + 0.5) * inv_scale_y + jitter_y;
            let h_src0 = h_src.floor() as isize;
            let mut resample_logits = [0.0f32; 9];

            for x in 0..pad_w {
                let x_clamp = x.min(ow - 1);
                let f_off = (y_clamp * pad_w + x_clamp) * feat0_c;

                let hist_gate = sigmoid(e3m4_to_f32(feat0[f_off + 19]));

                // Update hidden state for pixels inside logical output
                if let Some(ref mut hr) = nhid_row {
                    if x < ow {
                        let hid_blend =
                            sigmoid(e3m4_to_f32(feat0[f_off + 18])) * hist_gate * frame_accum_scale;
                        let prev_h = warped_prev_hidden[y * ow + x];
                        let mut h_out = [0.0f32; 4];
                        for c in 0..4 {
                            let h_new = sigmoid(e3m4_to_f32(feat0[f_off + 14 + c]));
                            h_out[c] = round_f16(h_new + hid_blend * (prev_h[c] - h_new));
                        }
                        hr[x] = h_out;
                    }
                }

                // Learned 3×3 softmax unjittered color resample
                for k_i in 0..9 {
                    resample_logits[k_i] = e3m4_to_f32(feat0[f_off + 20 + k_i]);
                }
                softmax_inplace(&mut resample_logits);

                let w_src = (x_clamp as f32 + 0.5) * inv_scale_x + jitter_x;
                let w_src0 = w_src.floor() as isize;
                let mut resampled = [0.0f32; 3];
                for kh in 0..3isize {
                    let sy = (h_src0 + kh - 1).clamp(0, ih as isize - 1) as usize;
                    for kw in 0..3isize {
                        let sx = (w_src0 + kw - 1).clamp(0, iw as isize - 1) as usize;
                        let wt = resample_logits[(kh * 3 + kw) as usize];
                        let c_raw = input.color[sy * iw + sx];
                        resampled[0] += sanitize_pyramid_color(c_raw[0]) * wt;
                        resampled[1] += sanitize_pyramid_color(c_raw[1]) * wt;
                        resampled[2] += sanitize_pyramid_color(c_raw[2]) * wt;
                    }
                }

                let hist_w =
                    sigmoid(e3m4_to_f32(feat0[f_off + 29])) * hist_gate * frame_accum_scale;
                let prev_c = warped_prev_output[y_clamp * ow + x_clamp];
                l0_row[x] = [
                    round_f16(resampled[0] + hist_w * (prev_c[0] - resampled[0])),
                    round_f16(resampled[1] + hist_w * (prev_c[1] - resampled[1])),
                    round_f16(resampled[2] + hist_w * (prev_c[2] - resampled[2])),
                ];
            }
        });

        let pyramid = build_pyramid_5(level0, pad_h, pad_w);

        // 5. Coarse-to-fine 3×3 kernel-predicting pyramid filter
        let k = 3usize;
        let (h4, w4) = (pad_h >> 4, pad_w >> 4);
        let (h3, w3) = (pad_h >> 3, pad_w >> 3);
        let (h2, w2) = (pad_h >> 2, pad_w >> 2);
        let (h1, w1) = (pad_h >> 1, pad_w >> 1);

        let (f4, _) = output_filter_level(
            &pyramid[4], h4, w4, &feats.levels[4], feats.ch[4], None, k, h4, w4, false, false,
        );
        let (f3, _) = output_filter_level(
            &pyramid[3], h3, w3, &feats.levels[3], feats.ch[3], Some((&f4, h4, w4)), k, h3, w3,
            false, false,
        );
        let (f2, _) = output_filter_level(
            &pyramid[2], h2, w2, &feats.levels[2], feats.ch[2], Some((&f3, h3, w3)), k, h2, w2,
            false, false,
        );
        let (f1, _) = output_filter_level(
            &pyramid[1], h1, w1, &feats.levels[1], feats.ch[1], Some((&f2, h2, w2)), k, h1, w1,
            false, false,
        );
        let (out, next_out_hist) = output_filter_level(
            &pyramid[0], pad_h, pad_w, &feats.levels[0], feats.ch[0], Some((&f1, h1, w1)), k, oh,
            ow, true, true,
        );

        // 6. Advance temporal recurrence state
        state.history_output = next_out_hist.expect("store_history was true");
        state.history_hidden = next_hidden;
        state.prev_dilated_depth = cur_dilated_depth;
        state.prev_jitter = [jitter_x, jitter_y];
        state.prev_exposure = if used_auto_exp { Some(exposure) } else { None };
        state.frame_index += 1;

        Ok(out)
    }
}
