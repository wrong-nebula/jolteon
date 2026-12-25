//! Exact OIDN 3 mathematical primitives: IEEE-754 `f16`, E3M4 logits, PU transfer,
//! autoexposure, rounding, softmax, sigmoid, and Catmull-Rom interpolation.

/// Maximum finite IEEE-754 binary16 value (`65504.0`), matching OIDN `HLF_MAX` / `HDR_Y_MAX`.
pub const HLF_MAX: f32 = 65504.0;

// Fit of PU2 curve normalized at 100 cd/m² (Aydin et al., 2008), matching `oidn3/core/color.h`.
const PU_A: f32 = 1.412_837_6e+03;
const PU_B: f32 = 1.645_931_7e+00;
const PU_C: f32 = 4.313_849_8e-01;
const PU_D: f32 = -2.941_396_1e-03;
const PU_E: f32 = 1.926_532_5e-01;
const PU_F: f32 = 6.260_260_9e-03;
const PU_G: f32 = 9.986_201_5e-01;
const PU_Y0: f32 = 1.579_457_6e-06;
const PU_Y1: f32 = 3.220_876_3e-02;

/// `1.0 / pu_forward(65504.0)` matching `oidn3/core/color.cpp` and `training/color.py`.
const PU_NORM_SCALE: f32 = 0.318_967_16;

#[inline(always)]
pub fn nan_to_zero(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else {
        x
    }
}

/// Forward PU2 perceptual uniformity transfer function (unnormalized).
#[inline(always)]
pub fn pu_forward(y: f32) -> f32 {
    if y <= PU_Y0 {
        PU_A * y
    } else if y <= PU_Y1 {
        PU_B * y.powf(PU_C) + PU_D
    } else {
        PU_E * (y + PU_F).ln() + PU_G
    }
}

/// Normalized forward PU2 transfer function matching `oidn3` `TransferFunction::Type::PU`.
#[inline(always)]
pub fn pu_norm_forward(y: f32) -> f32 {
    pu_forward(y) * PU_NORM_SCALE
}

/// Exact OIDN 3 color encoding for `fe_input`: scale by exposure, sanitize to `[0, FLT_MAX]`, apply PU.
#[inline(always)]
pub fn encode_hdr_color(rgb: [f32; 3], exposure: f32) -> [f32; 3] {
    [
        pu_norm_forward(nan_to_zero(rgb[0] * exposure).clamp(0.0, f32::MAX)),
        pu_norm_forward(nan_to_zero(rgb[1] * exposure).clamp(0.0, f32::MAX)),
        pu_norm_forward(nan_to_zero(rgb[2] * exposure).clamp(0.0, f32::MAX)),
    ]
}

/// Sanitize linear color for the FP16 input pyramid (`NaN -> 0`, clamp `[0, 65504]`).
#[inline(always)]
pub fn sanitize_pyramid_color(c: f32) -> f32 {
    nan_to_zero(c).clamp(0.0, HLF_MAX)
}

/// Sanitize albedo or roughness to `[0, 1]`.
#[inline(always)]
pub fn encode_albedo_scalar(v: f32) -> f32 {
    nan_to_zero(v).clamp(0.0, 1.0)
}

/// Sanitize normal component from `[-1, 1]` and map to `[0, 1]`.
#[inline(always)]
pub fn encode_normal_scalar(v: f32) -> f32 {
    nan_to_zero(v).clamp(-1.0, 1.0) * 0.5 + 0.5
}

/// OIDN 3 luminance weights (`core/color.h`).
#[inline(always)]
pub fn oidn_luminance(rgb: [f32; 3]) -> f32 {
    0.212_671 * rgb[0] + 0.715_160 * rgb[1] + 0.072_169 * rgb[2]
}

/// Compute OIDN 3 autoexposure from an interleaved RGB (3 floats/px) image.
///
/// Matches `core/autoexposure.h` and `devices/sycl/sycl_autoexposure.h` exactly.
#[must_use]
pub fn compute_autoexposure(color_rgb: &[[f32; 3]], width: usize, height: usize) -> f32 {
    const MAX_BIN_SIZE: usize = 16;
    const KEY: f32 = 0.18;
    const EPS: f32 = 1e-8;

    if width == 0 || height == 0 {
        return 1.0;
    }

    let num_bins_h = height.div_ceil(MAX_BIN_SIZE);
    let num_bins_w = width.div_ceil(MAX_BIN_SIZE);
    let mut sum_log2 = 0.0f64;
    let mut count = 0usize;

    for bh in 0..num_bins_h {
        let begin_h = bh * height / num_bins_h;
        let end_h = (bh + 1) * height / num_bins_h;
        for bw in 0..num_bins_w {
            let begin_w = bw * width / num_bins_w;
            let end_w = (bw + 1) * width / num_bins_w;
            let mut bin_sum = 0.0f32;
            let bin_area = (end_h - begin_h) * (end_w - begin_w);
            for y in begin_h..end_h {
                let row = y * width;
                for x in begin_w..end_w {
                    let c = color_rgb[row + x];
                    let sanitized = [
                        nan_to_zero(c[0]).clamp(0.0, f32::MAX),
                        nan_to_zero(c[1]).clamp(0.0, f32::MAX),
                        nan_to_zero(c[2]).clamp(0.0, f32::MAX),
                    ];
                    bin_sum += oidn_luminance(sanitized);
                }
            }
            let avg_l = bin_sum / (bin_area as f32);
            if avg_l > EPS {
                sum_log2 += f64::from(avg_l.log2());
                count += 1;
            }
        }
    }

    if count == 0 {
        return 1.0;
    }
    let mean_log2 = (sum_log2 / (count as f64)) as f32;
    let exposure = KEY / mean_log2.exp2();
    if exposure > 0.0 && exposure.is_finite() {
        exposure
    } else {
        1.0
    }
}

/// Smooth temporal autoexposure in inverse-exposure (brightness) space (`5%` new, `95%` previous).
#[inline(always)]
#[must_use]
pub fn smooth_autoexposure(current: f32, prev: Option<f32>) -> f32 {
    match prev {
        None => current,
        Some(p) => {
            let blended = 1.0 / (0.05 / current + 0.95 / p);
            if blended > 0.0 && blended.is_finite() {
                blended
            } else {
                p
            }
        }
    }
}

/// Convert IEEE-754 binary16 bits to `f32`.
#[inline(always)]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal binary16 -> normal binary32
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Convert `f32` to IEEE-754 binary16 bits using round-to-nearest-even.
#[inline(always)]
#[must_use]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        let h_mant = if mant == 0 { 0 } else { ((mant >> 13) as u16).max(1) };
        return sign | 0x7C00 | h_mant;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> Inf
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal binary16 with round-to-nearest-even
        let shift = (-14 - unbiased) as u32; // 1..=10
        let sig = mant | 0x0080_0000;
        let round_shift = shift + 13;
        let half_bit = 1u32 << (round_shift - 1);
        let mask = (1u32 << round_shift) - 1;
        let rem = sig & mask;
        let mut h_mant = sig >> round_shift;
        if rem > half_bit || (rem == half_bit && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }

    // Normal binary16 with round-to-nearest-even
    let h_exp = (unbiased + 15) as u32;
    let half_bit = 1u32 << 12;
    let rem = mant & 0x1FFF;
    let mut h_mant = mant >> 13;
    if rem > half_bit || (rem == half_bit && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            let next_exp = h_exp + 1;
            if next_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((h_exp as u16) << 10) | (h_mant as u16)
}

/// Round an `f32` to the nearest IEEE-754 binary16 value and back to `f32`.
#[inline(always)]
#[must_use]
pub fn round_f16(v: f32) -> f32 {
    f16_to_f32(f32_to_f16(v))
}

/// ReLU + round-to-nearest-even + saturate to `u8` (`0..=255`), matching `saturate<u8>(rnde(x))`.
#[inline(always)]
#[must_use]
pub fn rnde_u8(x: f32) -> u8 {
    if x <= 0.0 || x.is_nan() {
        0
    } else if x >= 255.0 {
        255
    } else {
        x.round_ties_even() as u8
    }
}

/// Quantize a `fe_conv` output (already in units of `1/32`!) to OIDN 3 8-bit E3M4 (exp=3, mant=4, bias=2).
///
/// Matches `FloatQuant(3, 4, 2)` and `sycl_common.h::floatToE3M4`.
#[inline(always)]
#[must_use]
pub fn float_to_e3m4(v: f32) -> i8 {
    if v.is_nan() {
        return 0;
    }
    let mag = v.abs().min(1984.0);
    let mut shift = 0u32;
    if mag >= 32.0 {
        shift = 1;
        if mag >= 64.0 {
            shift = 2;
            if mag >= 128.0 {
                shift = 3;
                if mag >= 256.0 {
                    shift = 4;
                    if mag >= 512.0 {
                        shift = 5;
                        if mag >= 1024.0 {
                            shift = 6;
                        }
                    }
                }
            }
        }
    }
    let q = (mag / ((1u32 << shift) as f32)).round_ties_even() as u32;
    let code = ((shift << 4) + q).min(127) as u8;
    let signed = if v.is_sign_negative() {
        code | 0x80
    } else {
        code
    };
    signed as i8
}

const E3M4_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut b = 0usize;
    while b < 256 {
        let exp = (b >> 4) & 0x07;
        let mant = b & 0x0F;
        let mag = if exp > 0 {
            (16 + mant) << (exp - 1)
        } else {
            mant
        };
        let val = (mag as f32) * (1.0 / 32.0);
        lut[b] = if (b & 0x80) != 0 { -val } else { val };
        b += 1;
    }
    lut
};

/// Decode an 8-bit E3M4 code (exp=3, mant=4, bias=2) to `f32` logit value in `[-62.0, 62.0]`.
#[inline(always)]
#[must_use]
pub fn e3m4_to_f32(code: i8) -> f32 {
    E3M4_LUT[code as u8 as usize]
}

/// Standard logistic sigmoid.
#[inline(always)]
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Numerically stable softmax in-place over `logits` (max-subtracted).
#[inline]
pub fn softmax_inplace(logits: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits.iter() {
        if x > max_v {
            max_v = x;
        }
    }
    let mut sum = 0.0f32;
    for x in logits.iter_mut() {
        let e = (*x - max_v).exp();
        *x = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for x in logits.iter_mut() {
        *x *= inv;
    }
}

/// 4-tap Catmull-Rom interpolation weights for fractional coordinate `t in [0, 1]`.
#[inline(always)]
#[must_use]
pub fn catmull_rom_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    [
        t * (-0.5 + t * (1.0 - 0.5 * t)),
        1.0 + t2 * (-2.5 + 1.5 * t),
        t * (0.5 + t * (2.0 - 1.5 * t)),
        t2 * (-0.5 + 0.5 * t),
    ]
}

/// Compute padded `(pad_h, pad_w)` for OIDN 3 `KPUNet` (multiple of 32, width at least 64).
#[inline(always)]
#[must_use]
pub const fn padded_size(height: usize, width: usize) -> (usize, usize) {
    const ALIGN: usize = 32;
    let pad_h = height.div_ceil(ALIGN) * ALIGN;
    let pad_w_raw = width.div_ceil(ALIGN) * ALIGN;
    let pad_w = if pad_w_raw < 2 * ALIGN {
        2 * ALIGN
    } else {
        pad_w_raw
    };
    (pad_h, pad_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pu_norm_scale_matches_formula() {
        let exact = 1.0 / pu_forward(HLF_MAX);
        assert!((PU_NORM_SCALE - exact).abs() < 1e-6, "got {PU_NORM_SCALE}, exact {exact}");
        assert!((pu_norm_forward(HLF_MAX) - 1.0).abs() < 1e-5);
        assert_eq!(pu_norm_forward(0.0), 0.0);
    }

    #[test]
    fn e3m4_round_trip_boundaries() {
        assert_eq!(e3m4_to_f32(float_to_e3m4(0.0)), 0.0);
        assert_eq!(e3m4_to_f32(float_to_e3m4(1.0)), 1.0 / 32.0);
        assert_eq!(e3m4_to_f32(float_to_e3m4(16.0)), 0.5);
        assert_eq!(e3m4_to_f32(float_to_e3m4(32.0)), 1.0);
        assert_eq!(e3m4_to_f32(float_to_e3m4(1984.0)), 62.0);
        assert_eq!(e3m4_to_f32(float_to_e3m4(5000.0)), 62.0);
        assert_eq!(e3m4_to_f32(float_to_e3m4(-1984.0)), -62.0);
        assert_eq!(e3m4_to_f32(float_to_e3m4(31.5)), 1.0); // tie to even -> 32 -> 1.0
    }

    #[test]
    fn f16_round_trip() {
        for &x in &[0.0f32, -0.0, 1.0, -1.5, 0.0001, 65504.0, 0.333_251_95] {
            let h = f32_to_f16(x);
            let back = f16_to_f32(h);
            assert!((back - x).abs() <= x.abs() * 1e-3 + 1e-6, "x={x} back={back}");
        }
    }
}
