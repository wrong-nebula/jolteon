// Native Apple Silicon Metal compute shaders for Intel Open Image Denoise 3 (KPUNet):
// - RTViewportSpatialDenoise (5x5 KPUNet, color + albedo + normal)
// - RTViewportTemporalDenoiseUpscale (3x3 recurrent KPUNet + 1x-3x upscaling)
//
// Uses `simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8` hardware matrix units.
// Every `uint8` (0..255) and `int8` (-128..127) is represented bit-exactly in IEEE binary16,
// and FP32 accumulation is exact for integer sums up to 16,777,216.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float OIDN3_HLF_MAX = 65504.0f;
constant float OIDN3_FLT_MAX = 3.402823466e+38f;
constant float OIDN3_FLT_MIN = 1.175494351e-38f;

constant float PU_A = 1.41283765e+03f;
constant float PU_B = 1.64593172e+00f;
constant float PU_C = 4.31384981e-01f;
constant float PU_D = -2.94139609e-03f;
constant float PU_E = 1.92653254e-01f;
constant float PU_F = 6.26026094e-03f;
constant float PU_G = 9.98620152e-01f;
constant float PU_Y0 = 1.57945760e-06f;
constant float PU_Y1 = 3.22087631e-02f;
constant float PU_NORM_SCALE = 0.31896716f;

struct Oidn3AutoExpParams {
    uint width;
    uint height;
    uint num_bins_w;
    uint num_bins_h;
    float smoothing_weight; // 1.0 = no smoothing, 0.05 = temporal smoothing
    float manual_exposure;  // > 0 overrides autoexposure
    uint color_stride_f4;   // stride in float4s between pixels (1 for float4, 4 for GpuPixelOut)
    uint _pad;
};

struct Oidn3DisoccParams {
    uint in_w;
    uint in_h;
    float jitter_x;
    float jitter_y;
    float prev_jitter_x;
    float prev_jitter_y;
    float motion_scale;
    float disocc_threshold;
};

struct Oidn3EmbedParams {
    uint in_w;
    uint in_h;
    uint out_w;
    uint out_h;
    uint pad_w;
    uint pad_h;
    float jitter_x;
    float jitter_y;
    float inv_scale_x;
    float inv_scale_y;
    float upscale_x;
    float upscale_y;
    float motion_scale;
    uint in_c;              // 9 (spatial) or 26 (temporal)
    uint color_stride_f4;   // 1 for float4, 4 for GpuPixelOut
    uint _pad;
};

struct Oidn3ConvParams {
    uint h;
    uint w;
    uint in_c;
    uint out_c;
    uint out_c_pad;         // multiple of 32 for tiled weights
    uint flags;             // bit0=up_add (3x3), bit1=residual (1x1)
    float res_scale;
    uint _pad;
};

struct Oidn3PoolParams {
    uint in_h;
    uint in_w;
    uint channels;
    uint _pad;
};

struct Oidn3PyrL0Params {
    uint in_w;
    uint in_h;
    uint out_w;
    uint out_h;
    uint pad_w;
    uint pad_h;
    float jitter_x;
    float jitter_y;
    float inv_scale_x;
    float inv_scale_y;
    float accum_scale;
    uint feat_c;            // 30
    uint color_stride_f4;   // 1 for float4, 4 for GpuPixelOut
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Oidn3PyrDownParams {
    uint prev_w;
    uint prev_h;
    uint next_w;
    uint next_h;
};

struct Oidn3OutFilterParams {
    uint fine_w;
    uint fine_h;
    uint coarse_w;
    uint coarse_h;
    uint out_w;
    uint out_h;
    uint feat_c;
    uint filter_k;          // 3 or 5
    uint flags;             // bit0=blend_coarse, bit1=clamp_nonneg, bit2=store_history, bit3=write_pixel_out
    uint dst_stride_f4;     // 1 for float4, 4 for GpuPixelOut
    uint _pad0;
    uint _pad1;
};

inline float oidn3_nan_to_zero(float x) {
    return isnan(x) ? 0.0f : x;
}

inline float oidn3_pu_norm(float y) {
    float v;
    if (y <= PU_Y0) {
        v = PU_A * y;
    } else if (y <= PU_Y1) {
        v = PU_B * pow(y, PU_C) + PU_D;
    } else {
        v = PU_E * log(y + PU_F) + PU_G;
    }
    return v * PU_NORM_SCALE;
}

inline float3 oidn3_encode_color(float3 c, float exposure) {
    float3 s = clamp(float3(oidn3_nan_to_zero(c.x * exposure),
                            oidn3_nan_to_zero(c.y * exposure),
                            oidn3_nan_to_zero(c.z * exposure)),
                     float3(0.0f), float3(OIDN3_FLT_MAX));
    return float3(oidn3_pu_norm(s.x), oidn3_pu_norm(s.y), oidn3_pu_norm(s.z));
}

inline float3 oidn3_sanitize_pyr(float3 c) {
    return clamp(float3(oidn3_nan_to_zero(c.x),
                        oidn3_nan_to_zero(c.y),
                        oidn3_nan_to_zero(c.z)),
                 float3(0.0f), float3(OIDN3_HLF_MAX));
}

inline uchar oidn3_rnde_u8(float x) {
    if (isnan(x) || x <= 0.0f) return 0u;
    if (x >= 255.0f) return 255u;
    return uchar(rint(x));
}

inline char oidn3_float_to_e3m4(float v) {
    if (isnan(v)) return 0;
    float mag = min(abs(v), 1984.0f);
    uint shift = 0u;
    if (mag >= 32.0f) shift = 1u;
    if (mag >= 64.0f) shift = 2u;
    if (mag >= 128.0f) shift = 3u;
    if (mag >= 256.0f) shift = 4u;
    if (mag >= 512.0f) shift = 5u;
    if (mag >= 1024.0f) shift = 6u;
    uint q = uint(rint(mag / float(1u << shift)));
    uchar code = uchar(min((shift << 4u) + q, 127u));
    if (signbit(v)) code |= 0x80u;
    return as_type<char>(code);
}

constant float OIDN3_E3M4_LUT[256] = {
    0.0f, 0.03125f, 0.0625f, 0.09375f, 0.125f, 0.15625f, 0.1875f, 0.21875f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.53125f, 0.5625f, 0.59375f, 0.625f, 0.65625f, 0.6875f, 0.71875f,
    0.75f, 0.78125f, 0.8125f, 0.84375f, 0.875f, 0.90625f, 0.9375f, 0.96875f,
    1.0f, 1.0625f, 1.125f, 1.1875f, 1.25f, 1.3125f, 1.375f, 1.4375f,
    1.5f, 1.5625f, 1.625f, 1.6875f, 1.75f, 1.8125f, 1.875f, 1.9375f,
    2.0f, 2.125f, 2.25f, 2.375f, 2.5f, 2.625f, 2.75f, 2.875f,
    3.0f, 3.125f, 3.25f, 3.375f, 3.5f, 3.625f, 3.75f, 3.875f,
    4.0f, 4.25f, 4.5f, 4.75f, 5.0f, 5.25f, 5.5f, 5.75f,
    6.0f, 6.25f, 6.5f, 6.75f, 7.0f, 7.25f, 7.5f, 7.75f,
    8.0f, 8.5f, 9.0f, 9.5f, 10.0f, 10.5f, 11.0f, 11.5f,
    12.0f, 12.5f, 13.0f, 13.5f, 14.0f, 14.5f, 15.0f, 15.5f,
    16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f,
    24.0f, 25.0f, 26.0f, 27.0f, 28.0f, 29.0f, 30.0f, 31.0f,
    32.0f, 34.0f, 36.0f, 38.0f, 40.0f, 42.0f, 44.0f, 46.0f,
    48.0f, 50.0f, 52.0f, 54.0f, 56.0f, 58.0f, 60.0f, 62.0f,
    -0.0f, -0.03125f, -0.0625f, -0.09375f, -0.125f, -0.15625f, -0.1875f, -0.21875f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.53125f, -0.5625f, -0.59375f, -0.625f, -0.65625f, -0.6875f, -0.71875f,
    -0.75f, -0.78125f, -0.8125f, -0.84375f, -0.875f, -0.90625f, -0.9375f, -0.96875f,
    -1.0f, -1.0625f, -1.125f, -1.1875f, -1.25f, -1.3125f, -1.375f, -1.4375f,
    -1.5f, -1.5625f, -1.625f, -1.6875f, -1.75f, -1.8125f, -1.875f, -1.9375f,
    -2.0f, -2.125f, -2.25f, -2.375f, -2.5f, -2.625f, -2.75f, -2.875f,
    -3.0f, -3.125f, -3.25f, -3.375f, -3.5f, -3.625f, -3.75f, -3.875f,
    -4.0f, -4.25f, -4.5f, -4.75f, -5.0f, -5.25f, -5.5f, -5.75f,
    -6.0f, -6.25f, -6.5f, -6.75f, -7.0f, -7.25f, -7.5f, -7.75f,
    -8.0f, -8.5f, -9.0f, -9.5f, -10.0f, -10.5f, -11.0f, -11.5f,
    -12.0f, -12.5f, -13.0f, -13.5f, -14.0f, -14.5f, -15.0f, -15.5f,
    -16.0f, -17.0f, -18.0f, -19.0f, -20.0f, -21.0f, -22.0f, -23.0f,
    -24.0f, -25.0f, -26.0f, -27.0f, -28.0f, -29.0f, -30.0f, -31.0f,
    -32.0f, -34.0f, -36.0f, -38.0f, -40.0f, -42.0f, -44.0f, -46.0f,
    -48.0f, -50.0f, -52.0f, -54.0f, -56.0f, -58.0f, -60.0f, -62.0f,
};

inline float oidn3_e3m4_to_float(char code_i8) {
    return OIDN3_E3M4_LUT[as_type<uchar>(code_i8)];
}

inline float oidn3_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float4 oidn3_catmull_rom(float t) {
    float t2 = t * t;
    return float4(
        t * (-0.5f + t * (1.0f - 0.5f * t)),
        1.0f + t2 * (-2.5f + 1.5f * t),
        t * (0.5f + t * (2.0f - 1.5f * t)),
        t2 * (-0.5f + 0.5f * t)
    );
}

// ── 1. Autoexposure downsample bins ──────────────────────────────────────────
kernel void oidn3_autoexposure_bins(
    constant Oidn3AutoExpParams& p [[buffer(0)]],
    device const float4* color_buf [[buffer(1)]],
    device float* bins_out [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.num_bins_w || gid.y >= p.num_bins_h) return;
    uint begin_h = gid.y * p.height / p.num_bins_h;
    uint end_h = (gid.y + 1u) * p.height / p.num_bins_h;
    uint begin_w = gid.x * p.width / p.num_bins_w;
    uint end_w = (gid.x + 1u) * p.width / p.num_bins_w;

    float sum = 0.0f;
    for (uint y = begin_h; y < end_h; ++y) {
        uint row = y * p.width;
        for (uint x = begin_w; x < end_w; ++x) {
            float3 c = color_buf[(row + x) * p.color_stride_f4].xyz;
            c = clamp(float3(oidn3_nan_to_zero(c.x), oidn3_nan_to_zero(c.y), oidn3_nan_to_zero(c.z)),
                      float3(0.0f), float3(OIDN3_FLT_MAX));
            sum += 0.212671f * c.x + 0.715160f * c.y + 0.072169f * c.z;
        }
    }
    uint area = max((end_h - begin_h) * (end_w - begin_w), 1u);
    bins_out[gid.y * p.num_bins_w + gid.x] = sum / float(area);
}

// ── 2. Autoexposure reduction + temporal smoothing (1 threadgroup of 256) ───
kernel void oidn3_autoexposure_reduce(
    constant Oidn3AutoExpParams& p [[buffer(0)]],
    device const float* bins [[buffer(1)]],
    device float* exposure_io [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_sum[256];
    threadgroup uint s_cnt[256];

    uint n = p.num_bins_w * p.num_bins_h;
    float local_sum = 0.0f;
    uint local_cnt = 0u;
    for (uint i = tid; i < n; i += 256u) {
        float l = bins[i];
        if (l > 1e-8f) {
            local_sum += log2(l);
            local_cnt += 1u;
        }
    }
    s_sum[tid] = local_sum;
    s_cnt[tid] = local_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_cnt[tid] += s_cnt[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        if (p.manual_exposure > 0.0f && isfinite(p.manual_exposure)) {
            exposure_io[0] = p.manual_exposure;
            return;
        }
        float prev = (p.smoothing_weight < 1.0f) ? exposure_io[0] : 1.0f;
        float val = (s_cnt[0] > 0u) ? (0.18f / exp2(s_sum[0] / float(s_cnt[0]))) : prev;
        if (!(val > 0.0f && val <= OIDN3_FLT_MAX)) {
            val = prev;
        }
        if (p.smoothing_weight < 1.0f) {
            float blended = 1.0f / (p.smoothing_weight / val + (1.0f - p.smoothing_weight) / prev);
            val = (blended > 0.0f && isfinite(blended)) ? blended : prev;
        }
        exposure_io[0] = val;
    }
}

// ── 3. Temporal Disocclusion + 3x3 Min-Depth Dilation ────────────────────────
kernel void oidn3_disocclusion(
    constant Oidn3DisoccParams& p [[buffer(0)]],
    device const float* depth_in [[buffer(1)]],
    device const float4* motion_in [[buffer(2)]],       // xyz = backward 2.5D motion
    device const float* prev_ddepth [[buffer(3)]],
    device half4* disocc_pack_out [[buffer(4)]],        // mx, my, disocc, depth_slope
    device float* cur_ddepth_out [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.in_w || gid.y >= p.in_h) return;
    int iw = int(p.in_w);
    int ih = int(p.in_h);
    int x = int(gid.x);
    int y = int(gid.y);

    const int2 neighbors[9] = {
        int2(0, 0), int2(-1, -1), int2(0, -1), int2(1, -1),
        int2(-1, 0), int2(1, 0), int2(-1, 1), int2(0, 1), int2(1, 1)
    };

    float raw_d = 0.0f, dd = 0.0f, dd_cur = 0.0f, mx = 0.0f, my = 0.0f;
    for (int k = 0; k < 9; ++k) {
        int nx = clamp(x + neighbors[k].x, 0, iw - 1);
        int ny = clamp(y + neighbors[k].y, 0, ih - 1);
        uint ni = uint(ny * iw + nx);
        float d_raw = depth_in[ni];
        float d = (d_raw > 0.0f && d_raw < OIDN3_FLT_MAX) ? d_raw : OIDN3_FLT_MAX;
        float3 mv = motion_in[ni].xyz;
        float mxk = clamp(oidn3_nan_to_zero(mv.x * p.motion_scale), -OIDN3_HLF_MAX, OIDN3_HLF_MAX);
        float myk = clamp(oidn3_nan_to_zero(mv.y * p.motion_scale), -OIDN3_HLF_MAX, OIDN3_HLF_MAX);
        float mzk = clamp(oidn3_nan_to_zero(mv.z), -OIDN3_FLT_MAX, OIDN3_FLT_MAX);
        float d_cur = d + mzk;

        if (k == 0) {
            raw_d = dd = d;
            dd_cur = d_cur;
            mx = mxk;
            my = myk;
        } else {
            if (d < dd) {
                dd = d;
                mx = mxk;
                my = myk;
            }
            if (d_cur < dd_cur) {
                dd_cur = d_cur;
            }
        }
    }
    dd_cur = min(dd_cur, OIDN3_FLT_MAX);
    float depth_slope = (raw_d - dd) / max(raw_d, OIDN3_FLT_MIN);

    float wxp = float(x) + (mx + (p.prev_jitter_x - p.jitter_x));
    float wyp = float(y) + (my + (p.prev_jitter_y - p.jitter_y));
    float xf = floor(wxp);
    float yf = floor(wyp);
    float fx = wxp - xf;
    float fy = wyp - yf;
    int x0 = int(xf);
    int y0 = int(yf);
    float wx[2] = { 1.0f - fx, fx };
    float wy[2] = { 1.0f - fy, fy };

    float disocc = 0.0f;
    for (int iy = 0; iy < 2; ++iy) {
        for (int ix = 0; ix < 2; ++ix) {
            int tx = x0 + ix;
            int ty = y0 + iy;
            if (tx >= 0 && tx < iw && ty >= 0 && ty < ih) {
                float pd = prev_ddepth[uint(ty * iw + tx)];
                float rel = abs(dd_cur - pd) / max(pd, 1e-7f);
                if (rel < p.disocc_threshold) {
                    disocc += wx[ix] * wy[iy];
                }
            }
        }
    }
    disocc = max(disocc, 0.0f);

    uint idx = gid.y * p.in_w + gid.x;
    disocc_pack_out[idx] = half4(half(mx), half(my), half(disocc), half(depth_slope));
    cur_ddepth_out[idx] = dd;
}

// ── 4. Spatial Input Embed (9 -> 64 -> 32 + 2x2 pixel_unshuffle -> 128 u8) ───
// Threadgroup: 64 threads (2 simdgroups) covering an 8x8 full-res pixel tile.
// Grid (threadgroups): (pad_w / 8, pad_h / 8, 1).
kernel void oidn3_embed_spatial(
    constant Oidn3EmbedParams& p [[buffer(0)]],
    device const float4* color_buf [[buffer(1)]],
    device const float4* albedo_buf [[buffer(2)]],
    device const float4* normal_buf [[buffer(3)]],
    device const float* exposure_ptr [[buffer(4)]],
    device const half* weight_a [[buffer(5)]],      // [64, 9]
    device const float* bias_a [[buffer(6)]],       // [64]
    device const half* weight_b [[buffer(7)]],      // [32, 64]
    device const float* bias_b [[buffer(8)]],       // [32]
    device uchar* dst_u8 [[buffer(9)]],             // [pad_h/2, pad_w/2, 128]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half wb_t[64 * 32];                 // 4,096 B: weight_b transposed [64][32]
    threadgroup uchar out_q[64 * 32];               // 2,048 B: quantized u8 outputs per pixel
    threadgroup half wa[64 * 9];                    // 1,152 B
    threadgroup float ba[64];
    threadgroup float bb[32];

    // Cooperatively load weights & biases once per 8x8 tile
    ba[tid] = bias_a[tid];
    if (tid < 32u) bb[tid] = bias_b[tid];
    for (uint i = tid; i < 64u * 9u; i += 64u) wa[i] = weight_a[i];
    for (uint o = 0u; o < 32u; ++o) wb_t[tid * 32u + o] = weight_b[o * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lx = tid & 7u;
    uint ly = tid >> 3u;
    uint x = (tgid.x << 3u) + lx;
    uint y = (tgid.y << 3u) + ly;

    half fe[9];
    if (y < p.in_h && x < p.in_w) {
        float exposure = exposure_ptr[0];
        uint idx = (y * p.in_w + x) * p.color_stride_f4;
        uint alb_idx = idx + (p.color_stride_f4 == 4u ? 1u : 0u);
        uint nrm_idx = idx + (p.color_stride_f4 == 4u ? 2u : 0u);
        float3 col = oidn3_encode_color(color_buf[idx].xyz, exposure);
        float3 alb = albedo_buf[alb_idx].xyz;
        float3 nrm = normal_buf[nrm_idx].xyz;
        fe[0] = half(col.x); fe[1] = half(col.y); fe[2] = half(col.z);
        fe[3] = half(clamp(oidn3_nan_to_zero(alb.x), 0.0f, 1.0f));
        fe[4] = half(clamp(oidn3_nan_to_zero(alb.y), 0.0f, 1.0f));
        fe[5] = half(clamp(oidn3_nan_to_zero(alb.z), 0.0f, 1.0f));
        fe[6] = half(clamp(oidn3_nan_to_zero(nrm.x), -1.0f, 1.0f) * 0.5f + 0.5f);
        fe[7] = half(clamp(oidn3_nan_to_zero(nrm.y), -1.0f, 1.0f) * 0.5f + 0.5f);
        fe[8] = half(clamp(oidn3_nan_to_zero(nrm.z), -1.0f, 1.0f) * 0.5f + 0.5f);
    } else {
        for (uint c = 0u; c < 9u; ++c) fe[c] = half(0.0h);
    }

    // Layer 1 (9 -> 64) in registers (exact FP32 accumulation order matching PyTorch/SYCL)
    half mid[64];
    for (uint m = 0u; m < 64u; ++m) {
        uint wo = m * 9u;
        float acc = ba[m];
        for (uint c = 0u; c < 9u; ++c) {
            acc += float(fe[c]) * float(wa[wo + c]);
        }
        mid[m] = half(max(acc, 0.0f));
    }

    // Layer 2 (64 -> 32): 4 channels at a time using broadcast half4 loads from wb_t (zero bank conflicts, bit-exact)
    uint q_row = tid * 32u;
    for (uint o = 0u; o < 32u; o += 4u) {
        float4 acc = *(threadgroup float4*)(bb + o);
        for (uint m = 0u; m < 64u; ++m) {
            acc += float(mid[m]) * float4(*(threadgroup half4*)(wb_t + m * 32u + o));
        }
        *(threadgroup uchar4*)(out_q + q_row + o) = uchar4(
            oidn3_rnde_u8(acc.x), oidn3_rnde_u8(acc.y),
            oidn3_rnde_u8(acc.z), oidn3_rnde_u8(acc.w)
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced uchar4 writes for 2x2 pixel_unshuffle (16 half-res blocks x 32 channels = 512 uchar4s)
    uint blk = tid >> 2u;       // 0..15
    uint by = blk >> 2u;        // 0..3
    uint bx = blk & 3u;         // 0..3
    uint o0 = (tid & 3u) * 8u;  // 0, 8, 16, 24
    uint p00 = (by * 2u) * 8u + (bx * 2u);
    uint p01 = p00 + 1u;
    uint p10 = p00 + 8u;
    uint p11 = p00 + 9u;
    uint hw = p.pad_w >> 1u;
    uint hy = (tgid.y << 2u) + by;
    uint hx = (tgid.x << 2u) + bx;
    uint dst_base = (hy * hw + hx) * 128u;
    for (uint o = o0; o < o0 + 8u; ++o) {
        uchar4 q = uchar4(
            out_q[p00 * 32u + o],
            out_q[p01 * 32u + o],
            out_q[p10 * 32u + o],
            out_q[p11 * 32u + o]
        );
        *(device uchar4*)(dst_u8 + dst_base + o * 4u) = q;
    }
}

// ── 5. Temporal Input Embed (26 -> 64 -> 32 + pixel_unshuffle + history warp) ─
// Threadgroup: 64 threads (2 simdgroups) covering an 8x8 full-res pixel tile.
// Grid (threadgroups): (pad_w / 8, pad_h / 8, 1).
kernel void oidn3_embed_temporal(
    constant Oidn3EmbedParams& p [[buffer(0)]],
    device const float4* color_buf [[buffer(1)]],
    device const float4* dalb_buf [[buffer(2)]],
    device const float4* salb_buf [[buffer(3)]],
    device const float4* nrm_rgh_buf [[buffer(4)]],
    device const float4* motion_buf [[buffer(5)]],
    device const half4* disocc_pack [[buffer(6)]],
    device const half4* hist_out [[buffer(7)]],
    device const half4* hist_hid [[buffer(8)]],
    device half4* warped_out_dst [[buffer(9)]],
    device half4* warped_hid_dst [[buffer(10)]],
    device const float* exposure_ptr [[buffer(11)]],
    device const half* weight_a [[buffer(12)]],         // [64, 26]
    device const float* bias_a [[buffer(13)]],          // [64]
    device const half* weight_b [[buffer(14)]],         // [32, 64]
    device const float* bias_b [[buffer(15)]],          // [32]
    device uchar* dst_u8 [[buffer(16)]],                // [pad_h/2, pad_w/2, 128]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half wb_t[64 * 32];                 // 4,096 B
    threadgroup uchar out_q[64 * 32];               // 2,048 B
    threadgroup half wa[64 * 26];                   // 3,328 B
    threadgroup float ba[64];
    threadgroup float bb[32];

    ba[tid] = bias_a[tid];
    if (tid < 32u) bb[tid] = bias_b[tid];
    for (uint i = tid; i < 64u * 26u; i += 64u) wa[i] = weight_a[i];
    for (uint o = 0u; o < 32u; ++o) wb_t[tid * 32u + o] = weight_b[o * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lx = tid & 7u;
    uint ly = tid >> 3u;
    uint x = (tgid.x << 3u) + lx;
    uint y = (tgid.y << 3u) + ly;
    int iw = int(p.in_w);
    int ih = int(p.in_h);
    int ow = int(p.out_w);
    int oh = int(p.out_h);

    half fe[26];
    if (y < p.out_h && x < p.out_w) {
        float exposure = exposure_ptr[0];
        float hsf = (float(y) + 0.5f) * p.inv_scale_y + p.jitter_y;
        float hs_floor = floor(hsf);
        float fy_res = hsf - hs_floor;
        int hs = clamp(int(hs_floor), 0, ih - 1);

        float wsf = (float(x) + 0.5f) * p.inv_scale_x + p.jitter_x;
        float ws_floor = floor(wsf);
        float fx_res = wsf - ws_floor;
        int ws = clamp(int(ws_floor), 0, iw - 1);
        uint si = uint(hs * iw + ws);

        float3 col = oidn3_encode_color(color_buf[si * p.color_stride_f4].xyz, exposure);
        float3 dalb = dalb_buf[si].xyz;
        float3 salb = salb_buf[si].xyz;
        float4 nr = nrm_rgh_buf[si];
        float4 dp = float4(disocc_pack[si]);

        float2 raw_m = motion_buf[si].xy;
        float rmx = clamp(oidn3_nan_to_zero(raw_m.x * p.motion_scale), -OIDN3_HLF_MAX, OIDN3_HLF_MAX);
        float rmy = clamp(oidn3_nan_to_zero(raw_m.y * p.motion_scale), -OIDN3_HLF_MAX, OIDN3_HLF_MAX);
        float spd = length(float2(rmx * p.upscale_x, rmy * p.upscale_y));

        float w_prev = float(x) + dp.x * p.upscale_x;
        float h_prev = float(y) + dp.y * p.upscale_y;
        float wf = floor(w_prev);
        float hf = floor(h_prev);
        int w0 = int(wf);
        int h0 = int(hf);
        float4 ww = oidn3_catmull_rom(w_prev - wf);
        float4 hw_cr = oidn3_catmull_rom(h_prev - hf);

        float3 sum_o = float3(0.0f);
        float3 min_o = float3(OIDN3_FLT_MAX);
        float3 max_o = float3(-OIDN3_FLT_MAX);
        float4 sum_h = float4(0.0f);
        float4 min_h = float4(OIDN3_FLT_MAX);
        float4 max_h = float4(-OIDN3_FLT_MAX);

        for (int kh = 0; kh < 4; ++kh) {
            int ty = h0 + kh - 1;
            bool yin = (ty >= 0 && ty < oh);
            for (int kw = 0; kw < 4; ++kw) {
                int tx = w0 + kw - 1;
                bool inside = yin && (tx >= 0 && tx < ow);
                float wt = inside ? (ww[kw] * hw_cr[kh]) : 0.0f;
                float3 vo = inside ? float3(hist_out[uint(ty * ow + tx)].xyz) : float3(0.0f);
                float4 vh = inside ? float4(hist_hid[uint(ty * ow + tx)]) : float4(0.0f);
                sum_o += vo * wt;
                sum_h += vh * wt;
                if ((kh == 1 || kh == 2) && (kw == 1 || kw == 2)) {
                    min_o = min(min_o, vo);
                    max_o = max(max_o, vo);
                    min_h = min(min_h, vh);
                    max_h = max(max_h, vh);
                }
            }
        }
        sum_o = clamp(sum_o, min_o, max_o);
        sum_h = clamp(sum_h, min_h, max_h);

        uint oi = y * p.out_w + x;
        warped_out_dst[oi] = half4(half3(sum_o), half(0.0h));
        warped_hid_dst[oi] = half4(sum_h);

        float3 prev_col = oidn3_encode_color(sum_o, exposure);
        fe[0] = half(col.x); fe[1] = half(col.y); fe[2] = half(col.z);
        fe[3] = half(clamp(oidn3_nan_to_zero(dalb.x), 0.0f, 1.0f));
        fe[4] = half(clamp(oidn3_nan_to_zero(dalb.y), 0.0f, 1.0f));
        fe[5] = half(clamp(oidn3_nan_to_zero(dalb.z), 0.0f, 1.0f));
        fe[6] = half(clamp(oidn3_nan_to_zero(salb.x), 0.0f, 1.0f));
        fe[7] = half(clamp(oidn3_nan_to_zero(salb.y), 0.0f, 1.0f));
        fe[8] = half(clamp(oidn3_nan_to_zero(salb.z), 0.0f, 1.0f));
        fe[9] = half(clamp(oidn3_nan_to_zero(nr.x), -1.0f, 1.0f) * 0.5f + 0.5f);
        fe[10] = half(clamp(oidn3_nan_to_zero(nr.y), -1.0f, 1.0f) * 0.5f + 0.5f);
        fe[11] = half(clamp(oidn3_nan_to_zero(nr.z), -1.0f, 1.0f) * 0.5f + 0.5f);
        fe[12] = half(clamp(oidn3_nan_to_zero(nr.w), 0.0f, 1.0f));
        fe[13] = half(dp.z);
        fe[14] = half(dp.w);
        fe[15] = half(fx_res);
        fe[16] = half(fy_res);
        fe[17] = half(clamp(spd, 0.0f, 1.0f));
        fe[18] = half(clamp(spd * (1.0f / 64.0f), 0.0f, 1.0f));
        fe[19] = half(prev_col.x); fe[20] = half(prev_col.y); fe[21] = half(prev_col.z);
        fe[22] = half(sum_h.x); fe[23] = half(sum_h.y); fe[24] = half(sum_h.z); fe[25] = half(sum_h.w);
    } else {
        for (uint c = 0u; c < 26u; ++c) fe[c] = half(0.0h);
    }

    half mid[64];
    for (uint m = 0u; m < 64u; ++m) {
        float acc = ba[m];
        uint wo = m * 26u;
        for (uint c = 0u; c < 26u; ++c) {
            acc += float(fe[c]) * float(wa[wo + c]);
        }
        mid[m] = half(max(acc, 0.0f));
    }

    uint q_row = tid * 32u;
    for (uint o = 0u; o < 32u; o += 4u) {
        float4 acc = *(threadgroup float4*)(bb + o);
        for (uint m = 0u; m < 64u; ++m) {
            acc += float(mid[m]) * float4(*(threadgroup half4*)(wb_t + m * 32u + o));
        }
        *(threadgroup uchar4*)(out_q + q_row + o) = uchar4(
            oidn3_rnde_u8(acc.x), oidn3_rnde_u8(acc.y),
            oidn3_rnde_u8(acc.z), oidn3_rnde_u8(acc.w)
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint blk = tid >> 2u;
    uint by = blk >> 2u;
    uint bx = blk & 3u;
    uint o0 = (tid & 3u) * 8u;
    uint p00 = (by * 2u) * 8u + (bx * 2u);
    uint p01 = p00 + 1u;
    uint p10 = p00 + 8u;
    uint p11 = p00 + 9u;
    uint hw = p.pad_w >> 1u;
    uint hy = (tgid.y << 2u) + by;
    uint hx = (tgid.x << 2u) + bx;
    uint dst_base = (hy * hw + hx) * 128u;
    for (uint o = o0; o < o0 + 8u; ++o) {
        uchar4 q = uchar4(
            out_q[p00 * 32u + o],
            out_q[p01 * 32u + o],
            out_q[p10 * 32u + o],
            out_q[p11 * 32u + o]
        );
        *(device uchar4*)(dst_u8 + dst_base + o * 4u) = q;
    }
}

inline void oidn3_store_u16_to_h4(threadgroup half* dst, uint4 raw) {
    *(threadgroup half4*)(dst + 0u)  = half4(as_type<uchar4>(raw.x));
    *(threadgroup half4*)(dst + 4u)  = half4(as_type<uchar4>(raw.y));
    *(threadgroup half4*)(dst + 8u)  = half4(as_type<uchar4>(raw.z));
    *(threadgroup half4*)(dst + 12u) = half4(as_type<uchar4>(raw.w));
}

inline void oidn3_store_u16_add_to_h4(threadgroup half* dst, uint4 a, uint4 b) {
    *(threadgroup half4*)(dst + 0u)  = half4(addsat(as_type<uchar4>(a.x), as_type<uchar4>(b.x)));
    *(threadgroup half4*)(dst + 4u)  = half4(addsat(as_type<uchar4>(a.y), as_type<uchar4>(b.y)));
    *(threadgroup half4*)(dst + 8u)  = half4(addsat(as_type<uchar4>(a.z), as_type<uchar4>(b.z)));
    *(threadgroup half4*)(dst + 12u) = half4(addsat(as_type<uchar4>(a.w), as_type<uchar4>(b.w)));
}

inline void oidn3_store_s16_to_h4(threadgroup half* dst, uint4 raw) {
    *(threadgroup half4*)(dst + 0u)  = half4(as_type<char4>(raw.x));
    *(threadgroup half4*)(dst + 4u)  = half4(as_type<char4>(raw.y));
    *(threadgroup half4*)(dst + 8u)  = half4(as_type<char4>(raw.z));
    *(threadgroup half4*)(dst + 12u) = half4(as_type<char4>(raw.w));
}

// ── 6A. 2D Halo-Tiled 8x8x64 (K=32) simdgroup_matrix 3x3 INT8 Conv ──────────
// Used when `out_c_pad % 64 == 0` (dec0.spat=128, enc3/dec3/enc4=128).
// 256 threads (8 simdgroups, acc[2][4]) doubles Apple Silicon occupancy (512 threads/core).
// Grid (threadgroups): (ceil_div(w, 8), ceil_div(h, 8), out_c_pad / 64), tg = (256, 1, 1).
kernel void oidn3_conv3x3_u8_8x8x64(
    constant Oidn3ConvParams& p [[buffer(0)]],
    device const uchar* src_u8 [[buffer(1)]],
    device const uchar* up_src_u8 [[buffer(2)]],
    device const char* weight_tiled [[buffer(3)]],
    device const float* scale [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    device uchar* dst_u8 [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    // 16,384 B TG mem: tile_a[10*10*32] (6,400 B) + tile_b[2][32*64] (8,192 B), aliased by out_tile[64*64] (16,384 B)
    threadgroup uint tg_mem[4096];
    threadgroup half* tile_a = (threadgroup half*)tg_mem;
    threadgroup half* tile_b0 = (threadgroup half*)(tg_mem + 1600);
    threadgroup half* tile_b1 = (threadgroup half*)(tg_mem + 2624);
    threadgroup float* out_tile = (threadgroup float*)tg_mem;

    uint k_tiles = p.in_c >> 5u;
    uint o_tiles = p.out_c_pad >> 5u;
    uint ot0 = tgid.z * 2u;
    uint oc0 = tgid.z << 6u;
    bool has_up = (p.flags & 1u) != 0u;
    uint up_w = p.w >> 1u;
    int tile_x0 = int(tgid.x << 3u);
    int tile_y0 = int(tgid.y << 3u);

    uint sg_m = sg_id >> 1u;   // 0..3 (2 output rows = 16 pixels each)
    uint sg_n = sg_id & 1u;    // 0 or 1 (32 output channels each)
    uint sg_r0 = sg_m * 2u;

    simdgroup_float8x8 acc[2][4];
    for (uint r = 0u; r < 2u; ++r)
        for (uint c = 0u; c < 4u; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Precompute halo load coordinates (tid < 200 -> 1 single uint4 per thread!)
    uint a_pidx = tid >> 1u;
    uint a_k16 = (tid & 1u) << 4u;
    uint a_hy = a_pidx / 10u;
    uint a_hx = a_pidx - a_hy * 10u;
    int a_iy = tile_y0 + int(a_hy) - 1;
    int a_ix = tile_x0 + int(a_hx) - 1;
    bool a_in = (tid < 200u) && (a_iy >= 0 && a_iy < int(p.h) && a_ix >= 0 && a_ix < int(p.w));
    uint a_src_off = (uint(max(a_iy, 0)) * p.w + uint(max(a_ix, 0))) * p.in_c + a_k16;
    uint a_up_off = ((uint(max(a_iy, 0)) >> 1u) * up_w + (uint(max(a_ix, 0)) >> 1u)) * p.in_c + a_k16;
    threadgroup half* a_dst_ptr = tile_a + a_pidx * 32u + a_k16;

    // Weight load mapping for tid < 128 (1 uint4 per thread)
    uint b_k = tid >> 2u;
    uint b_n16 = (tid & 3u) << 4u;
    uint b_half = b_n16 >> 5u;
    uint b_ln16 = b_n16 & 16u;
    uint b_src_off = b_k * 32u + b_ln16;
    uint b_dst_off = b_k * 64u + b_n16;

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        uint k_base = kt << 5u;
        // 1. Load 10x10x32 input halo ONCE (1 uint4 load for tid < 200, no loop!)
        if (tid < 200u) {
            if (a_in) {
                uint4 sv = *(device const uint4*)(src_u8 + a_src_off + k_base);
                if (has_up) {
                    uint4 uv = *(device const uint4*)(up_src_u8 + a_up_off + k_base);
                    oidn3_store_u16_add_to_h4(a_dst_ptr, sv, uv);
                } else {
                    oidn3_store_u16_to_h4(a_dst_ptr, sv);
                }
            } else {
                oidn3_store_u16_to_h4(a_dst_ptr, uint4(0u));
            }
        }

        // Prefetch tap=0 weights [32, 64] into tile_b0
        if (tid < 128u) {
            uint wb = (kt * o_tiles + ot0 + b_half) * 1024u;
            oidn3_store_s16_to_h4(tile_b0 + b_dst_off, *(device const uint4*)(weight_tiled + wb + b_src_off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Sweep all 9 spatial taps with register software-pipelined weight loads
        for (uint tap = 0u; tap < 9u; ++tap) {
            uint ky = tap / 3u;
            uint kx = tap - ky * 3u;
            threadgroup half* tb_cur = ((tap & 1u) == 0u) ? tile_b0 : tile_b1;
            threadgroup half* tb_nxt = ((tap & 1u) == 0u) ? tile_b1 : tile_b0;

            uint4 w_nxt = uint4(0u);
            if (tap + 1u < 9u && tid < 128u) {
                uint wb = (((tap + 1u) * k_tiles + kt) * o_tiles + ot0 + b_half) * 1024u;
                w_nxt = *(device const uint4*)(weight_tiled + wb + b_src_off);
            }

            uint a_base = ((sg_r0 + ky) * 10u + kx) * 32u;
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, tile_a + a_base + kk, 32);
                simdgroup_load(a1, tile_a + a_base + 320u + kk, 32);
                simdgroup_load(b0, tb_cur + kk * 64u + (sg_n * 32u + 0u), 64);
                simdgroup_load(b1, tb_cur + kk * 64u + (sg_n * 32u + 8u), 64);
                simdgroup_load(b2, tb_cur + kk * 64u + (sg_n * 32u + 16u), 64);
                simdgroup_load(b3, tb_cur + kk * 64u + (sg_n * 32u + 24u), 64);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
                simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
                simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
                simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
            }

            if (tap + 1u < 9u) {
                if (tid < 128u) oidn3_store_s16_to_h4(tb_nxt + b_dst_off, w_nxt);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (kt + 1u < k_tiles) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 2u; ++r) {
        uint row_px = (sg_r0 + r) * 8u;
        for (uint c = 0u; c < 4u; ++c) {
            simdgroup_store(acc[r][c], out_tile + row_px * 64u + (sg_n * 32u + c * 8u), 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint p_base = (tid >> 4u) * 4u;
    uint on4 = (tid & 15u) << 2u;
    if ((oc0 + on4) < p.out_c) {
        float4 sc = *(device const float4*)(scale + oc0 + on4);
        float4 bi = *(device const float4*)(bias + oc0 + on4);
        for (uint dp = 0u; dp < 4u; ++dp) {
            uint pp = p_base + dp;
            uint oy = uint(tile_y0) + (pp >> 3u);
            uint ox = uint(tile_x0) + (pp & 7u);
            if (oy < p.h && ox < p.w) {
                float4 v = *(threadgroup float4*)(out_tile + pp * 64u + on4);
                v = v * sc + bi;
                *(device uchar4*)(dst_u8 + (oy * p.w + ox) * p.out_c + oc0 + on4) = uchar4(
                    oidn3_rnde_u8(v.x), oidn3_rnde_u8(v.y),
                    oidn3_rnde_u8(v.z), oidn3_rnde_u8(v.w)
                );
            }
        }
    }
}

// ── 6B. 2D Halo-Tiled 16x8x32 (K=32) simdgroup_matrix 3x3 INT8 Conv ─────────
// Used when `out_c_pad % 64 != 0` (e.g. enc0/enc1/enc2/dec1/dec2.spat = 96).
// 256 threads (8 simdgroups, acc[2][4]) doubles Apple Silicon occupancy (512 threads/core).
// Grid (threadgroups): (ceil_div(w, 16), ceil_div(h, 8), out_c_pad / 32), tg = (256, 1, 1).
kernel void oidn3_conv3x3_u8_16x8x32(
    constant Oidn3ConvParams& p [[buffer(0)]],
    device const uchar* src_u8 [[buffer(1)]],
    device const uchar* up_src_u8 [[buffer(2)]],
    device const char* weight_tiled [[buffer(3)]],
    device const float* scale [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    device uchar* dst_u8 [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    // 16,384 B TG mem: tile_a[10*18*32] (11,520 B) + tile_b[2][32*32] (4,096 B), aliased by out_tile[128*32] (16,384 B)
    threadgroup uint tg_mem[4096];
    threadgroup half* tile_a = (threadgroup half*)tg_mem;
    threadgroup half* tile_b0 = (threadgroup half*)(tg_mem + 2880);
    threadgroup half* tile_b1 = (threadgroup half*)(tg_mem + 3392);
    threadgroup float* out_tile = (threadgroup float*)tg_mem;

    uint k_tiles = p.in_c >> 5u;
    uint o_tiles = p.out_c_pad >> 5u;
    uint o_tile_idx = tgid.z;
    uint oc0 = o_tile_idx << 5u;
    bool has_up = (p.flags & 1u) != 0u;
    uint up_w = p.w >> 1u;
    int tile_x0 = int(tgid.x << 4u);
    int tile_y0 = int(tgid.y << 3u);

    simdgroup_float8x8 acc[2][4];
    for (uint r = 0u; r < 2u; ++r)
        for (uint c = 0u; c < 4u; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint b_k = tid >> 1u;           // 0..31 for tid < 64
    uint b_n16 = (tid & 1u) << 4u;  // 0 or 16
    uint b_off = b_k * 32u + b_n16;
    uint sg_row = sg_id;            // 0..7 (each simdgroup owns 1 row of 16 pixels x 32 channels)

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        uint k_base = kt << 5u;
        // 1. Load 10x18x32 input halo ONCE (360 uint4s / 256 threads <= 2 loads/thread)
        for (uint idx = tid; idx < 360u; idx += 256u) {
            uint p_idx = idx >> 1u;       // 0..179
            uint k16 = (idx & 1u) << 4u;  // 0 or 16
            uint hy = p_idx / 18u;
            uint hx = p_idx - hy * 18u;
            int iy = tile_y0 + int(hy) - 1;
            int ix = tile_x0 + int(hx) - 1;
            threadgroup half* dst_a = tile_a + p_idx * 32u + k16;
            if (iy >= 0 && iy < int(p.h) && ix >= 0 && ix < int(p.w)) {
                uint4 sv = *(device const uint4*)(src_u8 + (uint(iy) * p.w + uint(ix)) * p.in_c + k_base + k16);
                if (has_up) {
                    uint4 uv = *(device const uint4*)(up_src_u8 + ((uint(iy) >> 1u) * up_w + (uint(ix) >> 1u)) * p.in_c + k_base + k16);
                    oidn3_store_u16_add_to_h4(dst_a, sv, uv);
                } else {
                    oidn3_store_u16_to_h4(dst_a, sv);
                }
            } else {
                oidn3_store_u16_to_h4(dst_a, uint4(0u));
            }
        }

        // Prefetch tap=0 weights [32, 32] into tile_b0 (64 uint4 loads)
        if (tid < 64u) {
            uint wb = (kt * o_tiles + o_tile_idx) * 1024u;
            oidn3_store_s16_to_h4(tile_b0 + b_off, *(device const uint4*)(weight_tiled + wb + b_off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Sweep all 9 spatial taps with register software-pipelined weight loads
        for (uint tap = 0u; tap < 9u; ++tap) {
            uint ky = tap / 3u;
            uint kx = tap - ky * 3u;
            threadgroup half* tb_cur = ((tap & 1u) == 0u) ? tile_b0 : tile_b1;
            threadgroup half* tb_nxt = ((tap & 1u) == 0u) ? tile_b1 : tile_b0;

            uint4 w_nxt = uint4(0u);
            if (tap + 1u < 9u && tid < 64u) {
                uint wb = (((tap + 1u) * k_tiles + kt) * o_tiles + o_tile_idx) * 1024u;
                w_nxt = *(device const uint4*)(weight_tiled + wb + b_off);
            }

            uint a_r = ((sg_row + ky) * 18u + kx) * 32u;

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, tile_a + a_r + kk, 32);
                simdgroup_load(a1, tile_a + a_r + 256u + kk, 32);
                simdgroup_load(b0, tb_cur + kk * 32u + 0u, 32);
                simdgroup_load(b1, tb_cur + kk * 32u + 8u, 32);
                simdgroup_load(b2, tb_cur + kk * 32u + 16u, 32);
                simdgroup_load(b3, tb_cur + kk * 32u + 24u, 32);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
                simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
                simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
                simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
            }

            if (tap + 1u < 9u) {
                if (tid < 64u) {
                    oidn3_store_s16_to_h4(tb_nxt + b_off, w_nxt);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (kt + 1u < k_tiles) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dc = 0u; dc < 4u; ++dc) {
        simdgroup_store(acc[0][dc], out_tile + (sg_row * 16u + 0u) * 32u + dc * 8u, 32);
        simdgroup_store(acc[1][dc], out_tile + (sg_row * 16u + 8u) * 32u + dc * 8u, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint on4 = (tid & 7u) << 2u;
    uint p_base = (tid >> 3u) * 4u;
    float4 sc = *(device const float4*)(scale + oc0 + on4);
    float4 bi = *(device const float4*)(bias + oc0 + on4);
    if ((oc0 + on4) < p.out_c) {
        for (uint dp = 0u; dp < 4u; ++dp) {
            uint pp = p_base + dp;
            uint oy = uint(tile_y0) + (pp >> 4u);
            uint ox = uint(tile_x0) + (pp & 15u);
            if (oy < p.h && ox < p.w) {
                float4 v = *(threadgroup float4*)(out_tile + pp * 32u + on4);
                v = v * sc + bi;
                *(device uchar4*)(dst_u8 + (oy * p.w + ox) * p.out_c + oc0 + on4) = uchar4(
                    oidn3_rnde_u8(v.x), oidn3_rnde_u8(v.y),
                    oidn3_rnde_u8(v.z), oidn3_rnde_u8(v.w)
                );
            }
        }
    }
}

// ── 7A. Software-Pipelined 64x64 (K=32) simdgroup_matrix 1x1 INT8 Conv ───────
// Used when `out_c_pad % 64 == 0`. 256 threads (8 simdgroups, acc[2][4]);
// tid < 128 loads A while tid >= 128 loads B (1 uint4 load per thread total!).
// Grid (threadgroups): (ceil_div(h * w, 64), out_c_pad / 64, 1), tg = (256, 1, 1).
kernel void oidn3_conv1x1_u8_64x64(
    constant Oidn3ConvParams& p [[buffer(0)]],
    device const uchar* src_u8 [[buffer(1)]],
    device const uchar* res_u8 [[buffer(2)]],       // used when flags & 2
    device const char* weight_tiled [[buffer(3)]],
    device const float* scale [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    device uchar* dst_u8 [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    // 16,384 B TG mem: tile_a[2][64*32] (8 KB) + tile_b[2][32*64] (8 KB), aliased by out_tile[64*64] (16 KB)
    threadgroup uint tg_mem[4096];
    threadgroup half* ta0 = (threadgroup half*)tg_mem;
    threadgroup half* ta1 = (threadgroup half*)(tg_mem + 1024);
    threadgroup half* tb0 = (threadgroup half*)(tg_mem + 2048);
    threadgroup half* tb1 = (threadgroup half*)(tg_mem + 3072);
    threadgroup float* out_tile = (threadgroup float*)tg_mem;

    uint n_px = p.h * p.w;
    uint px0 = tgid.x * 64u;
    uint oc0 = tgid.y * 64u;
    uint k_tiles = p.in_c >> 5u;
    uint o_tiles = p.out_c_pad >> 5u;
    uint ot0 = tgid.y * 2u;
    bool has_res = (p.flags & 2u) != 0u;

    uint sg_m = sg_id >> 1u;   // 0..3 (16 rows each)
    uint sg_n = sg_id & 1u;    // 0 or 1 (32 cols each)

    simdgroup_float8x8 acc[2][4];
    for (uint r = 0u; r < 2u; ++r)
        for (uint c = 0u; c < 4u; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool is_a = tid < 128u;
    uint lt = tid & 127u;
    uint a_m = lt >> 1u;
    uint a_k16 = (lt & 1u) << 4u;
    uint a_px = px0 + a_m;
    bool a_valid = is_a && (a_px < n_px);
    uint a_dst_off = a_m * 32u + a_k16;
    uint a_src_base = a_px * p.in_c + a_k16;

    uint b_k = lt >> 2u;
    uint b_n16 = (lt & 3u) << 4u;
    uint b_half = b_n16 >> 5u;
    uint b_ln16 = b_n16 & 16u;
    uint b_src_off = b_k * 32u + b_ln16;
    uint b_dst_off = b_k * 64u + b_n16;

    // Load kt = 0 into buffer 0 (1 uint4 per thread!)
    if (is_a) {
        uint4 av = a_valid ? *(device const uint4*)(src_u8 + a_src_base) : uint4(0u);
        oidn3_store_u16_to_h4(ta0 + a_dst_off, av);
    } else {
        uint wb = (ot0 + b_half) * 1024u;
        oidn3_store_s16_to_h4(tb0 + b_dst_off, *(device const uint4*)(weight_tiled + wb + b_src_off));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        threadgroup half* ta_cur = ((kt & 1u) == 0u) ? ta0 : ta1;
        threadgroup half* tb_cur = ((kt & 1u) == 0u) ? tb0 : tb1;
        threadgroup half* ta_nxt = ((kt & 1u) == 0u) ? ta1 : ta0;
        threadgroup half* tb_nxt = ((kt & 1u) == 0u) ? tb1 : tb0;

        uint4 pref_nxt = uint4(0u);
        if (kt + 1u < k_tiles) {
            if (is_a) {
                uint k_base = (kt + 1u) << 5u;
                if (a_valid) pref_nxt = *(device const uint4*)(src_u8 + a_src_base + k_base);
            } else {
                uint wb = ((kt + 1u) * o_tiles + ot0 + b_half) * 1024u;
                pref_nxt = *(device const uint4*)(weight_tiled + wb + b_src_off);
            }
        }

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, ta_cur + (sg_m * 16u + 0u) * 32u + kk, 32);
            simdgroup_load(a1, ta_cur + (sg_m * 16u + 8u) * 32u + kk, 32);
            simdgroup_load(b0, tb_cur + kk * 64u + (sg_n * 32u + 0u), 64);
            simdgroup_load(b1, tb_cur + kk * 64u + (sg_n * 32u + 8u), 64);
            simdgroup_load(b2, tb_cur + kk * 64u + (sg_n * 32u + 16u), 64);
            simdgroup_load(b3, tb_cur + kk * 64u + (sg_n * 32u + 24u), 64);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }

        if (kt + 1u < k_tiles) {
            if (is_a) {
                oidn3_store_u16_to_h4(ta_nxt + a_dst_off, pref_nxt);
            } else {
                oidn3_store_s16_to_h4(tb_nxt + b_dst_off, pref_nxt);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 2u; ++r)
        for (uint c = 0u; c < 4u; ++c)
            simdgroup_store(acc[r][c], out_tile + (sg_m * 16u + r * 8u) * 64u + (sg_n * 32u + c * 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint om0 = (tid >> 4u) * 4u;
    uint on4 = (tid & 15u) << 2u;
    if ((oc0 + on4) < p.out_c) {
        float4 sc = *(device const float4*)(scale + oc0 + on4);
        float4 bi = *(device const float4*)(bias + oc0 + on4);
        for (uint dm = 0u; dm < 4u; ++dm) {
            uint out_px = px0 + om0 + dm;
            if (out_px < n_px) {
                float4 v = *(threadgroup float4*)(out_tile + (om0 + dm) * 64u + on4);
                v = v * sc + bi;
                if (has_res) {
                    uchar4 rv = *(device const uchar4*)(res_u8 + out_px * p.out_c + oc0 + on4);
                    v += float4(rv) * p.res_scale;
                }
                *(device uchar4*)(dst_u8 + out_px * p.out_c + oc0 + on4) = uchar4(
                    oidn3_rnde_u8(v.x), oidn3_rnde_u8(v.y),
                    oidn3_rnde_u8(v.z), oidn3_rnde_u8(v.w)
                );
            }
        }
    }
}

// ── 7B. Software-Pipelined 64x32 (K=32) simdgroup_matrix 1x1 INT8 Conv ───────
// Used when `out_c_pad % 64 != 0` (e.g. out_c = 96).
// Grid (threadgroups): (ceil_div(h * w, 64), out_c_pad / 32, 1), tg = (128, 1, 1).
kernel void oidn3_conv1x1_u8_64x32(
    constant Oidn3ConvParams& p [[buffer(0)]],
    device const uchar* src_u8 [[buffer(1)]],
    device const uchar* res_u8 [[buffer(2)]],
    device const char* weight_tiled [[buffer(3)]],
    device const float* scale [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    device uchar* dst_u8 [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    // 12,288 B TG mem: tile_a[2][64*32] (8 KB) + tile_b[2][32*32] (4 KB), aliased by out_tile[64*32] (8 KB)
    threadgroup uint tg_mem[3072];
    threadgroup half* ta0 = (threadgroup half*)tg_mem;
    threadgroup half* ta1 = (threadgroup half*)(tg_mem + 1024);
    threadgroup half* tb0 = (threadgroup half*)(tg_mem + 2048);
    threadgroup half* tb1 = (threadgroup half*)(tg_mem + 2560);
    threadgroup float* out_tile = (threadgroup float*)tg_mem;

    uint n_px = p.h * p.w;
    uint px0 = tgid.x * 64u;
    uint oc0 = tgid.y * 32u;
    uint k_tiles = p.in_c >> 5u;
    uint o_tiles = p.out_c_pad >> 5u;
    uint ot = tgid.y;
    bool has_res = (p.flags & 2u) != 0u;

    uint sg_m = sg_id >> 1u;   // 0 or 1 (32 rows each)
    uint sg_n = sg_id & 1u;    // 0 or 1 (16 cols each)

    simdgroup_float8x8 acc[4][2];
    for (uint r = 0u; r < 4u; ++r)
        for (uint c = 0u; c < 2u; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_m = tid >> 1u;
    uint a_k16 = (tid & 1u) << 4u;
    uint a_px = px0 + a_m;
    bool a_valid = a_px < n_px;
    uint a_dst_off = a_m * 32u + a_k16;
    uint a_src_base = a_px * p.in_c + a_k16;

    uint b_k = tid >> 1u;
    uint b_n16 = (tid & 1u) << 4u;
    uint b_off = b_k * 32u + b_n16;

    {
        uint4 av = a_valid ? *(device const uint4*)(src_u8 + a_src_base) : uint4(0u);
        oidn3_store_u16_to_h4(ta0 + a_dst_off, av);
        if (tid < 64u) {
            uint wb = ot * 1024u;
            oidn3_store_s16_to_h4(tb0 + b_off, *(device const uint4*)(weight_tiled + wb + b_off));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        threadgroup half* ta_cur = ((kt & 1u) == 0u) ? ta0 : ta1;
        threadgroup half* tb_cur = ((kt & 1u) == 0u) ? tb0 : tb1;
        threadgroup half* ta_nxt = ((kt & 1u) == 0u) ? ta1 : ta0;
        threadgroup half* tb_nxt = ((kt & 1u) == 0u) ? tb1 : tb0;

        uint4 a_nxt = uint4(0u);
        uint4 b_nxt = uint4(0u);
        if (kt + 1u < k_tiles) {
            uint k_base = (kt + 1u) << 5u;
            if (a_valid) a_nxt = *(device const uint4*)(src_u8 + a_src_base + k_base);
            if (tid < 64u) {
                uint wb = ((kt + 1u) * o_tiles + ot) * 1024u;
                b_nxt = *(device const uint4*)(weight_tiled + wb + b_off);
            }
        }

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b0, b1;
            for (uint r = 0u; r < 4u; ++r)
                simdgroup_load(a[r], ta_cur + (sg_m * 32u + r * 8u) * 32u + kk, 32);
            simdgroup_load(b0, tb_cur + kk * 32u + (sg_n * 16u + 0u), 32);
            simdgroup_load(b1, tb_cur + kk * 32u + (sg_n * 16u + 8u), 32);
            for (uint r = 0u; r < 4u; ++r) {
                simdgroup_multiply_accumulate(acc[r][0], a[r], b0, acc[r][0]);
                simdgroup_multiply_accumulate(acc[r][1], a[r], b1, acc[r][1]);
            }
        }

        if (kt + 1u < k_tiles) {
            oidn3_store_u16_to_h4(ta_nxt + a_dst_off, a_nxt);
            if (tid < 64u) oidn3_store_s16_to_h4(tb_nxt + b_off, b_nxt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 4u; ++r) {
        simdgroup_store(acc[r][0], out_tile + (sg_m * 32u + r * 8u) * 32u + (sg_n * 16u + 0u), 32);
        simdgroup_store(acc[r][1], out_tile + (sg_m * 32u + r * 8u) * 32u + (sg_n * 16u + 8u), 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint om0 = (tid >> 3u) * 4u;
    uint on4 = (tid & 7u) << 2u;
    if ((oc0 + on4) < p.out_c) {
        float4 sc = *(device const float4*)(scale + oc0 + on4);
        float4 bi = *(device const float4*)(bias + oc0 + on4);
        for (uint dm = 0u; dm < 4u; ++dm) {
            uint out_px = px0 + om0 + dm;
            if (out_px < n_px) {
                float4 v = *(threadgroup float4*)(out_tile + (om0 + dm) * 32u + on4);
                v = v * sc + bi;
                if (has_res) {
                    uchar4 rv = *(device const uchar4*)(res_u8 + out_px * p.out_c + oc0 + on4);
                    v += float4(rv) * p.res_scale;
                }
                *(device uchar4*)(dst_u8 + out_px * p.out_c + oc0 + on4) = uchar4(
                    oidn3_rnde_u8(v.x), oidn3_rnde_u8(v.y),
                    oidn3_rnde_u8(v.z), oidn3_rnde_u8(v.w)
                );
            }
        }
    }
}

// ── 8A. Software-Pipelined 64x64 (K=32) 1x1 fe_conv -> E3M4 + 2x2 shuffle ────
// 256 threads (8 simdgroups, acc[2][4]); tid < 128 loads A, tid >= 128 loads B.
kernel void oidn3_conv1x1_fe_e3m4_64x64(
    constant Oidn3ConvParams& p [[buffer(0)]],
    device const uchar* src_u8 [[buffer(1)]],
    device const char* weight_tiled [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device char* dst_e3m4 [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint tg_mem[4096];
    threadgroup half* ta0 = (threadgroup half*)tg_mem;
    threadgroup half* ta1 = (threadgroup half*)(tg_mem + 1024);
    threadgroup half* tb0 = (threadgroup half*)(tg_mem + 2048);
    threadgroup half* tb1 = (threadgroup half*)(tg_mem + 3072);
    threadgroup float* out_tile = (threadgroup float*)tg_mem;

    uint n_px = p.h * p.w;
    uint px0 = tgid.x * 64u;
    uint oc0 = tgid.y * 64u;
    uint k_tiles = p.in_c >> 5u;
    uint o_tiles = p.out_c_pad >> 5u;
    uint ot0 = tgid.y * 2u;
    uint feat_c = p.out_c >> 2u;
    uint out_w = p.w << 1u;

    uint sg_m = sg_id >> 1u;
    uint sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[2][4];
    for (uint r = 0u; r < 2u; ++r)
        for (uint c = 0u; c < 4u; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool is_a = tid < 128u;
    uint lt = tid & 127u;
    uint a_m = lt >> 1u;
    uint a_k16 = (lt & 1u) << 4u;
    uint a_px = px0 + a_m;
    bool a_valid = is_a && (a_px < n_px);
    uint a_dst_off = a_m * 32u + a_k16;
    uint a_src_base = a_px * p.in_c + a_k16;

    uint b_k = lt >> 2u;
    uint b_n16 = (lt & 3u) << 4u;
    uint b_half = b_n16 >> 5u;
    uint b_ln16 = b_n16 & 16u;
    uint b_src_off = b_k * 32u + b_ln16;
    uint b_dst_off = b_k * 64u + b_n16;

    if (is_a) {
        uint4 av = a_valid ? *(device const uint4*)(src_u8 + a_src_base) : uint4(0u);
        oidn3_store_u16_to_h4(ta0 + a_dst_off, av);
    } else {
        uint wb = (ot0 + b_half) * 1024u;
        oidn3_store_s16_to_h4(tb0 + b_dst_off, *(device const uint4*)(weight_tiled + wb + b_src_off));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        threadgroup half* ta_cur = ((kt & 1u) == 0u) ? ta0 : ta1;
        threadgroup half* tb_cur = ((kt & 1u) == 0u) ? tb0 : tb1;
        threadgroup half* ta_nxt = ((kt & 1u) == 0u) ? ta1 : ta0;
        threadgroup half* tb_nxt = ((kt & 1u) == 0u) ? tb1 : tb0;

        uint4 pref_nxt = uint4(0u);
        if (kt + 1u < k_tiles) {
            if (is_a) {
                uint k_base = (kt + 1u) << 5u;
                if (a_valid) pref_nxt = *(device const uint4*)(src_u8 + a_src_base + k_base);
            } else {
                uint wb = ((kt + 1u) * o_tiles + ot0 + b_half) * 1024u;
                pref_nxt = *(device const uint4*)(weight_tiled + wb + b_src_off);
            }
        }

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, ta_cur + (sg_m * 16u + 0u) * 32u + kk, 32);
            simdgroup_load(a1, ta_cur + (sg_m * 16u + 8u) * 32u + kk, 32);
            simdgroup_load(b0, tb_cur + kk * 64u + (sg_n * 32u + 0u), 64);
            simdgroup_load(b1, tb_cur + kk * 64u + (sg_n * 32u + 8u), 64);
            simdgroup_load(b2, tb_cur + kk * 64u + (sg_n * 32u + 16u), 64);
            simdgroup_load(b3, tb_cur + kk * 64u + (sg_n * 32u + 24u), 64);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }

        if (kt + 1u < k_tiles) {
            if (is_a) {
                oidn3_store_u16_to_h4(ta_nxt + a_dst_off, pref_nxt);
            } else {
                oidn3_store_s16_to_h4(tb_nxt + b_dst_off, pref_nxt);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 2u; ++r)
        for (uint c = 0u; c < 4u; ++c)
            simdgroup_store(acc[r][c], out_tile + (sg_m * 16u + r * 8u) * 64u + (sg_n * 32u + c * 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint om0 = (tid >> 4u) * 4u;
    uint on4 = (tid & 15u) << 2u;
    uint raw_o0 = oc0 + on4;
    if (raw_o0 >= p.out_c) return;
    uint feat_idx = raw_o0 >> 2u;
    float4 sc = *(device const float4*)(scale + raw_o0);
    float4 bi = *(device const float4*)(bias + raw_o0);
    for (uint dm = 0u; dm < 4u; ++dm) {
        uint src_px = px0 + om0 + dm;
        if (src_px < n_px) {
            uint y = src_px / p.w;
            uint x = src_px - y * p.w;
            float4 v = *(threadgroup float4*)(out_tile + (om0 + dm) * 64u + on4);
            v = v * sc + bi;
            uint y0 = y << 1u;
            uint x0 = x << 1u;
            dst_e3m4[(y0 * out_w + x0) * feat_c + feat_idx] = oidn3_float_to_e3m4(v.x);
            dst_e3m4[(y0 * out_w + x0 + 1u) * feat_c + feat_idx] = oidn3_float_to_e3m4(v.y);
            dst_e3m4[((y0 + 1u) * out_w + x0) * feat_c + feat_idx] = oidn3_float_to_e3m4(v.z);
            dst_e3m4[((y0 + 1u) * out_w + x0 + 1u) * feat_c + feat_idx] = oidn3_float_to_e3m4(v.w);
        }
    }
}

// ── 8B. Software-Pipelined 64x32 (K=32) 1x1 fe_conv -> E3M4 + 2x2 shuffle ────
kernel void oidn3_conv1x1_fe_e3m4_64x32(
    constant Oidn3ConvParams& p [[buffer(0)]],
    device const uchar* src_u8 [[buffer(1)]],
    device const char* weight_tiled [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device char* dst_e3m4 [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint tg_mem[3072];
    threadgroup half* ta0 = (threadgroup half*)tg_mem;
    threadgroup half* ta1 = (threadgroup half*)(tg_mem + 1024);
    threadgroup half* tb0 = (threadgroup half*)(tg_mem + 2048);
    threadgroup half* tb1 = (threadgroup half*)(tg_mem + 2560);
    threadgroup float* out_tile = (threadgroup float*)tg_mem;

    uint n_px = p.h * p.w;
    uint px0 = tgid.x * 64u;
    uint oc0 = tgid.y * 32u;
    uint k_tiles = p.in_c >> 5u;
    uint o_tiles = p.out_c_pad >> 5u;
    uint ot = tgid.y;
    uint feat_c = p.out_c >> 2u;
    uint out_w = p.w << 1u;

    uint sg_m = sg_id >> 1u;
    uint sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[4][2];
    for (uint r = 0u; r < 4u; ++r)
        for (uint c = 0u; c < 2u; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_m = tid >> 1u;
    uint a_k16 = (tid & 1u) << 4u;
    uint a_px = px0 + a_m;
    bool a_valid = a_px < n_px;
    uint a_dst_off = a_m * 32u + a_k16;
    uint a_src_base = a_px * p.in_c + a_k16;

    uint b_k = tid >> 1u;
    uint b_n16 = (tid & 1u) << 4u;
    uint b_off = b_k * 32u + b_n16;

    {
        uint4 av = a_valid ? *(device const uint4*)(src_u8 + a_src_base) : uint4(0u);
        oidn3_store_u16_to_h4(ta0 + a_dst_off, av);
        if (tid < 64u) {
            uint wb = ot * 1024u;
            oidn3_store_s16_to_h4(tb0 + b_off, *(device const uint4*)(weight_tiled + wb + b_off));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        threadgroup half* ta_cur = ((kt & 1u) == 0u) ? ta0 : ta1;
        threadgroup half* tb_cur = ((kt & 1u) == 0u) ? tb0 : tb1;
        threadgroup half* ta_nxt = ((kt & 1u) == 0u) ? ta1 : ta0;
        threadgroup half* tb_nxt = ((kt & 1u) == 0u) ? tb1 : tb0;

        uint4 a_nxt = uint4(0u);
        uint4 b_nxt = uint4(0u);
        if (kt + 1u < k_tiles) {
            uint k_base = (kt + 1u) << 5u;
            if (a_valid) a_nxt = *(device const uint4*)(src_u8 + a_src_base + k_base);
            if (tid < 64u) {
                uint wb = ((kt + 1u) * o_tiles + ot) * 1024u;
                b_nxt = *(device const uint4*)(weight_tiled + wb + b_off);
            }
        }

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b0, b1;
            for (uint r = 0u; r < 4u; ++r)
                simdgroup_load(a[r], ta_cur + (sg_m * 32u + r * 8u) * 32u + kk, 32);
            simdgroup_load(b0, tb_cur + kk * 32u + (sg_n * 16u + 0u), 32);
            simdgroup_load(b1, tb_cur + kk * 32u + (sg_n * 16u + 8u), 32);
            for (uint r = 0u; r < 4u; ++r) {
                simdgroup_multiply_accumulate(acc[r][0], a[r], b0, acc[r][0]);
                simdgroup_multiply_accumulate(acc[r][1], a[r], b1, acc[r][1]);
            }
        }

        if (kt + 1u < k_tiles) {
            oidn3_store_u16_to_h4(ta_nxt + a_dst_off, a_nxt);
            if (tid < 64u) oidn3_store_s16_to_h4(tb_nxt + b_off, b_nxt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 4u; ++r) {
        simdgroup_store(acc[r][0], out_tile + (sg_m * 32u + r * 8u) * 32u + (sg_n * 16u + 0u), 32);
        simdgroup_store(acc[r][1], out_tile + (sg_m * 32u + r * 8u) * 32u + (sg_n * 16u + 8u), 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint om0 = (tid >> 3u) * 4u;
    uint on4 = (tid & 7u) << 2u;
    uint raw_o0 = oc0 + on4;
    if (raw_o0 >= p.out_c) return;
    uint feat_idx = raw_o0 >> 2u;
    float4 sc = *(device const float4*)(scale + raw_o0);
    float4 bi = *(device const float4*)(bias + raw_o0);
    for (uint dm = 0u; dm < 4u; ++dm) {
        uint src_px = px0 + om0 + dm;
        if (src_px < n_px) {
            uint y = src_px / p.w;
            uint x = src_px - y * p.w;
            float4 v = *(threadgroup float4*)(out_tile + (om0 + dm) * 32u + on4);
            v = v * sc + bi;
            uint y0 = y << 1u;
            uint x0 = x << 1u;
            dst_e3m4[(y0 * out_w + x0) * feat_c + feat_idx] = oidn3_float_to_e3m4(v.x);
            dst_e3m4[(y0 * out_w + x0 + 1u) * feat_c + feat_idx] = oidn3_float_to_e3m4(v.y);
            dst_e3m4[((y0 + 1u) * out_w + x0) * feat_c + feat_idx] = oidn3_float_to_e3m4(v.z);
            dst_e3m4[((y0 + 1u) * out_w + x0 + 1u) * feat_c + feat_idx] = oidn3_float_to_e3m4(v.w);
        }
    }
}

// ── 9. 2x2 Max Pool on u8 HWC tensor ─────────────────────────────────────────
kernel void oidn3_max_pool2d_u8(
    constant Oidn3PoolParams& p [[buffer(0)]],
    device const uchar* src_u8 [[buffer(1)]],
    device uchar* dst_u8 [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ow = p.in_w >> 1u;
    uint oh = p.in_h >> 1u;
    if (gid.x >= ow || gid.y >= oh) return;

    uint y0 = gid.y << 1u;
    uint x0 = gid.x << 1u;
    uint c = p.channels;
    uint i00 = (y0 * p.in_w + x0) * c;
    uint i01 = i00 + c;
    uint i10 = ((y0 + 1u) * p.in_w + x0) * c;
    uint i11 = i10 + c;
    uint dst_off = (gid.y * ow + gid.x) * c;

    for (uint ch = 0u; ch < c; ch += 4u) {
        uchar4 a = *(device const uchar4*)(src_u8 + i00 + ch);
        uchar4 b = *(device const uchar4*)(src_u8 + i01 + ch);
        uchar4 d = *(device const uchar4*)(src_u8 + i10 + ch);
        uchar4 e = *(device const uchar4*)(src_u8 + i11 + ch);
        *(device uchar4*)(dst_u8 + dst_off + ch) = max(max(a, b), max(d, e));
    }
}

// ── 10. Pyramid L0 (Spatial: replicate-pad sanitized color to half4) ─────────
kernel void oidn3_pyramid_l0_spatial(
    constant Oidn3PyrL0Params& p [[buffer(0)]],
    device const float4* color_buf [[buffer(1)]],
    device half4* pyr0_out [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.pad_w || gid.y >= p.pad_h) return;
    uint sx = min(gid.x, p.in_w - 1u);
    uint sy = min(gid.y, p.in_h - 1u);
    float3 c = oidn3_sanitize_pyr(color_buf[(sy * p.in_w + sx) * p.color_stride_f4].xyz);
    pyr0_out[gid.y * p.pad_w + gid.x] = half4(half3(c), half(0.0h));
}

// ── 11. Pyramid L0 (Temporal: learned 3x3 resample + history blend + hidden) ─
kernel void oidn3_pyramid_l0_temporal(
    constant Oidn3PyrL0Params& p [[buffer(0)]],
    device const float4* color_buf [[buffer(1)]],
    device const char* feat0_e3m4 [[buffer(2)]],
    device const half4* warped_out [[buffer(3)]],
    device const half4* warped_hid [[buffer(4)]],
    device half4* hist_hid_out [[buffer(5)]],
    device half4* pyr0_out [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.pad_w || gid.y >= p.pad_h) return;
    uint xc = min(gid.x, p.out_w - 1u);
    uint yc = min(gid.y, p.out_h - 1u);
    uint f_off = (yc * p.pad_w + xc) * p.feat_c;

    float hist_gate = oidn3_sigmoid(oidn3_e3m4_to_float(feat0_e3m4[f_off + 19u]));

    // Update hidden state inside logical output
    if (gid.x < p.out_w && gid.y < p.out_h) {
        float hb = oidn3_sigmoid(oidn3_e3m4_to_float(feat0_e3m4[f_off + 18u])) * hist_gate * p.accum_scale;
        float4 prev_h = float4(warped_hid[gid.y * p.out_w + gid.x]);
        float4 h_new = float4(
            oidn3_sigmoid(oidn3_e3m4_to_float(feat0_e3m4[f_off + 14u])),
            oidn3_sigmoid(oidn3_e3m4_to_float(feat0_e3m4[f_off + 15u])),
            oidn3_sigmoid(oidn3_e3m4_to_float(feat0_e3m4[f_off + 16u])),
            oidn3_sigmoid(oidn3_e3m4_to_float(feat0_e3m4[f_off + 17u]))
        );
        hist_hid_out[gid.y * p.out_w + gid.x] = half4(h_new + hb * (prev_h - h_new));
    }

    // Learned 3x3 softmax unjittered color resample
    float logits[9];
    float max_l = -OIDN3_FLT_MAX;
    for (uint k = 0u; k < 9u; ++k) {
        logits[k] = oidn3_e3m4_to_float(feat0_e3m4[f_off + 20u + k]);
        max_l = max(max_l, logits[k]);
    }
    float sum_w = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        logits[k] = exp(logits[k] - max_l);
        sum_w += logits[k];
    }
    float inv_w = 1.0f / sum_w;

    int iw = int(p.in_w);
    int ih = int(p.in_h);
    int ws0 = int(floor((float(xc) + 0.5f) * p.inv_scale_x + p.jitter_x));
    int hs0 = int(floor((float(yc) + 0.5f) * p.inv_scale_y + p.jitter_y));

    float3 resampled = float3(0.0f);
    for (int kh = 0; kh < 3; ++kh) {
        int sy = clamp(hs0 + kh - 1, 0, ih - 1);
        for (int kw = 0; kw < 3; ++kw) {
            int sx = clamp(ws0 + kw - 1, 0, iw - 1);
            float w_tap = logits[kh * 3 + kw] * inv_w;
            float3 c = oidn3_sanitize_pyr(color_buf[(uint(sy) * p.in_w + uint(sx)) * p.color_stride_f4].xyz);
            resampled += c * w_tap;
        }
    }

    float hist_w = oidn3_sigmoid(oidn3_e3m4_to_float(feat0_e3m4[f_off + 29u])) * hist_gate * p.accum_scale;
    float3 prev_c = float3(warped_out[yc * p.out_w + xc].xyz);
    float3 final_c = resampled + hist_w * (prev_c - resampled);
    pyr0_out[gid.y * p.pad_w + gid.x] = half4(half3(final_c), half(0.0h));
}

// ── 12. Pyramid 2x2 Average Pool (half4 -> half4) ────────────────────────────
kernel void oidn3_pyramid_downsample(
    constant Oidn3PyrDownParams& p [[buffer(0)]],
    device const half4* prev_lvl [[buffer(1)]],
    device half4* next_lvl [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.next_w || gid.y >= p.next_h) return;
    uint y0 = gid.y << 1u;
    uint x0 = gid.x << 1u;
    float3 a = float3(prev_lvl[y0 * p.prev_w + x0].xyz);
    float3 b = float3(prev_lvl[y0 * p.prev_w + x0 + 1u].xyz);
    float3 c = float3(prev_lvl[(y0 + 1u) * p.prev_w + x0].xyz);
    float3 d = float3(prev_lvl[(y0 + 1u) * p.prev_w + x0 + 1u].xyz);
    next_lvl[gid.y * p.next_w + gid.x] = half4(half3((a + b + c + d) * 0.25f), half(0.0h));
}

// ── 13. Coarse-to-Fine Kernel-Predicting Output Filter (K=3 or K=5) ──────────
// Uses 12x12 threadgroup halo tile for 8x8 output threads (eliminates 11x redundant fine_lvl reads).
// Grid (threadgroups): (ceil_div(out_w, 8), ceil_div(out_h, 8), 1), tg = (8, 8, 1).
kernel void oidn3_output_filter(
    constant Oidn3OutFilterParams& p [[buffer(0)]],
    device const half4* fine_lvl [[buffer(1)]],
    device const char* feat_e3m4 [[buffer(2)]],
    device const half4* coarse_lvl [[buffer(3)]],   // bound even when unused
    device half4* dst_half [[buffer(4)]],           // intermediate levels (when !(flags & 8))
    device float4* dst_f4 [[buffer(5)]],            // final output (when flags & 8)
    device half4* hist_out [[buffer(6)]],           // unclamped history (when flags & 4)
    uint2 gid [[thread_position_in_grid]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half4 fine_tile[12 * 12];
    int fw = int(p.fine_w);
    int fh = int(p.fine_h);
    int tx0 = int(tgid.x << 3u) - 2;
    int ty0 = int(tgid.y << 3u) - 2;
    for (uint idx = tid; idx < 144u; idx += 64u) {
        uint ly = idx / 12u;
        uint lx = idx - ly * 12u;
        int sy = clamp(ty0 + int(ly), 0, fh - 1);
        int sx = clamp(tx0 + int(lx), 0, fw - 1);
        fine_tile[idx] = fine_lvl[uint(sy * fw + sx)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x >= p.out_w || gid.y >= p.out_h) return;
    uint k = p.filter_k;
    uint k2 = k * k;
    uint halo = k >> 1u;
    uint f_off = (gid.y * p.fine_w + gid.x) * p.feat_c;

    float tap_w[25];
    float max_l = -OIDN3_FLT_MAX;
    for (uint n = 0u; n < k2; ++n) {
        tap_w[n] = oidn3_e3m4_to_float(feat_e3m4[f_off + n]);
        max_l = max(max_l, tap_w[n]);
    }
    float sum_w = 0.0f;
    for (uint n = 0u; n < k2; ++n) {
        tap_w[n] = exp(tap_w[n] - max_l);
        sum_w += tap_w[n];
    }
    float inv_w = 1.0f / sum_w;

    float3 acc = float3(0.0f);
    uint base_ty = ltid.y + 2u - halo;
    uint base_tx = ltid.x + 2u - halo;
    for (uint ky = 0u; ky < k; ++ky) {
        uint row_off = (base_ty + ky) * 12u + base_tx;
        for (uint kx = 0u; kx < k; ++kx) {
            float3 c = float3(fine_tile[row_off + kx].xyz);
            acc += c * (tap_w[ky * k + kx] * inv_w);
        }
    }

    if ((p.flags & 1u) != 0u) {
        float up_w[4];
        float umax = -OIDN3_FLT_MAX;
        for (uint u = 0u; u < 4u; ++u) {
            up_w[u] = oidn3_e3m4_to_float(feat_e3m4[f_off + k2 + u]);
            umax = max(umax, up_w[u]);
        }
        float usum = 0.0f;
        for (uint u = 0u; u < 4u; ++u) {
            up_w[u] = exp(up_w[u] - umax);
            usum += up_w[u];
        }
        float uinv = 1.0f / usum;
        float blend_w = oidn3_sigmoid(oidn3_e3m4_to_float(feat_e3m4[f_off + k2 + 4u]));

        int cw = int(p.coarse_w);
        int ch = int(p.coarse_h);
        int cy0 = (int(gid.y) - 1) >> 1;
        int cx0 = (int(gid.x) - 1) >> 1;
        float3 up = float3(0.0f);
        for (int j = 0; j < 2; ++j) {
            int cy = clamp(cy0 + j, 0, ch - 1);
            for (int i = 0; i < 2; ++i) {
                int cx = clamp(cx0 + i, 0, cw - 1);
                float3 cp = float3(coarse_lvl[uint(cy * cw + cx)].xyz);
                up += cp * (up_w[j * 2 + i] * uinv);
            }
        }
        acc += blend_w * (up - acc);
    }

    if ((p.flags & 4u) != 0u) {
        hist_out[gid.y * p.out_w + gid.x] = half4(half3(acc), half(0.0h));
    }

    if ((p.flags & 8u) != 0u) {
        float3 out_c = ((p.flags & 2u) != 0u) ? max(acc, float3(0.0f)) : acc;
        // Round to FP16 matching OIDN 3 viewport spec, preserve existing alpha in `.w`
        half3 h_c = half3(out_c);
        uint dst_idx = (gid.y * p.out_w + gid.x) * p.dst_stride_f4;
        float prev_a = dst_f4[dst_idx].w;
        dst_f4[dst_idx] = float4(float3(h_c), prev_a);
    } else {
        dst_half[gid.y * p.out_w + gid.x] = half4(half3(acc), half(0.0h));
    }
}

// Mirror a `GpuPixelOut` image (4 float4 per pixel) into a frame with `border` more pixels per side.
kernel void oidn3_pad_border(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant uint4& p [[buffer(2)]], // width, height, border
    uint2 id [[thread_position_in_grid]]
) {
    int2 size = int2(p.xy);
    int2 q = abs(int2(id) - int(p.z));
    q = clamp(min(q, 2 * (size - 1) - q), int2(0), size - 1);
    uint from = (uint(q.y) * p.x + uint(q.x)) * 4u;
    uint to = (id.y * (p.x + 2u * p.z) + id.x) * 4u;
    for (uint i = 0u; i < 4u; ++i) dst[to + i] = src[from + i];
}

// Copy the denoised colour of the padded image back.
kernel void oidn3_crop_border(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant uint4& p [[buffer(2)]],
    uint2 id [[thread_position_in_grid]]
) {
    dst[(id.y * p.x + id.x) * 4u] = src[((id.y + p.z) * (p.x + 2u * p.z) + id.x + p.z) * 4u];
}
