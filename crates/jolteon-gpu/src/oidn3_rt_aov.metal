// ── Apple Silicon Metal OIDN 3 Temporal AOV & Float4 Tonemap Kernels ──
// Appended to `shaders.metal` on macOS only so `shaders.metal` and Vulkan SPIR-V remain untouched.

inline float3 project_prev_mv3(float3 pos, uint2 gid, float curr_z, thread const GpuFrameParams& fp) {
    float w = float(fp.dims_spp_bounces.x);
    float h = float(fp.dims_spp_bounces.y);
    float2 curr_uv = (float2(gid) + 0.5f) / float2(w, h);
    float3 rel = pos - fp.prev_pos_taa.xyz;
    float pz = dot(rel, fp.prev_fwd_still.xyz);
    if (pz <= 1e-4f) return float3(0.0f);
    float2 img = float2(dot(rel, fp.prev_right_hw.xyz) / pz, dot(rel, fp.prev_up_hh.xyz) / pz);
    if (fp.dist_p.z > 0.5f) {
        img = distort_brown_conrady(img, fp.dist_k, fp.dist_p.xy);
    }
    float ndc_x = img.x / max(fp.prev_right_hw.w, 1e-5f) - 2.0f * fp.shift_jit.x;
    float ndc_y = img.y / max(fp.prev_up_hh.w, 1e-5f) - 2.0f * fp.shift_jit.y;
    float2 prev_uv = float2(0.5f * (ndc_x + 1.0f), 0.5f * (1.0f - ndc_y));
    return float3((prev_uv - curr_uv) * float2(w, h), pz - curr_z);
}

// ── KERNEL 1A: Metal Real-Time Kernel with Full OIDN 3 Temporal+Upscale AOVs ──
// Outputs raw jittered linear color, diffuseAlbedo, preintegrated specularAlbedo,
// normal+roughness, linear view-plane depth, and unjittered backward 2.5D motion.
kernel void kernel_realtime_oidn3(
    instance_acceleration_structure accel [[buffer(0)]],
    device const GpuVertex* verts [[buffer(1)]],
    device const uint* tri_indices [[buffer(2)]],
    device const uint* tri_mats [[buffer(3)]],
    device const GpuInstance* instances [[buffer(4)]],
    device const GpuMaterial* mats [[buffer(5)]],
    device const GpuTexDesc* tex_descs [[buffer(6)]],
    device const uchar* tex_pixels [[buffer(7)]],
    device const GpuLight* lights [[buffer(8)]],
    device const GpuEnvHeader* env_hdr [[buffer(9)]],
    device const float4* env_pix [[buffer(10)]],
    device const GpuFrameParams* fp_ptr [[buffer(11)]],
    device GpuPixelOut* out_buf [[buffer(12)]],
    device float4* dalb_buf [[buffer(13)]],
    device float4* salb_buf [[buffer(14)]],
    device float4* nrm_rgh_buf [[buffer(15)]],
    device float* depth_buf [[buffer(16)]],
    device float4* mv3_buf [[buffer(17)]],
    device const uint4* shader_ops [[buffer(18)]],
    uint2 gid [[thread_position_in_grid]]
) {
    GpuFrameParams fp = *fp_ptr;
    uint w = fp.dims_spp_bounces.x, h = fp.dims_spp_bounces.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    uint rng = (gid.x * 1973u ^ gid.y * 9277u ^ (fp.flags_seed.w * 26699u + fp.flags_seed.z * 911u)) | 1u;
    float3 ray_o;
    float3 ray_d = generate_primary_dir(gid, fp, float2(0.5f, 0.5f), ray_o);

    float frame_f = float(fp.flags_seed.w & 31u);
    float ign = fract(52.9829189f * fract(0.06711056f * float(gid.x) + 0.00583715f * float(gid.y) + 0.137f * frame_f));
    float ign2 = fract(52.9829189f * fract(0.06711056f * float(gid.x + 17u) + 0.00583715f * float(gid.y + 31u) + 0.293f * frame_f));

    HitInfo hit;
    GpuPixelOut po;
    bool has_mask = (fp.opts.x & 2u) != 0u;
    uint n_lights = fp.flags_seed.y;
    if (!hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, ray_o, ray_d, fp.cam_pos_near.w, fp.cam_fwd_far.w, hit)) {
        float3 bg = eval_env_bg(ray_d, *env_hdr, env_pix);
        if (env_hdr->vol_sigma.w > 1e-6f) {
            float vol_jit = fract(ign + float(fp.flags_seed.w) * 0.61803399f);
            float vol_tr = 1.0f;
            float3 vol_in = vol_raymarch_single_scatter(
                accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels,
                lights, n_lights, *env_hdr, ray_o, ray_d, fp.cam_fwd_far.w, vol_jit, rng, vol_tr
            );
            bg = bg * vol_tr + vol_in;
        }
        po.beauty_alpha = float4(bg, fp.opts.y != 0u ? 0.0f : 1.0f);
        po.albedo_rough = float4(1.0f);
        po.normal_depth = float4(0.0f, 0.0f, 0.0f, 1e30f);
        po.meta = float4(0.0f);
        out_buf[idx] = po;
        dalb_buf[idx] = float4(0.0f);
        salb_buf[idx] = float4(0.0f);
        nrm_rgh_buf[idx] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        depth_buf[idx] = 1e30f;
        float2 sky_mv = project_prev_mv(ray_o + ray_d * 1000.0f, gid, fp);
        mv3_buf[idx] = float4(sky_mv.x, sky_mv.y, 0.0f, 0.0f);
        return;
    }

    Surface sp = resolve_surface(hit, ray_o, ray_d, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shader_ops);
    float3 wo = normalize(-ray_d);
    float3 sh_o = sp.pos + sp.geom_n * 2e-4f;
    float linear_z = max(dot(sp.pos - fp.cam_pos_near.xyz, fp.cam_fwd_far.xyz), 1e-4f);

    float3 direct_occ = float3(0.0f);
    uint sh_spp = clamp(uint(fp.aperture_scale.y + 0.5f), 1u, 16u);
    float sh_occ_sum = 0.0f;
    float sh_den = 0.0f;
    uint loop_n = (n_lights <= 16u) ? n_lights : 4u;
    for (uint ti = 0u; ti < loop_n; ++ti) {
        uint li = (n_lights <= 16u) ? ti : pick_light_cdf(lights, n_lights, rng_f32(rng));
        float weight_mul = (n_lights <= 16u) ? 1.0f : (0.25f / max(lights[li].cdf_info.x, 1e-6f));
        GpuLight l = lights[li];
        int lkind = int(l.pos_kind.w + 0.5f);
        float soft_r = light_soft_radius(l);
        uint l_taps = (soft_r > 1e-4f) ? sh_spp : 1u;
        float inv_taps = 1.0f / float(l_taps);
        float l_ign1 = fract(ign + float(ti) * 0.61803399f);
        float l_ign2 = fract(ign2 + float(ti) * 0.32471796f);

        for (uint tap = 0u; tap < l_taps; ++tap) {
            float3 wi, lrad;
            float ldist, lpdf;
            bool is_d;
            float2 u = vogel_light_uv(lkind, tap, l_taps, l_ign1, l_ign2);
            if (sample_gpu_light(l, sp.pos, u, wi, ldist, lrad, lpdf, is_d, tex_descs, tex_pixels)) {
                float ndl = dot(sp.n, wi);
                if (ndl > 1e-4f && max(max(lrad.x, lrad.y), lrad.z) * ndl > 1e-3f) {
                    float3 f = eval_bsdf_pbr(sp, wo, wi);
                    float3 contrib = f * lrad * ((ndl * weight_mul * inv_taps) / max(lpdf, 1e-5f));
                    if (env_hdr->vol_sigma.w > 1e-6f) {
                        contrib *= exp(-vol_optical_depth(sh_o, wi, min(ldist, env_hdr->vol_params.y), *env_hdr));
                    }
                    sh_den += inv_taps;
                    bool occ = hw_occluded(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o, wi, 1e-4f, ldist - 1e-4f);
                    if (!occ) {
                        direct_occ += contrib;
                    } else {
                        sh_occ_sum += inv_taps;
                    }
                }
            }
        }
    }
    float3 direct = sp.emission + direct_occ;

    float3 t_b, b_b;
    make_onb(sp.n, t_b, b_b);
    float ao_vis = 0.0f;
    for (uint a = 0u; a < 2u; ++a) {
        float r1 = clamp((float(a) + 0.5f) * 0.45f, 0.05f, 0.92f);
        float sr = sqrt(r1);
        float phi = (ign + float(a) * 0.5f) * TAU;
        float3 ad = normalize(t_b * (sr * cos(phi)) + b_b * (sr * sin(phi)) + sp.n * sqrt(max(1.0f - r1, 0.0f)));
        if (!hw_occluded(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o, ad, 1e-4f, 1.8f)) {
            ao_vis += 0.5f;
        }
    }
    float ao = mix(0.32f, 1.0f, ao_vis) * sp.baked_ao;
    float3 a_j = 2.0404f * sp.base_color - 0.3324f;
    float3 b_j = -4.7951f * sp.base_color + 0.6417f;
    float3 c_j = 2.7552f * sp.base_color + 0.6903f;
    float3 mb_ao = clamp(ao * (c_j + ao * (b_j + ao * a_j)), float3(0.25f), float3(1.0f));

    float nov = clamp(dot(sp.n, wo), 0.01f, 1.0f);
    float3 r_dir = normalize(reflect(-wo, sp.n));
    float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f) * sp.spec_w;
    float3 f0 = mix(float3(f0_d), sp.base_color, sp.metalness);
    float3 f_spec = env_brdf_approx(f0, sp.roughness, nov);
    float3 env_spec = eval_env_mip(r_dir, sp.roughness, *env_hdr, env_pix);
    float spec_ao = clamp(pow(nov + ao, exp2(-16.0f * sp.roughness - 1.0f)) - 1.0f + ao, 0.25f, 1.0f);
    float3 spec_ibl = env_spec * f_spec * spec_ao;
    float3 diff_ibl = eval_env_sh(sp.n, *env_hdr) * sp.base_color * ((1.0f - f_spec) * (1.0f - sp.metalness) * (1.0f - sp.trans_w) * INV_PI) * mb_ao;
    float3 sheen_ibl = (sp.fuzz_w > 1e-3f)
        ? eval_env_sh(sp.n, *env_hdr) * sp.fuzz_col * (sp.fuzz_w * (0.28f + 0.72f * pow(1.0f - nov, 3.0f)) * INV_PI) * mb_ao
        : float3(0.0f);
    float3 trans_ibl = float3(0.0f);
    if (sp.trans_w > 1e-3f) {
        float eta = 1.0f / max(sp.ior, 1.01f);
        float k = max(1.0f - eta * eta * (1.0f - nov * nov), 0.0f);
        float3 refr_d = normalize(ray_d * eta + sp.n * (eta * nov - sqrt(k)));
        float3 transmitted = eval_env_mip(refr_d, sp.roughness, *env_hdr, env_pix);
        trans_ibl = transmitted * sp.trans_col * (sp.trans_w * (1.0f - fresnel_schlick_s(nov, f0_d)) * (1.0f - sp.metalness));
    }

    float3 col = direct + diff_ibl + spec_ibl + sheen_ibl + trans_ibl;
    if (env_hdr->vol_sigma.w > 1e-6f) {
        float vol_jit = fract(ign + float(fp.flags_seed.w) * 0.61803399f);
        float vol_surf_tr = 1.0f;
        float3 vol_in = vol_raymarch_single_scatter(
            accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels,
            lights, n_lights, *env_hdr, ray_o, ray_d, hit.t, vol_jit, rng, vol_surf_tr
        );
        col = col * vol_surf_tr + vol_in;
    }

    po.beauty_alpha = float4(col, 1.0f);
    po.albedo_rough = float4(sp.base_color, sp.roughness);
    po.normal_depth = float4(sp.n, linear_z);
    po.meta = float4(0.0f, as_type<float>(sp.obj_id), 0.0f, sh_den > 0.0f ? (sh_occ_sum / sh_den) : 0.0f);
    out_buf[idx] = po;

    float3 diff_alb = sp.base_color * ((1.0f - sp.metalness) * (1.0f - sp.trans_w));
    dalb_buf[idx] = float4(clamp(diff_alb, 0.0f, 1.0f), 0.0f);
    salb_buf[idx] = float4(clamp(f_spec, 0.0f, 1.0f), 0.0f);
    nrm_rgh_buf[idx] = float4(sp.n, sp.roughness);
    depth_buf[idx] = linear_z;
    float3 mv3 = project_prev_mv3(sp.pos, gid, linear_z, fp);
    mv3_buf[idx] = float4(mv3, 0.0f);
}

kernel void kernel_tonemap_cas_f4(
    device const float4* src_f4 [[buffer(0)]],
    device const GpuPostParams* pp_ptr [[buffer(1)]],
    device uchar4* dst_rgba [[buffer(2)]],
    device const uint* filmic_table [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    GpuPostParams pp = *pp_ptr;
    uint dw = pp.dims.z, dh = pp.dims.w;
    if (gid.x >= dw || gid.y >= dh) return;
    float exp_s = pp.tone_opts.x;
    float sharp = pp.tone_opts.y;
    int mode = int(pp.tone_opts.w + 0.5f);
    int ix = int(gid.x), iy = int(gid.y);
    int mw = int(dw) - 1, mh = int(dh) - 1;

    float3 col = lin_to_srgb3(gpu_tonemap(src_f4[gid.y * dw + gid.x].rgb * exp_s, mode, filmic_table));
    if (sharp > 1e-3f) {
        float3 n_c = lin_to_srgb3(gpu_tonemap(src_f4[uint(max(iy - 1, 0)) * dw + gid.x].rgb * exp_s, mode, filmic_table));
        float3 s_c = lin_to_srgb3(gpu_tonemap(src_f4[uint(min(iy + 1, mh)) * dw + gid.x].rgb * exp_s, mode, filmic_table));
        float3 w_c = lin_to_srgb3(gpu_tonemap(src_f4[gid.y * dw + uint(max(ix - 1, 0))].rgb * exp_s, mode, filmic_table));
        float3 e_c = lin_to_srgb3(gpu_tonemap(src_f4[gid.y * dw + uint(min(ix + 1, mw))].rgb * exp_s, mode, filmic_table));
        float3 mn = min(col, min(min(n_c, s_c), min(w_c, e_c)));
        float3 mx = max(col, max(max(n_c, s_c), max(w_c, e_c)));
        float3 amp = clamp(min(mn, 1.0f - mx) / max(mx, float3(1e-4f)), 0.0f, 1.0f);
        float3 w_cas = sqrt(amp) * (-mix(0.125f, 0.20f, clamp(sharp, 0.0f, 1.0f)));
        col = clamp((col + (n_c + s_c + w_c + e_c) * w_cas) / max(1.0f + 4.0f * w_cas, float3(1e-4f)), 0.0f, 1.0f);
    }
    float ign = fract(52.9829189f * fract(0.06711056f * float(gid.x) + 0.00583715f * float(gid.y))) - 0.5f;
    float3 q = clamp(col * 255.0f + ign, 0.0f, 255.0f);
    dst_rgba[gid.y * dw + gid.x] = uchar4(uchar(q.x), uchar(q.y), uchar(q.z), 255u);
}
