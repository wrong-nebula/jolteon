// Resident decoded Radiant patch coefficients, before temporal filtering and display mapping.
inline float3 radiant_bounce(Surface sp, uint2 range, device const float4* patches) {
    if (range.y == 0 || any(sp.emission > 0.0f) || sp.trans_w > .05f || sp.metalness > .5f ||
        (sp.roughness < .08f && sp.spec_w > 0.f && all(sp.base_color < .01f))) return 0.f;
    float3 sum = 0.f;
    float weight = 0.f, root_y = 0.f, facing = 0.f;
    for (uint i = 0; i < range.y; ++i) {
        device const float4* p = patches + 8 * (range.x + i);
        float3 d = (sp.pos - p[0].xyz) * p[1].w;
        float3 local = float3(dot(p[2].xyz, sp.n), dot(p[3].xyz, sp.n), dot(p[1].xyz, sp.n));
        float ndot = saturate(local.z);
        float plane = dot(d, p[1].xyz);
        float spatial = exp(-(dot(d, d) * p[0].w + plane * plane / .14f));
        float w = spatial * (ndot * ndot * sqrt(ndot) + .025f * smoothstep(.02f,.35f,ndot)) + 1e-7f;
        float3 proj = p[5].xyz * local.x + p[6].xyz * local.y + p[7].xyz * local.z;
        float3 irr = max(p[4].xyz * (2.f-ndot) + (proj-p[7].xyz)*1.5f, 0.f);
        sum += w * irr;
        root_y += w * sqrt(sqrt(dot(irr, float3(.2126f,.7152f,.0722f))));
        facing += w * ndot;
        weight += w;
    }
    float inv = 1.f / max(weight, 1e-6f);
    float3 mean = sum * inv;
    float root = root_y * inv;
    float gain = min((root*root)*(root*root) / max(dot(mean,float3(.2126f,.7152f,.0722f)), 1e-8f), 1.f);
    return sp.base_color * mean * mix(1.f,gain,smoothstep(.7f,.95f,facing*inv)) * (1.f-sp.metalness)*(1.f-sp.trans_w);
}
