//! Question-focused path tracing driven by Sculta face provenance (`SCULTA_provenance`).
//!
//! The fixture `fixtures/sculta_provenance.glb` was written by
//! `sculta eval --scene --provenance` from `base = box(2, 2, 0.2, z0=-0.2)` and
//! `pin = cyl(0.3, 1, z0=0)`.
use jolteon_bvh::SceneBvh;
use jolteon_cpu::env::BakedEnv;
use jolteon_cpu::loaders::load_scene_bytes;
use jolteon_cpu::path_cycles::{build_focus_mask, render_path_cycles};
use jolteon_cpu::postfx::{denoise_atrous, RenderBuffers};
use jolteon_ir::{kelvin_to_rgb, DenoiseMode, EnvPreset, FocusSpec, Light, RenderConfig, RenderEngineKind, Scene, Vec3};

const GLB: &[u8] = include_bytes!("fixtures/sculta_provenance.glb");

fn load() -> Scene {
    let mut scene = Scene::default();
    load_scene_bytes(&mut scene, GLB, "glb", "asm").expect("fixture loads");
    scene
}

fn lit_scene() -> Scene {
    let mut scene = load();
    scene.env.preset = EnvPreset::StudioSoft;
    scene.lights.push(Light::area_rect(
        "key",
        Vec3::new(2.5, -2.5, 3.0),
        Vec3::new(0.0, 0.0, 0.5),
        2.0,
        1.5,
        kelvin_to_rgb(5600.0),
        240.0,
    ));
    let b = scene.hero_bounds(false, 0);
    scene.camera.frame_aabb(b, 0.8, 32.0, 22.0, 1.0);
    scene
}

fn object<'a>(scene: &'a Scene, name: &str) -> &'a jolteon_ir::SceneObject {
    scene.objects.iter().find(|o| o.name == name).expect("object exists")
}

fn render(scene: &Scene, spp: u32) -> RenderBuffers {
    let cfg = RenderConfig {
        width: 48,
        height: 48,
        engine: RenderEngineKind::Path,
        spp,
        adaptive_threshold: 0.0,
        denoise: DenoiseMode::Off,
        ..RenderConfig::default()
    };
    let bvh = SceneBvh::build(scene, cfg.include_collision_hulls, cfg.lod_level);
    let env = BakedEnv::build(&scene.env);
    render_path_cycles(scene, &bvh, &env, &cfg)
}

fn bits(v: Vec3) -> [u32; 3] {
    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
}

#[test]
fn loader_reads_one_record_per_triangle() {
    let scene = load();
    for name in ["base", "pin"] {
        let mesh = &scene.meshes[object(&scene, name).mesh_idx];
        assert!(!mesh.provenance.is_empty(), "{name} has records");
        assert_eq!(mesh.tri_provenance.len(), mesh.indices.len(), "{name}: one id per triangle");
        assert!(mesh.tri_provenance.iter().all(|&r| (r as usize) < mesh.provenance.len()));
    }
    let pin = &scene.meshes[object(&scene, "pin").mesh_idx];
    let tops = pin.provenance.iter().filter(|r| r.tags.iter().any(|t| t == "top")).count();
    assert_eq!(tops, 1, "the cylinder has one top cap face");
}

#[test]
fn focus_filters_combine_parts_tags_and_lineage() {
    let scene = load();
    let bvh = SceneBvh::build(&scene, false, 0);
    let count = |spec: FocusSpec| build_focus_mask(&scene, &bvh, &spec).iter().filter(|&&m| m).count();
    let pin = &scene.meshes[object(&scene, "pin").mesh_idx];
    let base = &scene.meshes[object(&scene, "base").mesh_idx];
    let tagged = |m: &jolteon_ir::Mesh, tag: &str| {
        m.tri_provenance.iter().filter(|&&r| m.provenance[r as usize].tags.iter().any(|t| t == tag)).count()
    };

    assert_eq!(count(FocusSpec { parts: vec!["pin".into()], ..Default::default() }), pin.indices.len());
    assert_eq!(
        count(FocusSpec { parts: vec!["pin".into()], tags: vec!["top".into()], ..Default::default() }),
        tagged(pin, "top")
    );
    assert_eq!(
        count(FocusSpec { tags: vec!["top".into()], ..Default::default() }),
        tagged(pin, "top") + tagged(base, "top"),
        "tags without parts select across parts"
    );
    let top_lineage = pin.provenance.iter().find(|r| r.tags.iter().any(|t| t == "top")).expect("top").lineage;
    assert_eq!(
        count(FocusSpec { parts: vec!["pin".into()], lineages: vec![top_lineage], ..Default::default() }),
        tagged(pin, "top")
    );
    assert_eq!(count(FocusSpec { parts: vec!["missing".into()], ..Default::default() }), 0);
}

/// Sobol scrambling depends on the total `spp`, so the context pixels are the first `context_spp`
/// samples of the `spp` sequence. A focus that selects nothing renders exactly those.
fn context_only(scene: &Scene, spp: u32) -> RenderBuffers {
    let mut s = scene.clone();
    s.focus = Some(FocusSpec { parts: vec!["missing".into()], context_spp: 4, ..Default::default() });
    render(&s, spp)
}

#[test]
fn focused_render_matches_uniform_renders_bit_for_bit() {
    let mut scene = lit_scene();
    let full = render(&scene, 16);
    let context = context_only(&scene, 16);
    assert!(full.focus.is_none());

    scene.focus = Some(FocusSpec { parts: vec!["pin".into()], context_spp: 4, dilate: 1, ..Default::default() });
    let focused = render(&scene, 16);
    let report = focused.focus.expect("focused render reports its budget");
    assert!(report.focus_pixels > 0 && report.focus_pixels < report.total_pixels);
    assert!(report.samples < report.uniform_samples);

    let pin_id = object(&scene, "pin").id;
    let mut from_full = 0;
    for i in 0..focused.beauty.len() {
        let got = bits(focused.beauty[i]);
        let is_full = got == bits(full.beauty[i]);
        let is_context = got == bits(context.beauty[i]);
        assert!(is_full || is_context, "pixel {i} matches neither uniform render");
        if focused.obj_id[i] == pin_id {
            assert!(is_full, "pixel {i} shows the pin but did not get the full budget");
        }
        if is_full && !is_context {
            from_full += 1;
        }
    }
    assert!(from_full > 0 && from_full <= report.focus_pixels as usize);
    // The surface AOVs come from sample 0, which both renders share.
    assert_eq!(focused.obj_id, full.obj_id);
    assert_eq!(focused.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>(), full.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>());
}

#[test]
fn focus_that_selects_nothing_takes_only_the_context_budget() {
    let scene = lit_scene();
    let focused = context_only(&scene, 16);
    let report = focused.focus.expect("report");
    assert_eq!((report.focus_tris, report.touched_pixels, report.focus_pixels), (0, 0, 0));
    assert_eq!(report.samples, report.total_pixels as u64 * 4);
    assert_eq!(report.uniform_samples, report.total_pixels as u64 * 16);
}

#[test]
fn context_budget_at_or_above_spp_is_a_plain_render() {
    let mut scene = lit_scene();
    let plain = render(&scene, 8);
    scene.focus = Some(FocusSpec { parts: vec!["pin".into()], context_spp: 8, ..Default::default() });
    let same = render(&scene, 8);
    assert!(same.focus.is_none());
    assert!(same.beauty.iter().zip(&plain.beauty).all(|(a, b)| bits(*a) == bits(*b)));
}

#[test]
fn denoiser_keeps_context_noise_out_of_focus_pixels() {
    let mut scene = lit_scene();
    scene.focus = Some(FocusSpec { parts: vec!["pin".into()], context_spp: 4, ..Default::default() });
    let focused = render(&scene, 16);
    assert_eq!(focused.focus_mask.len(), focused.beauty.len());

    let mut clean = focused.clone();
    let mut corrupted = focused.clone();
    for (i, &m) in focused.focus_mask.iter().enumerate() {
        if m == 0 {
            corrupted.beauty[i] = Vec3::splat(50.0 * ((i % 7) as f32));
            corrupted.variance[i] = 10.0;
        }
    }
    denoise_atrous(&mut clean, DenoiseMode::Atrous5x5);
    denoise_atrous(&mut corrupted, DenoiseMode::Atrous5x5);
    let mut focus_px = 0;
    for (i, &m) in focused.focus_mask.iter().enumerate() {
        if m != 0 {
            focus_px += 1;
            assert_eq!(bits(clean.beauty[i]), bits(corrupted.beauty[i]), "context noise reached focus pixel {i}");
        }
    }
    assert!(focus_px > 0);
    assert_eq!(clean.focus_mask, focused.focus_mask, "the mask survives denoising");
}
