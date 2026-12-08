//! Exercise the installed Blender exporter and the user-facing .blend render command.
use jolteon_cpu::{blender_bridge, loaders::load_scene_path};
use jolteon_ir::Scene;
use std::{fs, path::Path, process::Command};

struct TempDir(std::path::PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn saved_blender_scene_keeps_materials_procedurals_and_camera_optics() {
    if !blender_bridge::available() {
        assert!(
            std::env::var_os("JOLTEON_REQUIRE_BLENDER").is_none(),
            "Blender required for this test"
        );
        return;
    }
    let work =
        TempDir(std::env::temp_dir().join(format!("jolteon-blender-test-{}", std::process::id())));
    fs::create_dir(&work.0).unwrap();
    let blend = work.0.canonicalize().unwrap().join("materials.blend");
    let blender = std::env::var_os("BLENDER_BIN").unwrap_or_else(|| {
        let mac = Path::new("/Applications/Blender.app/Contents/MacOS/Blender");
        if mac.exists() {
            mac.as_os_str().into()
        } else {
            "blender".into()
        }
    });
    let generated = Command::new(blender)
        .args([
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python-expr",
            include_str!("blender_fixture.py"),
            "--",
        ])
        .arg(&blend)
        .output()
        .unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let source = fs::read(&blend).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_jolteon"))
        .current_dir(&work.0)
        .args([
            "render",
            "materials.blend",
            "--backend",
            "cpu",
            "--mode",
            "pt",
            "--res",
            "64x64",
            "--spp",
            "8",
            "--no-strict",
            "--out",
            "scene.png",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(work.0.join("scene.png").is_file());
    assert_eq!(
        fs::read(&blend).unwrap(),
        source,
        "export changed the blend file"
    );
    let glb = fs::read_dir(work.0.join(".jolteon_cache"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|ext| ext == "glb"))
        .unwrap();
    let mut scene = Scene::default();
    load_scene_path(&mut scene, &glb, "evaluated").unwrap();
    assert!(scene.camera_from_asset);
    assert_eq!(scene.camera.focal_length_mm, 45.0);
    assert_eq!(scene.camera.aperture_blades, 3);
    assert!((scene.camera.aperture_rotation - 0.25).abs() < 1e-5);
    assert!((scene.camera.aperture_ratio - 1.5).abs() < 1e-5);
    assert!((scene.camera.f_stop - 1.4).abs() < 1e-5);
    assert!((scene.camera.focus_distance - (25.0f32 + 0.8 * 0.8).sqrt()).abs() < 1e-3);
    let mesh_of = |name| {
        let object = scene.objects.iter().find(|obj| obj.name == name).unwrap();
        &scene.meshes[object.mesh_idx as usize]
    };
    let material_of = |name| {
        let mesh = mesh_of(name);
        &scene.materials[mesh.tri_materials[0] as usize]
    };
    assert_eq!(scene.view_transform, Some(jolteon_ir::ToneMapper::Filmic));
    let sampling = scene.cycles_sampling.unwrap();
    assert_eq!(sampling.max_bounces, 0);
    assert_eq!(sampling.direct_clamp, 4.0);
    let slat = scene.objects.iter().find(|o| o.name == "Posed slat").unwrap();
    assert!(!slat.casts_shadow);
    let mesh = mesh_of("Posed slat");
    let center_x = mesh.positions.iter().map(|&v| slat.transform.transform_point(v).x).sum::<f32>()
        / mesh.positions.len() as f32;
    assert!((center_x - 0.75).abs() < 1e-4, "posed center {center_x}");
    let lamp = scene.lights.iter().find(|l| l.name == "Warm lamp").unwrap();
    assert_eq!(lamp.power, 21.0);
    assert_eq!(lamp.falloff_smooth, 0.5);
    assert!(lamp.color.x > 1.1 && lamp.color.z < 0.8);
    assert!(matches!(lamp.kind, jolteon_ir::LightKind::Point { radius } if radius == 0.125));
    let floor = &material_of("Floor").pbr;
    assert_ne!(floor.flags & jolteon_ir::LOBE_ASHIKHMIN_VELVET, 0);
    assert_ne!(floor.flags & jolteon_ir::LOBE_GLOSSY_TINT, 0);
    assert!((floor.fuzz_weight - 0.25).abs() < 1e-5);
    assert!((floor.base_color[0] - 0.15).abs() < 1e-5);
    let panel = scene.lights.iter().find(|light| light.name == "Directional panel").unwrap();
    assert!(panel.visible_camera);
    assert!(panel.dir.z < -0.99);
    let radiance = |x| panel.emitted_radiance(jolteon_ir::Vec3::new(x, 0.0, -0.6), &scene.textures);
    assert!(radiance(0.8).x > 1.5);
    assert!(radiance(-0.8).x < 0.05);
    let glass = material_of("Dispersive glass");
    assert_eq!(glass.pbr.transmission_dispersion, 0.5);
    assert_eq!(glass.pbr.transmission_weight, 1.0);
    let paint = material_of("Layered paint");
    let mesh = mesh_of("Layered paint");
    let [a, b, c] = mesh.indices[mesh.indices.len() / 2].map(|i| mesh.uvs[i as usize]);
    let roughness_map = paint.textures.metallic_roughness.map_or(1.0, |id| {
        scene.textures[id as usize]
            .sample_nearest((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0)
            .y
    });
    let roughness = paint.pbr.specular_roughness * roughness_map;
    assert!((roughness - 0.3).abs() < 0.01, "paint roughness {roughness}");
    assert_eq!(paint.pbr.base_metalness, 1.0);
    let ceramic = material_of("Noise ceramic");
    assert!(ceramic.textures.normal.is_some());
    assert!(!ceramic.svm.is_empty());
    for id in [
        ceramic.textures.base_color,
        ceramic.textures.metallic_roughness,
    ] {
        let image = &scene.textures[id.unwrap() as usize];
        assert_eq!(image.width, 512);
        let (min, max) = image
            .rgba8
            .chunks_exact(4)
            .map(|p| p[1])
            .fold((255u8, 0u8), |(lo, hi), v| (lo.min(v), hi.max(v)));
        assert!(
            max.saturating_sub(min) > 32,
            "expected a spatially varying bake"
        );
    }
}

#[test]
fn saved_blender_world_hdri_auto_imports_external_and_packed() {
    if !blender_bridge::available() {
        assert!(
            std::env::var_os("JOLTEON_REQUIRE_BLENDER").is_none(),
            "Blender required for this test"
        );
        return;
    }
    let work = TempDir(
        std::env::temp_dir().join(format!("jolteon-blender-hdri-test-{}", std::process::id())),
    );
    fs::create_dir(&work.0).unwrap();
    let work_dir = work.0.canonicalize().unwrap();
    let exr_path = work_dir.join("studio_hdri.exr");
    let ext_blend = work_dir.join("external_world.blend");
    let packed_blend = work_dir.join("packed_world.blend");

    let blender = std::env::var_os("BLENDER_BIN").unwrap_or_else(|| {
        let mac = Path::new("/Applications/Blender.app/Contents/MacOS/Blender");
        if mac.exists() {
            mac.as_os_str().into()
        } else {
            "blender".into()
        }
    });

    // Generate an equirectangular EXR with a bright warm hotspot at center (u=0.5, v=0.5)
    // and two .blend files: one referencing the external EXR (with Mapping Z=90 deg and
    // Light Path camera-ray dimming) and one with the EXR packed directly inside the .blend.
    let fixture_py = r#"
import math, sys, bpy
exr_path, ext_blend, packed_blend = sys.argv[-3], sys.argv[-2], sys.argv[-1]
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

w, h = 64, 32
img = bpy.data.images.new("StudioHDRI", width=w, height=h, alpha=False, float_buffer=True)
pix = [0.0] * (w * h * 4)
for y in range(h):
    for x in range(w):
        i = (y * w + x) * 4
        dx = x - (w // 2)
        dy = y - (h // 2)
        if dx * dx + dy * dy <= 9:
            pix[i:i+4] = [10.0, 6.0, 2.0, 1.0]
        else:
            pix[i:i+4] = [0.05, 0.08, 0.12, 1.0]
img.pixels.foreach_set(pix)
scene = bpy.context.scene
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "16"
scene.render.image_settings.exr_codec = "ZIP"
scene.view_settings.view_transform = "Raw"
scene.view_settings.look = "None"
img.save_render(exr_path, scene=scene)
bpy.data.images.remove(img)

bpy.ops.mesh.primitive_uv_sphere_add(radius=0.8, location=(0, 0, 0.8))
bpy.ops.object.camera_add(location=(0, -4, 1.2))
scene.camera = bpy.context.object

world = bpy.data.worlds.new("HDRIWorld")
scene.world = world
world.use_nodes = True
tree = world.node_tree
tree.nodes.clear()
out = tree.nodes.new("ShaderNodeOutputWorld")
mix = tree.nodes.new("ShaderNodeMixShader")
lp = tree.nodes.new("ShaderNodeLightPath")
bg_light = tree.nodes.new("ShaderNodeBackground")
bg_light.inputs["Strength"].default_value = 2.0
bg_cam = tree.nodes.new("ShaderNodeBackground")
bg_cam.inputs["Strength"].default_value = 0.5
env = tree.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(exr_path)
mapping = tree.nodes.new("ShaderNodeMapping")
mapping.vector_type = "POINT"
mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(90.0))
tc = tree.nodes.new("ShaderNodeTexCoord")

tree.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])
tree.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
tree.links.new(env.outputs["Color"], bg_light.inputs["Color"])
tree.links.new(env.outputs["Color"], bg_cam.inputs["Color"])
tree.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
tree.links.new(bg_light.outputs[0], mix.inputs[1])
tree.links.new(bg_cam.outputs[0], mix.inputs[2])
tree.links.new(mix.outputs[0], out.inputs["Surface"])

vol = tree.nodes.new("ShaderNodeVolumeScatter")
vol.inputs["Color"].default_value = (0.75, 0.85, 0.95, 1.0)
vol.inputs["Density"].default_value = 0.05
vol.inputs["Anisotropy"].default_value = 0.7
tree.links.new(vol.outputs[0], out.inputs["Volume"])

bpy.ops.wm.save_as_mainfile(filepath=ext_blend)
env.image.pack()
bpy.ops.wm.save_as_mainfile(filepath=packed_blend)
"#;

    let generated = Command::new(&blender)
        .args([
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python-expr",
            fixture_py,
            "--",
        ])
        .arg(&exr_path)
        .arg(&ext_blend)
        .arg(&packed_blend)
        .output()
        .unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );

    // 1. Render external_world.blend via CLI (must auto-import HDRI without --env)
    let out_ext = Command::new(env!("CARGO_BIN_EXE_jolteon"))
        .current_dir(&work_dir)
        .args([
            "render",
            "external_world.blend",
            "--backend",
            "cpu",
            "--mode",
            "rt",
            "--res",
            "64x64",
            "--no-strict",
            "--out",
            "ext.png",
        ])
        .output()
        .unwrap();
    assert!(
        out_ext.status.success(),
        "{}",
        String::from_utf8_lossy(&out_ext.stderr)
    );
    assert!(work_dir.join("ext.png").is_file());

    let cache_dir = work_dir.join(".jolteon_cache");
    let ext_glb = fs::read_dir(&cache_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "glb"))
        .unwrap();
    let ext_deps = ext_glb.with_extension("deps");
    let deps_text = fs::read_to_string(&ext_deps).unwrap();
    assert!(
        deps_text.contains("studio_hdri.exr"),
        "expected external HDRI path in .deps cache manifest, got:\n{deps_text}"
    );

    let mut scene = Scene::default();
    load_scene_path(&mut scene, &ext_glb, "ext").unwrap();
    assert!(
        matches!(scene.env.preset, jolteon_ir::EnvPreset::Hdri(_)),
        "expected EnvPreset::Hdri from external .blend world, got {:?}",
        scene.env.preset
    );
    assert!(
        (scene.env.exposure_ev - 1.0).abs() < 1e-4,
        "expected exposure_ev=1.0 (strength=2.0), got {}",
        scene.env.exposure_ev
    );
    assert!(
        (scene.env.rotation_deg - 90.0).abs() < 1e-3,
        "expected rotation_deg=90.0, got {}",
        scene.env.rotation_deg
    );
    assert!(
        (scene.env.bg_exposure_ev - (-2.0)).abs() < 1e-4,
        "expected bg_exposure_ev=-2.0 (cam_strength=0.5 / light_strength=2.0), got {}",
        scene.env.bg_exposure_ev
    );
    assert!(
        (scene.volume.density - 0.05).abs() < 1e-4,
        "expected world volume density=0.05, got {}",
        scene.volume.density
    );
    assert!(
        (scene.volume.anisotropy - 0.7).abs() < 1e-4,
        "expected world volume anisotropy=0.7, got {}",
        scene.volume.anisotropy
    );
    assert!(
        (scene.volume.color.x - 0.75).abs() < 1e-3 && (scene.volume.color.z - 0.95).abs() < 1e-3,
        "expected world volume color (0.75,0.85,0.95), got {:?}",
        scene.volume.color
    );
    let baked = jolteon_cpu::env::BakedEnv::build(&scene.env);
    // Hotspot at u_blender=0.5 (+X) with Mapping POINT rot_z=+90 deg aligns with dir=(0, -1, 0):
    // R_z(+90 deg) * (0, -1, 0) = (+1, 0, 0).
    let hot = baked.eval_dir(jolteon_ir::Vec3::new(0.0, -1.0, 0.0));
    let cold = baked.eval_dir(jolteon_ir::Vec3::new(1.0, 0.0, 0.0));
    assert!(
        hot.x > 12.0 && cold.x < 1.0,
        "expected directional hotspot at (0,-1,0) ({hot:?}) >> cold at (1,0,0) ({cold:?})"
    );
    let bg_hot = baked.eval_background(jolteon_ir::Vec3::new(0.0, -1.0, 0.0));
    assert!(
        (bg_hot.x / hot.x - 0.25).abs() < 0.05,
        "expected camera backdrop dimmed to 0.25x lighting ({bg_hot:?} vs {hot:?})"
    );

    // 2. Delete external EXR and render packed_world.blend (must extract sidecar from packed bytes)
    fs::remove_file(&exr_path).unwrap();
    let out_packed = Command::new(env!("CARGO_BIN_EXE_jolteon"))
        .current_dir(&work_dir)
        .args([
            "render",
            "packed_world.blend",
            "--backend",
            "cpu",
            "--mode",
            "rt",
            "--res",
            "64x64",
            "--no-strict",
            "--out",
            "packed.png",
        ])
        .output()
        .unwrap();
    assert!(
        out_packed.status.success(),
        "{}",
        String::from_utf8_lossy(&out_packed.stderr)
    );
    assert!(work_dir.join("packed.png").is_file());

    let packed_glb = fs::read_dir(&cache_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "glb") && p != &ext_glb)
        .unwrap();
    let packed_sidecar = packed_glb.with_extension("world.exr");
    assert!(
        packed_sidecar.is_file(),
        "expected cached packed world sidecar at {}",
        packed_sidecar.display()
    );
    let mut packed_scene = Scene::default();
    load_scene_path(&mut packed_scene, &packed_glb, "packed").unwrap();
    assert!(matches!(packed_scene.env.preset, jolteon_ir::EnvPreset::Hdri(_)));
    let baked_packed = jolteon_cpu::env::BakedEnv::build(&packed_scene.env);
    let packed_hot = baked_packed.eval_dir(jolteon_ir::Vec3::new(0.0, -1.0, 0.0));
    assert!(
        packed_hot.x > 12.0,
        "expected packed HDRI hotspot ({packed_hot:?}) > 12.0"
    );
}
