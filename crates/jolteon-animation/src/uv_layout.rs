use crate::model::*;
use glam::{Vec2, Vec3};
use jolteon_cpu::encode::encode_png_rgba;
fn raster(uv: [Vec2; 3], res: usize, mut visit: impl FnMut(usize, Vec3)) {
    let [a, b, c] = uv.map(|p| p * res as f32);
    let det = (b - a).perp_dot(c - a);
    if det.abs() < 1e-10 {
        return;
    }
    let lo = a
        .min(b)
        .min(c)
        .floor()
        .clamp(Vec2::ZERO, Vec2::splat(res as f32));
    let hi = a
        .max(b)
        .max(c)
        .ceil()
        .clamp(Vec2::ZERO, Vec2::splat(res as f32));
    for y in lo.y as usize..hi.y as usize {
        for x in lo.x as usize..hi.x as usize {
            let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a;
            let u = d.perp_dot(c - a) / det;
            let v = (b - a).perp_dot(d) / det;
            let w = 1. - u - v;
            if w >= -1e-6 && u >= -1e-6 && v >= -1e-6 {
                visit(y * res + x, Vec3::new(w, u, v))
            }
        }
    }
}
pub fn layout(mesh: &Mesh, ch: usize, res: usize) -> Result<Vec<u8>> {
    dimensions(ch, mesh, res)?;
    let mut px = vec![24; res * res * 4];
    for p in px.as_chunks_mut::<4>().0 {
        p[3] = 255
    }
    for (idx, f) in mesh.faces.values().enumerate() {
        let color = [75 + (idx % 125) as u8, 160, 210, 255];
        for t in f.triangles(&mesh.positions)? {
            raster(t.map(|i| f.uv[ch][i]), res, |i, w| {
                px[4 * i..4 * i + 4].copy_from_slice(if w.min_element() < 0.025 {
                    &[250, 250, 250, 255]
                } else {
                    &color
                })
            })
        }
    }
    Ok(encode_png_rgba(res as u32, res as u32, &px))
}
fn dimensions(ch: usize, m: &Mesh, res: usize) -> Result<()> {
    if ch >= m.channels() || !(1..=4096).contains(&res) {
        Err("invalid channel or resolution (1..4096)".into())
    } else {
        Ok(())
    }
}

pub fn checker(
    asset: &Asset,
    name: &str,
    channel: usize,
    dir: &crate::ResourceDir,
    warnings: &mut Vec<serde_json::Value>,
) -> Result<Vec<u8>> {
    use base64::{engine::general_purpose::STANDARD, Engine};
    use jolteon_ir::{Light, RenderConfig, Scene, Vec3};
    let mut mesh = crate::mesh(asset, name)?.clone();
    if channel >= mesh.channels() {
        return Err("unknown checker channel".into());
    }
    for face in mesh.faces.values_mut() {
        face.uv = vec![face.uv[channel].clone()];
        face.material = 0;
    }
    let mut preview = asset.clone();
    preview.meshes = vec![mesh];
    let mut mat = preview.materials.first().cloned().ok_or("no material")?;
    mat.color = [1.; 4];
    mat.two_sided = true;
    mat.textures.clear();
    mat.textures.insert(
        "color".into(),
        Binding {
            path: "checker".into(),
            channel: 0,
        },
    );
    preview.materials = vec![mat];
    let pixels: Vec<u8> = (0..64)
        .flat_map(|i| {
            if (i / 8 + i % 8) % 2 == 0 {
                [240, 240, 240, 255]
            } else {
                [40, 70, 100, 255]
            }
        })
        .collect();
    preview.images.insert(
        "checker".into(),
        STANDARD.encode(encode_png_rgba(8, 8, &pixels)),
    );
    let mut scene = Scene::default();
    let glb = crate::glb::export(&preview, dir, warnings)?;
    jolteon_cpu::loaders::load_glb(&mut scene, &glb, "checker")?;
    scene.lights.push(Light::sun(
        "Key",
        Vec3::new(-0.4, -0.6, 1.),
        Vec3::ONE,
        4.,
        5.,
    ));
    scene
        .camera
        .frame_aabb(scene.hero_bounds(false, 0), 0.85, 20., 15., 1.);
    let cfg = RenderConfig {
        width: 256,
        height: 256,
        ..Default::default()
    };
    Ok(encode_png_rgba(
        256,
        256,
        &jolteon_cpu::render_scene(&scene, &cfg).rgba8,
    ))
}
