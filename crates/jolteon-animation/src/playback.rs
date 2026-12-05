//! Render a timed APNG preview with a fixed camera and atomic file publication.
use crate::files::ResourceDir;
use crate::{animation, glb, model::*, posed};
use jolteon_ir::{Light, RenderConfig, Scene, Vec3};
use serde_json::Value;
use std::io::Write;

pub fn frame_count(duration: f32, fps: u16) -> Result<u32> {
    if fps == 0 {
        return Err("frame rate must be positive".into());
    }
    let n = (f64::from(duration) * f64::from(fps)).ceil();
    if !n.is_finite() || n > 1_000_000. {
        return Err("clip exceeds one million frames at this rate".into());
    }
    let n = n as u32;
    // A non-integral f32 endpoint can round to the same time as the last grid tick.
    Ok(if n > 1 && (n - 1) as f32 / f32::from(fps) >= duration {
        n - 1
    } else {
        n.max(1)
    })
}
#[derive(Clone, Copy)]
pub struct Preview {
    pub fps: u16,
    azimuth: f32,
    elevation: f32,
    pub size: u32,
}

impl Preview {
    pub fn new(fps: u16, view: &str, size: u32) -> Result<Self> {
        let (azimuth, elevation) = match view {
            "three-quarter" => (35., 12.),
            "front" => (0., 0.),
            "side" => (90., 0.),
            _ => return Err(format!("unknown playback view '{view}'")),
        };
        if !(16..=2048).contains(&size) {
            return Err("playback image size must be between 16 and 2048 pixels".into());
        }
        Ok(Self {
            fps,
            azimuth,
            elevation,
            size,
        })
    }
}
pub fn render(
    a: &Asset,
    mesh: &str,
    clip: &str,
    preview: Preview,
    dir: &ResourceDir,
    file: impl Write,
    warnings: &mut Vec<Value>,
) -> Result<u32> {
    let fps = preview.fps;
    let duration = animation::duration(a.clips.get(clip).ok_or("unknown clip")?);
    let intervals = frame_count(duration, fps)?;
    let looping = a.looping.contains(clip);
    let count = intervals + u32::from(!looping && duration > 0.);
    let time_at = |frame: u32| (frame as f32 / f32::from(fps)).min(duration);
    let mut bounds = jolteon_ir::Aabb::EMPTY;
    for frame in 0..count {
        grow_bounds(a, mesh, clip, time_at(frame), true, &mut bounds)?;
    }
    let mut enc = png::Encoder::new(file, preview.size, preview.size);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_animated(count, if looping { 0 } else { 1 })
        .map_err(|e| e.to_string())?;
    enc.set_frame_delay(1, fps).map_err(|e| e.to_string())?;
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    let renderer = FrameRenderer {
        asset: a,
        mesh,
        preview,
        bounds,
        dir,
    };
    for frame in 0..count {
        let time = time_at(frame);
        let pixels = renderer.frame(clip, time, true, warnings)?;
        if frame + 1 == intervals && duration > 0. {
            // APNG delays are rational seconds. The final interval may be shorter.
            let fraction = (duration - time) * f32::from(fps);
            if (fraction - 1.).abs() > 1e-5 {
                let ticks = ((duration - time) * 65535.).round().clamp(1., 65535.) as u16;
                writer
                    .set_frame_delay(ticks, 65535)
                    .map_err(|e| e.to_string())?;
            }
        } else {
            writer.set_frame_delay(1, fps).map_err(|e| e.to_string())?
        }
        writer
            .write_image_data(&pixels)
            .map_err(|e| e.to_string())?;
    }
    writer.finish().map_err(|e| e.to_string())?;
    Ok(count)
}

pub fn grow_bounds(
    a: &Asset,
    mesh: &str,
    clip: &str,
    time: f32,
    wrap: bool,
    bounds: &mut jolteon_ir::Aabb,
) -> Result<()> {
    let source = crate::mesh(a, mesh)?;
    let mats = crate::skin_matrices(a, source, clip, time, wrap)?;
    for (&p, w) in source.positions.iter().zip(&source.weights) {
        let p = crate::skinned_position(p, w, &mats) - a.pivot;
        bounds.grow_point(Vec3::new(p.x, -p.z, p.y));
    }
    Ok(())
}
pub struct FrameRenderer<'a> {
    pub asset: &'a Asset,
    pub mesh: &'a str,
    pub preview: Preview,
    pub bounds: jolteon_ir::Aabb,
    pub dir: &'a ResourceDir,
}
impl FrameRenderer<'_> {
    pub fn frame(
        &self,
        clip: &str,
        time: f32,
        wrap: bool,
        warnings: &mut Vec<Value>,
    ) -> Result<Vec<u8>> {
        let Self {
            asset: a,
            mesh,
            preview,
            bounds,
            dir,
        } = self;
        let cfg = RenderConfig {
            width: preview.size,
            height: preview.size,
            auto_exposure: false,
            ..Default::default()
        };

        let pose = posed(a, mesh, clip, time, wrap)?;
        let mut frame_warnings = Vec::new();
        let bytes = glb::export(&pose, dir, &mut frame_warnings)?;
        for w in frame_warnings {
            if !warnings.contains(&w) {
                warnings.push(w)
            }
        }
        let mut scene = Scene::default();
        jolteon_cpu::loaders::load_glb(&mut scene, &bytes, "asset")?;
        scene.lights.push(Light::sun(
            "Key",
            Vec3::new(-0.4, -0.6, 1.),
            Vec3::ONE,
            4.,
            5.,
        ));
        scene.lights.push(Light::sun(
            "Fill",
            Vec3::new(0.6, 0.5, 0.4),
            Vec3::ONE,
            1.5,
            10.,
        ));
        scene
            .camera
            .frame_aabb(*bounds, 0.84, preview.azimuth, preview.elevation, 1.);
        Ok(jolteon_cpu::render_scene(&scene, &cfg).rgba8)
    }
}
