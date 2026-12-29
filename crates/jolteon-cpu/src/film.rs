//! Animation recorded from Blender: one exported geometry plus the state of every frame.
use crate::loaders::{apply_world_extras, basis_det, light_from_extras, parse_json, JVal};
use jolteon_ir::{Camera, CameraProjection, Light, Mat4, Scene, SvmOp, Vec3};
use std::collections::HashMap;
use std::path::Path;

struct Frame {
    time: f32,
    out: Option<String>,
    camera: Camera,
    /// World matrix per film object; `None` while it is hidden.
    objects: Vec<Option<Mat4>>,
    lights: Vec<Light>,
    programs: Vec<usize>,
    world: usize,
}

pub struct Film {
    frames: Vec<Frame>,
    objects: Vec<usize>,
    /// Scene materials and their compiled states.
    programs: Vec<(Vec<usize>, Vec<Vec<SvmOp>>)>,
    worlds: Vec<JVal>,
    world: usize,
    pub resolution: (u32, u32),
    /// Exposure time in frames when the source scene has motion blur enabled.
    pub shutter: f32,
    /// Keeps the exported sky maps on disk while frames still need them.
    pub(crate) _files: Option<crate::blender_bridge::Job>,
}

/// Which recorded neighbour a value follows inside the shutter interval, and how far.
/// `other` and the negative amount continue the motion from the opposite side.
#[derive(Clone, Copy)]
struct Step<'a> {
    ahead: Option<&'a Frame>,
    behind: Option<&'a Frame>,
    ahead_amount: f32,
    behind_amount: f32,
}

impl<'a> Step<'a> {
    /// Interpolate toward `ahead`; continue the motion from `behind` when the way ahead is a jump.
    fn choose<T>(&self, now: &T, get: impl Fn(&'a Frame) -> Option<&'a T>, distance: impl Fn(&T, &T) -> f32, slack: f32) -> Option<(&'a T, f32)>
    where
        T: 'a,
    {
        let ahead = self.ahead.and_then(&get);
        let behind = self.behind.and_then(&get);
        let jump = match (ahead, behind) {
            (Some(a), Some(b)) => distance(now, a) > 8.0 * distance(now, b) + slack,
            (Some(a), None) => distance(now, a) > 2.0 * slack,
            _ => true,
        };
        match (ahead, behind) {
            (Some(a), _) if !jump => Some((a, self.ahead_amount)),
            // The motion behind may itself have been the jump.
            (a, Some(b)) if a.map_or(true, |a| distance(now, b) <= distance(now, a)) && distance(now, b) <= 2.0 * slack => {
                Some((b, self.behind_amount))
            }
            _ => None,
        }
    }
}

fn camera_distance(a: &Camera, b: &Camera) -> f32 {
    let direction = |c: &Camera| (c.target - c.pos).normalize();
    (a.pos - b.pos).len() + (direction(a) - direction(b)).len() * a.focus_distance.max(1.0)
}

fn origin(m: &Mat4) -> Vec3 {
    Vec3::new(m.cols[3][0], m.cols[3][1], m.cols[3][2])
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn mix3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + (b - a) * t
}

fn mix_camera(a: &Camera, b: &Camera, t: f32) -> Camera {
    let direction = |c: &Camera| (c.target - c.pos).normalize();
    let mut camera = *a;
    camera.pos = mix3(a.pos, b.pos, t);
    camera.target = camera.pos + mix3(direction(a), direction(b), t).normalize();
    camera.up = mix3(a.up, b.up, t).normalize();
    camera.fov_y_deg = mix(a.fov_y_deg, b.fov_y_deg, t);
    camera.focal_length_mm = mix(a.focal_length_mm, b.focal_length_mm, t);
    camera.focus_distance = mix(a.focus_distance, b.focus_distance, t);
    camera.f_stop = mix(a.f_stop, b.f_stop, t).max(0.0);
    camera.shift_x = mix(a.shift_x, b.shift_x, t);
    camera.shift_y = mix(a.shift_y, b.shift_y, t);
    camera
}

impl Film {
    /// Read `frames.json` for a scene whose geometry is already loaded.
    pub fn load(path: &Path, scene: &Scene, scene_objects: &[usize]) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root = parse_json(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let list = |key: &str| root.get(key).and_then(JVal::as_arr).ok_or_else(|| format!("{}: no '{key}'", path.display()));
        let fields = |v: Option<&'_ JVal>| match v {
            Some(JVal::Obj(fields)) => fields.clone(),
            _ => Vec::new(),
        };

        let by_name: HashMap<&str, usize> = scene_objects.iter().map(|&i| (scene.objects[i].name.as_str(), i)).collect();
        let mut slots: HashMap<String, usize> = HashMap::new();
        let mut objects = Vec::new();
        let mut programs = Vec::new();
        let mut program_slots: HashMap<String, usize> = HashMap::new();
        for (name, sources) in fields(root.get("programs")) {
            let materials = (0..scene.materials.len()).filter(|&i| scene.materials[i].name == name).collect();
            let compiled = sources.as_arr().unwrap_or_default().iter()
                .map(|s| jolteon_ir::shader::compile(s.as_str().unwrap_or_default()).map_err(|e| format!("material '{name}': {e}")))
                .collect::<Result<Vec<_>, _>>()?;
            program_slots.insert(name, programs.len());
            programs.push((materials, compiled));
        }

        let mut frames: Vec<Frame> = Vec::new();
        for item in list("frames")? {
            let (mut matrices, mut states) = frames.last()
                .map_or_else(|| (Vec::new(), vec![0; programs.len()]), |f| (f.objects.clone(), f.programs.clone()));
            for (name, value) in fields(item.get("objects")) {
                let slot = match slots.get(&name) {
                    Some(&slot) => slot,
                    None => {
                        // Curves with baked textures are exported under a derived name.
                        let Some(&object) = by_name.get(name.as_str()).or_else(|| by_name.get(format!("{name}_surface").as_str()))
                        else { continue }; // no renderable surface
                        slots.insert(name.clone(), objects.len());
                        objects.push(object);
                        objects.len() - 1
                    }
                };
                matrices.resize(objects.len().max(matrices.len()), None);
                matrices[slot] = match value.as_arr() {
                    Some(v) if v.len() == 12 => {
                        let mut m = Mat4::IDENTITY;
                        for (i, x) in v.iter().enumerate() {
                            m.cols[i % 4][i / 4] = x.as_f32().unwrap_or_default();
                        }
                        // A zero-size object has no inverse and nothing to show.
                        (basis_det(&m).abs() > 1e-18).then(|| m * Mat4::yup_to_zup())
                    }
                    _ => None,
                };
            }
            for (name, value) in fields(item.get("materials")) {
                if let (Some(&slot), Some(state)) = (program_slots.get(&name), value.as_usize()) {
                    states[slot] = state;
                }
            }
            frames.push(Frame {
                time: item.get("time").and_then(JVal::as_f32).unwrap_or(0.0),
                out: item.get("out").and_then(JVal::as_str).map(String::from),
                camera: camera(&scene.camera, item.get("camera").ok_or("frame without a camera")?)?,
                objects: matrices,
                lights: item.get("lights").and_then(JVal::as_arr).unwrap_or_default().iter()
                    .map(|l| light_from_extras(l).ok_or("invalid light")).collect::<Result<_, _>>()?,
                programs: states,
                world: item.get("world").and_then(JVal::as_usize).unwrap_or(0),
            });
        }
        for frame in &mut frames {
            frame.objects.resize(objects.len(), None);
        }
        let size = |i: usize| root.get("resolution").and_then(JVal::as_arr).and_then(|v| v.get(i)).and_then(JVal::as_usize);
        let blurred = root.get("motion_blur").and_then(JVal::as_bool) == Some(true);
        Ok(Self {
            frames,
            objects,
            programs,
            worlds: list("worlds")?.to_vec(),
            world: usize::MAX,
            resolution: (size(0).unwrap_or(1920) as u32, size(1).unwrap_or(1080) as u32),
            shutter: if blurred { root.get("shutter").and_then(JVal::as_f32).unwrap_or(0.5) } else { 0.0 },
            _files: None,
        })
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Timeline frame number and the output path set by the source scene.
    pub fn frame(&self, index: usize) -> (f32, Option<&str>) {
        (self.frames[index].time, self.frames[index].out.as_deref())
    }

    /// Set materials and the world of a frame. Returns whether the world changed.
    pub fn begin(&mut self, scene: &mut Scene, index: usize) -> bool {
        let frame = &self.frames[index];
        for ((materials, states), &state) in self.programs.iter().zip(&frame.programs) {
            for &material in materials {
                scene.materials[material].svm.clone_from(&states[state]);
            }
        }
        if frame.world == self.world {
            return false;
        }
        self.world = frame.world;
        scene.env = Default::default();
        apply_world_extras(scene, &self.worlds[frame.world], None);
        true
    }

    /// Place camera, objects and lights `offset` frames away from the middle of the exposure.
    pub fn pose(&self, scene: &mut Scene, index: usize, offset: f32) {
        let now = &self.frames[index];
        let side = |back: bool| -> (Option<&Frame>, f32) {
            let frame = if back { index.checked_sub(1).and_then(|i| self.frames.get(i)) } else { self.frames.get(index + 1) };
            let gap = frame.map_or(1.0, |f| f.time - now.time);
            (frame.filter(|_| gap != 0.0), if gap != 0.0 { offset / gap } else { 0.0 })
        };
        let ((ahead, ahead_amount), (behind, behind_amount)) = (side(offset < 0.0), side(offset >= 0.0));
        let step = Step { ahead, behind, ahead_amount, behind_amount };

        let slack = 0.1 * now.camera.focus_distance.max(1.0);
        let camera = step.choose(&now.camera, |f| Some(&f.camera), camera_distance, slack);
        scene.camera = camera.map_or(now.camera, |(to, t)| mix_camera(&now.camera, to, t));
        // At a cut everything keeps following the shot this frame belongs to.
        let step = match camera {
            Some((_, t)) if t == ahead_amount => step,
            Some(_) => Step { ahead: behind, behind: None, ahead_amount: behind_amount, behind_amount: 0.0 },
            None => Step { ahead: None, behind: None, ..step },
        };
        for (slot, (&object, matrix)) in self.objects.iter().zip(&now.objects).enumerate() {
            let object = &mut scene.objects[object];
            object.visible = matrix.is_some();
            let Some(matrix) = matrix else { continue };
            let slack = 0.1 * (origin(matrix) - now.camera.pos).len();
            let moved = step.choose(matrix, |f| f.objects[slot].as_ref(), |a, b| (origin(a) - origin(b)).len(), slack);
            object.set_transform(moved.map_or(*matrix, |(to, t)| {
                let mut m = *matrix;
                for (column, other) in m.cols.iter_mut().zip(&to.cols) {
                    for (v, o) in column.iter_mut().zip(other) {
                        *v = mix(*v, *o, t);
                    }
                }
                m
            }));
        }
        scene.lights.clone_from(&now.lights);
        for light in &mut scene.lights {
            let slack = 0.1 * (light.pos - now.camera.pos).len();
            let find = |f: &'_ Frame| -> Option<usize> { f.lights.iter().position(|l| l.name == light.name) };
            let moved = step.choose(&*light, |f| find(f).map(|i| &f.lights[i]), |a, b| (a.pos - b.pos).len(), slack);
            if let Some((to, t)) = moved {
                light.pos = mix3(light.pos, to.pos, t);
                light.dir = mix3(light.dir, to.dir, t).normalize();
                light.up = mix3(light.up, to.up, t).normalize();
                light.power = mix(light.power, to.power, t).max(0.0);
                light.color = mix3(light.color, to.color, t).max(Vec3::ZERO);
            }
        }
    }
}

fn camera(base: &Camera, v: &JVal) -> Result<Camera, String> {
    let number = |key: &str| v.get(key).and_then(JVal::as_f32).ok_or_else(|| format!("camera without '{key}'"));
    let vector = |key: &str| v.get(key).and_then(JVal::as_vec3).map(Vec3::from_array).ok_or_else(|| format!("camera without '{key}'"));
    let mut camera = *base;
    camera.pos = vector("pos")?;
    camera.target = camera.pos + vector("dir")?;
    camera.up = vector("up")?;
    if v.get("ortho_scale").is_some() {
        camera.projection = CameraProjection::Orthographic { ortho_scale: number("ortho_scale")? };
    } else {
        camera.projection = CameraProjection::Perspective;
        camera.fov_y_deg = number("fov_y_deg")?;
        camera.fov_from_lens = false;
    }
    camera.focal_length_mm = number("lens_mm")?;
    camera.f_stop = number("fstop")?;
    camera.focus_distance = number("focus")?;
    camera.aperture_blades = number("blades")? as u32;
    camera.aperture_rotation = number("rotation")?;
    camera.aperture_ratio = number("ratio")?.max(0.01);
    camera.shift_x = number("shift_x")?;
    camera.shift_y = number("shift_y")?;
    camera.z_near = number("near")?;
    camera.z_far = number("far")?;
    Ok(camera)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolteon_ir::{Mesh, SceneObject};

    #[test]
    fn shutter_follows_motion_but_not_cuts() {
        let mut scene = Scene::default();
        let mesh = scene.add_prepared_mesh(Mesh::default());
        let object = scene.add_object(SceneObject::new(0, "box", mesh));
        // The camera cuts between frames 2 and 3, where the box also jumps far away.
        let frame = |time: usize, eye: f32, x: f32| format!(
            r#"{{"time":{time},"out":"f{time}.png","world":0,"materials":{{}},"lights":[],
            "objects":{{"box":[1,0,0,{x},0,1,0,0,0,0,1,0]}},"camera":{{"pos":[{eye},-10,0],"dir":[0,1,0],"up":[0,0,1],
            "fov_y_deg":30,"lens_mm":50,"fstop":0,"focus":10,"blades":0,"rotation":0,"ratio":1,"shift_x":0,"shift_y":0,"near":0.1,"far":100}}}}"#);
        let text = format!(r#"{{"resolution":[640,360],"motion_blur":true,"shutter":0.5,"worlds":[{{"jolteon_world":[0,0,1]}}],
            "programs":{{}},"frames":[{},{},{},{}]}}"#, frame(1, 0.0, 0.0), frame(2, 0.0, 1.0), frame(3, 40.0, 41.0), frame(4, 40.0, 43.0));
        let path = std::env::temp_dir().join(format!("jolteon-film-{}.json", std::process::id()));
        std::fs::write(&path, text).unwrap();
        let mut film = Film::load(&path, &scene, &[object]).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert!(film.begin(&mut scene, 0));
        assert!(!film.begin(&mut scene, 1));
        assert_eq!((film.shutter, film.resolution), (0.5, (640, 360)));
        let mut x = |index, offset| {
            film.pose(&mut scene, index, offset);
            (scene.objects[object].transform.cols[3][0], scene.camera.pos.x)
        };
        assert_eq!(x(0, 0.25), (0.25, 0.0));
        assert_eq!(x(0, -0.25), (-0.25, 0.0));
        assert_eq!(x(1, 0.25), (1.25, 0.0));
        assert_eq!(x(2, -0.25), (40.5, 40.0));
        assert_eq!(x(3, 0.25), (43.5, 40.0));
    }
}
