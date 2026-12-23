//! Shutter motion: where objects and the camera are at any moment while the shutter is open.
//!
//! The scene itself holds the shutter-open state. Every track adds later keys, evenly spaced up to
//! shutter-close. Between keys, vertices, matrices and camera fields move in straight lines, so a
//! fast rotation needs more than two keys to follow its arc.

use crate::math::{Aabb, Mat4, Vec3};
use crate::scene::{Camera, Mesh, Scene};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Moments per frame when a script does not choose (`render(motion_steps=...)`).
pub const DEFAULT_MOTION_STEPS: u32 = 8;

#[derive(Clone, Copy, Debug)]
pub struct MotionKey {
    /// Index into `Scene::meshes`. Same vertex and triangle layout as the moving object's mesh.
    pub mesh_idx: usize,
    pub transform: Mat4,
}

#[derive(Clone, Debug)]
pub struct MotionTrack {
    /// Index into `Scene::objects`.
    pub object: usize,
    /// States after shutter-open, in time order. Never empty.
    pub keys: Vec<MotionKey>,
}

#[derive(Clone, Debug, Default)]
pub struct ShutterMotion {
    pub tracks: Vec<MotionTrack>,
    /// Camera states after shutter-open, in time order. Empty for a still camera.
    pub camera: Vec<Camera>,
}

impl ShutterMotion {
    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty() && self.camera.is_empty()
    }
}

/// Key interval and position inside it for shutter time `u` in `[0, 1]` and `later` keys after the first.
fn segment(u: f32, later: usize) -> (usize, f32) {
    let x = u.clamp(0.0, 1.0) * later as f32;
    let i = (x as usize).min(later - 1);
    (i, x - i as f32)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + (b - a) * t
}

fn lerp_mat(a: &Mat4, b: &Mat4, t: f32) -> Mat4 {
    let mut m = *a;
    for (col, to) in m.cols.iter_mut().zip(&b.cols) {
        for (v, w) in col.iter_mut().zip(to) {
            *v = lerp(*v, *w, t);
        }
    }
    m
}

fn lerp_mesh(a: &Mesh, b: &Mesh, t: f32) -> Mesh {
    let mut m = a.clone();
    m.bounds = Aabb::EMPTY;
    for (p, q) in m.positions.iter_mut().zip(&b.positions) {
        *p = lerp3(*p, *q, t);
        m.bounds.grow_point(*p);
    }
    for (n, q) in m.normals.iter_mut().zip(&b.normals) {
        let v = lerp3(*n, *q, t);
        if v.len() > 1e-6 {
            *n = v.normalize();
        }
    }
    m
}

fn lerp_camera(a: &Camera, b: &Camera, t: f32) -> Camera {
    let mut c = *a;
    c.pos = lerp3(a.pos, b.pos, t);
    c.target = lerp3(a.target, b.target, t);
    c.up = lerp3(a.up, b.up, t);
    c.fov_y_deg = lerp(a.fov_y_deg, b.fov_y_deg, t);
    c.focal_length_mm = lerp(a.focal_length_mm, b.focal_length_mm, t);
    c.focus_distance = lerp(a.focus_distance, b.focus_distance, t);
    c
}

impl Scene {
    /// Make `object` pass through the states of `later` (object indices, in time order) while the
    /// shutter is open. Those objects only describe poses, so they are hidden.
    ///
    /// # Errors
    /// The meshes must share vertex count and triangles; otherwise nothing changes.
    pub fn add_motion(&mut self, object: usize, later: &[usize]) -> Result<(), String> {
        let first = self.objects.get(object).ok_or("motion: unknown object")?;
        let open = &self.meshes[first.mesh_idx];
        if later.is_empty() {
            return Err("motion: needs at least one later pose".into());
        }
        let mut keys = Vec::with_capacity(later.len());
        for &k in later {
            let pose = self.objects.get(k).ok_or("motion: unknown object")?;
            let mesh = &self.meshes[pose.mesh_idx];
            if k == object {
                return Err(format!("motion: '{}' cannot be its own later pose", first.name));
            }
            if mesh.positions.len() != open.positions.len() || mesh.indices != open.indices {
                return Err(format!(
                    "motion: '{}' has {} vertices and {} triangles but its later pose '{}' has {} and {}, or their order differs; poses must share topology",
                    first.name, open.positions.len(), open.indices.len(), pose.name, mesh.positions.len(), mesh.indices.len(),
                ));
            }
            keys.push(MotionKey { mesh_idx: pose.mesh_idx, transform: pose.transform });
        }
        for &k in later {
            self.objects[k].visible = false;
        }
        let motion = self.motion.get_or_insert_with(Default::default);
        motion.tracks.retain(|t| t.object != object);
        motion.tracks.push(MotionTrack { object, keys });
        Ok(())
    }

    /// The scene frozen at shutter time `u` (`0` = open, `1` = close), without any motion left in it.
    pub fn at_shutter(&self, u: f32) -> Scene {
        let mut out = self.clone();
        let Some(motion) = out.motion.take() else { return out };
        // Instances share meshes, so blend each pair of meshes once.
        let mut blended: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
        for track in &motion.tracks {
            let Some(obj) = self.objects.get(track.object) else { continue };
            let open = MotionKey { mesh_idx: obj.mesh_idx, transform: obj.transform };
            let (i, t) = segment(u, track.keys.len());
            let a = if i == 0 { open } else { track.keys[i - 1] };
            let b = track.keys[i];
            out.objects[track.object].set_transform(lerp_mat(&a.transform, &b.transform, t));
            let (ma, mb) = (&self.meshes[a.mesh_idx], &self.meshes[b.mesh_idx]);
            let still = |m: &Arc<Mesh>| {
                Arc::ptr_eq(m, &self.meshes[open.mesh_idx]) || m.positions == self.meshes[open.mesh_idx].positions
            };
            if still(ma) && still(mb) {
                continue;
            }
            let slot = *blended.entry((open.mesh_idx, a.mesh_idx, b.mesh_idx)).or_insert_with(|| {
                // Materials, UVs and part records come from the shutter-open mesh.
                let mut mesh = lerp_mesh(ma, mb, t);
                let base = &self.meshes[open.mesh_idx];
                mesh.uvs.clone_from(&base.uvs);
                mesh.tri_materials.clone_from(&base.tri_materials);
                out.add_displaced_mesh_from(open.mesh_idx, mesh)
            });
            out.objects[track.object].mesh_idx = slot;
        }
        if !motion.camera.is_empty() {
            let (i, t) = segment(u, motion.camera.len());
            let a = if i == 0 { &self.camera } else { &motion.camera[i - 1] };
            out.camera = lerp_camera(a, &motion.camera[i], t);
        }
        out
    }
}
