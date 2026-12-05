use glam::{Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub use crate::animation::Track;
pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    pub version: u32,
    pub name: String,
    #[serde(default)]
    pub pivot: Vec3,
    pub materials: Vec<Material>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub images: BTreeMap<String, String>,
    pub meshes: Vec<Mesh>,
    #[serde(default)]
    pub bones: Vec<Bone>,
    #[serde(default)]
    pub clips: BTreeMap<String, Vec<Track>>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub looping: BTreeSet<String>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub name: String,
    #[serde(default)]
    pub masked: bool,
    #[serde(default = "white")]
    pub color: [f32; 4],
    #[serde(default = "roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default)]
    pub two_sided: bool,
    #[serde(default)]
    pub textures: BTreeMap<String, Binding>,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub path: String,
    pub channel: usize,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mesh {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub faces: BTreeMap<String, Face>,
    #[serde(default)]
    pub seams: BTreeSet<[usize; 2]>,
    #[serde(default)]
    pub weights: Vec<BTreeMap<usize, f32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inverse_binds: Vec<Mat4>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Face {
    pub vertices: Vec<usize>,
    pub material: usize,
    pub uv: Vec<Vec<Vec2>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub normals: Vec<Vec3>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub translation: Vec3,
    #[serde(default = "identity")]
    pub rotation: Quat,
    #[serde(default = "unit_scale")]
    pub scale: Vec3,
}
fn unit_scale() -> Vec3 {
    Vec3::ONE
}
fn identity() -> Quat {
    Quat::IDENTITY
}

pub fn edge(a: usize, b: usize) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

fn white() -> [f32; 4] {
    [1.; 4]
}
fn roughness() -> f32 {
    1.
}

impl Face {
    pub fn normal(&self, positions: &[Vec3]) -> Vec3 {
        face_normal(&self.vertices, positions)
    }
    pub fn triangles(&self, positions: &[Vec3]) -> Result<Vec<[usize; 3]>> {
        if self.vertices.len() == 3 {
            return Ok(vec![[0, 1, 2]]);
        }
        let normal = self.normal(positions);
        let axis = normal.abs().max_position();
        let xy: Vec<_> = self
            .vertices
            .iter()
            .flat_map(|&v| {
                let p = positions[v];
                [p[(axis + 1) % 3] as f64, p[(axis + 2) % 3] as f64]
            })
            .collect();
        let indices = earcutr::earcut(&xy, &[], 2).map_err(|e| e.to_string())?;
        if indices.len() != 3 * (self.vertices.len() - 2) {
            return Err("polygon is degenerate or non-simple".into());
        }
        Ok(indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let mut tri = *t;
                let [a, b, c] = tri.map(|i| positions[self.vertices[i]]);
                if (b - a).cross(c - a).dot(normal) < 0. {
                    tri.swap(1, 2);
                }
                tri
            })
            .collect())
    }
}

impl Mesh {
    pub fn channels(&self) -> usize {
        self.faces.values().next().map_or(0, |f| f.uv.len())
    }
    pub fn tri_count(&self) -> usize {
        self.faces.values().map(|f| f.vertices.len() - 2).sum()
    }
    pub fn edges(&self) -> BTreeMap<[usize; 2], Vec<(String, usize)>> {
        let mut edges = BTreeMap::new();
        for (id, f) in &self.faces {
            for (i, &a) in f.vertices.iter().enumerate() {
                let b = f.vertices[(i + 1) % f.vertices.len()];
                edges
                    .entry(edge(a, b))
                    .or_insert_with(Vec::new)
                    .push((id.clone(), i));
            }
        }
        edges
    }
}

impl Asset {
    pub fn validate(&self) -> Result<()> {
        if !matches!(self.version, 1 | 2) {
            return Err(format!(
                "unsupported animation document version {}",
                self.version
            ));
        }
        if self.name.is_empty()
            || !self.pivot.is_finite()
            || self.meshes.is_empty()
            || self.materials.is_empty()
        {
            return Err("asset needs a name, finite pivot, mesh and material".into());
        }
        for names in [
            self.meshes
                .iter()
                .map(|m| m.name.as_str())
                .collect::<Vec<_>>(),
            self.materials.iter().map(|m| m.name.as_str()).collect(),
            self.bones.iter().map(|b| b.name.as_str()).collect(),
        ] {
            if names.iter().any(|n| n.is_empty())
                || names.iter().collect::<BTreeSet<_>>().len() != names.len()
            {
                return Err("duplicate or empty name".into());
            }
        }
        for m in &self.materials {
            if m.color
                .iter()
                .chain([&m.roughness, &m.metallic])
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            {
                return Err(format!("invalid material factors on {}", m.name));
            }
        }
        for (i, b) in self.bones.iter().enumerate() {
            if b.parent.is_some_and(|p| p >= i)
                || !b.translation.is_finite()
                || !b.rotation.is_normalized()
                || !b.scale.is_finite()
                || b.scale.abs().min_element() == 0.
                || i > u16::MAX as usize
            {
                return Err(format!("invalid parent or bind pose for {}", b.name));
            }
        }
        if self.looping.iter().any(|n| !self.clips.contains_key(n)) {
            return Err("unknown looping clip".into());
        }
        for (name, tracks) in &self.clips {
            let mut targets = BTreeSet::new();
            if name.is_empty() || tracks.is_empty() {
                return Err("empty animation clip".into());
            }
            for t in tracks {
                if t.bone >= self.bones.len() || !targets.insert(t.bone) || t.curves.is_empty() {
                    return Err(format!("invalid keys or target in {name}"));
                }
                for (&path, c) in &t.curves {
                    c.validate(path)
                        .map_err(|e| format!("{name} / {}: {e}", t.bone))?;
                }
            }
        }
        for m in &self.meshes {
            if m.positions.iter().any(|p| !p.is_finite()) || m.faces.is_empty() {
                return Err(format!("invalid geometry in {}", m.name));
            }
            for (id, f) in &m.faces {
                let n = f.vertices.len();
                if n < 3
                    || f.vertices.iter().collect::<BTreeSet<_>>().len() != n
                    || f.vertices.iter().any(|&v| v >= m.positions.len())
                    || f.material >= self.materials.len()
                    || f.uv.len() != m.channels()
                    || f.uv
                        .iter()
                        .any(|u| u.len() != n || u.iter().any(|p| !p.is_finite()))
                    || (!f.normals.is_empty()
                        && (f.normals.len() != n || f.normals.iter().any(|n| !n.is_normalized())))
                    || f.normal(&m.positions) == Vec3::ZERO
                {
                    return Err(format!("invalid face {} / {id}", m.name));
                }
                f.triangles(&m.positions)?;
            }
            if !m.seams.is_empty() {
                let edges = m.edges();
                if m.seams.iter().any(|e| !edges.contains_key(e)) {
                    return Err(format!("invalid seam on {}", m.name));
                }
            }
            if !m.inverse_binds.is_empty()
                && (m.inverse_binds.len() != self.bones.len()
                    || m.inverse_binds.iter().any(|m| !m.is_finite()))
            {
                return Err("invalid inverse bind matrices".into());
            }
            if !m.weights.is_empty()
                && (m.weights.len() != m.positions.len()
                    || m.weights.iter().any(|w| {
                        w.len() > 4
                            || w.is_empty()
                            || w.iter()
                                .any(|(b, v)| *b >= self.bones.len() || !v.is_finite() || *v <= 0.)
                            || (w.values().sum::<f32>() - 1.).abs() > 1e-5
                    }))
            {
                return Err(format!("invalid skin weights on {}", m.name));
            }
        }
        Ok(())
    }
    /// Use a compatible skeleton's joint order. Every numeric joint reference moves together.
    pub fn reuse_rig(&mut self, template: &Asset) -> Result<()> {
        if self.bones.is_empty() || self.bones.len() != template.bones.len() {
            return Err("rigs need the same nonempty joint set".into());
        }
        let indices: BTreeMap<_, _> = template
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        let mut mapping = Vec::with_capacity(self.bones.len());
        for bone in &self.bones {
            let &i = indices
                .get(bone.name.as_str())
                .ok_or_else(|| format!("template missing joint '{}'", bone.name))?;
            let other = &template.bones[i];
            if bone.parent.map(|p| &self.bones[p].name)
                != other.parent.map(|p| &template.bones[p].name)
                || !bone.scale.abs_diff_eq(other.scale, 1e-5)
                || !bone.translation.abs_diff_eq(other.translation, 1e-5)
                || !Mat4::from_quat(bone.rotation)
                    .abs_diff_eq(Mat4::from_quat(other.rotation), 1e-5)
            {
                return Err(format!(
                    "incompatible parent or rest transform for '{}'",
                    bone.name
                ));
            }
            mapping.push(i);
        }
        for m in &mut self.meshes {
            for weights in &mut m.weights {
                *weights = weights.iter().map(|(&i, &v)| (mapping[i], v)).collect();
            }
            if !m.inverse_binds.is_empty() {
                let original = m.inverse_binds.clone();
                for (i, &new) in mapping.iter().enumerate() {
                    m.inverse_binds[new] = original[i];
                }
            }
        }
        for track in self.clips.values_mut().flatten() {
            track.bone = mapping[track.bone];
        }
        self.bones = template.bones.clone();
        self.validate()
    }
    pub fn bind_matrices(&self) -> Vec<Mat4> {
        world_matrices(&self.bones)
    }
}
pub fn world_matrices(bones: &[Bone]) -> Vec<Mat4> {
    let mut world = Vec::with_capacity(bones.len());
    for b in bones {
        let local = Mat4::from_scale_rotation_translation(b.scale, b.rotation, b.translation);
        world.push(b.parent.map_or(local, |p| world[p] * local));
    }
    world
}
/// BM_face_calc_normal, including BMesh's triangle and quad specializations.
pub fn face_normal(vertices: &[usize], positions: &[Vec3]) -> Vec3 {
    let p = |i: usize| positions[vertices[i]];
    let n = match vertices.len() {
        3 => (p(0) - p(1)).cross(p(1) - p(2)),
        4 => (p(0) - p(2)).cross(p(1) - p(3)),
        _ => {
            let mut n = Vec3::ZERO;
            let mut prev = p(vertices.len() - 1);
            for &index in vertices {
                let curr = positions[index];
                let d = prev - curr;
                let sum = prev + curr;
                n += Vec3::new(d.y * sum.z, d.z * sum.x, d.x * sum.y);
                prev = curr;
            }
            n
        }
    };
    n.normalize_or_zero()
}

/// BKE_defvert_normalize, after validating the editable weight map.
pub fn normalize(weights: &mut BTreeMap<usize, f32>) -> Result<()> {
    if weights.values().any(|v| !v.is_finite() || *v < 0.) {
        return Err("invalid skin influence".into());
    }
    weights.retain(|_, v| *v > 0.);
    let sum = weights.values().sum::<f32>();
    if sum <= 0. || !sum.is_finite() {
        return Err("invalid skin weight sum".into());
    }
    if weights.len() == 1 {
        *weights.values_mut().next().unwrap() = 1.;
    } else {
        for v in weights.values_mut() {
            *v = (*v / sum).clamp(0., 1.)
        }
    }
    Ok(())
}
