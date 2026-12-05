use crate::model::*;
use glam::Vec4;

/// The same per-corner MikkTSpace basis is used to bake and export a normal map.
pub struct Surface<'a> {
    mesh: &'a Mesh,
    pub triangles: Vec<(&'a Face, [usize; 3])>,
    channel: usize,
    pub tangents: Vec<[Vec4; 3]>,
}
impl<'a> Surface<'a> {
    pub fn new(mesh: &'a Mesh, slot: usize, channel: Option<usize>) -> Result<Self> {
        let mut triangles = vec![];
        for f in mesh.faces.values().filter(|f| f.material == slot) {
            for t in f.triangles(&mesh.positions)? {
                triangles.push((f, t))
            }
        }
        let mut s = Self {
            mesh,
            triangles,
            channel: channel.unwrap_or(0),
            tangents: vec![],
        };
        if channel.is_some_and(|c| c < mesh.channels()) && !s.triangles.is_empty() {
            s.tangents.resize(s.triangles.len(), [Vec4::ZERO; 3]);
            bevy_mikktspace::generate_tangents(&mut s)
                .map_err(|e| format!("tangent generation: {e:?}"))?;
        }
        Ok(s)
    }
}
impl bevy_mikktspace::Geometry for Surface<'_> {
    fn num_faces(&self) -> usize {
        self.triangles.len()
    }
    fn num_vertices_of_face(&self, _: usize) -> usize {
        3
    }
    fn position(&self, i: usize, j: usize) -> [f32; 3] {
        let (f, t) = self.triangles[i];
        self.mesh.positions[f.vertices[t[j]]].to_array()
    }
    fn normal(&self, i: usize, j: usize) -> [f32; 3] {
        let (f, t) = self.triangles[i];
        f.normals
            .get(t[j])
            .copied()
            .unwrap_or_else(|| f.normal(&self.mesh.positions))
            .to_array()
    }
    fn tex_coord(&self, i: usize, j: usize) -> [f32; 2] {
        let (f, t) = self.triangles[i];
        f.uv[self.channel][t[j]].to_array()
    }
    fn set_tangent(&mut self, t: Option<bevy_mikktspace::TangentSpace>, i: usize, j: usize) {
        let normal = glam::Vec3::from(self.normal(i, j));
        self.tangents[i][j] = t
            .map(|v| Vec4::from(v.tangent_encoded()))
            .filter(|v| v.is_finite() && v.truncate().is_normalized())
            .unwrap_or_else(|| normal.any_orthonormal_vector().extend(1.));
    }
}
