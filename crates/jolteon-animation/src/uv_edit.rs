use crate::{model::*, uv};
use glam::Vec2;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    AverageIslandScale {
        channel: usize,
    },
    Seam {
        edge: [usize; 2],
        marked: bool,
    },
    SetUv {
        face: String,
        channel: usize,
        coords: Vec<Vec2>,
    },
    AddChannel {
        copy: Option<usize>,
    },
    RemoveChannel {
        channel: usize,
    },
    Unwrap {
        faces: Vec<String>,
        channel: usize,
    },
    Island {
        face: String,
        channel: usize,
        #[serde(default)]
        offset: Vec2,
        #[serde(default)]
        degrees: f32,
        #[serde(default = "one")]
        scale: Vec2,
    },
    Density {
        face: String,
        channel: usize,
        resolution: u32,
        pixels_per_meter: f32,
    },
    Pack {
        channel: usize,
        resolution: u32,
        margin: u32,
    },
}

fn one() -> Vec2 {
    Vec2::ONE
}

pub fn apply(asset: &mut Asset, name: &str, operations: Vec<Operation>) -> Result<()> {
    let index = asset
        .meshes
        .iter()
        .position(|m| m.name == name)
        .ok_or("unknown mesh")?;
    for op in operations {
        let m = &mut asset.meshes[index];
        match op {
            Operation::AverageIslandScale { channel } => {
                check_ch(m, channel)?;
                uv::average_scale(m, channel)?
            }
            Operation::Seam {
                edge: [a, b],
                marked,
            } => {
                let e = edge(a, b);
                if !m.edges().contains_key(&e) {
                    return Err("unknown edge".into());
                }
                if marked {
                    m.seams.insert(e);
                } else {
                    m.seams.remove(&e);
                }
            }
            Operation::AddChannel { copy } => {
                if copy.is_some_and(|ch| ch >= m.channels()) {
                    return Err("unknown UV channel".into());
                }
                for f in m.faces.values_mut() {
                    f.uv.push(
                        copy.map_or_else(
                            || vec![Vec2::ZERO; f.vertices.len()],
                            |ch| f.uv[ch].clone(),
                        ),
                    )
                }
            }
            Operation::RemoveChannel { channel } => {
                check_ch(m, channel)?;
                if channel + 1 != m.channels() {
                    return Err(
                        "remove the last UV channel first to preserve binding indices".into(),
                    );
                }
                if m.faces.values().any(|f| {
                    asset.materials[f.material]
                        .textures
                        .values()
                        .any(|binding| binding.channel == channel)
                }) {
                    return Err("UV channel is used by a material".into());
                }
                for f in m.faces.values_mut() {
                    f.uv.remove(channel);
                }
            }
            Operation::SetUv {
                face,
                channel,
                coords,
            } => {
                check_ch(m, channel)?;
                m.faces.get_mut(&face).ok_or("unknown face")?.uv[channel] = coords;
            }
            Operation::Unwrap { faces, channel } => {
                check_ch(m, channel)?;
                if faces.iter().any(|id| !m.faces.contains_key(id)) {
                    return Err("unknown face".into());
                }
                uv::unwrap(m, &faces.into_iter().collect(), channel)?
            }
            Operation::Island {
                face,
                channel,
                offset,
                degrees,
                scale,
            } => {
                check_ch(m, channel)?;
                uv::transform(m, &face, channel, offset, degrees, scale, None)?
            }
            Operation::Pack {
                channel,
                resolution,
                margin,
            } => {
                check_ch(m, channel)?;
                uv::pack(m, channel, resolution, margin)?
            }
            Operation::Density {
                face,
                channel,
                resolution,
                pixels_per_meter,
            } => {
                check_ch(m, channel)?;
                uv::transform(
                    m,
                    &face,
                    channel,
                    Vec2::ZERO,
                    0.,
                    Vec2::ONE,
                    Some((resolution, pixels_per_meter)),
                )?
            }
        }
        asset.validate()?;
    }
    Ok(())
}
fn check_ch(m: &Mesh, ch: usize) -> Result<()> {
    if ch >= m.channels() {
        Err(format!("{} has no UV channel {ch}", m.name))
    } else {
        Ok(())
    }
}
