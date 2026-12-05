//! Joint channels keep independent glTF timelines and derivatives in units per second.
use crate::model::{Asset, Bone, Result};
use glam::{Quat, Vec4};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub fn joint_index(a: &Asset, name: &str) -> Result<usize> {
    a.bones
        .iter()
        .position(|b| b.name == name)
        .ok_or_else(|| format!("unknown joint '{name}'"))
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    X,
    Y,
    Z,
    W,
}
impl Axis {
    pub fn index(self) -> usize {
        self as usize
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Property {
    Translation,
    Rotation,
    Scale,
}

impl Property {
    pub fn width(self) -> usize {
        if self == Self::Rotation {
            4
        } else {
            3
        }
    }
    pub fn components(self, v: Vec4) -> Vec<f32> {
        v.to_array()[..self.width()].to_vec()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Interpolation {
    Step,
    #[default]
    Linear,
    #[serde(rename = "CUBICSPLINE")]
    Cubic,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub time: f32,
    pub value: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incoming: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outgoing: Vec<f32>,
}
impl Point {
    pub fn new(time: f32, value: Vec<f32>) -> Self {
        Self {
            time,
            value,
            incoming: vec![],
            outgoing: vec![],
        }
    }
}
pub fn vector(values: &[f32]) -> Vec4 {
    let mut v = [0.; 4];
    for (to, from) in v.iter_mut().zip(values) {
        *to = *from;
    }
    Vec4::from_array(v)
}
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Curve {
    #[serde(default)]
    pub interpolation: Interpolation,
    pub keys: Vec<Point>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentKey {
    pub time: f32,
    pub value: f32,
    pub incoming: Option<f32>,
    pub outgoing: Option<f32>,
}
impl Curve {
    pub fn patch_component(
        &mut self,
        path: Property,
        axis: Axis,
        patch: Vec<ComponentKey>,
    ) -> Result<Vec<serde_json::Value>> {
        let axis = axis.index();
        if axis >= path.width() || patch.is_empty() {
            return Err("invalid axis or empty key patch".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut changes = Vec::new();
        for point in patch {
            if !point.time.is_finite() {
                return Err("patch time must be finite".into());
            }
            let index = self
                .keys
                .binary_search_by(|k| k.time.partial_cmp(&point.time).expect("finite key times"))
                .map_err(|_| format!("no key at {}", point.time))?;
            if !seen.insert(index) {
                return Err(format!("duplicate patch time {}", point.time));
            }
            let key = &mut self.keys[index];
            let scalar = |k: &Point| {
                (
                    k.value[axis],
                    k.incoming.get(axis).copied(),
                    k.outgoing.get(axis).copied(),
                )
            };
            let before = scalar(key);
            key.value[axis] = point.value;
            for (tangent, update) in [
                (&mut key.incoming, point.incoming),
                (&mut key.outgoing, point.outgoing),
            ] {
                if let Some(x) = update {
                    *tangent
                        .get_mut(axis)
                        .ok_or("tangent edits require a cubic curve")? = x;
                }
            }
            let after = scalar(key);
            if before != after {
                changes.push(serde_json::json!({"time":key.time,"before":{"value":before.0,"incoming":before.1,"outgoing":before.2},"after":{"value":after.0,"incoming":after.1,"outgoing":after.2}}));
            }
        }
        self.validate(path)?;
        Ok(changes)
    }

    pub fn validate(&self, path: Property) -> Result<()> {
        if self.keys.is_empty() || self.keys.windows(2).any(|p| p[0].time >= p[1].time) {
            return Err("channel needs strictly increasing key times".into());
        }
        if self.interpolation == Interpolation::Cubic && self.keys.len() < 2 {
            return Err("cubic channel needs at least two keys".into());
        }
        for k in &self.keys {
            let valid = |v: &[f32]| v.len() == path.width() && v.iter().all(|x| x.is_finite());
            if !k.time.is_finite()
                || k.time < 0.
                || !valid(&k.value)
                || (path == Property::Rotation
                    && !Quat::from_vec4(vector(&k.value)).is_normalized())
            {
                return Err(format!("invalid {path:?} key at {}", k.time));
            }
            for tangent in [&k.incoming, &k.outgoing] {
                if self.interpolation == Interpolation::Cubic && !valid(tangent)
                    || self.interpolation != Interpolation::Cubic && !tangent.is_empty()
                {
                    return Err(format!("invalid {path:?} tangent at {}", k.time));
                }
            }
        }
        Ok(())
    }

    pub fn sample(&self, path: Property, time: f32) -> Result<(Vec4, Vec4)> {
        let end = self.keys.partition_point(|k| k.time <= time);
        let a = &self.keys[end.saturating_sub(1)];
        let av = vector(&a.value);
        if end == 0 || end == self.keys.len() || self.interpolation == Interpolation::Step {
            return Ok((av, Vec4::ZERO));
        }
        let b = &self.keys[end];
        let bv = vector(&b.value);
        let dt = b.time - a.time;
        let u = (time - a.time) / dt;
        if self.interpolation == Interpolation::Linear {
            let value = if path == Property::Rotation {
                Vec4::from_array(Quat::from_vec4(av).slerp(Quat::from_vec4(bv), u).to_array())
            } else {
                av.lerp(bv, u)
            };
            return Ok((value, (bv - av) / dt));
        }
        let m = vector(&a.outgoing);
        let n = vector(&b.incoming);
        let u2 = u * u;
        let u3 = u2 * u;
        let v = av * (2. * u3 - 3. * u2 + 1.)
            + bv * (-2. * u3 + 3. * u2)
            + m * (dt * (u3 - 2. * u2 + u))
            + n * (dt * (u3 - u2));
        let d = (av - bv) * ((6. * u2 - 6. * u) / dt)
            + m * (3. * u2 - 4. * u + 1.)
            + n * (3. * u2 - 2. * u);
        if path != Property::Rotation {
            return Ok((v, d));
        }
        let len = v.length();
        if len < 1e-10 || !len.is_finite() {
            return Err(format!("undefined cubic rotation at {time}"));
        }
        let q = v / len;
        Ok((q, (d - q * q.dot(d)) / len))
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Track {
    pub bone: usize,
    pub curves: BTreeMap<Property, Curve>,
}
impl Track {
    pub fn apply(&self, b: &mut Bone, time: f32) -> Result<()> {
        for (&path, curve) in &self.curves {
            let v = curve.sample(path, time)?.0;
            match path {
                Property::Translation => b.translation = v.truncate(),
                Property::Rotation => b.rotation = Quat::from_vec4(v),
                Property::Scale => b.scale = v.truncate(),
            }
        }
        Ok(())
    }
}
pub fn duration(tracks: &[Track]) -> f32 {
    tracks
        .iter()
        .flat_map(|t| t.curves.values())
        .filter_map(|c| c.keys.last())
        .map(|k| k.time)
        .fold(0., f32::max)
}
pub fn sample_bones(a: &Asset, clip: &str, time: f32, wrap: bool) -> Result<Vec<Bone>> {
    let tracks = a.clips.get(clip).ok_or("unknown clip")?;
    let end = duration(tracks);
    let time = if wrap && end > 0. && a.looping.contains(clip) {
        time.rem_euclid(end)
    } else {
        time
    };
    let mut bones = a.bones.clone();
    for track in tracks {
        track.apply(&mut bones[track.bone], time)?
    }
    Ok(bones)
}
