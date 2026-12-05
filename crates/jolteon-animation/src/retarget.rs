//! Bake model-space rest-relative joint rotations onto a destination rig.
use crate::animation::{
    duration, joint_index, sample_bones, Interpolation, Point, Property, Track,
};
use crate::model::{Asset, Bone, Result};
use glam::{Mat4, Quat};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mapping {
    /// Source joint name to destination joint name. Unmapped destination joints keep their local rest pose.
    joints: BTreeMap<String, String>,
    #[serde(default = "identity")]
    alignment: Quat,
    #[serde(default = "one")]
    translation_scale: f32,
}
fn identity() -> Quat {
    Quat::IDENTITY
}
fn one() -> f32 {
    1.
}
fn world_rotations(bones: &[Bone]) -> Vec<Quat> {
    let mut world = Vec::with_capacity(bones.len());
    for b in bones {
        world.push(b.parent.map_or(b.rotation, |p| world[p] * b.rotation))
    }
    world
}
fn parent_matrix(matrices: &[Mat4], b: &Bone) -> Mat4 {
    b.parent.map_or(Mat4::IDENTITY, |p| matrices[p])
}

pub fn transfer(
    src: &Asset,
    clip: &str,
    target: &mut Asset,
    map: Mapping,
    name: &str,
    fps: u16,
    warnings: &mut Vec<Value>,
) -> Result<()> {
    let tracks = src.clips.get(clip).ok_or("unknown source clip")?;
    if name.is_empty() || target.clips.contains_key(name) {
        return Err("choose a new destination clip name".into());
    }
    if fps == 0
        || !map.translation_scale.is_finite()
        || map.translation_scale <= 0.
        || !map.alignment.is_normalized()
        || map.joints.is_empty()
    {
        return Err("invalid retarget settings or empty joint map".into());
    }
    let mut sources = BTreeSet::new();
    let mut pairs = BTreeMap::new();
    for (from, to) in map.joints {
        let i = joint_index(src, &from)?;
        let j = joint_index(target, &to)?;
        if pairs.insert(j, i).is_some() {
            return Err(format!("multiple sources mapped to '{to}'"));
        }
        sources.insert(i);
    }
    for t in tracks.iter().filter(|t| !sources.contains(&t.bone)) {
        warnings.push(
            json!({"code":"unmapped_animated_joint","clip":clip,"joint":src.bones[t.bone].name}),
        );
    }
    let end = duration(tracks);
    let frames = crate::playback::frame_count(end, fps)?;
    let mut times: Vec<f32> = (0..frames).map(|i| i as f32 / f32::from(fps)).collect();
    times.push(end);
    for c in tracks.iter().flat_map(|t| t.curves.values()) {
        for (i, k) in c.keys.iter().enumerate() {
            times.push(k.time);
            if i > 0 && c.interpolation == Interpolation::Step && k.time > 0. {
                times.push(k.time.next_down());
            }
        }
    }
    times.sort_by(f32::total_cmp);
    times.dedup();
    let src_rest = world_rotations(&src.bones);
    let dst_rest = world_rotations(&target.bones);
    let src_bind = src.bind_matrices();
    let dst_bind = target.bind_matrices();
    let mut result: BTreeMap<usize, Track> = pairs
        .keys()
        .map(|&bone| {
            (
                bone,
                Track {
                    bone,
                    curves: BTreeMap::new(),
                },
            )
        })
        .collect();
    for time in times {
        let posed = sample_bones(src, clip, time, false)?;
        let src_rot = world_rotations(&posed);
        let mut world = Vec::<Quat>::with_capacity(target.bones.len());
        for (j, b) in target.bones.iter().enumerate() {
            let parent = b.parent.map_or(Quat::IDENTITY, |p| world[p]);
            let Some(&i) = pairs.get(&j) else {
                world.push(parent * b.rotation);
                continue;
            };
            let delta =
                map.alignment * src_rot[i] * src_rest[i].inverse() * map.alignment.inverse();
            let global = (delta * dst_rest[j]).normalize();
            world.push(global);
            let local = (parent.inverse() * global).normalize();
            let offset = parent_matrix(&src_bind, &src.bones[i])
                .transform_vector3(posed[i].translation - src.bones[i].translation);
            let translation = b.translation
                + parent_matrix(&dst_bind, b)
                    .inverse()
                    .transform_vector3(map.alignment * offset * map.translation_scale);
            let scale = b.scale * (posed[i].scale / src.bones[i].scale);
            let curves = &mut result.get_mut(&j).unwrap().curves;
            for (p, value) in [
                (Property::Rotation, local.to_array().to_vec()),
                (Property::Translation, translation.to_array().to_vec()),
                (Property::Scale, scale.to_array().to_vec()),
            ] {
                curves
                    .entry(p)
                    .or_default()
                    .keys
                    .push(Point::new(time, value));
            }
        }
    }
    target
        .clips
        .insert(name.into(), result.into_values().collect());
    if src.looping.contains(clip) {
        target.looping.insert(name.into());
    }
    target.validate()
}
