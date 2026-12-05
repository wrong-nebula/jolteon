use crate::{
    animation::{self, Axis, ComponentKey, Property},
    model::*,
};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Edit {
    DuplicateClip {
        source: String,
        clip: String,
    },
    PatchComponent {
        clip: String,
        joint: String,
        path: Property,
        axis: Axis,
        keys: Vec<ComponentKey>,
    },
}

pub fn apply(asset: &mut Asset, ops: Vec<Edit>) -> Result<Vec<Value>> {
    if ops.is_empty() {
        return Err("expected at least one clip edit".into());
    }
    let mut changes = Vec::new();
    for op in ops {
        match op {
            Edit::DuplicateClip { source, clip } => {
                if clip.is_empty() || asset.clips.contains_key(&clip) {
                    return Err(format!("expected a new nonempty clip name, got '{clip}'"));
                }
                let tracks = asset
                    .clips
                    .get(&source)
                    .ok_or_else(|| format!("unknown clip '{source}'"))?
                    .clone();
                asset.clips.insert(clip.clone(), tracks);
                let looping = asset.looping.contains(&source);
                if looping {
                    asset.looping.insert(clip.clone());
                }
                changes.push(
                    json!({"op":"duplicate_clip","source":source,"clip":clip,"looping":looping}),
                );
            }
            Edit::PatchComponent {
                clip,
                joint,
                path,
                axis,
                keys,
            } => {
                let bone = animation::joint_index(asset, &joint)?;
                let curve = asset
                    .clips
                    .get_mut(&clip)
                    .and_then(|tracks| tracks.iter_mut().find(|t| t.bone == bone))
                    .and_then(|t| t.curves.get_mut(&path))
                    .ok_or_else(|| format!("missing curve '{clip}' / '{joint}' / {path:?}"))?;
                let updates = curve.patch_component(path, axis, keys)?;
                changes.push(json!({"op":"patch_component","clip":clip,"joint":joint,"path":path,"axis":axis,"changed_keys":updates}));
            }
        }
    }
    asset.validate()?;
    Ok(changes)
}
