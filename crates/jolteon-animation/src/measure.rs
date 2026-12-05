//! Sample authored joint transforms, including the exact clip endpoint, without wrapping.
use crate::{
    animation::{self, Axis},
    model::*,
    playback::frame_count,
};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub fps: u16,
    pub joints: Vec<String>,
    #[serde(default)]
    pub relative_to: Option<String>,
    #[serde(default)]
    pub transforms: bool,
    #[serde(default)]
    pub crossings: Vec<Pair>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Pair {
    first: String,
    second: String,
    axis: Axis,
}

#[derive(Serialize)]
pub struct Range {
    min: Vec3,
    max: Vec3,
    pub range: Vec3,
}

#[derive(Default)]
struct Crossings {
    last: Option<(f32, f32)>,
    first_sign: Option<f32>,
    starts_at_zero: bool,
    zero_since: Option<f32>,
    times: Vec<f32>,
}
impl Crossings {
    fn push(&mut self, time: f32, v: f32) {
        if v == 0. {
            self.zero_since.get_or_insert(time);
            if time == 0. {
                self.starts_at_zero = true;
            }
            return;
        }
        self.first_sign.get_or_insert(v.signum());
        if let Some((t, prev)) = self.last {
            if prev.signum() != v.signum() {
                self.times.push(
                    self.zero_since
                        .unwrap_or(t + (time - t) * (-prev) / (v - prev)),
                );
            }
        }
        self.zero_since = None;
        self.last = Some((time, v));
    }
    fn finish(mut self, pair: &Pair, looping: bool, end: f32) -> Value {
        if looping
            && self.starts_at_zero
            && self.zero_since.is_some()
            && self.last.map(|(_, v)| v.signum()) != self.first_sign
        {
            self.times.insert(0, 0.);
        }
        let mut intervals: Vec<_> = self.times.windows(2).map(|p| p[1] - p[0]).collect();
        if looping {
            if let (Some(first), Some(last)) = (self.times.first(), self.times.last()) {
                intervals.push(end - last + first);
            }
        }
        json!({"pair":pair,"times_seconds":self.times,"intervals_seconds":intervals})
    }
}
#[derive(Serialize)]
pub struct Measurement {
    clip: String,
    duration_seconds: f32,
    fps: u16,
    sample_count: u32,
    coordinate_system: &'static str,
    space: &'static str,
    relative_to: Option<String>,
    joint_order: Vec<String>,
    pub positions: BTreeMap<String, Range>,
    crossings: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frames: Option<Vec<Value>>,
}
fn pose(a: &Asset, clip: &str, time: f32, relative: Option<usize>) -> Result<(Vec<Mat4>, Mat4)> {
    let m = world_matrices(&animation::sample_bones(a, clip, time, false)?);
    let basis = if let Some(i) = relative {
        if m[i].determinant() == 0. {
            return Err(format!("singular reference joint at {time}s"));
        }
        m[i].inverse()
    } else {
        Mat4::IDENTITY
    };
    Ok((m, basis))
}

#[derive(Default, Serialize)]
pub struct Peak {
    distance_m: f32,
    seconds: f32,
}
/// Compare positions at the same instant, including the exact endpoint. Short clips hold their last pose.
pub fn peak_differences(
    a: &Asset,
    names: [&str; 2],
    ends: [f32; 2],
    request: &Request,
) -> Result<BTreeMap<String, Peak>> {
    let end = ends[0].max(ends[1]);
    let intervals = frame_count(end, request.fps)?;
    let relative = request
        .relative_to
        .as_ref()
        .map(|n| animation::joint_index(a, n))
        .transpose()?;
    let mut peaks = request
        .joints
        .iter()
        .map(|j| Ok((j, animation::joint_index(a, j)?, Peak::default())))
        .collect::<Result<Vec<_>>>()?;
    for tick in 0..=if end == 0. { 0 } else { intervals } {
        let time = (tick as f32 / f32::from(request.fps)).min(end);
        let (left, l) = pose(a, names[0], time.min(ends[0]), relative)?;
        let (right, r) = pose(a, names[1], time.min(ends[1]), relative)?;
        for (_, i, peak) in &mut peaks {
            let p = l.transform_point3(left[*i].w_axis.truncate());
            let q = r.transform_point3(right[*i].w_axis.truncate());
            let distance = p.distance(q);
            if !distance.is_finite() {
                return Err(format!("nonfinite joint difference at {time}s"));
            }
            if distance > peak.distance_m {
                *peak = Peak {
                    distance_m: distance,
                    seconds: time,
                };
            }
        }
    }
    Ok(peaks.into_iter().map(|(n, _, p)| (n.clone(), p)).collect())
}
pub fn sample(
    a: &Asset,
    clip: &str,
    request: &Request,
    include_frames: bool,
) -> Result<Measurement> {
    let end = animation::duration(
        a.clips
            .get(clip)
            .ok_or_else(|| format!("unknown clip '{clip}'"))?,
    );
    let intervals = frame_count(end, request.fps)?;
    let count = if end == 0. { 1 } else { intervals + 1 };
    if request.joints.is_empty()
        || request.joints.iter().collect::<BTreeSet<_>>().len() != request.joints.len()
    {
        return Err("specify one or more distinct joint names".into());
    }
    if include_frames && u64::from(count) * request.joints.len() as u64 > 1_000_000 {
        return Err("batch exceeds one million joint samples; reduce the rate or selection".into());
    }
    let joints = request
        .joints
        .iter()
        .map(|j| animation::joint_index(a, j))
        .collect::<Result<Vec<_>>>()?;
    let relative = request
        .relative_to
        .as_ref()
        .map(|n| animation::joint_index(a, n))
        .transpose()?;
    let mut crossings = Vec::new();
    for pair in &request.crossings {
        if pair.axis.index() >= 3 || pair.first == pair.second {
            return Err("a crossing requires two different joints and an x, y or z axis".into());
        }
        crossings.push((
            animation::joint_index(a, &pair.first)?,
            animation::joint_index(a, &pair.second)?,
            Crossings::default(),
        ));
    }
    let mut bounds =
        vec![(Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)); joints.len()];
    let mut frames = include_frames.then(Vec::new);
    for frame in 0..count {
        let t = if frame + 1 == count {
            end
        } else {
            frame as f32 / f32::from(request.fps)
        };
        let (m, basis) = pose(a, clip, t, relative)?;
        let mut positions = Vec::new();
        let mut matrices = Vec::new();
        for (&i, (min, max)) in joints.iter().zip(&mut bounds) {
            let matrix = basis * m[i];
            if !matrix.is_finite() {
                return Err(format!("nonfinite joint transform at {t}s"));
            }
            let p = matrix.w_axis.truncate();
            *min = min.min(p);
            *max = max.max(p);
            if include_frames {
                positions.push(p);
                if request.transforms {
                    matrices.push(matrix.to_cols_array());
                }
            }
        }
        for (pair, (i, j, state)) in request.crossings.iter().zip(&mut crossings) {
            let delta = basis.transform_vector3((m[*i].w_axis - m[*j].w_axis).truncate());
            if !delta.is_finite() {
                return Err(format!("nonfinite separation at {t}s"));
            }
            state.push(t, delta[pair.axis.index()]);
        }
        if let Some(frames) = &mut frames {
            let mut row = json!({"seconds":t,"positions":positions});
            if request.transforms {
                row["matrices"] = json!(matrices);
            }
            frames.push(row);
        }
    }
    let positions = request
        .joints
        .iter()
        .cloned()
        .zip(bounds.into_iter().map(|(min, max)| Range {
            min,
            max,
            range: max - min,
        }))
        .collect();
    let crossings = crossings
        .into_iter()
        .zip(&request.crossings)
        .map(|((_, _, state), pair)| state.finish(pair, a.looping.contains(clip), end))
        .collect();
    Ok(Measurement {
        clip: clip.into(),
        duration_seconds: end,
        fps: request.fps,
        sample_count: count,
        coordinate_system: "right-handed, Y-up, metres, ordered XYZ",
        space: if relative.is_some() { "joint" } else { "model" },
        relative_to: request.relative_to.clone(),
        joint_order: request.joints.clone(),
        positions,
        crossings,
        frames,
    })
}
