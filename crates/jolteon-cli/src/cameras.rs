//! Multi-camera flight path parser (`--cameras flight.json`) and frame path formatting.
use jolteon_cpu::loaders::{parse_json, JVal};
use jolteon_ir::{Camera, LensDistortion, Vec3};
use std::path::Path;

/// One frame in a camera trajectory, overriding any subset of the base camera and output paths.
#[derive(Clone, Debug)]
pub struct CameraFrame {
    pub camera: Camera,
    pub seed: Option<u32>,
    pub out_png: Option<String>,
    pub out_exr: Option<String>,
}

/// Parse a flight-path JSON file (either `[ {...}, ... ]` or `{ "cameras"|"frames": [ ... ] }`).
pub fn load_camera_frames(
    path: &Path,
    base: &Camera,
    aspect: f32,
) -> Result<Vec<CameraFrame>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("read cameras '{}': {e}", path.display()))?;
    let root = parse_json(&raw).map_err(|e| format!("parse cameras '{}': {e}", path.display()))?;
    let list = match &root {
        JVal::Arr(arr) => arr.as_slice(),
        JVal::Obj(_) => root
            .get("cameras")
            .or_else(|| root.get("frames"))
            .and_then(|v| match v {
                JVal::Arr(arr) => Some(arr.as_slice()),
                _ => None,
            })
            .ok_or_else(|| {
                format!(
                    "cameras '{}': expected a JSON array or an object with a 'cameras'/'frames' array",
                    path.display()
                )
            })?,
        _ => {
            return Err(format!(
                "cameras '{}': expected a JSON array or object",
                path.display()
            ));
        }
    };
    if list.is_empty() {
        return Err(format!("cameras '{}': camera list is empty", path.display()));
    }

    let mut frames = Vec::with_capacity(list.len());
    for (idx, item) in list.iter().enumerate() {
        let mut cam = *base;
        if let Some(p) = item.get("pos").and_then(JVal::as_vec3) {
            cam.pos = Vec3::from_array(p);
        }
        if let Some(t) = item.get("target").and_then(JVal::as_vec3) {
            cam.target = Vec3::from_array(t);
        } else if let Some(d) = item.get("dir").and_then(JVal::as_vec3) {
            let dir = Vec3::from_array(d);
            if dir.len_sq() > 1e-8 {
                cam.target = cam.pos + dir.normalize();
            }
        }
        if let Some(u) = item.get("up").and_then(JVal::as_vec3) {
            let up = Vec3::from_array(u);
            if up.len_sq() > 1e-8 {
                cam.up = up.normalize();
            }
        }
        if let Some(fov) = item.get("fov").or_else(|| item.get("fov_y_deg")).and_then(JVal::as_f32) {
            cam.fov_y_deg = fov.clamp(5.0, 140.0);
            cam.fov_from_lens = false;
        }
        if let Some(lens) = item
            .get("lens")
            .or_else(|| item.get("focal_length_mm"))
            .and_then(JVal::as_f32)
        {
            let sensor = item
                .get("sensor")
                .or_else(|| item.get("sensor_width_mm"))
                .and_then(JVal::as_f32)
                .unwrap_or(cam.sensor_width_mm);
            cam.set_lens_mm(lens, sensor, aspect);
        }
        if let Some(sh) = item.get("shift").and_then(|v| match v {
            JVal::Arr(a) if a.len() >= 2 => Some([a[0].as_f32()?, a[1].as_f32()?]),
            _ => None,
        }) {
            cam.shift_x = sh[0];
            cam.shift_y = sh[1];
        }
        if let Some(sx) = item.get("shift_x").and_then(JVal::as_f32) {
            cam.shift_x = sx;
        }
        if let Some(sy) = item.get("shift_y").and_then(JVal::as_f32) {
            cam.shift_y = sy;
        }
        if let Some(fs) = item.get("fstop").or_else(|| item.get("f_stop")).and_then(JVal::as_f32) {
            cam.f_stop = fs.max(0.0);
        }
        if let Some(fd) = item
            .get("focus")
            .or_else(|| item.get("focus_distance"))
            .and_then(JVal::as_f32)
        {
            cam.focus_distance = fd.max(0.01);
        }
        if let Some(near) = item.get("near").or_else(|| item.get("z_near")).and_then(JVal::as_f32) {
            if !(near.is_finite() && near > 0.0) {
                return Err(format!("cameras frame {idx}: invalid near={near}"));
            }
            cam.z_near = near;
        }
        if let Some(far_val) = item.get("far").or_else(|| item.get("z_far")) {
            let far = match far_val {
                JVal::Str(s) if s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("infinity") => {
                    f32::INFINITY
                }
                _ => far_val
                    .as_f32()
                    .ok_or_else(|| format!("cameras frame {idx}: invalid far value"))?,
            };
            if !(far.is_infinite() || (far.is_finite() && far > cam.z_near)) {
                return Err(format!(
                    "cameras frame {idx}: need 0 < near < far, got near={} far={far}",
                    cam.z_near
                ));
            }
            cam.z_far = far;
        }
        parse_distortion(item, &mut cam.distortion)
            .map_err(|e| format!("cameras frame {idx}: {e}"))?;
        cam.sync_lens_fov(aspect);

        let seed = item.get("seed").and_then(JVal::as_usize).map(|s| s as u32);
        let out_png = item.get("out").and_then(JVal::as_str).map(String::from);
        let out_exr = item.get("exr").and_then(JVal::as_str).map(String::from);
        frames.push(CameraFrame { camera: cam, seed, out_png, out_exr });
    }
    Ok(frames)
}

fn parse_distortion(item: &JVal, dst: &mut LensDistortion) -> Result<(), String> {
    if let Some(dval) = item.get("distortion") {
        match dval {
            JVal::Arr(arr) => {
                let mut vals = [0.0f32; 6];
                if arr.len() > 6 {
                    return Err("distortion array accepts at most 6 values [k1,k2,k3,k4,p1,p2]".into());
                }
                for (i, v) in arr.iter().enumerate() {
                    vals[i] = v.as_f32().ok_or("distortion array entries must be numbers")?;
                }
                *dst = LensDistortion {
                    k1: vals[0],
                    k2: vals[1],
                    k3: vals[2],
                    k4: vals[3],
                    p1: vals[4],
                    p2: vals[5],
                };
            }
            JVal::Obj(_) => {
                if let Some(v) = dval.get("k1").and_then(JVal::as_f32) { dst.k1 = v; }
                if let Some(v) = dval.get("k2").and_then(JVal::as_f32) { dst.k2 = v; }
                if let Some(v) = dval.get("k3").and_then(JVal::as_f32) { dst.k3 = v; }
                if let Some(v) = dval.get("k4").and_then(JVal::as_f32) { dst.k4 = v; }
                if let Some(v) = dval.get("p1").and_then(JVal::as_f32) { dst.p1 = v; }
                if let Some(v) = dval.get("p2").and_then(JVal::as_f32) { dst.p2 = v; }
            }
            _ => return Err("distortion must be an array or object".into()),
        }
    }
    if let Some(v) = item.get("k1").and_then(JVal::as_f32) { dst.k1 = v; }
    if let Some(v) = item.get("k2").and_then(JVal::as_f32) { dst.k2 = v; }
    if let Some(v) = item.get("k3").and_then(JVal::as_f32) { dst.k3 = v; }
    if let Some(v) = item.get("k4").and_then(JVal::as_f32) { dst.k4 = v; }
    if let Some(v) = item.get("p1").and_then(JVal::as_f32) { dst.p1 = v; }
    if let Some(v) = item.get("p2").and_then(JVal::as_f32) { dst.p2 = v; }
    Ok(())
}

/// Parse a CLI `--distortion k1,k2[,k3,k4,p1,p2]` list.
pub fn parse_distortion_csv(raw: &str) -> Result<LensDistortion, String> {
    let parts: Vec<f32> = raw
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| format!("invalid --distortion '{raw}': expected comma-separated numbers"))?;
    if parts.is_empty() || parts.len() > 6 || parts.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "invalid --distortion '{raw}': expected 1 to 6 finite numbers (k1,k2,k3,k4,p1,p2)"
        ));
    }
    let mut vals = [0.0f32; 6];
    vals[..parts.len()].copy_from_slice(&parts);
    Ok(LensDistortion {
        k1: vals[0],
        k2: vals[1],
        k3: vals[2],
        k4: vals[3],
        p1: vals[4],
        p2: vals[5],
    })
}

/// Expand a frame output template such as `frame_%05d.png`, `frame_{}.png`, or `frame.png`.
pub fn format_frame_path(template: &str, index: usize, total: usize) -> String {
    if let Some(pct) = template.find('%') {
        let rest = &template[pct + 1..];
        let mut digits_end = 0;
        for (i, ch) in rest.char_indices() {
            if ch.is_ascii_digit() {
                digits_end = i + 1;
            } else if ch == 'd' {
                let width: usize = rest[..digits_end].parse().unwrap_or(0);
                let num = format!("{index:0width$}");
                return format!("{}{}{}", &template[..pct], num, &rest[i + 1..]);
            } else {
                break;
            }
        }
    }
    if template.contains("{index}") {
        return template.replace("{index}", &index.to_string());
    }
    if template.contains("{}") {
        return template.replacen("{}", &index.to_string(), 1);
    }
    if total <= 1 {
        return template.to_string();
    }
    match template.rfind('.') {
        Some(dot) => format!("{}_{index:05}{}", &template[..dot], &template[dot..]),
        None => format!("{template}_{index:05}"),
    }
}

/// Parse `FIRST..LAST` or `FIRST..LAST:STEP`, both ends included.
pub fn parse_frame_range(text: &str) -> Option<(i32, i32, i32)> {
    let (range, step) = text.split_once(':').unwrap_or((text, "1"));
    let (first, last) = range.split_once("..")?;
    let (first, last, step) = (first.parse().ok()?, last.parse().ok()?, step.parse().ok()?);
    (first <= last && step > 0).then_some((first, last, step))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_frame_path_handles_printf_braces_and_suffix() {
        assert_eq!(format_frame_path("out/frame_%05d.png", 7, 100), "out/frame_00007.png");
        assert_eq!(format_frame_path("out/f_%d.exr", 12, 20), "out/f_12.exr");
        assert_eq!(format_frame_path("out/f_{}.png", 3, 10), "out/f_3.png");
        assert_eq!(format_frame_path("out/frame.png", 4, 10), "out/frame_00004.png");
        assert_eq!(format_frame_path("out/frame.png", 0, 1), "out/frame.png");
    }

    #[test]
    fn frame_ranges() {
        assert_eq!(parse_frame_range("1..48"), Some((1, 48, 1)));
        assert_eq!(parse_frame_range("-4..10:2"), Some((-4, 10, 2)));
        assert_eq!(parse_frame_range("9..3"), None);
        assert_eq!(parse_frame_range("5"), None);
    }

    #[test]
    fn parse_distortion_csv_accepts_partial_and_full_lists() {
        let d = parse_distortion_csv("-0.2,0.05").unwrap();
        assert_eq!(d, LensDistortion { k1: -0.2, k2: 0.05, k3: 0.0, k4: 0.0, p1: 0.0, p2: 0.0 });
        let full = parse_distortion_csv("-0.1,0.02,-0.003,0.0004,0.001,-0.002").unwrap();
        assert_eq!(full.p1, 0.001);
        assert_eq!(full.p2, -0.002);
        assert!(parse_distortion_csv("1,2,3,4,5,6,7").is_err());
    }
}
