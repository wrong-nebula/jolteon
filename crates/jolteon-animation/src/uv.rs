// SPDX-FileCopyrightText: 2023 Blender Authors
// SPDX-License-Identifier: GPL-2.0-or-later
use crate::model::*;
use glam::{Mat2, Vec2};
use std::collections::{BTreeMap, BTreeSet};

/// A seam or a discontinuity at either end of a shared edge splits a UV chart.
pub fn islands(
    mesh: &Mesh,
    selected: &BTreeSet<String>,
    channel: Option<usize>,
) -> Vec<Vec<String>> {
    let mut neighbors: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (e, sides) in mesh.edges() {
        if sides.len() != 2 || mesh.seams.contains(&e) {
            continue;
        }
        let [(a, i), (b, j)] = [&sides[0], &sides[1]];
        if let Some(ch) = channel {
            let uv_edge = |id: &str, i: usize| {
                let f = &mesh.faces[id];
                let mut uv = [f.uv[ch][i], f.uv[ch][(i + 1) % f.vertices.len()]];
                if f.vertices[i] != e[0] {
                    uv.swap(0, 1)
                }
                uv
            };
            if uv_edge(a, *i) != uv_edge(b, *j) {
                continue;
            }
        }
        neighbors.entry(a.clone()).or_default().push(b.clone());
        neighbors.entry(b.clone()).or_default().push(a.clone());
    }
    let mut left = selected.clone();
    let mut groups = Vec::new();
    while let Some(seed) = left.pop_first() {
        let mut stack = vec![seed];
        let mut group = Vec::new();
        while let Some(id) = stack.pop() {
            for n in neighbors.get(&id).into_iter().flatten() {
                if left.remove(n) {
                    stack.push(n.clone())
                }
            }
            group.push(id);
        }
        groups.push(group);
    }
    groups
}

fn bounds(mesh: &Mesh, group: &[String], ch: usize) -> (Vec2, Vec2) {
    group
        .iter()
        .flat_map(|id| mesh.faces[id].uv[ch].iter())
        .fold(
            (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
            |(lo, hi), &p| (lo.min(p), hi.max(p)),
        )
}

pub fn unwrap(mesh: &mut Mesh, ids: &BTreeSet<String>, ch: usize) -> Result<()> {
    if ids.is_empty() {
        return Err("unwrap requires selected faces".into());
    }
    let positions: Vec<_> = mesh.positions.iter().map(|p| p.to_array()).collect();
    let mut indices = vec![];
    let mut seams = vec![];
    let mut polygons = vec![];
    let mut corners = vec![];
    for (polygon, id) in ids.iter().enumerate() {
        let face = &mesh.faces[id];
        for t in face.triangles(&mesh.positions)? {
            let v = t.map(|i| face.vertices[i]);
            seams.push([0, 1, 2].map(|i| mesh.seams.contains(&edge(v[i], v[(i + 1) % 3]))));
            indices.extend(v.map(|i| i as u32));
            polygons.push(polygon as u32);
            corners.extend(t.map(|i| (id, i)));
        }
    }
    let mut input = uvunwrap::MeshInput::new(&positions, &indices);
    input.seams = Some(&seams);
    input.polygons = Some(&polygons);
    let options = uvunwrap::Options {
        packing: uvunwrap::Packing::Fast,
        ..Default::default()
    };
    let atlas = uvunwrap::generate(&[input], &options).map_err(|e| e.to_string())?;
    if atlas.page_count != 1 {
        return Err("selected charts need multiple atlas pages".into());
    }
    let out = &atlas.meshes[0];
    let mut assigned = BTreeMap::new();
    for ((id, corner), &index) in corners.into_iter().zip(&out.indices) {
        let uv = Vec2::from(out.vertices[index as usize].uv);
        if assigned
            .insert((id, corner), uv)
            .is_some_and(|prev| prev != uv)
        {
            return Err(format!("nonplanar face {id} needs triangulation"));
        }
        mesh.faces.get_mut(id).unwrap().uv[ch][corner] = uv;
    }
    Ok(())
}

pub fn pack(mesh: &mut Mesh, ch: usize, res: u32, margin: u32) -> Result<()> {
    if res == 0 {
        return Err("resolution must be positive".into());
    }
    let groups = islands(mesh, &mesh.faces.keys().cloned().collect(), Some(ch));
    let boxes: Vec<_> = groups.iter().map(|g| bounds(mesh, g, ch)).collect();
    let sizes: Vec<_> = boxes.iter().map(|(lo, hi)| *hi - *lo).collect();
    let largest = sizes.iter().map(|s| s.max_element()).fold(0., f32::max);
    if largest <= 0. {
        return Err("empty UV extent".into());
    }
    let pad = margin as f32 / res as f32;
    let layout = |scale| {
        pack_boxes(
            &sizes
                .iter()
                .map(|&s| s * scale + 2. * pad)
                .collect::<Vec<_>>(),
        )
    };
    let (mut lo, mut hi) = (0., 1. / largest);
    for _ in 0..32 {
        let candidate = (lo + hi) * 0.5;
        if layout(candidate).0.max_element() <= 1. {
            lo = candidate
        } else {
            hi = candidate
        }
    }
    if lo == 0. {
        return Err("pixel margins exceed the atlas".into());
    }
    let origins = layout(lo).1;
    for ((group, (min, _)), origin) in groups.iter().zip(boxes).zip(origins) {
        for id in group {
            for p in &mut mesh.faces.get_mut(id).unwrap().uv[ch] {
                *p = (*p - min) * lo + origin + pad
            }
        }
    }
    Ok(())
}

fn chart_area(mesh: &Mesh, group: &[String], ch: usize) -> Result<(f32, f32)> {
    let (mut world, mut uv) = (0., 0.);
    for id in group {
        let f = &mesh.faces[id];
        for t in f.triangles(&mesh.positions)? {
            let [a, b, c] = t.map(|i| mesh.positions[f.vertices[i]]);
            world += (b - a).cross(c - a).length() * 0.5;
            uv += polygon_area(&t.map(|i| f.uv[ch][i]));
        }
    }
    Ok((world, uv))
}

/// Uniform-scale branch of Blender 4.5 uv_parametrizer_average (GPL-2.0-or-later).
/// Copyright 2023 Blender Authors. Keep each chart's original bounding-box midpoint.
/// Uniform island scaling adapted from Blender 4.5.0 uv_parametrizer_average.
pub fn average_scale(mesh: &mut Mesh, ch: usize) -> Result<()> {
    let groups = islands(mesh, &mesh.faces.keys().cloned().collect(), Some(ch));
    let areas: Vec<_> = groups
        .iter()
        .map(|g| chart_area(mesh, g, ch))
        .collect::<Result<_>>()?;
    let world: f32 = areas.iter().map(|a| a.0).sum();
    let uv: f32 = areas.iter().map(|a| a.1).sum();
    if world == 0. || uv == 0. {
        return Ok(());
    }
    for (g, (a, b)) in groups.iter().zip(areas) {
        if a == 0. || b == 0. {
            continue;
        }
        let scale = ((a / b) / (world / uv)).sqrt();
        let (lo, hi) = bounds(mesh, g, ch);
        let center = (lo + hi) * 0.5;
        for id in g {
            for p in &mut mesh.faces.get_mut(id).unwrap().uv[ch] {
                *p = center + (*p - center) * scale
            }
        }
    }
    Ok(())
}

pub fn transform(
    mesh: &mut Mesh,
    seed: &str,
    ch: usize,
    offset: Vec2,
    degrees: f32,
    scale: Vec2,
    density: Option<(u32, f32)>,
) -> Result<()> {
    let group = islands(mesh, &mesh.faces.keys().cloned().collect(), Some(ch))
        .into_iter()
        .find(|g| g.iter().any(|id| id == seed))
        .ok_or("unknown island seed")?;
    let (lo, hi) = bounds(mesh, &group, ch);
    let center = (lo + hi) * 0.5;
    let mut scale = scale;
    if let Some((res, texels)) = density {
        if res == 0 || !texels.is_finite() || texels <= 0. {
            return Err("invalid texel density or resolution".into());
        }
        let (world, uv) = chart_area(mesh, &group, ch)?;
        if uv <= 0. {
            return Err("zero UV area".into());
        }
        scale *= texels / res as f32 * (world / uv).sqrt();
    }
    let rot = Mat2::from_angle(degrees.to_radians());
    for id in group {
        for p in &mut mesh.faces.get_mut(&id).unwrap().uv[ch] {
            *p = center + rot * ((*p - center) * scale) + offset;
        }
    }
    Ok(())
}

fn polygon_area(p: &[Vec2]) -> f32 {
    p[1..]
        .windows(2)
        .map(|w| (w[0] - p[0]).perp_dot(w[1] - p[0]))
        .sum::<f32>()
        .abs()
        * 0.5
}

fn overlap(a: &[Vec2; 3], b: &[Vec2; 3]) -> bool {
    let origin = a[0].as_dvec2();
    let a = a.map(|v| v.as_dvec2() - origin);
    let b = b.map(|v| v.as_dvec2() - origin);
    [a, b].into_iter().all(|t| {
        (0..3).all(|i| {
            let axis = (t[i] - t[(i + 1) % 3]).perp().normalize_or_zero();
            let range = |tri: &[glam::DVec2; 3]| {
                tri.iter()
                    .map(|p| p.dot(axis))
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                        (lo.min(p), hi.max(p))
                    })
            };
            let (al, ah) = range(&a);
            let (bl, bh) = range(&b);
            ah.min(bh) - al.max(bl) > 1e-7
        })
    })
}

fn point_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let d = b - a;
    let t = if d.length_squared() > 0. {
        ((p - a).dot(d) / d.length_squared()).clamp(0., 1.)
    } else {
        0.
    };
    p.distance(a + d * t)
}
pub fn lightmap(mesh: &Mesh, ch: usize, res: u32, margin: u32) -> Result<Vec<String>> {
    if res == 0 || ch >= mesh.channels() {
        return Err("invalid lightmap channel or resolution".into());
    }
    let pad = margin as f32 / res as f32;
    let mut warnings = BTreeSet::new();
    let mut tris = Vec::new();
    for (chart, group) in islands(mesh, &mesh.faces.keys().cloned().collect(), Some(ch))
        .into_iter()
        .enumerate()
    {
        for id in group {
            let f = &mesh.faces[&id];
            for t in f.triangles(&mesh.positions)? {
                let pts = t.map(|i| f.uv[ch][i]);
                let lo = pts[0].min(pts[1]).min(pts[2]);
                let hi = pts[0].max(pts[1]).max(pts[2]);
                if lo.min_element() < 0. || hi.max_element() > 1. {
                    warnings.insert(format!("{id}: outside atlas"));
                } else if lo.min_element() + 1e-6 < pad || hi.max_element() > 1. - pad + 1e-6 {
                    warnings.insert(format!("{id}: insufficient border padding"));
                }
                if polygon_area(&pts) < 1e-10 {
                    warnings.insert(format!("{id}: zero UV area"));
                    continue;
                }
                tris.push((lo.x, hi.x, chart, id.clone(), pts));
            }
        }
    }
    tris.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (i, (_, x, chart, id, a)) in tris.iter().enumerate() {
        for (left, _, other, j, b) in &tris[i + 1..] {
            if *left > *x + pad {
                break;
            }
            if overlap(a, b) {
                warnings.insert(format!("{id} / {j}: overlap"));
            } else if chart != other
                && pad > 0.
                && [(a, b), (b, a)].into_iter().any(|(p, q)| {
                    p.iter().any(|v| {
                        (0..3).any(|k| point_segment(*v, q[k], q[(k + 1) % 3]) + 1e-6 < pad)
                    })
                })
            {
                warnings.insert(format!("{id} / {j}: insufficient island padding"));
            }
        }
    }
    Ok(warnings.into_iter().collect())
}

/// Non-rotating rectangle placement from Blender 4.5.0 pack_islands_alpaca_turbo.
fn pack_boxes(boxes: &[Vec2]) -> (Vec2, Vec<Vec2>) {
    let mut order: Vec<_> = (0..boxes.len()).collect();
    let area = |i: usize| boxes[i].x * boxes[i].y;
    order.sort_by(|&a, &b| area(b).total_cmp(&area(a)));
    let mut origins = vec![Vec2::ZERO; boxes.len()];
    let (mut extent, mut cursor) = (Vec2::ZERO, Vec2::ZERO);
    let mut vertical = false;
    for i in order {
        let size = boxes[i];
        let restart = if vertical {
            cursor.y + size.y > extent.y
        } else {
            cursor.x + size.x > extent.x
        };
        if restart {
            vertical = extent.x < extent.y;
            cursor = if vertical {
                Vec2::new(extent.x, 0.)
            } else {
                Vec2::new(0., extent.y)
            };
        }
        origins[i] = cursor;
        extent = extent.max(cursor + size);
        if vertical {
            cursor.y += size.y
        } else {
            cursor.x += size.x
        }
    }
    (extent, origins)
}
