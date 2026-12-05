use crate::animation::{Interpolation, Property};
use crate::files::ResourceDir;
use crate::model::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::{Mat4, Vec3};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Default)]
struct Buffer {
    bytes: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}
impl Buffer {
    fn view(&mut self, bytes: &[u8]) -> usize {
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.push(0)
        }
        let i = self.views.len();
        self.views
            .push(json!({"buffer":0,"byteOffset":self.bytes.len(),"byteLength":bytes.len()}));
        self.bytes.extend(bytes);
        i
    }
    fn floats(&mut self, values: &[f32], kind: &str, width: usize, bounds: bool) -> usize {
        let v = self.view(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let mut item =
            json!({"bufferView":v,"componentType":5126,"count":values.len()/width,"type":kind});
        if bounds {
            let range = |i, reduce: fn(f32, f32) -> f32| {
                values
                    .iter()
                    .copied()
                    .skip(i)
                    .step_by(width)
                    .reduce(reduce)
                    .unwrap()
            };
            item["min"] = json!((0..width).map(|i| range(i, f32::min)).collect::<Vec<_>>());
            item["max"] = json!((0..width).map(|i| range(i, f32::max)).collect::<Vec<_>>());
        }
        self.accessors.push(item);
        self.accessors.len() - 1
    }
    fn joints(&mut self, values: &[u16]) -> usize {
        let v = self.view(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        self.accessors.push(
            json!({"bufferView":v,"componentType":5123,"count":values.len()/4,"type":"VEC4"}),
        );
        self.accessors.len() - 1
    }
}

pub fn texture(asset: &Asset, dir: &ResourceDir, path: &str) -> std::io::Result<Vec<u8>> {
    match asset.images.get(path) {
        Some(data) => STANDARD.decode(data).map_err(std::io::Error::other),
        None => dir.read(path),
    }
}

pub fn export(asset: &Asset, dir: &ResourceDir, warnings: &mut Vec<Value>) -> Result<Vec<u8>> {
    let mut buf = Buffer::default();
    let (mut materials, mut images, mut textures) = (Vec::new(), Vec::new(), Vec::new());
    let mut known = BTreeMap::new();
    let mut variants = BTreeMap::new();
    for (slot, mat) in asset.materials.iter().enumerate() {
        let mut material = json!({"name":mat.name,"doubleSided":mat.two_sided,"alphaMode":if mat.masked{"MASK"}else{"OPAQUE"},
            "pbrMetallicRoughness":{"baseColorFactor":mat.color,"roughnessFactor":mat.roughness,"metallicFactor":mat.metallic}});
        for (role, b) in &mat.textures {
            let affected: Vec<_> = asset
                .meshes
                .iter()
                .filter(|m| {
                    !jolteon_cpu::loaders::is_collision_hull_name(&m.name)
                        && m.faces.values().any(|f| f.material == slot)
                })
                .collect();
            if affected.is_empty() {
                continue;
            }

            for m in affected {
                if b.channel >= m.channels() {
                    warnings.push(json!({"code":"missing_uv_channel","mesh":m.name,"slot":mat.name,"texture":b.path,"channel":b.channel}));
                }
            }

            let key = match role.as_str() {
                "color" => "baseColorTexture",
                "normal" => "normalTexture",
                "occlusion" => "occlusionTexture",
                "metallic_roughness" => "metallicRoughnessTexture",
                _ => {
                    warnings.push(
                        json!({"code":"unsupported_material_input","slot":mat.name,"input":role}),
                    );
                    continue;
                }
            };
            let tex = if let Some(&i) = known.get(&b.path) {
                i
            } else {
                let bytes = match texture(asset, dir, &b.path) {
                    Ok(v) => v,
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                        return Err(format!("{} / {}: {e}", mat.name, b.path))
                    }
                    Err(e) => {
                        warnings.push(json!({"code":"unreadable_texture","slot":mat.name,"texture":b.path,"message":e.to_string()}));
                        continue;
                    }
                };
                let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                    "image/png"
                } else if bytes.starts_with(&[255, 216, 255]) {
                    "image/jpeg"
                } else {
                    warnings.push(
                        json!({"code":"unsupported_texture","slot":mat.name,"texture":b.path}),
                    );
                    continue;
                };
                let i = images.len();
                images.push(json!({"name":b.path,"bufferView":buf.view(&bytes),"mimeType":mime}));
                textures.push(json!({"source":i}));
                known.insert(b.path.clone(), i);
                i
            };
            let info = json!({"index":tex,"texCoord":b.channel});
            if role == "color" || role == "metallic_roughness" {
                material["pbrMetallicRoughness"][key] = info
            } else {
                material[key] = info
            }
        }
        materials.push(material);
    }
    let (mut nodes, mut meshes, mut roots) = (Vec::new(), Vec::new(), Vec::new());
    let mut skins = Vec::new();
    for m in &asset.meshes {
        let mut prims = Vec::new();
        for slot in 0..asset.materials.len() {
            let (mut pos, mut normals, mut uvs) =
                (Vec::new(), Vec::new(), vec![Vec::new(); m.channels()]);
            let (mut joints, mut weights) = (Vec::new(), Vec::new());
            let mut vertices = BTreeMap::new();
            let mut indices = Vec::new();
            let normal_uv = asset.materials[slot]
                .textures
                .get("normal")
                .map(|b| b.channel);
            let surface = crate::tangent::Surface::new(m, slot, normal_uv)?;
            let mut tangents = vec![];
            for (i, &(f, t)) in surface.triangles.iter().enumerate() {
                let normal = f.normal(&m.positions);
                for (j, c) in t.into_iter().enumerate() {
                    let tangent = surface.tangents.get(i).map(|ts| ts[j].to_array());
                    let v = f.vertices[c];
                    let n = f.normals.get(c).copied().unwrap_or(normal);
                    let key = (
                        v,
                        n.to_array().map(f32::to_bits),
                        tangent.map(|v| v.map(f32::to_bits)),
                        f.uv.iter()
                            .map(|u| u[c].to_array().map(f32::to_bits))
                            .collect::<Vec<_>>(),
                    );
                    let next = u32::try_from(vertices.len()).map_err(|_| "too many vertices")?;
                    if let Some(&index) = vertices.get(&key) {
                        indices.push(index);
                        continue;
                    }
                    vertices.insert(key, next);
                    indices.push(next);
                    if let Some(t) = tangent {
                        tangents.extend(t);
                    }
                    pos.extend((m.positions[v] - asset.pivot).to_array());
                    normals.extend(n.to_array());
                    for (ch, coords) in uvs.iter_mut().enumerate() {
                        coords.extend(f.uv[ch][c].to_array())
                    }
                    if let Some(w) = m.weights.get(v) {
                        let mut js = [0u16; 4];
                        let mut ws = [0.; 4];
                        for (i, (&b, &value)) in w.iter().enumerate() {
                            js[i] = b as u16;
                            ws[i] = value
                        }
                        joints.extend(js);
                        weights.extend(ws);
                    }
                }
            }
            if pos.is_empty() {
                continue;
            }
            let mut attrs = json!({"POSITION":buf.floats(&pos,"VEC3",3,true),"NORMAL":buf.floats(&normals,"VEC3",3,false)});
            if !tangents.is_empty() {
                attrs["TANGENT"] = json!(buf.floats(&tangents, "VEC4", 4, false));
            }
            for (ch, uv) in uvs.iter().enumerate() {
                attrs[format!("TEXCOORD_{ch}")] = json!(buf.floats(uv, "VEC2", 2, false))
            }
            if !weights.is_empty() {
                attrs["JOINTS_0"] = json!(buf.joints(&joints));
                attrs["WEIGHTS_0"] = json!(buf.floats(&weights, "VEC4", 4, false))
            }
            let view = buf.view(
                &indices
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            for accessor in attrs.as_object().unwrap().values() {
                let view = buf.accessors[accessor.as_u64().unwrap() as usize]["bufferView"]
                    .as_u64()
                    .unwrap() as usize;
                buf.views[view]["target"] = json!(34962);
            }
            buf.views[view]["target"] = json!(34963);
            let index = buf.accessors.len();
            buf.accessors.push(json!({"bufferView":view,"count":indices.len(),"componentType":5125,"type":"SCALAR"}));
            let mut prim = json!({"attributes":attrs,"indices":index});
            if !jolteon_cpu::loaders::is_collision_hull_name(&m.name) {
                let missing = asset.materials[slot]
                    .textures
                    .values()
                    .any(|b| b.channel >= m.channels());
                let material = if !missing {
                    slot
                } else {
                    *variants.entry((slot, m.channels())).or_insert_with(|| {
                        let mut mat = materials[slot].clone();
                        for path in [
                            "/pbrMetallicRoughness/baseColorTexture",
                            "/pbrMetallicRoughness/metallicRoughnessTexture",
                            "/occlusionTexture",
                            "/normalTexture",
                        ] {
                            if mat
                                .pointer(path)
                                .and_then(|i| i["texCoord"].as_u64())
                                .is_some_and(|ch| ch as usize >= m.channels())
                            {
                                let (parent, key) = path.rsplit_once('/').unwrap();
                                mat.pointer_mut(parent)
                                    .unwrap()
                                    .as_object_mut()
                                    .unwrap()
                                    .remove(key);
                            }
                        }
                        let id = materials.len();
                        materials.push(mat);
                        id
                    })
                };
                prim["material"] = json!(material);
            }
            prims.push(prim);
        }
        let mut node = json!({"name":m.name,"mesh":meshes.len()});
        if !m.weights.is_empty() {
            node["skin"] = json!(skins.len());
            let inverse: Vec<_> = if m.inverse_binds.is_empty() {
                asset.bind_matrices().iter().map(|m| m.inverse()).collect()
            } else {
                m.inverse_binds.clone()
            };
            let inv: Vec<_> = inverse
                .iter()
                .flat_map(|m| (*m * Mat4::from_translation(asset.pivot)).to_cols_array())
                .collect();
            let base = asset.meshes.len();
            skins.push(json!({"name":asset.name,"joints":(base..base+asset.bones.len()).collect::<Vec<_>>(),"inverseBindMatrices":buf.floats(&inv,"MAT4",16,false)}));
        }
        roots.push(nodes.len());
        nodes.push(node);
        meshes.push(json!({"name":m.name,"primitives":prims}));
    }
    let base = nodes.len();
    if !asset.bones.is_empty() {
        let mut children = vec![Vec::new(); asset.bones.len()];
        for (i, b) in asset.bones.iter().enumerate() {
            if let Some(p) = b.parent {
                children[p].push(base + i)
            } else {
                roots.push(base + i)
            }
        }
        for (i, b) in asset.bones.iter().enumerate() {
            let translation = b.translation
                - if b.parent.is_none() {
                    asset.pivot
                } else {
                    Vec3::ZERO
                };
            let mut n = json!({"name":b.name,"translation":translation,"rotation":b.rotation,"scale":b.scale});
            if !children[i].is_empty() {
                n["children"] = json!(children[i])
            }
            nodes.push(n);
        }
    }
    let mut animations = Vec::new();
    for (name, tracks) in &asset.clips {
        let (mut samplers, mut channels) = (Vec::new(), Vec::new());
        for track in tracks {
            for (&path, curve) in &track.curves {
                let times: Vec<_> = curve.keys.iter().map(|k| k.time).collect();
                let input = buf.floats(&times, "SCALAR", 1, true);
                let mut values = Vec::new();
                for k in &curve.keys {
                    if curve.interpolation == Interpolation::Cubic {
                        values.extend_from_slice(&k.incoming)
                    }
                    if path == Property::Translation && asset.bones[track.bone].parent.is_none() {
                        values.extend((Vec3::from_slice(&k.value) - asset.pivot).to_array());
                    } else {
                        values.extend_from_slice(&k.value)
                    }
                    if curve.interpolation == Interpolation::Cubic {
                        values.extend_from_slice(&k.outgoing)
                    }
                }
                let output = buf.floats(
                    &values,
                    if path == Property::Rotation {
                        "VEC4"
                    } else {
                        "VEC3"
                    },
                    path.width(),
                    false,
                );
                channels.push(
                    json!({"sampler":samplers.len(),"target":{"node":base+track.bone,"path":path}}),
                );
                samplers.push(
                    json!({"input":input,"output":output,"interpolation":curve.interpolation}),
                );
            }
        }
        let mut animation = json!({"name":name,"channels":channels,"samplers":samplers});
        if asset.looping.contains(name) {
            animation["extras"] = json!({"jolteonLoop":true})
        }
        animations.push(animation);
    }
    let mut doc = json!({"asset":{"version":"2.0","generator":"Jolteon animation"},"scene":0,"scenes":[{"nodes":roots}],"nodes":nodes,"meshes":meshes,"materials":materials,"buffers":[{"byteLength":buf.bytes.len()}],"bufferViews":buf.views,"accessors":buf.accessors});
    for (key, values) in [
        ("images", images),
        ("textures", textures),
        ("skins", skins),
        ("animations", animations),
    ] {
        if !values.is_empty() {
            doc[key] = json!(values)
        }
    }
    let mut json = serde_json::to_vec(&doc).map_err(|e| e.to_string())?;
    while json.len() % 4 != 0 {
        json.push(b' ')
    }
    while buf.bytes.len() % 4 != 0 {
        buf.bytes.push(0)
    }
    let size = u32::try_from(28 + json.len() + buf.bytes.len()).map_err(|_| "GLB exceeds 4 GiB")?;
    let mut out = Vec::with_capacity(size as usize);
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend(size.to_le_bytes());
    for (tag, bytes) in [(b"JSON", json), (b"BIN\0", buf.bytes)] {
        out.extend((bytes.len() as u32).to_le_bytes());
        out.extend(tag);
        out.extend(bytes)
    }
    Ok(out)
}
