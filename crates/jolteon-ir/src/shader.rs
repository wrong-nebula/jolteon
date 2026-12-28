//! Straight-line surface programs shared by Rust and Metal. Each instruction writes
//! one vector register. Scalar expressions broadcast across all three components.

mod compiler;
pub use compiler::compile;

use crate::{SvmOp, Vec2, Vec3};

/// Bounds per-hit register storage and per-material work on both backends.
pub const MAX_OPS: usize = 64;

// Generate the Metal defines from the same numbers used by the compiler and CPU.
macro_rules! opcodes {
    ($($name:ident = $id:literal),* $(,)?) => {
        pub mod op { $(pub const $name: u32 = $id;)* }
        pub const METAL_DEFINES: &str = concat!($( "#define SVM_", stringify!($name), " ", stringify!($id), "u\n", )*);
    };
}

opcodes! {
    CONSTANT = 1, POSITION = 16, NORMAL = 17, UV = 18,
    BASE = 19, ROUGH = 20, METALLIC = 21, EMISSION = 22,
    ADD = 23, SUB = 24, MUL = 25, DIV = 26, NEG = 27,
    SIN = 28, COS = 29, ABS = 30, FLOOR = 31, FRACT = 32,
    MIN = 33, MAX = 34, MIX = 35, RGB = 36, DOT = 37, LENGTH = 38,
    X = 39, Y = 40, Z = 41, NOISE = 42,
    SET_BASE = 43, SET_ROUGH = 44, SET_METALLIC = 45, SET_EMISSION = 46,
    IOR = 47, DISPERSION = 48, COAT = 49, SET_IOR = 50, SET_DISPERSION = 51, SET_COAT = 52, TRANS_COLOR = 53, SET_TRANS_COLOR = 54,
    POW = 55, EXP = 56, RAY_LENGTH = 57, BACKFACING = 58, CAMERA_RAY = 59,
    OBJECT = 60, OBJECT_DX = 61, OBJECT_DY = 62, NOISE4 = 63, VORONOI4 = 64,
    GATE = 65, SELECT = 66, BUMP = 67, SET_NORMAL = 68, WEIGHT = 69, SET_WEIGHT = 70, VECTOR = 71,
}

/// True when a program reads object-space coordinates, so its mesh must keep its own instance.
pub fn reads_object_space(program: &[SvmOp]) -> bool {
    program.iter().any(|i| matches!(i.op, op::OBJECT | op::OBJECT_DX | op::OBJECT_DY))
}

/// Ray and object inputs of one shading point.
#[derive(Clone, Copy, Debug)]
pub struct ShaderHit {
    pub pos: Vec3,
    pub uv: Vec2,
    /// Z-up object-space position, and the same one step along each bump tangent.
    pub object: [Vec3; 3],
    /// Bump tangents (unit, spanning the surface) and the world length of the step.
    pub tangent: Vec3,
    pub bitangent: Vec3,
    pub step: f32,
    pub ray_length: f32,
    pub backfacing: bool,
    pub camera_ray: bool,
}

impl ShaderHit {
    /// World-space step used for bump differences: about one pixel at the hit distance.
    pub fn bump_step(ray_length: f32) -> f32 {
        (ray_length * 5e-4).max(1e-4)
    }

    pub fn new(pos: Vec3, uv: Vec2) -> Self {
        Self {
            pos,
            uv,
            object: [pos; 3],
            tangent: Vec3::X,
            bitangent: Vec3::Y,
            step: 1.0,
            ray_length: 0.0,
            backfacing: false,
            camera_ray: true,
        }
    }
}

/// Texture-resolved values available for both reading and writing in a shader.
#[derive(Clone, Copy, Debug)]
pub struct ShaderSurface {
    pub base: Vec3,
    pub rough: f32,
    pub metallic: f32,
    pub emission: Vec3,
    pub trans_color: Vec3,
    pub ior: f32,
    pub dispersion: f32,
    pub coat: f32,
    pub normal: Vec3,
    /// Share of the closure kept by a Mix Shader; emission is not scaled by it.
    pub weight: f32,
}

// Periodic 3D value noise. The integer hash is identical on all backends.
fn noise(p: Vec3) -> f32 {
    let cell = Vec3::from_array(p.to_array().map(f32::floor));
    let [x, y, z] = cell.to_array().map(|v| v.rem_euclid(256.0) as u32);
    let t = p - cell;
    let t = t * t * (Vec3::splat(3.0) - t * 2.0);
    let lattice = |i: u32, j: u32, k: u32| {
        let mut h = (i & 255) | ((j & 255) << 8) | ((k & 255) << 16);
        h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
        h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
        ((h ^ (h >> 16)) >> 8) as f32 / 16777216.0
    };
    let mix = |a: f32, b: f32, w: f32| a + (b - a) * w;
    let row = |j, k| mix(lattice(x, j, k), lattice(x + 1, j, k), t.x);
    let plane = |k| mix(row(y, k), row(y + 1, k), t.y);
    mix(plane(z), plane(z + 1), t.z)
}

// Blender-compatible 4D procedural textures, adapted from Cycles (Apache-2.0,
// Copyright 2011-2022 Blender Foundation): util/hash.h, svm/noise.h, svm/voronoi.h.
fn hash_uint4(k: [u32; 4]) -> u32 {
    let init = 0xdeadbeefu32.wrapping_add((4 << 2) + 13);
    let mut a = init.wrapping_add(k[0]);
    let mut b = init.wrapping_add(k[1]);
    let mut c = init.wrapping_add(k[2]);
    for (r0, r1, r2) in [(4, 6, 8), (16, 19, 4)] {
        a = a.wrapping_sub(c) ^ c.rotate_left(r0);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(r1);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(r2);
        b = b.wrapping_add(a);
    }
    a = a.wrapping_add(k[3]);
    c = (c ^ b).wrapping_sub(b.rotate_left(14));
    a = (a ^ c).wrapping_sub(c.rotate_left(11));
    b = (b ^ a).wrapping_sub(a.rotate_left(25));
    c = (c ^ b).wrapping_sub(b.rotate_left(16));
    a = (a ^ c).wrapping_sub(c.rotate_left(4));
    b = (b ^ a).wrapping_sub(a.rotate_left(14));
    (c ^ b).wrapping_sub(b.rotate_left(24))
}

fn perlin4(p: [f32; 4]) -> f32 {
    let cell = p.map(f32::floor);
    let f: [f32; 4] = std::array::from_fn(|i| p[i] - cell[i]);
    let fade = f.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let mut sum = 0.0;
    for corner in 0..16u32 {
        let on = |i: usize| (corner >> i) & 1;
        let h = hash_uint4(std::array::from_fn(|i| (cell[i] as i32).wrapping_add(on(i) as i32) as u32)) & 31;
        let [x, y, z, w]: [f32; 4] = std::array::from_fn(|i| f[i] - on(i) as f32);
        let sign = |v: f32, bit: u32| if h & bit != 0 { -v } else { v };
        let grad = sign(if h < 24 { x } else { y }, 1)
            + sign(if h < 16 { y } else { z }, 2)
            + sign(if h < 8 { z } else { w }, 4);
        let weight: f32 = (0..4).map(|i| if on(i) == 1 { fade[i] } else { 1.0 - fade[i] }).product();
        sum += weight * grad;
    }
    sum * 0.8344
}

/// Normalized Blender fBM noise with roughness 0.5 and lacunarity 2.
pub fn noise4(p: Vec3, w: f32, detail: f32) -> f32 {
    let detail = detail.clamp(0.0, 15.0);
    let (mut scale, mut amp, mut max_amp, mut sum) = (1.0, 1.0, 0.0, 0.0);
    let octave = |s: f32| perlin4([p.x * s, p.y * s, p.z * s, w * s]);
    for _ in 0..=detail as u32 {
        sum += octave(scale) * amp;
        max_amp += amp;
        amp *= 0.5;
        scale *= 2.0;
    }
    let value = 0.5 * sum / max_amp + 0.5;
    let rest = detail.fract();
    if rest == 0.0 {
        return value;
    }
    let finer = 0.5 * (sum + octave(scale) * amp) / (max_amp + amp) + 0.5;
    value + (finer - value) * rest
}

/// Blender Smooth F1 Voronoi distance (Euclidean, randomness 1).
pub fn voronoi4(p: Vec3, w: f32, smoothness: f32) -> f32 {
    let p = [p.x, p.y, p.z, w];
    let cell = p.map(f32::floor);
    let local: [f32; 4] = std::array::from_fn(|i| p[i] - cell[i]);
    let smooth = (0.5 * smoothness).clamp(1e-4, 0.5);
    let mut result = 0.0f32;
    for n in 0..625i32 {
        let offset = [n % 5 - 2, n / 5 % 5 - 2, n / 25 % 5 - 2, n / 125 - 2];
        let mut v: [i32; 4] = std::array::from_fn(|i| {
            (cell[i] as i32).wrapping_add(offset[i]).wrapping_mul(1664525).wrapping_add(1013904223)
        });
        for round in 0..2 {
            v[0] = v[0].wrapping_add(v[1].wrapping_mul(v[3]));
            v[1] = v[1].wrapping_add(v[2].wrapping_mul(v[0]));
            v[2] = v[2].wrapping_add(v[0].wrapping_mul(v[1]));
            v[3] = v[3].wrapping_add(v[1].wrapping_mul(v[2]));
            if round == 0 {
                v = v.map(|x| x ^ (x >> 16));
            }
        }
        let d2: f32 = (0..4)
            .map(|i| offset[i] as f32 + (v[i] & 0x7fffffff) as f32 / 2147483647.0 - local[i])
            .map(|d| d * d)
            .sum();
        let d = d2.sqrt();
        let h = if n == 0 {
            1.0
        } else {
            let t = (0.5 + 0.5 * (result - d) / smooth).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        result += (d - result) * h - smooth * h * (1.0 - h);
    }
    result
}

impl ShaderSurface {
    /// Execute a compiled program after texture sampling and before BSDF evaluation.
    pub fn shade(&mut self, program: &[SvmOp], hit: &ShaderHit) {
        let mut reg = [Vec3::ZERO; MAX_OPS];
        let mut skip_to = 0;
        for (pc, inst) in program.iter().take(MAX_OPS).enumerate() {
            if pc < skip_to {
                continue;
            }
            let read = |i: u32| reg.get(i as usize).copied().unwrap_or(Vec3::ZERO);
            let a = read(inst.a);
            let b = read(inst.b);
            let c = read(inst.c);
            let value = match inst.op {
                op::CONSTANT => Vec3::splat(f32::from_bits(inst.a)),
                op::VECTOR => Vec3::new(f32::from_bits(inst.a), f32::from_bits(inst.b), f32::from_bits(inst.c)),
                op::POSITION => hit.pos,
                op::NORMAL => self.normal,
                op::UV => Vec3::new(hit.uv.x, hit.uv.y, 0.0),
                op::BASE => self.base,
                op::ROUGH => Vec3::splat(self.rough),
                op::METALLIC => Vec3::splat(self.metallic),
                op::EMISSION => self.emission,
                op::TRANS_COLOR => self.trans_color,
                op::SET_TRANS_COLOR => {
                    self.trans_color = a.clamp(0.0, 1.0);
                    self.trans_color
                }
                op::IOR => Vec3::splat(self.ior),
                op::DISPERSION => Vec3::splat(self.dispersion),
                op::COAT => Vec3::splat(self.coat),
                op::SET_IOR => {
                    self.ior = a.x.clamp(1.01, 3.0);
                    Vec3::splat(self.ior)
                }
                op::SET_DISPERSION => {
                    self.dispersion = a.x.max(0.0);
                    Vec3::splat(self.dispersion)
                }
                op::SET_COAT => {
                    self.coat = a.x.clamp(0.0, 1.0);
                    Vec3::splat(self.coat)
                }
                op::ADD => a + b,
                op::SUB => a - b,
                op::MUL => a * b,
                op::DIV => a.div_elem(b),
                op::NEG => -a,
                op::SIN => Vec3::from_array(a.to_array().map(f32::sin)),
                op::COS => Vec3::from_array(a.to_array().map(f32::cos)),
                op::ABS => a.abs(),
                op::FLOOR => Vec3::from_array(a.to_array().map(f32::floor)),
                op::FRACT => Vec3::from_array(a.to_array().map(|v| v - v.floor())),
                op::MIN => a.min(b),
                op::MAX => a.max(b),
                op::MIX => a + (b - a) * c,
                op::RGB => Vec3::new(a.x, b.x, c.x),
                op::DOT => Vec3::splat(a.dot(b)),
                op::LENGTH => Vec3::splat(a.len()),
                op::X => Vec3::splat(a.x),
                op::Y => Vec3::splat(a.y),
                op::Z => Vec3::splat(a.z),
                op::NOISE => Vec3::splat(noise(a)),
                op::SET_BASE => {
                    self.base = a.clamp(0.0, 1.0);
                    self.base
                }
                op::SET_ROUGH => {
                    self.rough = a.x.clamp(0.015, 1.0);
                    Vec3::splat(self.rough)
                }
                op::SET_METALLIC => {
                    self.metallic = a.x.clamp(0.0, 1.0);
                    Vec3::splat(self.metallic)
                }
                op::SET_EMISSION => {
                    self.emission = a.max(Vec3::ZERO);
                    self.emission
                }
                op::POW => Vec3::new(a.x.powf(b.x), a.y.powf(b.y), a.z.powf(b.z)),
                op::EXP => Vec3::from_array(a.to_array().map(f32::exp)),
                op::RAY_LENGTH => Vec3::splat(hit.ray_length),
                op::BACKFACING => Vec3::splat(f32::from(hit.backfacing)),
                op::CAMERA_RAY => Vec3::splat(f32::from(hit.camera_ray)),
                op::OBJECT => hit.object[0],
                op::OBJECT_DX => hit.object[1],
                op::OBJECT_DY => hit.object[2],
                op::NOISE4 => Vec3::splat(noise4(a, b.x, c.x)),
                op::VORONOI4 => Vec3::splat(voronoi4(a, b.x, c.x)),
                op::GATE => {
                    if a.x == 0.0 {
                        skip_to = pc + 1 + inst.b as usize;
                    }
                    a
                }
                op::SELECT => {
                    if a.x == 0.0 {
                        Vec3::ZERO
                    } else {
                        b
                    }
                }
                op::BUMP => {
                    let grad = hit.tangent * (b.x - a.x) + hit.bitangent * (c.x - a.x);
                    (self.normal - grad * (1.0 / hit.step)).normalize()
                }
                op::SET_NORMAL => {
                    self.normal = a.try_normalize().unwrap_or(self.normal);
                    self.normal
                }
                op::WEIGHT => Vec3::splat(self.weight),
                op::SET_WEIGHT => {
                    self.weight = a.x.clamp(0.0, 1.0);
                    Vec3::splat(self.weight)
                }
                _ => Vec3::ZERO,
            };
            reg[pc] = if value.is_finite() { value } else { Vec3::ZERO };
        }
    }
}
