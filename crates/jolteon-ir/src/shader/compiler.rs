//! Compile quoted surface assignments into bounded, straight-line vector bytecode.

use crate::{
    shader::{op, MAX_OPS},
    SvmOp,
};
use std::collections::BTreeMap;

/// Compile a surface program or return a diagnostic before rendering.
pub fn compile(source: &str) -> Result<Vec<SvmOp>, String> {
    let mut program = Vec::new();
    let mut names = BTreeMap::new();
    let mut writes_surface = false;
    for stmt in source.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let (name, expression) = stmt
            .split_once('=')
            .ok_or_else(|| format!("shader: expected assignment in '{stmt}'"))?;
        let name = name.trim();
        if !valid_name(name) {
            return Err(format!("shader: invalid assignment name '{name}'"));
        }
        let mut parser = Parser {
            rest: expression,
            program: &mut program,
            names: &names,
        };
        let result = parser.expression(0, 0)?;
        if !parser.rest.trim().is_empty() {
            return Err(format!("shader: unexpected text '{}'", parser.rest.trim()));
        }
        let output = match name {
            "trans_color" => Some(op::SET_TRANS_COLOR),
            "ior" => Some(op::SET_IOR),
            "coat" => Some(op::SET_COAT),
            "dispersion" => Some(op::SET_DISPERSION),
            "base" => Some(op::SET_BASE),
            "rough" => Some(op::SET_ROUGH),
            "metallic" => Some(op::SET_METALLIC),
            "emission" => Some(op::SET_EMISSION),
            "normal" => Some(op::SET_NORMAL),
            "weight" => Some(op::SET_WEIGHT),
            "pos" | "uv" | "obj" | "obj_dx" | "obj_dy" | "ray_length" | "backfacing" | "camera_ray" => return Err(format!("shader: '{name}' is read-only")),
            _ => None,
        };
        let value = if let Some(output) = output {
            writes_surface = true;
            parser.emit(output, [result, 0, 0])?
        } else {
            result
        };
        names.insert(name, value);
    }
    if !writes_surface {
        return Err(
            "shader: assign at least one of base, rough, metallic, emission, ior, dispersion, coat, trans_color, normal, weight"
                .into(),
        );
    }
    Ok(program)
}

fn valid_name(name: &str) -> bool {
    let mut chars = name.bytes();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

struct Parser<'a, 'b> {
    rest: &'a str,
    names: &'b BTreeMap<&'a str, u32>,
    program: &'b mut Vec<SvmOp>,
}

impl Parser<'_, '_> {
    fn emit(&mut self, opcode: u32, [a, b, c]: [u32; 3]) -> Result<u32, String> {
        let dst = self.program.len();
        if dst >= MAX_OPS {
            return Err(format!("shader exceeds {MAX_OPS} instructions"));
        }
        self.program.push(SvmOp {
            op: opcode,
            a,
            b,
            c,
        });
        Ok(dst as u32)
    }

    fn take(&mut self, token: char) -> bool {
        self.rest = self.rest.trim_start();
        if let Some(rest) = self.rest.strip_prefix(token) {
            self.rest = rest;
            true
        } else {
            false
        }
    }

    fn require(&mut self, token: char) -> Result<(), String> {
        if self.take(token) {
            Ok(())
        } else {
            Err(format!("shader: expected '{token}' near '{}'", self.rest))
        }
    }

    fn expression(&mut self, min_precedence: u8, depth: usize) -> Result<u32, String> {
        if depth > 32 {
            return Err("shader exceeds 32 levels of nesting".into());
        }
        let mut lhs = if self.take('-') {
            let value = self.expression(3, depth + 1)?;
            self.emit(op::NEG, [value, 0, 0])?
        } else if self.take('(') {
            let value = self.expression(0, depth + 1)?;
            self.require(')')?;
            value
        } else {
            self.atom(depth)?
        };
        loop {
            self.rest = self.rest.trim_start();
            let (prec, opcode) = match self.rest.as_bytes().first() {
                Some(b'+') => (1, op::ADD),
                Some(b'-') => (1, op::SUB),
                Some(b'*') => (2, op::MUL),
                Some(b'/') => (2, op::DIV),
                _ => break,
            };
            if prec < min_precedence {
                break;
            }
            self.rest = &self.rest[1..];
            let rhs = self.expression(prec + 1, depth + 1)?;
            lhs = self.emit(opcode, [lhs, rhs, 0])?;
        }
        Ok(lhs)
    }

    fn atom(&mut self, depth: usize) -> Result<u32, String> {
        let source = self.rest;
        if source.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
            let mut len = source
                .bytes()
                .take_while(|c| c.is_ascii_digit() || *c == b'.')
                .count();
            if matches!(source.as_bytes().get(len), Some(b'e' | b'E')) {
                len += 1;
                if matches!(source.as_bytes().get(len), Some(b'+' | b'-')) {
                    len += 1;
                }
                len += source[len..].bytes().take_while(u8::is_ascii_digit).count();
            }
            let number = source[..len]
                .parse::<f32>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or_else(|| format!("shader: invalid number '{}'", &source[..len]))?;
            self.rest = &source[len..];
            return self.emit(op::CONSTANT, [number.to_bits(), 0, 0]);
        }
        let len = source
            .bytes()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == b'_')
            .count();
        if len == 0 {
            return Err(format!("shader: expected expression near '{source}'"));
        }
        let name = &source[..len];
        self.rest = &source[len..];
        if self.take('(') {
            if name == "gate" {
                // gate(condition, value): zero when the condition is zero, without running `value`.
                let condition = self.expression(0, depth + 1)?;
                self.require(',')?;
                let gate = self.emit(op::GATE, [condition, 0, 0])? as usize;
                let value = self.expression(0, depth + 1)?;
                self.program[gate].b = (self.program.len() - gate - 1) as u32;
                self.require(')')?;
                return self.emit(op::SELECT, [condition, value, 0]);
            }
            let (opcode, arity) = match name {
                "sin" => (op::SIN, 1),
                "cos" => (op::COS, 1),
                "abs" => (op::ABS, 1),
                "floor" => (op::FLOOR, 1),
                "fract" => (op::FRACT, 1),
                "length" => (op::LENGTH, 1),
                "x" => (op::X, 1),
                "y" => (op::Y, 1),
                "z" => (op::Z, 1),
                "noise" => (op::NOISE, 1),
                "exp" => (op::EXP, 1),
                "pow" => (op::POW, 2),
                "noise4" => (op::NOISE4, 3),
                "voronoi4" => (op::VORONOI4, 3),
                "bump" => (op::BUMP, 3),
                "min" => (op::MIN, 2),
                "max" => (op::MAX, 2),
                "dot" => (op::DOT, 2),
                "mix" => (op::MIX, 3),
                "rgb" => (op::RGB, 3),
                _ => return Err(format!("shader: unknown function '{name}'")),
            };
            let mut args = [0; 3];
            for (index, arg) in args[..arity].iter_mut().enumerate() {
                if index > 0 {
                    self.require(',')?;
                }
                *arg = self.expression(0, depth + 1)?;
            }
            self.require(')')?;
            if let (op::RGB, [.., a, b, c]) = (opcode, self.program.as_slice()) {
                if [a, b, c].iter().all(|i| i.op == op::CONSTANT) && args[0] as usize + 3 == self.program.len() {
                    let vector = [a.a, b.a, c.a];
                    self.program.truncate(args[0] as usize);
                    return self.emit(op::VECTOR, vector);
                }
            }
            return self.emit(opcode, args);
        }
        if let Some(value) = self.names.get(name) {
            return Ok(*value);
        }
        let opcode = match name {
            "pos" => op::POSITION,
            "normal" => op::NORMAL,
            "uv" => op::UV,
            "trans_color" => op::TRANS_COLOR,
            "ior" => op::IOR,
            "coat" => op::COAT,
            "dispersion" => op::DISPERSION,
            "base" => op::BASE,
            "rough" => op::ROUGH,
            "metallic" => op::METALLIC,
            "emission" => op::EMISSION,
            "weight" => op::WEIGHT,
            "obj" => op::OBJECT,
            "obj_dx" => op::OBJECT_DX,
            "obj_dy" => op::OBJECT_DY,
            "ray_length" => op::RAY_LENGTH,
            "backfacing" => op::BACKFACING,
            "camera_ray" => op::CAMERA_RAY,
            _ => return Err(format!("shader: unknown variable '{name}'")),
        };
        // Ray inputs never change, so read each once. A gate may have skipped the ones inside it.
        let fixed = matches!(opcode, op::POSITION | op::UV | op::OBJECT | op::OBJECT_DX | op::OBJECT_DY)
            || matches!(opcode, op::RAY_LENGTH | op::BACKFACING | op::CAMERA_RAY);
        let mut gated = 0;
        for (index, inst) in self.program.iter().enumerate().filter(|_| fixed) {
            if inst.op == op::GATE {
                gated = gated.max(index + inst.b as usize + 1);
            } else if inst.op == opcode && index >= gated {
                return Ok(index as u32);
            }
        }
        self.emit(opcode, [0; 3])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        shader::{ShaderHit, ShaderSurface},
        Vec2, Vec3,
    };

    #[test]
    fn expressions_read_hit_inputs_and_drive_multiple_properties() {
        let ops = compile("t=x(uv)+0.25*2; base=mix(base,rgb(1,0,0),t); metallic=1-t; emission=base*2; rough=-(-2e-1); coat=abs(z(normal)); ior=1.5; dispersion=2*noise(pos)").unwrap();
        let mut surface = ShaderSurface {
            trans_color: Vec3::ONE,
            base: Vec3::Z,
            rough: 1.0,
            metallic: 0.0,
            emission: Vec3::ZERO,
            coat: 0.0,
            ior: 1.0,
            dispersion: 1.0,
            normal: Vec3::Z,
            weight: 1.0,
        };
        surface.shade(&ops, &ShaderHit::new(Vec3::ZERO, Vec2::new(0.25, 0.0)));
        assert_eq!(surface.base, Vec3::new(0.75, 0.0, 0.25));
        assert_eq!(surface.emission, surface.base * 2.0);
        assert_eq!(
            (surface.rough, surface.metallic, surface.coat),
            (0.2, 0.25, 1.0)
        );
        assert_eq!((surface.ior, surface.dispersion), (1.5, 0.0));
    }

    #[test]
    fn repeated_inputs_and_constant_vectors_take_one_instruction() {
        assert_eq!(compile("base=pos*pos+rgb(1,2,3)*rgb(1,2,3)").unwrap().len(), 7);
        // `obj` read inside the gate may be missing, so it is read again after it.
        assert_eq!(compile("a=gate(backfacing,obj); base=a+obj").unwrap().iter().filter(|i| i.op == op::OBJECT).count(), 2);
    }

    #[test]
    fn gates_skip_work_and_bump_tilts_the_normal() {
        let mut surface = ShaderSurface {
            base: Vec3::ONE,
            rough: 1.0,
            metallic: 0.0,
            emission: Vec3::ZERO,
            trans_color: Vec3::ONE,
            ior: 1.5,
            dispersion: 0.0,
            coat: 0.0,
            normal: Vec3::Z,
            weight: 1.0,
        };
        let ops = compile("emission=gate(backfacing,voronoi4(obj,0,1)); base=gate(camera_ray,0.5)*rgb(1,1,1); normal=bump(x(obj),x(obj_dx),x(obj_dy)); weight=exp(-ray_length)").unwrap();
        let mut hit = ShaderHit::new(Vec3::ZERO, Vec2::new(0.0, 0.0));
        hit.step = 0.01;
        hit.object = [Vec3::ZERO, Vec3::X * 0.01, Vec3::ZERO];
        hit.ray_length = 1.0;
        surface.shade(&ops, &hit);
        assert_eq!((surface.emission, surface.base), (Vec3::ZERO, Vec3::splat(0.5)));
        assert!((surface.normal - Vec3::new(-0.5f32.sqrt(), 0.0, 0.5f32.sqrt())).len() < 1e-5);
        assert!((surface.weight - (-1.0f32).exp()).abs() < 1e-6);
        hit.backfacing = true;
        surface.shade(&ops, &hit);
        assert!(surface.emission.x > 0.0);
    }

    #[test]
    fn rejects_unknown_inputs_invalid_calls_and_excessive_programs() {
        for bad in [
            "rough=typo",
            "rough=unknown(1)",
            "base=rgb(1,2)",
            "uv=0",
            "base=1e",
            "base=1e999",
            "foo=1",
            "rough=1 2",
        ] {
            assert!(compile(bad).is_err(), "accepted {bad}");
        }
        assert!(compile(&"rough=0.3;".repeat(MAX_OPS)).is_err());
        assert!(compile(&format!("rough={}0{}", "(".repeat(64), ")".repeat(64))).is_err());
    }
}
