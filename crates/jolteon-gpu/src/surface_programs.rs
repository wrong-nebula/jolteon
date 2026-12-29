//! Turns the surface programs of a scene into Metal code, so the path tracer runs them natively
//! instead of interpreting them at every hit.
use jolteon_ir::shader::{op, MAX_OPS};
use jolteon_ir::SvmOp;
use std::collections::BTreeMap;
use std::fmt::Write;

fn is_literal(op: u32) -> bool {
    matches!(op, op::CONSTANT | op::VECTOR)
}

/// Program length in the low byte, and above it a hash of everything except the literals.
/// States of an animated material differ only in literals, so they share one compiled program.
pub fn packed_range(program: &[SvmOp]) -> u32 {
    let program = &program[..program.len().min(MAX_OPS)];
    let mut hash = 0x811C_9DC5u32;
    for i in program {
        let operands = if is_literal(i.op) { [0; 3] } else { [i.a, i.b, i.c] };
        for word in [i.op, operands[0], operands[1], operands[2]] {
            hash = (hash ^ word).wrapping_mul(0x0100_0193);
            hash ^= hash >> 15;
        }
    }
    if program.is_empty() { 0 } else { (hash << 8) | program.len() as u32 }
}

/// Metal code of the programs seen so far, by packed range.
#[cfg(any(target_os = "macos", test))]
#[derive(Default)]
pub struct CompiledPrograms(BTreeMap<u32, String>);

#[cfg(any(target_os = "macos", test))]
impl CompiledPrograms {
    /// Returns whether the set grew, or an error when two programs share a hash.
    pub fn add(&mut self, program: &[SvmOp]) -> Result<bool, ()> {
        if program.is_empty() {
            return Ok(false);
        }
        let (range, code) = (packed_range(program), emit(program));
        match self.0.get(&range) {
            Some(known) if *known == code => Ok(false),
            Some(_) => Err(()),
            None => {
                self.0.insert(range, code);
                Ok(true)
            }
        }
    }

    /// A `SHADE_COMPILED` macro that replaces the interpreter.
    pub fn define(&self) -> String {
        let mut out = "#define SHADE_COMPILED inline void shade_program(thread Surface& sp, float2 uv, GpuInstance inst, \
            float ray_length, bool camera_ray, device const uint4* program, uint offset, uint range) { \
            ShadePoint at = shade_point(sp, uv, inst, ray_length, camera_ray); switch (range) { ".to_string();
        for (range, code) in &self.0 {
            let _ = write!(out, "case {range}u: {{ {code}break; }} ");
        }
        out + "} }\n"
    }
}

/// Three noise lookups that a bump map makes around one point: same `w` and detail, no gate or
/// assignment in between, and only arithmetic to move ahead of the first of them.
#[cfg(any(target_os = "macos", test))]
fn bump_noise(program: &[SvmOp], first: usize) -> Option<([usize; 3], Vec<usize>)> {
    let i = program[first];
    let same: Vec<_> = (first..program.len())
        .filter(|&pc| (program[pc].op, program[pc].b, program[pc].c) == (op::NOISE4, i.b, i.c))
        .take(3)
        .collect();
    let group: [usize; 3] = same.try_into().ok()?;
    if program[first..group[2]].iter().any(|i| i.op == op::GATE) {
        return None;
    }
    let mut ahead = std::collections::BTreeSet::new();
    let mut need = vec![program[group[1]].a as usize, program[group[2]].a as usize];
    while let Some(pc) = need.pop() {
        if pc > first && ahead.insert(pc) {
            match program[pc].op {
                op::CONSTANT | op::VECTOR | op::OBJECT | op::OBJECT_DX | op::OBJECT_DY => {}
                op::ADD | op::SUB | op::MUL | op::RGB => {
                    need.extend([program[pc].a, program[pc].b, program[pc].c].map(|r| r as usize));
                }
                _ => return None,
            }
        }
    }
    Some((group, ahead.into_iter().collect()))
}

#[cfg(any(target_os = "macos", test))]
fn emit(program: &[SvmOp]) -> String {
    let program = &program[..program.len().min(MAX_OPS)];
    let mut out = String::new();
    for pc in 0..program.len() {
        let _ = write!(out, "float3 r{pc} = 0.0f; ");
    }
    let step = |out: &mut String, pc: usize| {
        let i = program[pc];
        let reg = |r: u32| if (r as usize) < pc { format!("r{r}") } else { "float3(0.0f)".into() };
        let _ = if is_literal(i.op) {
            write!(out, "r{pc} = shade_op(uint4({}u, program[offset + {pc}u].yzw), 0.0f, 0.0f, 0.0f, sp, at); ", i.op)
        } else {
            write!(out, "r{pc} = shade_op(uint4({}u, 0u, 0u, 0u), {}, {}, {}, sp, at); ", i.op, reg(i.a), reg(i.b), reg(i.c))
        };
    };
    // Every skipped instruction tests its gates itself; the compiler merges equal neighbours.
    let mut gates: Vec<(usize, usize)> = Vec::new();
    let mut done = vec![false; program.len()];
    for (pc, i) in program.iter().enumerate() {
        gates.retain(|&(_, end)| pc < end);
        if done[pc] {
            continue;
        }
        if i.op == op::NOISE4 && gates.is_empty() {
            if let Some((group, ahead)) = bump_noise(program, pc) {
                for ahead in ahead {
                    step(&mut out, ahead);
                    done[ahead] = true;
                }
                let [p, x, y] = group.map(|g| format!("float4(r{}, r{}.x)", program[g].a, i.b));
                let _ = write!(out, "{{ float3 n = noise4_near({p}, {x}, {y}, r{}.x); ", i.c);
                for (g, axis) in group.into_iter().zip(["x", "y", "z"]) {
                    let _ = write!(out, "r{g} = n.{axis}; ");
                    done[g] = true;
                }
                out += "} ";
                continue;
            }
        }
        let guard: Vec<_> = gates.iter().map(|(g, _)| format!("r{g}.x != 0.0f")).collect();
        if !guard.is_empty() {
            let _ = write!(out, "if ({}) ", guard.join(" && "));
        }
        step(&mut out, pc);
        if i.op == op::GATE {
            gates.push((pc, pc + 1 + i.b as usize));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolteon_ir::shader::compile;

    #[test]
    fn literals_share_a_program_and_structure_does_not() {
        let dim = compile("emission=emission*0.2").unwrap();
        let bright = compile("emission=emission*1.5").unwrap();
        let other = compile("emission=emission+0.2").unwrap();
        assert_eq!(packed_range(&dim), packed_range(&bright));
        assert_ne!(packed_range(&dim), packed_range(&other));
        let mut set = CompiledPrograms::default();
        assert_eq!([&dim, &bright, &other].map(|p| set.add(p)), [Ok(true), Ok(false), Ok(true)]);
    }

    #[test]
    fn a_gate_guards_only_its_own_instructions() {
        let program = compile("emission=gate(backfacing,noise(pos)); rough=0.5").unwrap();
        let gate = program.iter().position(|i| i.op == op::GATE).unwrap();
        let guarded = emit(&program).matches(&format!("if (r{gate}.x != 0.0f)")).count();
        assert_eq!(guarded, program[gate].b as usize);
    }

    #[test]
    fn bump_noise_is_looked_up_once() {
        let bump = "t=0.5; d=3; s=2; normal=bump(noise4(obj*s,t,d),noise4(obj_dx*s,t,d),noise4(obj_dy*s,t,d))";
        let code = emit(&compile(bump).unwrap());
        assert_eq!(code.matches("noise4_near").count(), 1);
        assert!(!code.contains(&format!("uint4({}u, 0u", op::NOISE4)));
        // The second lookup depends on the first, so they stay apart.
        let chained = "t=0.5; d=3; a=noise4(obj,t,d); b=noise4(obj_dx*sin(a),t,d); normal=bump(a,b,noise4(obj_dy,t,d))";
        assert!(!emit(&compile(chained).unwrap()).contains("noise4_near"));
    }
}
