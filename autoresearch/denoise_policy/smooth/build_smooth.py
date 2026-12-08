"""Add the smooth variant to the isolated production benchmark build."""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected renderer source around {old!r}")
    return text.replace(old, new)


def build(dest):
    post = dest / "crates/jolteon-cpu/src/postfx.rs"
    text = post.read_text()
    if 'pub fn denoise_smooth(' not in text:
        src = text[text.index('pub fn denoise_budgeted('):text.index('pub fn denoise_fixed(')]
        src = once(src, 'fn denoise_budgeted(', 'fn denoise_smooth(')
        src = once(src, '    for pass in 0..passes.min(limit)', '''    let map = pass_blend::budget_map(w, h, budgets);
    for pass in 0..passes.min(limit)''')
        src = once(src, 'if pass >= budgets[(y / 16) * w.div_ceil(16) + x / 16] as usize ||',
                   '''let remaining = map[idx].saturating_sub(pass as u8 * pass_blend::UNIT);
                if remaining == 0 ||''')
        src = once(src, 'var_pong[idx] = sum_v / (sum_w * sum_w);',
                   '''var_pong[idx] = sum_v / (sum_w * sum_w);
                    if remaining < pass_blend::UNIT {
                        let weight = f32::from(remaining) / f32::from(pass_blend::UNIT);
                        pong[idx] = cp + (pong[idx] - cp) * weight;
                        // The estimates share samples. Linear interpolation of their
                        // variances is a conservative bound for the blended estimate.
                        var_pong[idx] = var_ping[idx] + (var_pong[idx] - var_ping[idx]) * weight;
                    }''')
        shutil.copyfile(HERE/'pass_blend.rs',post.with_name('pass_blend.rs'))
        post.write_text(text+'\n#[path = "pass_blend.rs"]\nmod pass_blend;\n'+src)
    binpath=dest/'pilot/src/bin/smooth.rs'
    binpath.parent.mkdir(exist_ok=True)
    prod=(dest/'pilot/src/main.rs').read_text()
    binpath.write_text(prod[:prod.index('fn main()')]+(HERE/'frames.rs').read_text())
    cargo=shutil.which("cargo") or str(Path.home()/".cargo/bin/cargo")
    subprocess.run([cargo,'build','--release','--bin','smooth'],cwd=dest,check=True)


if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
