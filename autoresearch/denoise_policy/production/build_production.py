"""Build an isolated production-resolution benchmark against the current renderer."""
from pathlib import Path
import shutil
import sys
import subprocess

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build import build

def main(dest):
    build(dest)
    driver = (HERE.parent/'driver.rs').read_text()
    # Share the exact feature extraction and integer network from the pilot.
    shared = driver[driver.index("const TILE:"):driver.index("fn write_rgb(")]
    src = """use jolteon_cpu::postfx::{denoise_budgeted, RenderBuffers};
use jolteon_dsl::Session;
use jolteon_ir::DenoiseMode;
use std::{env, fs, path::Path, time::Instant};
""" + shared + (HERE/"frames.rs").read_text()
    (dest/'pilot/src/main.rs').write_text(src)
    path = dest/'crates/jolteon-cpu/src/path_cycles.rs'
    orig = path.read_text()
    block = orig[orig.index('pub fn render_path_cycles_with_mode('):orig.index('/// Render a horizontal scanline band')]
    assert block.count('tile_coords.push((tx, ty));') == 1
    block = block.replace('render_path_cycles_with_mode(', 'render_reference_tiles(').replace(
        'mis_mode: MisMode,', 'mis_mode: MisMode, mask: &[bool],').replace(
        'tile_coords.push((tx, ty));','if mask[ty * tx_cnt + tx] { tile_coords.push((tx, ty)); }')
    path.write_text(orig+'\n'+block)
    cargo = shutil.which("cargo") or str(Path.home()/".cargo/bin/cargo")
    subprocess.run([cargo,"build","--release","-p","pilot"],cwd=dest,check=True)

if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
