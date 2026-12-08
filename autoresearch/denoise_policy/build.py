"""Build the research binary in a scratch directory using the checkout's exact filter."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def build(dest):
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    names = ["jolteon-bvh", "jolteon-ir", "jolteon-cpu", "jolteon-dsl"]
    members = [f"crates/{n}" for n in names]
    for member in members:
        shutil.copytree(ROOT / member, dest / member, dirs_exist_ok=True)
    manifest = (ROOT / "Cargo.toml").read_text().split("[workspace.package]", 1)[1]
    (dest / "Cargo.toml").write_text('[workspace]\nresolver="2"\nmembers='
        + str(members + ["pilot"]).replace("'", '"') + '\n[workspace.package]' + manifest)
    crate = dest / "pilot"
    (crate / "src").mkdir(parents=True, exist_ok=True)
    (crate / "Cargo.toml").write_text('[package]\nname="pilot"\nversion="0.1.0"\nedition="2021"\n'
        + '[dependencies]\n' + ''.join(f'{n}={{path="../crates/{n}"}}\n' for n in names))
    shutil.copyfile(HERE / "driver.rs", crate / "src/main.rs")
    source = dest / "crates/jolteon-cpu/src/postfx.rs"
    original = source.read_text()
    start = original.index("pub fn denoise_atrous(")
    end = original.index("/// Dual Kawase", start)
    variant = original[start:end].replace("denoise_atrous(", "denoise_budgeted(").replace(
        "mode: DenoiseMode)", "mode: DenoiseMode, budgets: &[u8], limit: usize)")
    marker = "if buf.bypass_denoise[idx] || buf.obj_id[idx] == 0 {"
    assert variant.count(marker) == 1 and variant.count("0..passes") == 1
    variant = variant.replace("0..passes", "0..passes.min(limit)").replace(marker,
        "if pass >= budgets[(y / 16) * w.div_ceil(16) + x / 16] as usize || "
        + marker.removeprefix("if "))
    fixed = original[start:end].replace("denoise_atrous(", "denoise_fixed(").replace(
        "mode: DenoiseMode)", "mode: DenoiseMode, limit: usize)").replace("0..passes", "0..passes.min(limit)")
    source.write_text(original + "\n" + variant + "\n" + fixed)
    lib = source.with_name("lib.rs")
    renderer = lib.read_text()
    start = renderer.index("pub fn render_scene_with_cache(")
    end = renderer.index("/// Fast interactive", start)
    body = renderer[start:end]
    assert body.count("postfx::denoise_atrous(&mut buffers, cfg.denoise);") == 1
    body = body.replace("pub fn render_scene_with_cache(", "pub fn render_with_policy(").replace(
        "history: &mut realtime::TemporalHistory,", "history: &mut realtime::TemporalHistory, filter: impl FnOnce(&mut postfx::RenderBuffers),"
    ).replace("postfx::denoise_atrous(&mut buffers, cfg.denoise);", "filter(&mut buffers);")
    lib.write_text(renderer + "\n" + body)
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
    subprocess.run([cargo, "build", "--release", "-p", "pilot"], cwd=dest, check=True)


if __name__ == "__main__":
    build(sys.argv[1])
