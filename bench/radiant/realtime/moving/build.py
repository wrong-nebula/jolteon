"""Build the moving-light example against the isolated realtime renderer."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import build, ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out/radiant-three-moving")
    base = parser.parse_args().output.resolve()
    build(base)
    crate = base / "build/crates/jolteon-gpu"
    lib = crate / "src/lib.rs"
    marker = "    impl GpuUploadedScene {"
    lib.write_text(lib.read_text().replace(marker, marker + "\n" + (HERE / "update.rs.inc").read_text(), 1))
    shutil.copy2(HERE / "moving.rs", crate / "examples")
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "jolteon-gpu", "--example", "moving"], cwd=base / "build", check=True)
