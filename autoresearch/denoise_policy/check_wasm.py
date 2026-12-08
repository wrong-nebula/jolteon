"""Compare WASM integer predictions to all held-out Rust/PyTorch tile decisions."""
from pathlib import Path
import ctypes
import json
import platform
import subprocess
import sys
import tempfile
import zipfile


def check(bundle):
    source = Path(__file__).with_name("driver.rs").read_text()
    integer_functions = source[source.index("fn layer<"):source.index("fn write_rgb")]
    with zipfile.ZipFile(bundle) as archive, tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        cases = []
        models = []
        for item in sorted(n for n in archive.namelist() if n.endswith("/model.bin")):
            models.append(list(archive.read(item)))
            family = item.split("/")[0]
            for spp in (2, 8):
                prefix = f"{family}/{spp}/"
                features = archive.read(prefix+"input.u8")
                expected = archive.read(prefix+"predicted.u8")
                assert len(features) == 6*len(expected)
                for i, value in enumerate(expected):
                    row = features[6*i:6*i+6]
                    cases.append([len(models)-1,int.from_bytes(row[:4],"little"),int.from_bytes(row[4:],"little"),value])
        assert models and cases
        wrapper = """
#[no_mangle]
pub extern "C" fn score(model: usize, lo: u32, hi: u32) -> u8 {
    let [a,b,c,d] = lo.to_le_bytes();
    let [e,f,_,_] = hi.to_le_bytes();
    predict([a,b,c,d,e,f], &MODELS[model])
}
"""
        (work/"net.rs").write_text("const H:usize=8; const N:usize=6; const PASSES:usize=5;\n"
            + f"const MODELS:[[u8;140];{len(models)}]={models};\n"+integer_functions+wrapper)
        native = work/"native_policy.so"
        subprocess.run(["rustc","--edition=2021","--crate-type=cdylib","-O","net.rs","-o",str(native)],
                       cwd=work,check=True)
        score = ctypes.CDLL(str(native)).score
        score.argtypes = [ctypes.c_size_t,ctypes.c_uint32,ctypes.c_uint32]
        score.restype = ctypes.c_uint8
        for family, lo, hi, want in cases:
            assert score(family,lo,hi) == want, "Native policy mismatch"
        subprocess.run(["rustc","--edition=2021","--target","wasm32-unknown-unknown","--crate-type=cdylib",
                        "-O","net.rs","-o","net.wasm"],cwd=work,check=True)
        (work/"cases.json").write_text(json.dumps(cases))
        subprocess.run(["node","--input-type=module","-e","""
import fs from 'node:fs';
const {instance} = await WebAssembly.instantiate(fs.readFileSync('net.wasm'));
for(const [family,lo,hi,want] of JSON.parse(fs.readFileSync('cases.json'))) {
    if(instance.exports.score(family,lo,hi)!==want) throw Error('WASM policy mismatch');
}
"""],cwd=work,check=True)
        print(f"Matched {len(cases)} quantized tile decisions on {platform.machine()} and WASM across {len(models)} held-out models.")


if __name__ == "__main__":
    check(sys.argv[1])
