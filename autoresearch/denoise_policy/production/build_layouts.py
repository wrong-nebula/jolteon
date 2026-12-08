"""Add a comparison binary to the scratch build made by build_production.py."""
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def build(dest):
    post=dest/'crates/jolteon-cpu/src/postfx.rs'
    text=post.read_text()
    if 'pub fn denoise_layout8(' not in text:
        variant=text[text.index('pub fn denoise_budgeted('):text.index('pub fn denoise_fixed(')]
        key='(y / 16) * w.div_ceil(16) + x / 16'
        assert variant.count(key)==1
        post.write_text(text+'\n'+variant.replace(key,'(y / 8) * w.div_ceil(8) + x / 8').replace('fn denoise_budgeted(','fn denoise_layout8('))
    prod=(dest/'pilot/src/main.rs').read_text()
    shared=prod[:prod.index('fn main()')]
    # Extract the original per-tile feature math so every layout quantizes identically.
    start=shared.index('            let mut sum = ')
    end=shared.index('            rows.push(')
    body=shared[start:end].replace('if VAR_ONLY {\n                        continue;\n                    }','')
    body=body.replace('(y + TILE)', '(y + t.h)').replace('(x + TILE)', '(x + t.w)')
    feature='fn leaf_features(b:&RenderBuffers,t:Leaf)->[u8;N]{let (w,h)=(b.width as usize,b.height as usize); let (x,y)=(t.x,t.y);\n'+body+'\nsum.map(|v| (127.0*v.clamp(0.0,1.0)).round() as u8)\n}\n'
    path=dest/'pilot/src/bin/layouts.rs'
    path.parent.mkdir(exist_ok=True)
    path.write_text(shared+feature+(HERE/'layouts.rs').read_text())
    subprocess.run([shutil.which('cargo') or str(Path.home()/'.cargo/bin/cargo'),'build','--release','--bin','layouts'],cwd=dest,check=True)

if __name__=='__main__':build(Path(sys.argv[1]).resolve())
