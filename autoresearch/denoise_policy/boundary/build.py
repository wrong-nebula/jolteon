"""Create both boundary schedules around the unmodified core tap loop in a scratch build."""
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def once(src,old,new):
    if src.count(old)!=1:
        raise ValueError(f'unexpected renderer source near {old!r}')
    return src.replace(old,new)


def build(dest):
    post=dest/'crates/jolteon-cpu/src/postfx.rs'
    text=post.read_text()
    if 'pub fn denoise_boundary(' not in text:
        src=text[text.index('pub fn denoise_smooth('):]
        src=once(src,'fn denoise_smooth(', 'fn denoise_boundary(')
        src=once(src,'limit: usize)', 'limit: usize, radius: usize)')
        src=once(src,'let map = pass_blend::budget_map(w, h, budgets);',
                 'let plan = spans::Plan::new(w, h, budgets, radius, passes.min(limit));')
        start=src.index('            for x in 0..w {',src.index('for pass in 0..passes.min(limit)'))
        end=src.index('\n        }\n        core::mem::swap',start)
        loop=once(src[start:end],'for x in 0..w','for x in start..end')
        lookup='map[idx].saturating_sub(pass as u8 * pass_blend::UNIT)'
        # The constant in the full-span specialization removes interpolation and its branch.
        full=once(loop,lookup,'pass_blend::UNIT')
        blend=once(loop,lookup,'weights[x-start].saturating_sub(pass as u8 * pass_blend::UNIT)')
        src=src[:start]+'''
            let mut start = 0;
            for span in plan.row(pass,y) {
                let end = span.end;
                match span.work {
                    spans::Work::Skip => {
                        let range = y*w+start..y*w+end;
                        pong[range.clone()].copy_from_slice(&ping[range.clone()]);
                        var_pong[range.clone()].copy_from_slice(&var_ping[range]);
                    }
                    spans::Work::Full => {'''+full+'''}
                    spans::Work::Blend(offset) => {
                        let weights = &plan.weights[offset..offset+end-start];
                        '''+blend+'''}
                }
                start = end;
            }'''+src[end:]
        shutil.copyfile(HERE/'spans.rs',post.with_name('spans.rs'))
        post.write_text(text+'\n#[path="spans.rs"] mod spans;\n'+src+
                        '\npub fn boundary_weight_count(w:usize,h:usize,b:&[u8],radius:usize)->usize {spans::Plan::new(w,h,b,radius,0).weights.len()}\n')
    original=(dest/'pilot/src/bin/smooth.rs').read_text()
    shared=original[:original.index('fn main()')].replace('denoise_budgeted, RenderBuffers','RenderBuffers')
    main=shared+(HERE/'frames.rs').read_text()
    bin=dest/'pilot/src/bin/boundary.rs'
    bin.write_text(main)
    cargo=shutil.which('cargo') or str(Path.home()/'.cargo/bin/cargo')
    subprocess.run([cargo,'test','--release','-p','pilot','--bin','boundary'],cwd=dest,check=True)
    subprocess.run([cargo,'build','--release','--bin','boundary'],cwd=dest,check=True)


if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
