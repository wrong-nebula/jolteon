"""Score alternate layouts on identical reference windows and a common pool of stress segments."""
from pathlib import Path
import hashlib
import json
import sys
import csv
import statistics
import subprocess
import numpy as np
from artifacts import read_image, deltas
from run import MODEL

METHODS=['square','wide','tall','adaptive']
W,H=1920,1080

def slice_gradient(im,axis,boundary,start,length=8):
    if axis==0:
        return im[boundary,start:start+length].astype('i2')-im[boundary-1,start:start+length]
    return im[start:start+length,boundary].astype('i2')-im[start:start+length,boundary-1]

def stress(stock,im,budgets):
    candidates=[]
    for axis in (0,1):
        for i,j in np.argwhere(np.diff(budgets.astype('i2'),axis=axis)!=0):
            edge=8*int((i if axis==0 else j)+1)
            start=8*int(j if axis==0 else i)
            if edge<16 or edge>=stock.shape[axis]-16 or start+8>stock.shape[1-axis]:continue
            score=abs(slice_gradient(im,axis,edge,start)-slice_gradient(stock,axis,edge,start)).mean()
            candidates.append((float(score),axis,edge,start))
    chosen=[]
    for score,axis,boundary,start in sorted(candidates,reverse=True):
        cx,cy=(start,boundary) if axis==0 else (boundary,start)
        if all(max(abs(cx-x),abs(cy-y))>=64 for _,_,_,x,y in chosen):
            chosen.append((axis,boundary,start,cx,cy))
        if len(chosen)==3:break
    return [tuple(r[:3]) for r in chosen]

def study(build,data,name):
    prior=data/f'{name}-1920x1080-4spp'
    out=prior/'layouts'
    stock=read_image(prior/'stock.rgba',W,H)
    images={m:read_image(out/f'{m}.rgba',W,H) for m in METHODS}
    assert np.array_equal(images['square'],read_image(prior/'policy.rgba',W,H))
    maps={}
    for m in METHODS:
        raw=np.fromfile(out/f'{m}.map',dtype='u1')
        if m=='square':
            maps[m]=raw.reshape((H+15)//16,W//16).repeat(2,0).repeat(2,1)[:H//8]
        else:
            maps[m]=raw.reshape(H//8,W//8)
    assert all(a.min()>=1 and a.max()<=5 for a in maps.values())
    prim=json.loads((prior/'report.json').read_text())
    fixed=[(c['x'],c['y']) for c in prim['uniform_crops']]
    common_ref=read_image(prior/'reference.rgba',W,H)
    original=json.loads((prior/'transitions/transitions.json').read_text())
    picks={m:stress(stock,images[m],maps[m]) for m in METHODS}
    pool=sorted(set(seg for segs in picks.values() for seg in segs))
    # Include the original most regressed 16-pixel seam (score both halves).
    key=max(original,key=lambda v:v['delta'])
    orig=(key['axis'],key['boundary'],key['start'])
    pool=sorted(set(pool)|{orig,(orig[0],orig[1],orig[2]+8)})
    mask=np.zeros(((H+15)//16,W//16),'u1')
    for axis,b,s in pool:
        for yy,xx in ([(b-1,s),(b,s),(b-1,s+7),(b,s+7)] if axis==0 else [(s,b-1),(s,b),(s+7,b-1),(s+7,b)]):
            mask[yy//16,xx//16]=1
    mask.tofile(out/'reference.mask')
    subprocess.run([build/'target/release/pilot','reference',data/f'fixtures/{name}.jolt',out,MODEL,
                    str(W),str(H),'4'],check=True)
    ref=read_image(out/'reference.rgba',W,H)
    report={}
    with (out/'timings.csv').open() as f:
        times=[(int(rd),int(pos),m,float(t),float(ft)) for rd,pos,m,t,ft in csv.reader(f)]
    for m,im in {'stock':stock,**images}.items():
        color=[];edges=[];changed=[]
        for x,y in fixed:
            rect=np.s_[y:y+64,x:x+64]
            diff=im[rect].astype('i2')-common_ref[rect]
            color.append(abs(diff).mean(2).ravel())
            for axis in [0,1]:
                gap=abs(np.diff(diff,axis=axis)).mean(2)
                edges.append(np.take(gap,np.arange(7,63,8),axis=axis).ravel())
                if m!='stock':
                    local=maps[m][y//8:y//8+8,x//8:x//8+8].repeat(8,0).repeat(8,1)
                    switched=np.diff(local.astype('i2'),axis=axis)!=0
                    delta=gap-abs(deltas(stock[rect],axis)-deltas(common_ref[rect],axis)).mean(2)
                    changed.append(delta[switched])
        errors=[]
        for axis,b,s in pool:
            g=slice_gradient(im,axis,b,s);rg=slice_gradient(ref,axis,b,s)
            base=slice_gradient(stock,axis,b,s)
            errors.append(float(abs(g-rg).mean()-abs(base-rg).mean()))
        base=slice_gradient(stock,*orig,16)
        rg=slice_gradient(ref,*orig,16)
        obj=dict(uniform_color=float(np.concatenate(color).mean()),uniform_grid=float(np.concatenate(edges).mean()),
                 stress_segment_deltas=errors,worst_stress_delta=max(errors),
                 original_seam_delta=float(abs(slice_gradient(im,*orig,16)-rg).mean()-abs(base-rg).mean()))
        if m!='stock':
            row=[r for r in times if r[2]==m]
            switched=np.concatenate(changed)
            obj.update(median_frame_s=statistics.median(r[3] for r in row),median_filter_s=statistics.median(r[4] for r in row),
                       uniform_switch_edge_count=len(switched),uniform_switch_delta=float(switched.mean()) if len(switched) else None,
                       actual_leaf_counts_w_by_h=json.loads((out/f'{m}.counts').read_text()) if m!='square' else [[0,0,0],[0,8160,0],[0,0,0]])
        report[m]=obj
    result=dict(scene=name,width=W,height=H,spp=4,timings=times,methods=report,segments=pool,candidate_segments=picks,
                original_seam=orig,checkpoint_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest())
    (out/'layout-report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(name,{m:(v.get('median_frame_s'),v.get('median_filter_s'),v['original_seam_delta'],v['worst_stress_delta']) for m,v in report.items()},flush=True)

if __name__=='__main__':
    for name in ('parts','chair'):study(Path(sys.argv[1]),Path(sys.argv[2]),name)
