"""Evaluate fixed and newly located seams in production images against independent references."""
import csv
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys

import numpy as np
from run import CASES, MODEL, ROOT

METHODS=('stock','hard','smooth')


def gradient(image,segment,offset=0):
    axis,boundary,start=segment
    boundary+=offset
    if axis==0:
        return image[boundary,start:start+16].astype('i2')-image[boundary-1,start:start+16]
    return image[start:start+16,boundary].astype('i2')-image[start:start+16,boundary-1]


def stress_segments(stock,method):
    # Search each orientation on gridlines and also 4 and 8 px into the feather.
    # Rank 16-pixel segments; suppress neighboring hits before choosing a reference.
    ranked=[]
    for axis in (0,1):
        a=np.moveaxis(stock,axis,0)
        b=np.moveaxis(method,axis,0)
        width=(a.shape[1]//16)*16
        for line in range(16,a.shape[0]-16,4):
            change=(b[line,:width].astype('i2')-b[line-1,:width])-(a[line,:width].astype('i2')-a[line-1,:width])
            scores=abs(change).reshape(-1,16,3).mean((1,2))
            for i in np.argsort(scores,kind='stable')[-8:]:
                if scores[i]>0:
                    ranked.append((float(scores[i]),axis,line,int(i)*16))
    chosen=[]
    for _,axis,b,s in sorted(ranked,reverse=True):
        pos=(b,s) if axis==0 else (s,b)
        if all(max(abs(pos[0]-y),abs(pos[1]-x))>=64 for _,y,x in chosen):
            chosen.append(((axis,b,s),*pos))
        if len(chosen)==6:break
    return [v[0] for v in chosen]


def crop_pos(seg,w,h):
    axis,b,s=seg
    x,y=(s-16,b-32) if axis==0 else (b-32,s-16)
    return max(0,min(x//16*16,(w-64)//16*16)),max(0,min(y//16*16,(h-64)//16*16))


def metrics(images,ref,windows):
    scores={}
    for m,im in images.items():
        color=[];edge=[];control=[]
        for x,y in windows:
            diff=im[y:y+64,x:x+64].astype('i2')-ref[y:y+64,x:x+64]
            color.append(abs(diff).mean())
            for axis in (0,1):
                err=abs(np.diff(diff,axis=axis)).mean(2)
                edge.append(np.take(err,[15,31,47],axis=axis).mean())
                control.append(np.take(err,[7,23,39,55],axis=axis).mean())
        scores[m]={k:float(np.mean(v)) for k,v in [('color',color),('grid',edge),('interior',control)]}
    return scores


def case(build,out,prior,name,w,h,rounds):
    folder=out/f'{name}-{w}'
    def image(folder,key):
        return np.memmap(folder/f'{key}.rgba',mode='r',dtype='u1',shape=(h,w,4))[...,:3]
    imgs={key:image(folder,key) for key in METHODS}
    old=next(c for c in prior['cases'] if (c['scene'],c['width'],c['spp'])==(name,w,4))
    before=sorted(old['targeted_unequal_budget_transitions'],key=lambda r:-r['delta'])
    known=[(r['axis'],r['boundary'],r['start']) for r in before]
    picks={m:stress_segments(imgs['stock'],imgs[m]) for m in ('hard','smooth')}
    pool=list(dict.fromkeys(known+picks['hard']+picks['smooth']))
    uniform=[(r['x'],r['y']) for r in old['uniform_crops']]
    mask=np.zeros(((h+15)//16,(w+15)//16),dtype='u1')
    for x,y in uniform+[crop_pos(seg,w,h) for seg in pool]:
        mask[y//16:y//16+4,x//16:x//16+4]=1
    mask.tofile(folder/'reference.mask')
    subprocess.run([build/'target/release/pilot','reference',out/f'fixtures/{name}.jolt',folder,MODEL,str(w),str(h),'4'],check=True)
    ref=image(folder,'reference')
    errors=[]
    for seg in pool:
        measured={}
        for m,im in imgs.items():
            measured[m]={}
            for offset in [-8,-4,0,4,8]:
                measured[m][str(offset)]=float(abs(gradient(im,seg,offset)-gradient(ref,seg,offset)).mean())
        errors.append(dict(segment=seg,gradient_mae=measured))
    x,y=crop_pos(known[0],w,h)
    patches={m:im[y:y+64,x:x+64].copy() for m,im in {**imgs,'reference':ref}.items()}
    np.savez_compressed(folder/'crop.npz',**patches)
    with (folder/'timing.csv').open() as f:
        timings=[dict(round=int(r['round']),method=r['method'],frame_s=float(r['frame_s']),filter_s=float(r['filter_s'])) for r in csv.DictReader(f)]
    assert len(timings)==rounds*3
    medians={m:{k:statistics.median(r[k] for r in timings if r['method']==m) for k in ['frame_s','filter_s']} for m in METHODS}
    excess={m:max(s['gradient_mae'][m]['0']-s['gradient_mae']['stock']['0'] for s in errors) for m in METHODS}
    report=dict(scene=name,width=w,height=h,spp=4,timings=timings,medians=medians,
                uniform=metrics(imgs,ref,uniform),original_target=known[0],selection=picks,
                segments=errors,worst_sampled_excess=excess,uniform_windows=uniform)
    print(name,w,'original',errors[0], 'stress',excess,'timing',medians,flush=True)
    return report


if __name__=='__main__':
    build,out=map(lambda p:Path(p).resolve(),sys.argv[1:])
    prior=json.loads((ROOT/'bench/results/denoise_policy_production_colab.json').read_text())
    results=[case(build,out,prior,*item) for item in CASES]
    cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),platform.machine())
    (out/'results.json').write_text(json.dumps(dict(checkpoint_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        cpu=cpu,rust=subprocess.check_output([str(Path.home()/'.cargo/bin/rustc'),'-V'],text=True).strip(),
        full_frame='Fresh BVH, lighting, tracing, filter (including inference), tone mapping and audit. File I/O and scene import excluded.',
        protocol='Frozen 140-byte network. 25 fixed windows and union of earlier seams and new hard/smooth stress segments. Independent 256-spp reference. Signed-gradient MAE in display RGB units (0–255).',
        cases=results),indent=2)+'\n')
