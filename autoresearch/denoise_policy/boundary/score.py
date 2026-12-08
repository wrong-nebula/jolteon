"""Score identical production frames using the seam tests from the dense-smoothing study."""
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
import numpy as np
from run import CASES, METHODS, MODEL, POLICY, ROOT

sys.path.append(str(POLICY/'smooth'))
from evaluate import crop_pos, gradient, metrics, stress_segments


def case(build,data,previous,name,width,height):
    folder=data/f'{name}-{width}'
    def rgba(key):
        return np.memmap(folder/f'{key}.rgba',mode='r',dtype='u1',shape=(height,width,4))
    hashes={key:hashlib.sha256(rgba(key)).hexdigest() for key in METHODS}
    if hashes['wide']!=hashes['dense']:
        raise ValueError(f'Sparse/dense RGBA parity failed in {folder}')
    frames={m:rgba(m)[...,:3] for m in METHODS}
    prior=next(c for c in previous['cases'] if (c['scene'],c['width'],c['spp'])==(name,width,4))
    original=sorted(prior['targeted_unequal_budget_transitions'],key=lambda r:-r['delta'])
    known=[(r['axis'],r['boundary'],r['start']) for r in original]
    selected={m:stress_segments(frames['stock'],frames[m]) for m in ('wide','narrow')}
    pool=list(dict.fromkeys(known+selected['wide']+selected['narrow']))
    windows=[(r['x'],r['y']) for r in prior['uniform_crops']]
    mask=np.zeros(((height+15)//16,(width+15)//16),'u1')
    for x,y in windows+[crop_pos(seg,width,height) for seg in pool]:
        mask[y//16:y//16+4,x//16:x//16+4]=1
    mask.tofile(folder/'reference.mask')
    subprocess.run([build/'target/release/pilot','reference',data/f'fixtures/{name}.jolt',folder,
                    MODEL,str(width),str(height),'4'],check=True)
    ref=rgba('reference')[...,:3]
    errors=[]
    for seg in pool:
        row={m:{str(o):float(abs(gradient(im,seg,o)-gradient(ref,seg,o)).mean())
                for o in (-8,-4,0,4,8)} for m,im in frames.items()}
        errors.append(dict(segment=seg,gradient_mae=row))
    with (folder/'timing.csv').open() as f:
        raw=[dict(round=int(r['round']),method=r['method'],frame_s=float(r['frame_s']),filter_s=float(r['filter_s'])) for r in csv.DictReader(f)]
    assert len(raw)==16 and all({r['method'] for r in raw if r['round']==rd}==set(METHODS) for rd in range(4))
    get=lambda m,k:[r[k] for r in raw if r['method']==m]
    times={}
    for m in METHODS:
        paired=[100*(t/s-1) for t,s in zip(get(m,'frame_s'),get('stock','frame_s'))]
        times[m]=dict(frame_s=statistics.median(get(m,'frame_s')),filter_s=statistics.median(get(m,'filter_s')),
                      paired_change_pct=paired,median_paired_change_pct=statistics.median(paired))
    coverage={m:int((folder/f'{m}.count').read_text())/(width*height) for m in ('wide','narrow')}
    x,y=crop_pos(known[0],width,height)
    np.savez_compressed(folder/'crop.npz',**{m:im[y:y+64,x:x+64].copy() for m,im in {**frames,'reference':ref}.items()})
    result=dict(scene=name,width=width,height=height,spp=4,raw=raw,times=times,stored_weight_fraction=coverage,
                image_sha256=hashes,uniform=metrics(frames,ref,windows),target=known[0],segments=errors,
                worst_sampled_excess={m:max(r['gradient_mae'][m]['0']-r['gradient_mae']['stock']['0'] for r in errors) for m in METHODS})
    print(name,width,times,coverage,errors[0],flush=True)
    return result


if __name__=='__main__':
    build,data=(Path(p).resolve() for p in sys.argv[1:])
    previous=json.loads((ROOT/'bench/results/denoise_policy_production_colab.json').read_text())
    cases=[case(build,data,previous,*params) for params in CASES]
    cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),platform.machine())
    summary=dict(cpu=cpu,logical_cpus=len(os.sched_getaffinity(0)),checkpoint_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                 rust=subprocess.check_output([str(Path.home()/'.cargo/bin/rustc'),'-V'],text=True).strip(),
                 methods={'stock':'Five passes','dense':'Full-frame interpolated map, radius 8','wide':'Boundary-only radius 8','narrow':'Boundary-only radius 4'},
                 timing='Four rounds per case, balanced four-method Williams order, fresh BVH and lighting build, path tracing, filter with inference, tone mapping and audit. Import and file output excluded.',
                 quality='Bitwise RGBA equality for dense and wide. Independent 256-spp references on 25 fixed windows and union of known and newly selected stress segments, with offsets up to eight pixels. Error is displayed RGB gradient MAE in 0–255 units.',
                 cases=cases)
    (data/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
