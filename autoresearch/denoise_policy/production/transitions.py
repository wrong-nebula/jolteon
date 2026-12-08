"""Inspect three disjoint patches centered on the strongest changed pass transitions."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from artifacts import read_image, save_images
from run import CASES, MODEL


def gradient(im, axis, boundary, start):
    strip = im[boundary-1:boundary+1,start:start+16] if axis==0 else im[start:start+16,boundary-1:boundary+1]
    return np.diff(strip.astype('i2'),axis=axis).reshape(16,3)


def targets(stock,policy,budgets):
    h,w=stock.shape[:2]
    ranked=[]
    for axis in (0,1):
        changed=np.diff(budgets.astype('i2'),axis=axis)!=0
        for ty,tx in zip(*np.where(changed)):
            y,x=int(ty)*16,int(tx)*16
            boundary=(y if axis==0 else x)+16
            start=x if axis==0 else y
            # Two adjacent control lines must also fit in the sampled crop.
            if boundary<16 or boundary+16>stock.shape[axis] or start+16>stock.shape[1-axis]:
                continue
            s=gradient(stock,axis,boundary,start)
            p=gradient(policy,axis,boundary,start)
            ranked.append((float(abs(p-s).mean()),axis,boundary,start))
    selected=[]
    for delta,axis,boundary,start in sorted(ranked,reverse=True):
        x,y=(start-16,boundary-32) if axis==0 else (boundary-32,start-16)
        x=max(0,min(x,(w-64)//16*16))
        y=max(0,min(y,(h-64)//16*16))
        if any(max(abs(x-r['x']),abs(y-r['y']))<64 for r in selected): continue
        if axis==0 and not (y<=boundary-9 and boundary+8<y+64 and x<=start and start+16<=x+64): continue
        if axis==1 and not (x<=boundary-9 and boundary+8<x+64 and y<=start and start+16<=y+64): continue
        selected.append(dict(x=x,y=y,axis=axis,boundary=boundary,start=start,selection_delta=delta))
        if len(selected)==3: break
    return selected


def check(build,data,name,w,h,spp):
    folder=data/f'{name}-{w}x{h}-{spp}spp'
    dest=folder/'transitions'
    dest.mkdir(exist_ok=True)
    s,p=[read_image(folder/f'{m}.rgba',w,h) for m in ('stock','policy')]
    budgets=np.fromfile(folder/'budgets.u8',dtype='u1').reshape((h+15)//16,(w+15)//16)
    selected=targets(s,p,budgets)
    if selected:
        mask=np.zeros(budgets.shape,'u1')
        for row in selected:
            x,y=row['x']//16,row['y']//16
            mask[y:y+4,x:x+4]=1
        mask.tofile(dest/'reference.mask')
        subprocess.run([build/'target/release/pilot','reference',data/f'fixtures/{name}.jolt',dest,MODEL,
                        str(w),str(h),str(spp)],check=True)
        ref=read_image(dest/'reference.rgba',w,h)
        for row in selected:
            axis,boundary,start=[row[k] for k in ('axis','boundary','start')]
            for offset,key in ((0,'seam'),(-8,'before'),(8,'after')):
                ds,dp,dr=[gradient(im,axis,boundary+offset,start) for im in (s,p,ref)]
                row[key]={'stock':float(abs(ds-dr).mean()),'policy':float(abs(dp-dr).mean())}
            row['delta']=row['seam']['policy']-row['seam']['stock']
            control=np.mean([row[k]['policy']-row[k]['stock'] for k in ['before','after']])
            row['excess_over_controls']=row['delta']-float(control)
        save_images(dest,s,p,ref,budgets,selected)
    (dest/'transitions.json').write_text(json.dumps(selected,indent=2)+'\n')
    print(folder.name,[(round(r['delta'],2),round(r['excess_over_controls'],2)) for r in selected],flush=True)


if __name__=='__main__':
    for name,w,h,spp,_ in CASES:
        check(Path(sys.argv[1]),Path(sys.argv[2]),name,w,h,spp)
