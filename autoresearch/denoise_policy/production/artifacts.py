"""Measure display-space seams on a fixed grid and on the strongest changed grid patches."""
import argparse
import csv
import json
import math
import statistics
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from run import CASES, MODEL

SIDE=64
TILE=16


def read_image(path,w,h):
    return np.memmap(path,mode='r',dtype='u1',shape=(h,w,4))[...,:3]


def deltas(im,axis):
    return np.diff(im.astype(np.int16),axis=axis)


def summarize(values):
    if not len(values):
        return {'count':0,'mean':None,'p99':None}
    return {'count':len(values),'mean':float(values.mean()),'p99':float(np.percentile(values,99))}


def choose_windows(stock,policy,budgets):
    h,w=stock.shape[:2]
    # Gradients crossing a tile are at pixel pairs (k*16-1, k*16).
    # Select stress patches using the low-spp pair alone, before viewing references.
    sums=np.zeros((h//SIDE,w//SIDE),float)
    whole={}
    for axis in (0,1):
        selected=np.arange(TILE-1,stock.shape[axis]-1,TILE)
        all_edges=[]
        mixed_edges=[]
        stock_rows=np.moveaxis(stock,axis,0)
        policy_rows=np.moveaxis(policy,axis,0)
        for edge in selected:
            a=stock_rows[edge+1].astype('i2')-stock_rows[edge]
            b=policy_rows[edge+1].astype('i2')-policy_rows[edge]
            magnitude=abs(a-b).mean(1)
            mixed=np.take(budgets,edge//TILE,axis=axis)!=np.take(budgets,edge//TILE+1,axis=axis)
            mixed=np.repeat(mixed,TILE)[:len(magnitude)]
            all_edges.append(magnitude.astype('f'))
            mixed_edges.append(magnitude[mixed].astype('f'))
            # Exclude outer crop edges: each stored pair must lie inside its patch.
            if edge%SIDE!=SIDE-1 and (edge//SIDE)<sums.shape[axis]:
                n=sums.shape[1-axis]
                score=magnitude[:n*SIDE].reshape(n,SIDE).sum(1)
                if axis==0: sums[edge//SIDE,:]+=score
                else: sums[:,edge//SIDE]+=score
        whole[['horizontal','vertical'][axis]]={'all':summarize(np.concatenate(all_edges)),
                                                'unequal_budgets':summarize(np.concatenate(mixed_edges))}
    uniform=[]
    for fy in (.12,.32,.5,.68,.88):
        for fx in (.12,.32,.5,.68,.88):
            x=int((w-SIDE)*fx)//TILE*TILE
            y=int((h-SIDE)*fy)//TILE*TILE
            uniform.append((x,y))
    stress=[]
    for idx in np.argsort(-sums.ravel(),kind='stable'):
        r,c=np.unravel_index(idx,sums.shape)
        pos=(int(c*SIDE),int(r*SIDE))
        if sums[r,c] <= 0: break
        if all(max(abs(pos[0]-x),abs(pos[1]-y))>=SIDE for x,y in uniform+stress):
            stress.append(pos)
        if len(stress)==6: break
    return uniform,stress,whole


def quality(coords,stock,policy,ref,budgets):
    records={k:[[],[]] for k in ['color','grid','off_grid','unequal_budgets']}
    crops=[]
    for x,y in coords:
        s,p,r=[im[y:y+SIDE,x:x+SIDE] for im in (stock,policy,ref)]
        budgets_crop=budgets[y//TILE:y//TILE+4,x//TILE:x//TILE+4].repeat(TILE,0).repeat(TILE,1)
        values=[[],[]]
        for j,img in enumerate((s,p)):
            records['color'][j].append(abs(img.astype('i2')-r).mean(2).ravel())
            for axis in (0,1):
                gap=abs(deltas(img,axis)-deltas(r,axis)).mean(2)
                positions=np.arange(SIDE-1)+1
                seam=np.take(gap,np.flatnonzero(positions%TILE==0),axis=axis)
                records['grid'][j].append(seam.ravel())
                values[j].append(seam.ravel())
                records['off_grid'][j].append(np.take(gap,np.flatnonzero(positions%TILE==8),axis=axis).ravel())
                records['unequal_budgets'][j].append(gap[np.diff(budgets_crop.astype('i2'),axis=axis)!=0])
        a,b=[np.concatenate(v).mean() for v in values]
        crops.append({'x':x,'y':y,'stock_grid_mae':float(a),'policy_grid_mae':float(b),'delta':float(b-a)})
    out={}
    for k,methods in records.items():
        a,b=[np.concatenate(m) if m else np.empty(0) for m in methods]
        out[k]={'stock':summarize(a),'policy':summarize(b),'paired_delta':summarize(b-a)}
    return out,crops


def save_images(out,stock,policy,ref,budgets,rows):
    # Keep the three largest measured regressions, with coordinates for replay.
    worst=sorted(rows,key=lambda r:r['delta'],reverse=True)[:3]
    cols=['Stock','140-byte policy','256 spp reference','8x absolute difference','Passes (dark = fewer)']
    zoom=144
    sheet=Image.new('RGB',(len(cols)*(zoom+10)+16,len(worst)*(zoom+32)+40),(250,250,250))
    draw=ImageDraw.Draw(sheet)
    for j,title in enumerate(cols):draw.text((10+j*(zoom+10),8),title,fill='black')
    for i,row in enumerate(worst):
        x,y=row['x'],row['y']
        s,p,r=[np.array(im[y:y+SIDE,x:x+SIDE]) for im in (stock,policy,ref)]
        diff=np.clip(8*abs(p.astype('i2')-s),0,255).astype('u1')
        mask=budgets[y//16:y//16+4,x//16:x//16+4].repeat(16,0).repeat(16,1)
        imgs=[s,p,r,diff,np.stack([mask*35,mask*43,mask*50],axis=-1)]
        yy=32+i*(zoom+32)
        for j,img in enumerate(imgs):
            sheet.paste(Image.fromarray(img).resize((zoom,zoom),Image.Resampling.NEAREST),(10+j*(zoom+10),yy))
        draw.text((10,yy+zoom+3),f"x={x}, y={y}     change in grid gradient error {row['delta']:+.2f} RGB code values",fill='black')
    sheet.save(out/'worst-crops.png')
    return worst


def case(build,data,scene,w,h,spp):
    out=data/f'{scene}-{w}x{h}-{spp}spp'
    stock,policy=[read_image(out/f'{name}.rgba',w,h) for name in ('stock','policy')]
    budgets=np.fromfile(out/'budgets.u8',dtype='u1').reshape(math.ceil(h/TILE),math.ceil(w/TILE))
    uniform,stress,whole=choose_windows(stock,policy,budgets)
    mask=np.zeros(budgets.shape,'u1')
    for x,y in uniform+stress:mask[y//16:y//16+4,x//16:x//16+4]=1
    mask.tofile(out/'reference.mask')
    subprocess.run([build/'target/release/pilot','reference',data/f'fixtures/{scene}.jolt',out,MODEL,
                    str(w),str(h),str(spp)],check=True)
    ref=read_image(out/'reference.rgba',w,h)
    uq,ur=quality(uniform,stock,policy,ref,budgets)
    sq,sr=quality(stress,stock,policy,ref,budgets)
    worst=save_images(out,stock,policy,ref,budgets,ur+sr)
    with (out/'seconds.csv').open() as f:
        timings=[dict(pair=int(a),slot=int(b),method=c,seconds=float(d)) for a,b,c,d in csv.reader(f)]
    each={m:[t['seconds'] for t in timings if t['method']==m] for m in ('stock','policy')}
    pair_pct=[100*(p/s-1) for p,s in zip(each['policy'],each['stock'])]
    report=dict(scene=scene,width=w,height=h,spp=spp,raw_timings=timings,
                median_seconds={m:statistics.median(times) for m,times in each.items()},
                paired_change_pct=pair_pct,median_paired_change_pct=statistics.median(pair_pct),
                pass_histogram={str(p):int((budgets==p).sum()) for p in range(1,6)},
                whole_frame_gradient_difference=whole,uniform_reference=uq,stress_reference=sq,
                uniform_crops=ur,stress_crops=sr,worst_crops=worst)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(out.name,report['median_seconds'],report['median_paired_change_pct'],uq['grid']['paired_delta'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build',type=Path)
    parser.add_argument('data',type=Path)
    args=parser.parse_args()
    for scene,w,h,spp,_ in CASES:
        case(args.build,args.data,scene,w,h,spp)
