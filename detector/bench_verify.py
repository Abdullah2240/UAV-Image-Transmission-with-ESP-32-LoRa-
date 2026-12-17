#!/usr/bin/env python
"""Compares person models as the laptop's second opinion, on the same drone-style cut-outs (17 Dec comparison).

    python detector/bench_verify.py OUT name=weights.pt [name=weights.pt ...]
Every model gets the same pictures and the same canvas as ground_station.yolo_verifier. "Found at 5% false alarms"
puts every model's cutoff where it calls 5% of the empty places a person, so models that score low are not punished
for it. Positives: the 400 people of detector/eval_crops.py (val). Negatives: 400 places without a person in the same
photos, same sizes, shrinking and compression. Scores are saved per model, so more models can be added later."""
import json, random, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT)); import eval_crops as E
D=ROOT/'data/sar-practice'; OUT=Path(sys.argv[1]); OUT.mkdir(exist_ok=True)
def crops():
    labels=sorted((D/'labels/val').glob('*.txt')); random.Random(0).shuffle(labels); rng=random.Random(1)
    pos,neg=[],[]
    for l in labels:
        if len(pos)>=400 and len(neg)>=400: break
        p=next((D/'images/val').glob(l.stem+'.*'),None)
        if p is None: continue
        src=l.stem.split('_')[0]; im=None; px=[]; dims=[]
        rows=[tuple(map(float,x.split())) for x in l.read_text().splitlines()]
        im=Image.open(p).convert('RGB'); W,H=im.size
        for _,cx,cy,w,h in rows:
            bw,bh=w*W,h*H; px.append((cx*W-bw/2,cy*H-bh/2,cx*W+bw/2,cy*H+bh/2))
            if bh<12: continue
            x1,y1,x2,y2=px[-1][0]-.15*bw,px[-1][1]-.15*bh,px[-1][2]+.15*bw,px[-1][3]+.15*bh
            dims.append((x2-x1,y2-y1))
            if len(pos)<400: pos.append((src,im.crop((max(0,x1),max(0,y1),min(W,x2),min(H,y2))),bh/(y2-y1)))
        for bw,bh in dims[:2]:
            if len(neg)>=400 or bw>=W or bh>=H: continue
            for _ in range(40):
                x,y=rng.uniform(0,W-bw),rng.uniform(0,H-bh)
                if all(x+bw<=a or x>=c or y+bh<=b or y>=d for a,b,c,d in px):
                    neg.append((src,im.crop((x,y,x+bw,y+bh)),1/1.3)); break
    return pos,neg
def drone(c,f,size):
    h=max(8,round(size/f)); s=c.resize((max(8,round(c.width*h/c.height)),h),Image.LANCZOS)
    data,meta=E.C.enc_B3(s,30); im=E.C.dec_B3(data,meta)
    k=256/im.height; up=im.resize((max(1,round(im.width*k)),256),Image.BICUBIC)
    cv=Image.new('RGB',(max(320,up.width),320),(114,)*3); cv.paste(up,((cv.width-up.width)//2,32)); return cv
pos,neg=crops(); src=np.array([s for s,_,_ in pos]); nsrc=np.array([s for s,_,_ in neg])
print('people',dict(zip(*np.unique(src,return_counts=True))),'no person',dict(zip(*np.unique(nsrc,return_counts=True))),flush=True)
sets={z:([drone(c,f,z) for _,c,f in pos],[drone(c,f,z) for _,c,f in neg]) for z in (48,96)}
def auc(p,n): return float((p[:,None]>n[None]).mean()+.5*(p[:,None]==n[None]).mean())
def report(name,score):
    r={}
    for z,(P,N) in sets.items():
        t=time.time(); p,n=np.array(score(P)),np.array(score(N)); ms=(time.time()-t)/(len(P)+len(N))*1000
        np.savez(OUT/f'{name}_{z}.npz',p=p,n=n,src=src,nsrc=nsrc)
        thr=np.quantile(n,.95); r[z]=dict(recall25=(p>=.25).mean(),false25=(n>=.25).mean(),recall_at5=(p>thr).mean(),
          afo=(p[src=='afo']>thr).mean(),coco=(p[src=='coco']>thr).mean(),auc=auc(p,n),ms=ms)
        print(f'{name:16s} {z}px  found@25% {r[z]["recall25"]:.0%}  false@25% {r[z]["false25"]:.0%} | at 5% false alarms: found {r[z]["recall_at5"]:.0%} (water {r[z]["afo"]:.0%}, everyday {r[z]["coco"]:.0%})  AUC {r[z]["auc"]:.3f}  {ms:.0f} ms',flush=True)
    (OUT/f'{name}.json').write_text(json.dumps({str(k):{a:float(b) for a,b in v.items()} for k,v in r.items()},indent=1))
def ultra(w):
    from ultralytics import YOLO,RTDETR
    m=(RTDETR if 'rtdetr' in w else YOLO)(w)
    def s(ims):
        o=[]
        for i in ims:
            b=m.predict(i,imgsz=320,conf=.001,classes=[0],verbose=False,device='mps')[0].boxes; o.append(float(b.conf.max()) if len(b) else 0.)
        return o
    return s
for a in sys.argv[2:]:
    name,w=a.split('='); 
    try: report(name,ultra(w))
    except Exception as e: print('FAILED',name,type(e).__name__,str(e)[:200],flush=True)
print('BENCH DONE')
