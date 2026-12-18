"""Ranks open person models as the laptop's second opinion on the pictures our camera actually sent.
    python detector/compare_laptop_models.py [PICTURES]
PICTURES holds demo_*/roi_*.png (ground/out on the team laptop; not in git: faces). Labels: detector/camera_crop_labels.json
(37 people, 17 nobody, by eye, 17 Dec) plus 3 people / 2 nobody from the 18 Dec run. Results: detector/results/laptop_models_18dec.md.
"""
import sys,json,time
sys.path.insert(0,'detector')
from pathlib import Path
from PIL import Image
import numpy as np
import eval_camera_crops as E
from ultralytics import YOLO, RTDETR
root=Path(sys.argv[1]) if len(sys.argv) > 1 else Path("ground/out")  # folder with demo_*/roi_*.png (not in git: faces)
L=json.load(open('detector/camera_crop_labels.json'))
find=lambda n: next(iter(root.rglob(n)))
P=[Image.open(find(n)).convert('RGB') for n in L['person']]; N=[Image.open(find(n)).convert('RGB') for n in L['nobody']]
d=next(root.rglob('demo_20261218_141355'), Path('ground/out/demo_20261218_141355'))  # today's run may sit in this clone
TP=[Image.open(d/f's1_roi_t{a}.png').convert('RGB') for a in ('1_r2','3_r4','3_r5')]
TN=[Image.open(d/f's1_roi_t{a}.png').convert('RGB') for a in ('2_r1','4_r3')]
M=[('YOLO11n, plain','detector/data/models/yolo11n.pt'),('YOLO11s, plain','detector/data/models/yolo11s.pt'),
   ('YOLO11m, plain (now)','detector/data/models/yolo11m.pt'),('YOLO11x, plain','detector/data/models/yolo11x.pt'),
   ('RT-DETR-L, plain','detector/data/models/rtdetr-l.pt'),('YOLO11n, our AFO+COCO','detector/results/practice_afo_coco/best.pt'),
   ('YOLO11n, 1-round test','detector/results/smoke-afo/best.pt'),('YOLO11m, our crop fine-tune','detector/data/models/verify_yolo11m.pt')]
def auc(p,n): return np.mean([(a>b)+0.5*(a==b) for a in p for b in n])
rows=[]
for name,w in M:
    m=(RTDETR if 'rtdetr' in w else YOLO)(w)
    sc=lambda im: (lambda r: float(r.boxes.conf.max()) if len(r.boxes) else 0.0)(m.predict(E.canvas(im),imgsz=320,conf=0.001,classes=[0],verbose=False)[0])
    sc(P[0]); t=time.time(); p=np.array([sc(i) for i in P]); dt=(time.time()-t)/len(P)
    n=np.array([sc(i) for i in N]); tp=np.array([sc(i) for i in TP]); tn=np.array([sc(i) for i in TN])
    c0=n.max()+1e-6                       # strictest: no false alarm at all
    c1=np.sort(n)[-2]+1e-6                # allow 1 false alarm of 17
    rows.append((name,auc(p,n),int((p>=c0).sum()),c0,int((p>=c1).sum()),c1,int((tp>=c1).sum()),int((tn>=c1).sum()),dt*1000))
rows.sort(key=lambda r:-r[1])
print(f"{'model':30}{'AUC':>6}{'found,0 false':>16}{'found,1 false':>16}{'today @1-false cut':>21}{'ms/pic':>8}")
for r in rows: print(f"{r[0]:30}{r[1]:6.2f}{r[2]:>8}/37 @{r[3]:.2f}{r[4]:>8}/37 @{r[5]:.2f}{r[6]:>9}/3 ppl {r[7]}/2 false{r[8]:7.0f}")
