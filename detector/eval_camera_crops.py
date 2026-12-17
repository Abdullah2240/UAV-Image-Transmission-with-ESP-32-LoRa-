"""How well person models judge the pictures our camera actually sent (the laptop's second opinion).

    python detector/eval_camera_crops.py PICTURES yolo11m=detector/data/models/yolo11m.pt [name=weights.pt ...]
PICTURES is the folder that holds the demo_*/roi_*.png files (ground/out on the team laptop; not in git: faces).
Labels: detector/camera_crop_labels.json (37 clear people, 17 clearly nobody, by eye, 17 Dec). Each picture goes on
the same 320 px canvas as ground_station.yolo_verifier. 17 Dec result: plain YOLO11m at 0.10 found 21/37, 0/17 false.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def canvas(im: Image.Image) -> Image.Image:
    k = 256 / im.height
    up = im.resize((max(1, round(im.width * k)), 256), Image.BICUBIC)
    c = Image.new("RGB", (max(320, up.width), 320), (114, 114, 114))
    c.paste(up, ((c.width - up.width) // 2, 32))
    return c


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    labels = json.loads((HERE / "camera_crop_labels.json").read_text())
    pos = [canvas(Image.open(root / f).convert("RGB")) for f in labels["person"]]
    neg = [canvas(Image.open(root / f).convert("RGB")) for f in labels["nobody"]]
    from ultralytics import RTDETR, YOLO
    import torch
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{len(pos)} people, {len(neg)} nobody, on {dev}")
    for spec in sys.argv[2:]:
        name, w = spec.split("=", 1)
        m = (RTDETR if "rtdetr" in w.lower() else YOLO)(w)

        def score(x):
            b = m.predict(x, imgsz=320, conf=0.001, classes=[0], verbose=False, device=dev)[0].boxes
            return float(b.conf.max()) if len(b) else 0.0

        p, n = np.array([score(x) for x in pos]), np.array([score(x) for x in neg])
        auc = (p[:, None] > n[None]).mean() + 0.5 * (p[:, None] == n[None]).mean()
        cut = " | ".join(f"{t:.2f}: {(p >= t).sum()}/{len(p)} found, {(n >= t).sum()}/{len(n)} false" for t in (0.25, 0.10))
        print(f"{name:12s} AUC {auc:.2f} | {cut} | highest nobody {n.max():.2f}")


if __name__ == "__main__":
    main()
