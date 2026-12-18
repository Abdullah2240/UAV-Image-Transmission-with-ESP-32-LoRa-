"""Build the detector's training cache from detector/data/sar-practice (YOLO format), once.

    python detector/esp/build_det_cache.py --data detector/data/sar-practice --out <cache dir>

Every picture is letterboxed to 4:3 and turned into camera grey (train 192x144, so random zoom has room; val
160x120, the model input) and saved as train.npz / val.npz: `x` (pictures), `boxes` (x0 y0 x1 y1 in those pixels),
`n` (boxes per picture), `src` (0 = AFO water, 1 = COCO everyday, 2 = the camera's own frames) and `names`.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

import det_common as D

SIZE = {"train": (192, 144), "val": (D.IN_W, D.IN_H)}


def _one(args):
    img_path, lab_path, w, h = args
    im = Image.open(img_path)
    g, s, ox, oy = D.letterbox(im, w, h)
    text = lab_path.read_text() if lab_path.exists() else ""
    return g, D.yolo_boxes(text, im.width, im.height, s, ox, oy)


def build(data: Path, split: str, procs: int):
    w, h = SIZE[split]
    paths = sorted((data / "images" / split).glob("*.jpg"))
    jobs = [(p, data / "labels" / split / (p.stem + ".txt"), w, h) for p in paths]
    with Pool(procs) as pool:
        res = pool.map(_one, jobs, chunksize=32)
    x = np.stack([g for g, _ in res])
    n = np.array([len(b) for _, b in res], np.int32)
    boxes = np.concatenate([b for _, b in res]).astype(np.float32).reshape(-1, 4)
    src = np.array([0 if p.name.startswith("afo") else 1 for p in paths], np.uint8)
    return {"x": x, "boxes": boxes, "n": n, "src": src, "names": np.array([p.name for p in paths])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for split in ("val", "train"):
        c = build(a.data, split, a.procs)
        np.savez(a.out / f"{split}.npz", **c)
        print(f"{split}: {len(c['x'])} pictures, {len(c['boxes'])} people, {int((c['n'] == 0).sum())} empty", flush=True)


if __name__ == "__main__":
    main()
