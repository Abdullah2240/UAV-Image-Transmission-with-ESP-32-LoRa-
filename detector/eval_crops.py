"""Crop test: does the trained model still find a person in the small, compressed picture the drone sends?

For every person in the validation set: crop with 15% margin, scale so the person is N px tall (48 = what the
drone sends, 96 = double), compress with the drone's codec (32x32 stripped-JPEG tiles, quality 30, sim/codecs_roi),
decode, enlarge to 256 px tall on a 320x320 canvas (as ground_station --verify does) and run the model.
Reports recall (share of people still detected at conf >= 0.25) per size and the bytes sent.

Usage: python eval_crops.py --weights runs/.../best.pt [--data data/sar] [--max 400] [--out results/x/crops.json]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))
import codecs_roi as C  # noqa: E402

SIZES = (48, 96)


def person_crops(data: Path, limit: int, seed: int = 0):
    labels = sorted((data / "labels" / "val").glob("*.txt"))
    random.Random(seed).shuffle(labels)
    out = []
    for lbl in labels:
        img_path = next((data / "images" / "val").glob(lbl.stem + ".*"), None)
        if img_path is None:
            continue
        img = None
        for line in lbl.read_text().splitlines():
            _, cx, cy, w, h = (float(v) for v in line.split())
            img = img or Image.open(img_path).convert("RGB")
            W, H = img.size
            bw, bh = w * W, h * H
            if bh < 12:  # too small to be meaningful even before compression
                continue
            x1, y1 = cx * W - bw / 2 - 0.15 * bw, cy * H - bh / 2 - 0.15 * bh
            x2, y2 = cx * W + bw / 2 + 0.15 * bw, cy * H + bh / 2 + 0.15 * bh
            out.append((img.crop((max(0, x1), max(0, y1), min(W, x2), min(H, y2))), bh / (y2 - y1)))
            if len(out) >= limit:
                return out
    return out


def check(model, img: Image.Image) -> float:
    s = 256 / img.height
    up = img.resize((max(1, round(img.width * s)), 256), Image.BICUBIC)
    canvas = Image.new("RGB", (max(320, up.width), 320), (114, 114, 114))
    canvas.paste(up, ((canvas.width - up.width) // 2, 32))
    r = model.predict(canvas, imgsz=320, conf=0.01, classes=[0], verbose=False)[0]
    return float(r.boxes.conf.max()) if len(r.boxes) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", type=Path, default=HERE / "data" / "sar")
    ap.add_argument("--max", type=int, default=400)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    model = YOLO(a.weights)
    crops = person_crops(a.data, a.max)
    result = {"people_tested": len(crops)}
    for size in SIZES:
        hits, nbytes = [], []
        for crop, frac in crops:
            h = max(8, round(size / frac))
            small = crop.resize((max(8, round(crop.width * h / crop.height)), h), Image.LANCZOS)
            data, meta = C.enc_B3(small, 30)
            hits.append(check(model, C.dec_B3(data, meta)) >= 0.25)
            nbytes.append(len(data))
        result[f"{size}px"] = {"recall": round(sum(hits) / max(1, len(hits)), 3),
                               "median_bytes": int(st.median(nbytes)) if nbytes else 0}
        print(f"person {size} px tall: recall {result[f'{size}px']['recall']:.1%}, "
              f"median {result[f'{size}px']['median_bytes']} B sent")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
