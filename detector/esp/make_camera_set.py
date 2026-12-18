"""The camera's own pictures as extra training data for the detector (train_det.py --extra) and as a test set.

    python detector/esp/make_camera_set.py --frames <folder with full_*.jpg> --labels <frame_labels.json> \
        --crops-labels detector/camera_crop_labels.json --crop-root <ground/out> [--crop-root ...] --out <dir>

The pictures show people's faces: keep --frames, --labels and --out OUTSIDE the repository; nothing here is committed.

frame_labels.json: {"split": {"train": [names], "test": [names]}, "boxes": {name: [[x0, y0, x1, y1], ...] in the
640x480 frame, [] = nobody, null = unclear (left out)}}. Make it by running a big model on the frames, then fixing its
boxes by eye.

Writes <out>/camera_train.npz:
  cam_x, cam_boxes, cam_n : the train frames (192x144 camera grey, boxes in those pixels), like the cache's train.npz
  neg_x                   : empty views: pieces of the train frames away from every person (ceiling, lights, walls),
                            and the first half of the empty received crops, each stretched to 192x144
and <out>/camera_test.npz: the test frames at 160x120 (x, boxes, n, names) and the rest of the crops letterboxed
into 160x120 (crop_x, crop_y: 1 = person, 0 = nobody, crop_names).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import det_common as D
from esp_common import rgb_to_camera_grey

TW, TH = 192, 144


def frame(path, w, h, boxes):
    g = D.letterbox(Image.open(path), w, h)[0]
    s = w / 640
    return g, np.array(boxes, np.float32).reshape(-1, 4) * s


def empty_pieces(path, boxes, rng, n=40, tries=400):
    """Up to n pieces of the frame (4:3, 25-60% of its width) touching no person, as 192x144 camera grey."""
    im = Image.open(path).convert("RGB").resize((640, 480))
    out = []
    for _ in range(tries):
        if len(out) >= n:
            break
        w = rng.uniform(160, 384)
        h = w * 0.75
        x0, y0 = rng.uniform(0, 640 - w), rng.uniform(0, 480 - h)
        if any(min(x0 + w, b[2]) > max(x0, b[0]) and min(y0 + h, b[3]) > max(y0, b[1]) for b in boxes):
            continue
        piece = im.crop((int(x0), int(y0), int(x0 + w), int(y0 + h))).resize((TW, TH), Image.BILINEAR)
        out.append(rgb_to_camera_grey(np.asarray(piece)))
    return out


def find(rel, roots):
    for r in roots:
        if (r / rel).exists():
            return r / rel
    raise FileNotFoundError(rel)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--crops-labels", required=True, type=Path)
    ap.add_argument("--extra-crops", default="", help="more labelled crops: person:rel/path,nobody:rel/path,...")
    ap.add_argument("--crop-root", action="append", type=Path, required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    lab = json.loads(a.labels.read_text())
    boxes = lab["boxes"]
    a.out.mkdir(parents=True, exist_ok=True)

    cam_x, cam_b, cam_n, neg = [], [], [], []
    for name in lab["split"]["train"]:
        if boxes.get(name) is None:
            continue
        g, b = frame(a.frames / name, TW, TH, boxes[name])
        cam_x.append(g)
        cam_b.append(b)
        cam_n.append(len(b))
        neg += empty_pieces(a.frames / name, boxes[name], rng)

    cl = json.loads(a.crops_labels.read_text())
    crops = [(p, 1) for p in cl["person"]] + [(p, 0) for p in cl["nobody"]]
    for item in filter(None, a.extra_crops.split(",")):
        kind, rel = item.split(":", 1)
        crops.append((rel, int(kind == "person")))
    empties = sorted(p for p, y in crops if y == 0)
    train_empty = set(empties[::2])  # half the empty crops teach "nothing here"; the other half and all people test
    test_crops = []
    for rel, y in crops:
        im = Image.open(find(rel, a.crop_root)).convert("RGB")
        if rel in train_empty:
            neg.append(rgb_to_camera_grey(np.asarray(im.resize((TW, TH), Image.BILINEAR))))
            neg.append(D.letterbox(im, TW, TH)[0])
        else:
            test_crops.append((rel, y, D.letterbox(im, D.IN_W, D.IN_H)[0]))

    np.savez(a.out / "camera_train.npz", cam_x=np.stack(cam_x), cam_boxes=np.concatenate(cam_b).reshape(-1, 4),
             cam_n=np.array(cam_n, np.int32), neg_x=np.stack(neg))
    tx, tb, tn, names = [], [], [], []
    for name in lab["split"]["test"]:
        if boxes.get(name) is None:
            continue
        g, b = frame(a.frames / name, D.IN_W, D.IN_H, boxes[name])
        tx.append(g)
        tb.append(b)
        tn.append(len(b))
        names.append(name)
    np.savez(a.out / "camera_test.npz", x=np.stack(tx), boxes=np.concatenate(tb).reshape(-1, 4), n=np.array(tn, np.int32),
             names=np.array(names), crop_x=np.stack([c[2] for c in test_crops]),
             crop_y=np.array([c[1] for c in test_crops]), crop_names=np.array([c[0] for c in test_crops]))
    print(f"train: {len(cam_x)} frames, {sum(cam_n)} people, {len(neg)} empty views "
          f"({len(train_empty)} empty crops, x2 ways); test: {len(tx)} frames, {sum(tn)} people, "
          f"{sum(c[1] for c in test_crops)} person crops, {sum(1 - c[1] for c in test_crops)} empty crops")


if __name__ == "__main__":
    main()
