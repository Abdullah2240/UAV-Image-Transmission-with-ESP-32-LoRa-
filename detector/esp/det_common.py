"""Shared helpers for the on-camera person detector (one pass over the whole frame, boxes of any size).

No TensorFlow import here, so the pieces are testable without it.

- frames: letterboxed to 4:3 and turned grey exactly as the camera does (esp_common.rgb_to_camera_grey)
- targets: a grid per output head; each person is assigned to the head that matches its height, at the cell
  holding its centre (objectness 1, offset inside the cell, log of width/height over the head's anchor)
- decode + NMS: the same arithmetic the firmware does (vision::decode_grid in firmware/lib/vision)
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from esp_common import rgb_to_camera_grey

IN_W, IN_H = 160, 120            # model input: the VGA frame shrunk 4x
# (stride, anchor height in input px, people assigned to this head: height range in input px)
# People in the overlap bands are taught to both heads, so neither has a blind band at the hand-over. The stride-32
# head (5x4) is for people filling much of the frame, close to the camera; models with only the first two heads
# still decode correctly (zip stops at the outputs there are).
HEADS = ((8, 16.0, (0.0, 48.0)), (16, 48.0, (32.0, 96.0)), (32, 100.0, (80.0, 1e9)))
# Added to each head's objectness logit before the cutoff (firmware HEAD_LOGIT_OFFSET), for model v2
# (results/esp_det_v2): makes one cutoff fair to all grids, shifted so that cutoff is the firmware's DET_MIN 0.40
# (calibrate_det.py).
HEAD_LOGIT_OFFSETS = (-1.5, -0.1, -0.4)
MIN_BOX_PX = 3.0                 # smaller people are not learned (and not punished as background either)


def letterbox(img: Image.Image, w: int, h: int):
    """RGB picture -> (grey uint8 h x w as the camera sees it, scale, x offset, y offset). Bands are mid grey."""
    s = min(w / img.width, h / img.height)
    nw, nh = max(1, round(img.width * s)), max(1, round(img.height * s))
    canvas = Image.new("RGB", (w, h), (128, 128, 128))
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas.paste(img.convert("RGB").resize((nw, nh), Image.BILINEAR), (ox, oy))
    return rgb_to_camera_grey(np.asarray(canvas)), s, ox, oy


def yolo_boxes(text: str, img_w: int, img_h: int, s: float, ox: int, oy: int) -> np.ndarray:
    """YOLO label text -> boxes (x0, y0, x1, y1) in letterboxed pixels."""
    out = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 5 or p[0] != "0":
            continue
        cx, cy, bw, bh = (float(v) for v in p[1:5])
        out.append(((cx - bw / 2) * img_w * s + ox, (cy - bh / 2) * img_h * s + oy,
                    (cx + bw / 2) * img_w * s + ox, (cy + bh / 2) * img_h * s + oy))
    return np.array(out, np.float32).reshape(-1, 4)


def head_shapes():
    return [((IN_H + st - 1) // st, (IN_W + st - 1) // st) for st, _, _ in HEADS]


def make_targets(boxes: np.ndarray, n_heads: int | None = None, ignore: np.ndarray | None = None):
    """boxes in input px -> per head an array gh x gw x 6: [obj, dx, dy, log_w, log_h, weight].

    n_heads: for a model with only the first n_heads grids (the committed 2-grid model); the last of them then
    also takes every bigger person, so nobody falls off the top.

    weight: 1 = learn this cell (person or background), 0 = ignore: every cell whose centre lies on a person (of
    any size: a big person's body must not be taught as background on the small-people grid), the cells around
    a person's centre, and tiny people.

    ignore: boxes (x0 y0 x1 y1) of people mostly cut off by the frame edge: cells whose centre is on them are not
    taught either way (a bare shoulder at the edge is neither a person to box nor background)."""
    out = []
    n_heads = n_heads or len(HEADS)
    for k, ((st, anchor, (lo, hi)), (gh, gw)) in enumerate(zip(HEADS[:n_heads], head_shapes()[:n_heads])):
        if k == n_heads - 1:
            hi = 1e9
        t = np.zeros((gh, gw, 6), np.float32)
        t[..., 5] = 1.0
        ccx, ccy = (np.arange(gw) + 0.5) * st, (np.arange(gh) + 0.5) * st
        for x0, y0, x1, y1 in list(boxes) + (list(ignore) if ignore is not None else []):
            on = (ccy[:, None] >= y0) & (ccy[:, None] <= y1) & (ccx[None, :] >= x0) & (ccx[None, :] <= x1)
            t[..., 5][on] = 0.0
        for x0, y0, x1, y1 in boxes:
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, IN_W), min(y1, IN_H)
            w, h = x1 - x0, y1 - y0
            if w <= 0 or h <= 0:
                continue
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            gx, gy = min(int(cx // st), gw - 1), min(int(cy // st), gh - 1)
            if h < MIN_BOX_PX or not lo <= h < hi:
                # Seen by the other head or too small: no lesson here, either way.
                if t[gy, gx, 0] == 0:
                    t[gy, gx, 5] = 0.0
                continue
            ya, yb, xa, xb = max(gy - 1, 0), min(gy + 2, gh), max(gx - 1, 0), min(gx + 2, gw)
            nb = t[ya:yb, xa:xb]
            nb[..., 5] = np.where(nb[..., 0] > 0, nb[..., 5], 0.0)
            t[gy, gx] = (1.0, cx / st - gx, cy / st - gy, np.log(w / anchor), np.log(h / anchor), 1.0)
        out.append(t)
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def decode(outputs, thr: float, offsets=None):
    """Raw head outputs (each gh x gw x 5: obj logit, dx, dy logits, log w, log h) -> list of (x0, y0, x1, y1, score)
    in input px, before NMS. offsets: added to each head's objectness logit (per-head calibration), default 0."""
    dets = []
    for k, ((st, anchor, _), o) in enumerate(zip(HEADS, outputs)):
        score = sigmoid(o[..., 0] + (offsets[k] if offsets else 0.0))
        for gy, gx in zip(*np.nonzero(score >= thr)):
            v = o[gy, gx]
            cx, cy = (gx + sigmoid(v[1])) * st, (gy + sigmoid(v[2])) * st
            w, h = anchor * np.exp(np.clip(v[3], -4, 4)), anchor * np.exp(np.clip(v[4], -4, 4))
            dets.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, float(score[gy, gx])))
    return dets


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def nms(dets, iou_thr: float = 0.4, top: int | None = None):
    """Greedy non-maximum suppression, like vision::merge_boxes. top: consider only the best `top` boxes."""
    keep = []
    for d in sorted(dets, key=lambda d: -d[4])[:top]:
        if all(iou(d, k) <= iou_thr for k in keep):
            keep.append(d)
    return keep
