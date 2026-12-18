"""The detectors on the camera's own pictures (camera_test.npz from make_camera_set.py): held-out full frames with
boxes checked by eye, and received crops labelled person / nobody, each put into a frame as the camera would see it.

    python detector/esp/eval_camera.py --test <dir>/camera_test.npz \
        --model current=detector/results/esp_det/model.tflite:0,1.1,1.1:0.70 \
        --model v2=detector/results/esp_det_v2/model.tflite:0,0.4,0.6:0.40 --out <json>

Each --model is name=tflite:offsets:cutoff (offsets per grid, comma separated). The old scheme (quarters + whole
frame through the 96x96 classifier) is always included, at the firmware's 0.55. Prints and saves numbers only.
Found = a box contains the person's centre; tight = IoU >= 0.3 as well; a false box contains nobody's centre.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import det_common as D
from esp_common import camera_crop, load_interpreter, patch_quantized_dimension, person_probs, read_c_array

ROOT = Path(__file__).resolve().parents[2]
OLD_CPP = ROOT / "firmware" / "src" / "sender" / "tflm" / "person_detect_model_data.cpp"
QUARTERS = [(0, 0, 320, 240), (320, 0, 640, 240), (0, 240, 320, 480), (320, 240, 640, 480)]
WHOLE = (0, 0, 640, 480)


def old_detector(old_bytes, cutoff=0.55):
    interp = load_interpreter(old_bytes)

    def run(g160):
        vga = np.asarray(Image.fromarray(g160).resize((640, 480), Image.BILINEAR))
        crops = [camera_crop(vga, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)) for x0, y0, x1, y1 in QUARTERS + [WHOLE]]
        p = person_probs(interp, crops)
        b = [tuple(v / 4 for v in QUARTERS[i]) + (float(p[i]),) for i in range(4) if p[i] >= cutoff]
        return b if b else ([tuple(v / 4 for v in WHOLE) + (float(p[4]),)] if p[4] >= cutoff else [])
    return run


def new_detector(path, offsets, cutoff):
    import train_det as T
    interp = load_interpreter(Path(path).read_bytes())
    return lambda g: D.nms(D.decode(T.tflite_heads(interp, g), cutoff, offsets))


def score_frames(run, xs, gts):
    found = tight = fa = n = 0
    for g, gt in zip(xs, gts):
        boxes = run(g)
        n += len(gt)
        for p in gt:
            cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
            inside = [b for b in boxes if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
            found += bool(inside)
            tight += any(D.iou(b, p) >= 0.3 for b in inside)
        fa += sum(not any(b[0] <= (p[0] + p[2]) / 2 <= b[2] and b[1] <= (p[1] + p[3]) / 2 <= b[3] for p in gt) for b in boxes)
    return {"people": n, "found": found, "found_tight": tight, "false_boxes": fa, "frames": len(xs)}


def score_crops(run, xs, ys):
    hit = np.array([bool(run(g)) for g in xs])
    return {"person_crops": int(ys.sum()), "person_crops_with_box": int(hit[ys == 1].sum()),
            "empty_crops": int((ys == 0).sum()), "empty_crops_with_box": int(hit[ys == 0].sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, type=Path)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--old", default=str(OLD_CPP))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    t = np.load(a.test)
    off = np.concatenate([[0], np.cumsum(t["n"])])
    gts = [t["boxes"][off[i]:off[i + 1]] for i in range(len(t["x"]))]
    runs = {"old quarters + whole (0.55)": old_detector(patch_quantized_dimension(read_c_array(Path(a.old).read_text()))[0])}
    for spec in a.model:
        name, rest = spec.split("=", 1)
        path, offs, cut = rest.rsplit(":", 2)
        runs[f"{name} ({cut})"] = new_detector(path, [float(v) for v in offs.split(",")], float(cut))
    res = {}
    for name, run in runs.items():
        res[name] = {"frames": score_frames(run, t["x"], gts), "crops": score_crops(run, t["crop_x"], t["crop_y"])}
        f, c = res[name]["frames"], res[name]["crops"]
        print(f"{name:34s} frames: {f['found']}/{f['people']} people found ({f['found_tight']} tight), "
              f"{f['false_boxes']} false boxes in {f['frames']} frames | crops: {c['person_crops_with_box']}/{c['person_crops']} "
              f"people boxed, {c['empty_crops_with_box']}/{c['empty_crops']} empty crops boxed")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
