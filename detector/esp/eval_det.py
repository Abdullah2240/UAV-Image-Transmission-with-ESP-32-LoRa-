"""Old camera detector (four quarters + whole frame, 96x96 person/not-person model) against the new one-pass box
detector, on the same test pictures, both run as int8 exactly as the firmware feeds them.

    python detector/esp/eval_det.py --cache <dir with val.npz> --data detector/data/sar-practice --new detector/results/esp_det/model.tflite
    python detector/esp/eval_det.py --photos <folder of camera JPEGs> --sheet <out.jpg> --new ... --new-cutoff 0.4

Photo mode (no labels needed): draws on each camera photo what the old scheme would report (quarters or the whole
frame, blue) and the new detector's boxes (green), with their scores, for checking by eye. Keep the sheet out of the
repository if the photos show people.

A person counts as found when a box with score >= the threshold contains the centre of the person (the quarters
cannot do better than that); a box that contains no person's centre is a false alarm. For the new detector also
"found with a tight box": IoU >= 0.3. Results at fixed false alarms per picture, by person height (in the VGA frame)
and by kind of picture (people in water from above = AFO, everyday photos = COCO).
The old firmware's colour-patch candidates (vision::saliency_detect) are not simulated.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

import det_common as D
from esp_common import camera_crop, load_interpreter, patch_quantized_dimension, person_probs, read_c_array

ROOT = Path(__file__).resolve().parents[2]
OLD_CPP = ROOT / "firmware" / "src" / "sender" / "tflm" / "person_detect_model_data.cpp"
QUARTERS = [(0, 0, 320, 240), (320, 0, 640, 240), (0, 240, 320, 480), (320, 240, 640, 480)]
WHOLE = (0, 0, 640, 480)
SIZES = (("under 40 px", 0, 40), ("40-160 px", 40, 160), ("over 160 px", 160, 1e9))  # person height in 640x480


def _vga(path):
    return D.letterbox(Image.open(path), 640, 480)[0]


PROCS = 6


def old_scores(paths, old_bytes):
    """Per picture: P(person) of the four quarters and of the whole frame, cropped as detector_tflm.cpp does."""
    interp = load_interpreter(old_bytes)
    out = []
    with Pool(PROCS) as pool:
        for g in pool.imap(_vga, paths, chunksize=16):
            crops = [camera_crop(g, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)) for x0, y0, x1, y1 in QUARTERS + [WHOLE]]
            out.append(person_probs(interp, crops))
    return np.array(out)


def old_boxes(p, thr):
    """The firmware's rule: quarters at or above thr; the whole frame only when no quarter is."""
    b = [QUARTERS[i] + (float(p[i]),) for i in range(4) if p[i] >= thr]
    return b if b else ([WHOLE + (float(p[4]),)] if p[4] >= thr else [])


def new_boxes(interp, frame, thr):
    import train_det as T
    return [tuple(v * 4 for v in d[:4]) + (d[4],) for d in D.nms(D.decode(T.tflite_heads(interp, frame), thr))]


def score(per_pic, gts, srcs, thr_list, tight=False):
    """per_pic(i, thr) -> boxes in VGA px. Returns rows per threshold: found share per group, false alarms per picture."""
    rows = []
    for thr in thr_list:
        found = {}
        fa = 0
        empty_hit = 0
        n_empty = 0
        for i, gt in enumerate(gts):
            boxes = per_pic(i, thr)
            if len(gt) == 0:
                n_empty += 1
                empty_hit += bool(boxes)
            used = [False] * len(boxes)
            for g in gt:
                cx, cy, h = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2, g[3] - g[1]
                hit = False
                for k, b in enumerate(boxes):
                    if b[0] <= cx <= b[2] and b[1] <= cy <= b[3] and (not tight or D.iou(b, g) >= 0.3):
                        hit = used[k] = True
                size = next(n for n, lo, hi in SIZES if lo <= h < hi)
                for key in ("all", size, ("water", "everyday")[srcs[i]]):
                    f, n = found.get(key, (0, 0))
                    found[key] = (f + hit, n + 1)
            fa += sum(not u for u in used) if not tight else sum(
                not any(b[0] <= (g[0] + g[2]) / 2 <= b[2] and b[1] <= (g[1] + g[3]) / 2 <= b[3] for g in gt) for b in boxes)
        rows.append({"thr": float(thr), "fa_per_pic": fa / len(gts), "empty_pics_with_alarm": empty_hit / max(n_empty, 1),
                     **{k: f / n for k, (f, n) in found.items()}})
    return rows


def at_fa(rows, target):
    """The row with the most people found among thresholds giving at most `target` false alarms per picture."""
    ok = [r for r in rows if r["fa_per_pic"] <= target]
    return max(ok, key=lambda r: r["all"]) if ok else None


def photos(a, old_bytes):
    from PIL import ImageDraw
    import train_det as T
    paths = sorted(p for p in Path(a.photos).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    po = old_scores(paths, old_bytes)
    interp = load_interpreter(a.new.read_bytes())
    tiles = []
    print(f"{'photo':28s} {'old (cutoff ' + str(a.old_cutoff) + ')':32s} new (cutoff {a.new_cutoff})")
    for path, p in zip(paths, po):
        im = Image.open(path).convert("RGB")
        g = D.letterbox(im, D.IN_W, D.IN_H)[0]
        vga = Image.fromarray(D.letterbox(im, 640, 480)[0]).convert("RGB")
        ob = old_boxes(p, a.old_cutoff)
        nb = new_boxes(interp, g, a.new_cutoff)
        d = ImageDraw.Draw(vga)
        for b in ob:
            d.rectangle(b[:4], outline=(60, 120, 255), width=4)
            d.text((b[0] + 6, b[1] + 4), f"old {b[4]:.2f}", fill=(60, 120, 255))
        for b in nb:
            d.rectangle(b[:4], outline=(0, 255, 0), width=2)
            d.text((b[0] + 2, max(0, b[1] - 11)), f"{b[4]:.2f}", fill=(0, 255, 0))
        d.text((6, 466), f"{path.name}  quarters {' '.join(f'{v:.2f}' for v in p[:4])}  whole {p[4]:.2f}", fill=(255, 255, 0))
        tiles.append(vga.resize((480, 360)))
        print(f"{path.name:28s} {len(ob)} box(es) {' '.join(f'{b[4]:.2f}' for b in ob):20s} "
              f"{len(nb)} box(es) {' '.join(f'{b[4]:.2f}@{int(b[2] - b[0])}x{int(b[3] - b[1])}' for b in nb)}")
    cols = 3
    sheet = Image.new("RGB", (480 * cols, 360 * ((len(tiles) + cols - 1) // cols)))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * 480, (k // cols) * 360))
    sheet.save(a.sheet, quality=88)
    print(f"sheet: {a.sheet}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--new", required=True, type=Path)
    ap.add_argument("--first", type=Path, help="an earlier detector to compare as well")
    ap.add_argument("--offsets", default="", help="per-head logit offsets, e.g. 0,1.1,1.1 (stride 8, 16, 32)")
    ap.add_argument("--procs", type=int, default=6, help="processes preparing pictures for the old model")
    ap.add_argument("--old", default=str(OLD_CPP))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--photos", type=Path)
    ap.add_argument("--sheet", type=Path)
    ap.add_argument("--old-cutoff", type=float, default=0.55, help="the firmware's DET_PERSON_MIN was 0.55")
    ap.add_argument("--new-cutoff", type=float, default=0.4)
    a = ap.parse_args()
    global PROCS
    PROCS = a.procs
    if a.photos:
        return photos(a, patch_quantized_dimension(read_c_array(Path(a.old).read_text()))[0])
    val = np.load(a.cache / "val.npz")
    off = np.concatenate([[0], np.cumsum(val["n"])])
    gts = [val["boxes"][off[i]:off[i + 1]] * 4 for i in range(len(val["x"]))]  # 160x120 -> 640x480
    srcs = val["src"]
    paths = [a.data / "images" / "val" / n for n in val["names"]]
    old_bytes, _ = patch_quantized_dimension(read_c_array(Path(a.old).read_text()))
    po = old_scores(paths, old_bytes)
    import train_det as T
    thr_list = [round(t, 3) for t in np.concatenate([np.arange(0.05, 0.5, 0.025), np.arange(0.5, 0.96, 0.05)])]
    # Greedy NMS never lets a lower box remove a higher one, so NMS once at the lowest cutoff, then filter by score.
    res = {"old": score(lambda i, t: old_boxes(po[i], t), gts, srcs, thr_list),
           "old_firmware_threshold_0.55": score(lambda i, t: old_boxes(po[i], t), gts, srcs, [0.55])[0]}
    for name, path in (("first", a.first), ("new", a.new)):
        if path is None:
            continue
        interp = load_interpreter(path.read_bytes())
        offs = [float(v) for v in a.offsets.split(",")] if a.offsets else None
        kept = [[tuple(v * 4 for v in d[:4]) + (d[4],) for d in D.nms(D.decode(T.tflite_heads(interp, f), thr_list[0], offs), top=60)]
                for f in val["x"]]

        def at(i, thr, kept=kept):
            return [d for d in kept[i] if d[4] >= thr]
        res[name] = score(at, gts, srcs, thr_list)
        res[name + "_tight"] = score(at, gts, srcs, thr_list, tight=True)
    print(f"{len(gts)} test pictures, {sum(len(g) for g in gts)} people, {sum(len(g) == 0 for g in gts)} without people")
    keys = ["all", "water", "everyday"] + [n for n, _, _ in SIZES]
    print(f"{'':28s}" + "".join(f"{k:>13s}" for k in keys) + f"{'alarms/pic':>12s}{'empty pics alarmed':>20s}")
    r = res["old_firmware_threshold_0.55"]
    print(f"{'old, firmware cutoff 0.55':28s}" + "".join(f"{r.get(k, 0):>13.0%}" for k in keys) + f"{r['fa_per_pic']:>12.2f}{r['empty_pics_with_alarm']:>20.0%}")
    for fa in (0.1, 0.25, 0.5):
        for name in [n for n in ("old", "first", "first_tight", "new", "new_tight") if n in res]:
            r = at_fa(res[name], fa)
            label = f"{name} @<= {fa} alarms/pic"
            if r is None:
                print(f"{label:28s} never that few alarms")
                continue
            print(f"{label:28s}" + "".join(f"{r.get(k, 0):>13.0%}" for k in keys) + f"{r['fa_per_pic']:>12.2f}{r['empty_pics_with_alarm']:>20.0%}   (cutoff {r['thr']})")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
