"""Choose the per-grid score offsets (firmware HEAD_LOGIT_OFFSET) and the cutoff (DET_MIN) of a trained detector.

    python detector/esp/calibrate_det.py --cache <dir with val.npz> --model detector/results/esp_det_v2/model.tflite \
        --cutoff 0.40 --out detector/results/esp_det_v2/calibration.json

The bigger-people grids score lower than the stride-8 grid, so one cutoff hides them. This tries offsets for the
stride-16 and stride-32 grids and keeps those that find the most people (mean of water and everyday) at no more than
--fa false boxes per test picture. Adding the same amount to every grid's offset and moving the cutoff with it gives
the same boxes, so the offsets are then shifted until that cutoff is --cutoff: the firmware's DET_MIN stays below the
send rules' averages (possible 0.50, likely 0.65), and a score of 0.50 or 0.65 still means more than "just seen".
"""
from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import det_common as D
from eval_det import at_fa, score

OUTS = None
THR = [round(t, 3) for t in np.concatenate([np.arange(0.05, 0.5, 0.025), np.arange(0.5, 0.96, 0.025)])]


def logit(p):
    return float(np.log(p / (1 - p)))


def _init(outs):
    global OUTS
    OUTS = outs


def _kept(offs):
    return [[tuple(v * 4 for v in d[:4]) + (d[4],) for d in D.nms(D.decode(o, THR[0], list(offs)), top=60)] for o in OUTS]


def _try(args):
    offs, gts, srcs, fa = args
    kept = _kept(offs)
    rows = score(lambda i, t: [d for d in kept[i] if d[4] >= t], gts, srcs, THR)
    r = at_fa(rows, fa)
    return offs, r, rows


def main():
    global OUTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--fa", type=float, default=0.25, help="false boxes per picture allowed")
    ap.add_argument("--cutoff", type=float, default=0.40, help="the firmware cutoff (DET_MIN) to shift the offsets to")
    ap.add_argument("--grid", default="0,0.4,0.8,1.1,1.4,1.8,2.2", help="offsets tried for the stride-16 and -32 grids")
    ap.add_argument("--max-empty", type=float, default=1.0,
                    help="at most this share of the pictures without people may get a box (e.g. 0.12)")
    ap.add_argument("--fixed", default="", help="evaluate only these offsets, e.g. 0,1.1,1.1")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import train_det as T
    from esp_common import load_interpreter
    val = np.load(a.cache / "val.npz")
    off = np.concatenate([[0], np.cumsum(val["n"])])
    gts = [val["boxes"][off[i]:off[i + 1]] * 4 for i in range(len(val["x"]))]
    srcs = val["src"]
    interp = load_interpreter(a.model.read_bytes())
    OUTS = [T.tflite_heads(interp, f) for f in val["x"]]
    n_heads = len(OUTS[0])
    grid = [float(v) for v in a.grid.split(",")]
    if a.fixed:
        combos = [tuple(float(v) for v in a.fixed.split(","))[:n_heads]]
    else:
        combos = [(0.0,) + c for c in itertools.product(grid, repeat=n_heads - 1)]
    with Pool(a.procs, _init, (OUTS,)) as pool:
        res = pool.map(_try, [(c, gts, srcs, a.fa) for c in combos])
    ok = [(c, r, rows) for c, r, rows in res if r is not None and r["empty_pics_with_alarm"] <= a.max_empty]
    best_c, best, rows = max(ok, key=lambda t: (t[1]["water"] + t[1]["everyday"]) / 2)
    shift = logit(a.cutoff) - logit(best["thr"])
    offsets = [round(v + shift, 2) for v in best_c]
    keys = ["all", "water", "everyday", "under 40 px", "40-160 px", "over 160 px", "fa_per_pic", "empty_pics_with_alarm"]
    for c, r, _ in sorted(ok, key=lambda t: -(t[1]["water"] + t[1]["everyday"]))[:8]:
        print(f"offsets {c}: cutoff {r['thr']}: " + " ".join(f"{k} {r.get(k, 0):.2f}" for k in keys))
    print(f"best {best_c} at cutoff {best['thr']} -> firmware offsets {offsets} with DET_MIN {a.cutoff}")
    if a.out:
        a.out.write_text(json.dumps({"fa_target": a.fa, "offsets_searched": best_c, "cutoff_searched": best["thr"],
                                     "firmware_offsets": offsets, "firmware_cutoff": a.cutoff, "at_target": best,
                                     "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
