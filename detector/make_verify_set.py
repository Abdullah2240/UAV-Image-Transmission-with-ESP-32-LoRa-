"""Training pictures for the laptop's second opinion, made the way the drone sends people and the laptop checks them.

Each person in a training photo is cut out with a random margin, shrunk until it is 32-96 px tall (the drone's picture
modes send 48 or 96 px), compressed with the drone's codec (32x32 stripped-JPEG tiles, sim/codecs_roi), decoded, given a
little colour cast or blur, then enlarged onto the canvas ground_station.yolo_verifier uses (256 px tall on 320 x 320).
Everyone else who is visible in the cut-out is labelled too. Places with nobody, made the same way, are the negatives.

    python detector/make_verify_set.py                      # data/sar-practice -> data/verify-crops
Only the train split is read; 10% of its photos are held back as this set's own val, so detector/eval_crops.py and the
bench (both on data/.../val) stay unseen.
"""
from __future__ import annotations

import argparse
import random
import sys
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))
import codecs_roi as C  # noqa: E402

HEIGHTS = (32, 48, 48, 64, 96, 96)   # person height in the sent picture
QUALITIES = (15, 20, 30, 40)          # picture modes use 15-40


def boxes_of(label: Path, w: int, h: int):
    out = []
    for line in label.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def drone_view(crop: Image.Image, scale: float, rng: random.Random):
    """Shrink by scale, compress like the drone, decode, then a camera-ish defect. Returns the small picture."""
    small = crop.resize((max(8, round(crop.width * scale)), max(8, round(crop.height * scale))), Image.LANCZOS)
    data, meta = C.enc_B3(small, rng.choice(QUALITIES))
    im = C.dec_B3(data, meta).convert("RGB")
    if rng.random() < 0.4:  # leftover colour cast (the OV5640's green, partly corrected on the ground)
        g = [rng.uniform(0.85, 1.15) for _ in range(3)]
        im = Image.merge("RGB", [c.point(lambda v, k=k: min(255, round(v * k))) for c, k in zip(im.split(), g)])
    if rng.random() < 0.25:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return im


def canvas(im: Image.Image):
    """Exactly ground_station.yolo_verifier's input. Returns (canvas, scale, x offset, y offset)."""
    s = 256 / im.height
    up = im.resize((max(1, round(im.width * s)), 256), Image.BICUBIC)
    cv = Image.new("RGB", (max(320, up.width), 320), (114, 114, 114))
    x0 = (cv.width - up.width) // 2
    cv.paste(up, (x0, 32))
    return cv, s, x0, 32


def one(job):
    img_path, label, out_dir, stem, seed, kind = job
    rng = random.Random(seed)
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    boxes = boxes_of(label, W, H)
    if kind == "person":
        cand = [b for b in boxes if b[3] - b[1] >= 16]
        if not cand:
            return 0
        x1, y1, x2, y2 = rng.choice(cand)
        bw, bh = x2 - x1, y2 - y1
        m = rng.uniform(0.08, 0.4)
        jx, jy = rng.uniform(-0.12, 0.12) * bw, rng.uniform(-0.12, 0.12) * bh
        cx1, cy1 = max(0, x1 - m * bw + jx), max(0, y1 - m * bh + jy)
        cx2, cy2 = min(W, x2 + m * bw + jx), min(H, y2 + m * bh + jy)
        scale = min(1.0, rng.choice(HEIGHTS) / bh)
    else:
        if not boxes:
            bw, bh = rng.uniform(20, W / 3), rng.uniform(30, H / 2)
        else:
            ref = rng.choice(boxes)
            bw, bh = (ref[2] - ref[0]) * 1.3, (ref[3] - ref[1]) * 1.3
        if bw >= W or bh >= H:
            return 0
        for _ in range(40):
            cx1, cy1 = rng.uniform(0, W - bw), rng.uniform(0, H - bh)
            cx2, cy2 = cx1 + bw, cy1 + bh
            if all(cx2 <= a or cx1 >= c or cy2 <= b or cy1 >= d for a, b, c, d in boxes):
                break
        else:
            return 0
        scale = min(1.0, rng.choice(HEIGHTS) / (bh / 1.3))
    crop = img.crop((round(cx1), round(cy1), round(cx2), round(cy2)))
    if crop.width < 4 or crop.height < 4:
        return 0
    small = drone_view(crop, scale, rng)
    cv, s, ox, oy = canvas(small)
    k = s * small.width / crop.width  # crop px -> canvas px
    lines = []
    for a, b, c, d in boxes:  # everyone visible in the cut-out
        ia, ib, ic, id_ = max(a, cx1), max(b, cy1), min(c, cx2), min(d, cy2)
        if ic <= ia or id_ <= ib or (ic - ia) * (id_ - ib) < 0.35 * (c - a) * (d - b):
            continue
        X1, Y1 = ox + (ia - cx1) * k, oy + (ib - cy1) * k
        X2, Y2 = ox + (ic - cx1) * k, oy + (id_ - cy1) * k
        if X2 - X1 < 3 or Y2 - Y1 < 3:
            continue
        lines.append(f"0 {(X1 + X2) / 2 / cv.width:.6f} {(Y1 + Y2) / 2 / cv.height:.6f} "
                     f"{(X2 - X1) / cv.width:.6f} {(Y2 - Y1) / cv.height:.6f}")
    if kind == "person" and not lines:
        return 0
    cv.save(out_dir / "images" / f"{stem}.jpg", quality=95)
    (out_dir / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=HERE / "data" / "sar-practice")
    ap.add_argument("--out", type=Path, default=HERE / "data" / "verify-crops")
    ap.add_argument("--coco", type=int, default=7000, help="person pictures from COCO (people close to the camera)")
    ap.add_argument("--afo", type=int, default=5000, help="person pictures from AFO (people in water, from above)")
    ap.add_argument("--negatives", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    rng = random.Random(0)
    labels = sorted((a.src / "labels" / "train").glob("*.txt"))
    images = {f.stem: f for f in (a.src / "images" / "train").iterdir()}  # one listing, not one search per photo
    photos = {lb.stem: (images[lb.stem], lb) for lb in labels if lb.stem in images}
    stems = sorted(photos)
    rng.shuffle(stems)
    held = set(stems[: len(stems) // 10])
    jobs = []
    for split in ("train", "val"):
        pool = [s for s in stems if (s in held) == (split == "val")]
        k = 1 if split == "train" else 0.12
        for src, n in (("coco", a.coco), ("afo", a.afo)):
            cand = [s for s in pool if s.startswith(src + "_") and photos[s][1].read_text().strip()]
            for i in range(int(n * k)):
                s = cand[i % len(cand)]
                jobs.append((*photos[s], split, f"{s}_p{i}", rng.randrange(1 << 30), "person"))
        for i in range(int(a.negatives * k)):
            s = pool[rng.randrange(len(pool))]
            jobs.append((*photos[s], split, f"{s}_n{i}", rng.randrange(1 << 30), "background"))
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            (a.out / split / sub).mkdir(parents=True, exist_ok=True)
    jobs = [(p, lb, a.out / sp, stem, seed, kind) for p, lb, sp, stem, seed, kind in jobs]
    with Pool(a.workers) as pool:
        made = sum(pool.imap_unordered(one, jobs, chunksize=32))
    (a.out / "verify.yaml").write_text(f"path: {a.out.resolve().as_posix()}\ntrain: train/images\nval: val/images\n"
                                       "names:\n  0: person\n")
    print(f"{made} of {len(jobs)} pictures -> {a.out}")


if __name__ == "__main__":
    main()
