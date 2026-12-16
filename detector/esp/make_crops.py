"""Cut 96x96 camera-grey crops (person / background) from YOLO-labelled pictures.

    python detector/esp/make_crops.py
    python detector/esp/make_crops.py --extra detector/data/camera --limit 50

Layout read: <src>/images/<split>/*.jpg + <src>/labels/<split>/*.txt (class 0 = person).
An --extra folder may instead be flat (<dir>/images, <dir>/labels); then every 5th picture goes to val.
Layout written: <out>/<split>/{person,background}/*.png
"""
import argparse
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from esp_common import background_square, camera_crop, person_square, rgb_to_camera_grey, yolo_to_boxes

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val")
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
MIN_BOX_PX = 12
BG_RATIO = 1.5


def list_pictures(src):
    """{split: [(image, label file)]} for one dataset folder."""
    src = Path(src)
    out = {s: [] for s in SPLITS}
    if all((src / "images" / s).is_dir() for s in SPLITS):
        for s in SPLITS:
            for p in sorted((src / "images" / s).iterdir()):
                if p.suffix.lower() in IMAGE_EXT:
                    out[s].append((p, src / "labels" / s / (p.stem + ".txt")))
    else:
        for p in sorted((src / "images").iterdir()):
            if p.suffix.lower() in IMAGE_EXT:
                split = "val" if zlib.crc32(p.stem.encode()) % 5 == 0 else "train"
                out[split].append((p, src / "labels" / (p.stem + ".txt")))
    return out


def load_frame(path, frame_width):
    """Picture as the camera would see it: downscaled to frame_width (if wider), then camera grey."""
    img = Image.open(path).convert("RGB")
    scale = 1.0
    if frame_width and img.width > frame_width:
        scale = frame_width / img.width
        img = img.resize((frame_width, max(1, round(img.height * scale))), Image.BILINEAR)
    return rgb_to_camera_grey(np.asarray(img)), img.width, img.height


def crops_for_picture(grey, boxes, rng, train, sides):
    """(person crops, background crops) for one frame. `sides` collects person crop sizes across pictures."""
    h, w = grey.shape
    persons = []
    for b in boxes:
        if b[3] - b[1] < MIN_BOX_PX:
            continue
        cx, cy, side = person_square(b, rng if train else None)
        sides.append(side)
        persons.append(camera_crop(grey, cx, cy, side))
    n_bg = int(BG_RATIO * len(persons) + rng.random()) if persons else 1
    backgrounds = []
    for _ in range(n_bg):
        if sides and rng.random() < 0.7:
            side = sides[rng.integers(len(sides))]
        else:
            side = rng.uniform(24, min(w, h))
        sq = background_square(w, h, boxes, side, rng)
        if sq is not None:
            backgrounds.append(camera_crop(grey, *sq))
    return persons, backgrounds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "data" / "sar"))
    ap.add_argument("--extra", action="append", default=[], help="more YOLO folders (camera pictures); repeatable")
    ap.add_argument("--out", default=str(ROOT / "data" / "esp_crops"))
    ap.add_argument("--frame-width", type=int, default=640, help="downscale wider pictures to this (camera VGA)")
    ap.add_argument("--limit", type=int, default=0, help="pictures per split per source (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    sides = []
    counts = {s: [0, 0] for s in SPLITS}
    for src in [args.src] + args.extra:
        for split, pictures in list_pictures(src).items():
            if args.limit:
                pictures = pictures[:args.limit]
            for img_path, label_path in pictures:
                grey, w, h = load_frame(img_path, args.frame_width)
                lines = label_path.read_text().splitlines() if label_path.exists() else []
                boxes = yolo_to_boxes([ln for ln in lines if ln.split()[:1] == ["0"]], w, h)
                persons, backgrounds = crops_for_picture(grey, boxes, rng, split == "train", sides)
                tag = f"{Path(src).name}_{img_path.stem}"
                for kind, crops in (("person", persons), ("background", backgrounds)):
                    d = out / split / kind
                    d.mkdir(parents=True, exist_ok=True)
                    for i, c in enumerate(crops):
                        Image.fromarray(c).save(d / f"{tag}_{i}.png")
                counts[split][0] += len(persons)
                counts[split][1] += len(backgrounds)
    for s in SPLITS:
        print(f"{s}: {counts[s][0]} person, {counts[s][1]} background -> {out / s}")


if __name__ == "__main__":
    main()
