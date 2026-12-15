"""Convert aerial SAR datasets (Pascal VOC XML, e.g. HERIDAL from Zenodo, SARD VOC export) into YOLO format,
cutting large images into overlapping tiles so ~60 px people are not shrunk away at 640 px input.

Usage:
  python prepare_dataset.py --images HERIDAL/trainImages --labels HERIDAL/trainImages --out data/sar --split train
  python prepare_dataset.py --images HERIDAL/testImages  --labels HERIDAL/testImages  --out data/sar --split val
Then: python train.py
"""
from __future__ import annotations

import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

PERSON_NAMES = {"human", "person", "people", "pedestrian"}


def parse_voc(xml_path: Path) -> tuple[tuple[int, int] | None, list[tuple[int, int, int, int]]]:
    """(image size or None if the file does not say, person boxes). Objects without a name or box are skipped:
    some HERIDAL label files have no <size>, and one bad entry must not stop a build of thousands of files."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    try:
        wh = (int(size.find("width").text), int(size.find("height").text))
    except (AttributeError, TypeError, ValueError):
        wh = None
    boxes = []
    for obj in root.iter("object"):
        name, b = obj.findtext("name"), obj.find("bndbox")
        if not name or name.strip().lower() not in PERSON_NAMES or b is None:
            continue
        try:
            boxes.append(tuple(int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")))
        except (AttributeError, TypeError, ValueError):
            continue
    return wh, boxes


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    s = list(range(0, length - tile, stride))
    return s + [length - tile]


def tile_boxes(size, boxes, tile=1024, overlap=256, min_visible=0.6):
    """Returns {(x0, y0): [(cx, cy, w, h) normalised to the tile]} for every tile, empty lists included."""
    w, h = size
    stride = tile - overlap
    out = {}
    for y0 in _starts(h, tile, stride):
        for x0 in _starts(w, tile, stride):
            tw, th = min(tile, w - x0), min(tile, h - y0)
            keep = []
            for x1, y1, x2, y2 in boxes:
                ix1, iy1, ix2, iy2 = max(x1, x0), max(y1, y0), min(x2, x0 + tw), min(y2, y0 + th)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                if (ix2 - ix1) * (iy2 - iy1) < min_visible * (x2 - x1) * (y2 - y1):
                    continue
                keep.append((((ix1 + ix2) / 2 - x0) / tw, ((iy1 + iy2) / 2 - y0) / th,
                             (ix2 - ix1) / tw, (iy2 - iy1) / th))
            out[(x0, y0)] = keep
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True, help="folder with VOC .xml files (same stem as images)")
    ap.add_argument("--out", type=Path, default=Path("data/sar"))
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--neg-ratio", type=float, default=0.2, help="share of empty tiles to keep")
    a = ap.parse_args()
    img_dir, lbl_dir = a.out / "images" / a.split, a.out / "labels" / a.split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    n_tiles = n_boxes = 0
    for xml in sorted(a.labels.glob("*.xml")):
        img_path = next((p for p in a.images.glob(xml.stem + ".*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}), None)
        if img_path is None:
            print("no image for", xml.name)
            continue
        size, boxes = parse_voc(xml)
        if size is None:
            with Image.open(img_path) as im:
                size = im.size
        img = Image.open(img_path).convert("RGB")
        for (x0, y0), labels in tile_boxes(size, boxes, a.tile, a.overlap).items():
            if not labels and rng.random() > a.neg_ratio:
                continue
            name = f"{xml.stem}_{x0}_{y0}"
            img.crop((x0, y0, min(x0 + a.tile, size[0]), min(y0 + a.tile, size[1]))).save(img_dir / f"{name}.jpg", quality=95)
            (lbl_dir / f"{name}.txt").write_text("".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in labels))
            n_tiles += 1
            n_boxes += len(labels)
    yaml = a.out / "sar.yaml"
    yaml.write_text(f"path: {a.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    print(f"{a.split}: {n_tiles} tiles, {n_boxes} person boxes -> {a.out}; dataset file {yaml}")


if __name__ == "__main__":
    main()
