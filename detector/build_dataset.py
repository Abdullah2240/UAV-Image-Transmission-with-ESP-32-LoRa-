"""Builds one YOLO training set ("person", single class) from the raw downloads in data/raw/:

  heridal/  Zenodo "HERIDAL in keras-retinanet PASCAL VOC format" (unzipped): *.xml + *.jpg, 4000x3000
  sard/     Roboflow export in YOLOv8 format (unzipped): train|valid|test/{images,labels}
  afo/      Hugging Face Voxel51/AFO-Aerial_Floating_Objects: samples.json + data/*.jpg
  coco/     COCO 2017 subset of people close to the camera, from get_coco.py (YOLO export layout)

Large aerial images (HERIDAL, AFO) are cut into 1024 px tiles with 256 px overlap so small people stay large
enough at 640 px training size; SARD and COCO (~640 px) are copied as is. Output: data/sar/{images,labels}/{train,val},
data/sar/sar.yaml and data/sar/summary.json.

Usage: python build_dataset.py [--raw data/raw] [--out data/sar] [--only heridal sard afo]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
from pathlib import Path

from PIL import Image, ImageFile

from prepare_dataset import parse_voc, tile_boxes

ImageFile.LOAD_TRUNCATED_IMAGES = True  # one photo with missing last bytes must not stop an overnight run
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
PERSON_LABELS = {"human", "person", "people", "pedestrian", "swimmer"}


# ------------------------------------------------------------------ pure helpers (unit-tested)

def afo_boxes(sample: dict, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Person boxes in pixels (x1, y1, x2, y2) from one AFO FiftyOne sample (ground_truth only)."""
    out = []
    for det in (sample.get("ground_truth") or {}).get("detections", []):
        if det.get("label", "").lower() not in PERSON_LABELS:
            continue
        x, y, w, h = det["bounding_box"]  # relative top-left x, y, width, height
        out.append((round(x * width), round(y * height), round((x + w) * width), round((y + h) * height)))
    return out


def afo_val_files(samples: list[dict], val_fraction: float = 0.1) -> set[str]:
    """Validation photos: the last 10% of every video. AFO has no split of its own and its photos are numbered
    video frames (a_0, a_9, ... b0, ...), so a random split would put near-identical neighbours in both halves."""
    videos: dict[str, list[tuple[int, str]]] = {}
    for s in samples:
        m = re.match(r"([a-z]+)_?(\d+)", Path(s["filepath"]).stem.lower())
        video, frame = (m[1], int(m[2])) if m else ("", 0)
        videos.setdefault(video, []).append((frame, s["filepath"]))
    return {f for v in videos.values() for _, f in sorted(v)[-math.ceil(len(v) * val_fraction):]}


def yolo_to_single_class(text: str) -> str:
    """Rewrites every label line to class 0 (all SARD classes are people in different poses)."""
    lines = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 5:
            lines.append("0 " + " ".join(parts[1:]))
    return "".join(l + "\n" for l in lines)


def is_real(path: Path) -> bool:
    """False for the binary "__MACOSX/.../._name" twins that zips made on a Mac contain (HERIDAL on Zenodo)."""
    return "__MACOSX" not in path.parts and not path.name.startswith("._")


def heridal_split(path: Path) -> str:
    return "val" if "test" in str(path).lower() else "train"


# ------------------------------------------------------------------ writers

class Writer:
    def __init__(self, out: Path, tile: int, overlap: int, neg_ratio: float, seed: int = 0):
        self.out, self.tile, self.overlap, self.neg_ratio = out, tile, overlap, neg_ratio
        self.rng = random.Random(seed)
        self.counts: dict[str, dict[str, int]] = {}
        for split in ("train", "val"):
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    def _count(self, source: str, split: str, images: int, boxes: int) -> None:
        c = self.counts.setdefault(source, {"train_images": 0, "val_images": 0, "train_people": 0, "val_people": 0})
        c[f"{split}_images"] += images
        c[f"{split}_people"] += boxes

    def tiled(self, source: str, name: str, img_path: Path, boxes: list, split: str) -> None:
        img = Image.open(img_path).convert("RGB")
        for (x0, y0), labels in tile_boxes(img.size, boxes, self.tile, self.overlap).items():
            if not labels and self.rng.random() > self.neg_ratio:
                continue
            stem = f"{source}_{name}_{x0}_{y0}"
            img.crop((x0, y0, min(x0 + self.tile, img.width), min(y0 + self.tile, img.height))).save(
                self.out / "images" / split / f"{stem}.jpg", quality=95)
            (self.out / "labels" / split / f"{stem}.txt").write_text(
                "".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in labels))
            self._count(source, split, 1, len(labels))

    def copied(self, source: str, img_path: Path, label_text: str, split: str) -> None:
        stem = f"{source}_{img_path.stem}"
        shutil.copy(img_path, self.out / "images" / split / f"{stem}{img_path.suffix.lower()}")
        text = yolo_to_single_class(label_text)
        (self.out / "labels" / split / f"{stem}.txt").write_text(text)
        self._count(source, split, 1, text.count("\n"))


# ------------------------------------------------------------------ sources

def build_heridal(root: Path, w: Writer) -> None:
    xmls = sorted(p for p in root.rglob("*.xml") if is_real(p))
    images = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and is_real(p)}
    if not xmls:
        raise SystemExit(f"HERIDAL: no .xml annotations under {root}")
    for xml in xmls:
        img = images.get(xml.stem)
        if img is None:
            continue
        _, boxes = parse_voc(xml)
        w.tiled("heridal", xml.stem, img, boxes, heridal_split(xml.relative_to(root)))  # relative: a "test" in the folder above must not count


def build_yolo_export(source: str, root: Path, w: Writer) -> None:
    """Copies a set in YOLO export layout (train|valid|test/{images,labels}) as is: SARD (Roboflow), COCO."""
    found = False
    for split_dir in sorted(p for p in root.rglob("*") if p.is_dir() and p.name in ("train", "valid", "test")):
        img_dir, lbl_dir = split_dir / "images", split_dir / "labels"
        if not img_dir.is_dir():
            continue
        found = True
        split = "train" if split_dir.name == "train" else "val"  # Roboflow augments train only: no leakage
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
            lbl = lbl_dir / f"{img.stem}.txt"
            w.copied(source, img, lbl.read_text() if lbl.exists() else "", split)
    if not found:
        raise SystemExit(f"{source}: no train/valid/test folders with images/ under {root}")


def build_sard(root: Path, w: Writer) -> None:
    build_yolo_export("sard", root, w)


def build_coco(root: Path, w: Writer) -> None:
    if not (root / "done.txt").exists():
        raise SystemExit(f"COCO: download not finished under {root}: run python get_coco.py")
    build_yolo_export("coco", root, w)


def build_afo(root: Path, w: Writer) -> None:
    samples = json.loads((root / "samples.json").read_text())["samples"]
    val = afo_val_files(samples)
    for s in samples:
        img_path = root / s["filepath"]
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            width, height = im.size
        w.tiled("afo", img_path.stem, img_path, afo_boxes(s, width, height),
                "val" if s["filepath"] in val else "train")


SOURCES = {"heridal": build_heridal, "sard": build_sard, "afo": build_afo, "coco": build_coco}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=here / "data" / "raw")
    ap.add_argument("--out", type=Path, default=here / "data" / "sar")
    ap.add_argument("--only", nargs="+", choices=sorted(SOURCES), default=sorted(SOURCES))
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--neg-ratio", type=float, default=0.2)
    a = ap.parse_args()
    if a.out.exists():
        shutil.rmtree(a.out)
    w = Writer(a.out, a.tile, a.overlap, a.neg_ratio)
    for name in a.only:
        src = a.raw / name
        if not src.exists():
            print(f"skip {name}: {src} not found")
            continue
        print(f"building {name} ...", flush=True)
        SOURCES[name](src, w)
        print(f"  {w.counts.get(name)}", flush=True)
    (a.out / "sar.yaml").write_text(f"path: {a.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                                    "names:\n  0: person\n")
    (a.out / "summary.json").write_text(json.dumps(w.counts, indent=2))
    print(json.dumps(w.counts, indent=2))


if __name__ == "__main__":
    main()
