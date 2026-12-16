"""Downloads a COCO 2017 subset with people close to the camera (everyday photos: rooms, streets, close-ups).

The drone sets (HERIDAL, AFO) only show people from far above; the demo camera sees people standing in front of
it. Only the label file (~250 MB) and the chosen photos are downloaded, not the whole 20 GB set.

Output in YOLO export layout, which build_dataset.py copies like SARD:
  <out>/train/{images,labels}  <out>/valid/{images,labels}  <out>/done.txt

Labels: CC BY 4.0 (COCO Consortium). Photos: Flickr, various licences (see cocodataset.org/#termsofuse).
Usage: python get_coco.py [--out data/raw/coco] [--people 8000] [--empty 1000] [--val-people 500] [--val-empty 100]
"""
from __future__ import annotations

import argparse
import io
import json
import random
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/{split}2017/{name}"
PERSON = 1  # COCO category id


# ------------------------------------------------------------------ pure helpers (unit-tested)

def to_yolo(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    """COCO box (left, top, w, h in pixels) to YOLO (cx, cy, w, h normalised), clipped to the photo."""
    x, y, w, h = bbox
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)


def pick(coco: dict, n_people: int, n_empty: int, seed: int = 0) -> list[tuple[str, str]]:
    """Returns [(file_name, yolo_label_text)]: n_people photos with people and n_empty photos with none.
    Photos with a "crowd" person region are left out: a crowd has no single boxes, so the model would be
    taught that the people in it are background."""
    images = {im["id"]: im for im in coco["images"]}
    boxes: dict[int, list] = {}
    crowd: set[int] = set()
    for a in coco["annotations"]:
        if a["category_id"] != PERSON:
            continue
        if a.get("iscrowd"):
            crowd.add(a["image_id"])
        else:
            boxes.setdefault(a["image_id"], []).append(a["bbox"])
    people = sorted(i for i in boxes if i not in crowd)
    empty = sorted(i for i in images if i not in boxes and i not in crowd)
    rng = random.Random(seed)
    chosen = rng.sample(people, min(n_people, len(people))) + rng.sample(empty, min(n_empty, len(empty)))
    out = []
    for i in chosen:
        im = images[i]
        lines = "".join("0 %.6f %.6f %.6f %.6f\n" % to_yolo(b, im["width"], im["height"]) for b in boxes.get(i, []))
        out.append((im["file_name"], lines))
    return out


# ------------------------------------------------------------------ downloads

def fetch(url: str, dest: Path, tries: int = 8) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                expected = int(r.headers.get("Content-Length", -1))
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if expected >= 0 and tmp.stat().st_size != expected:
                raise OSError(f"cut off at {tmp.stat().st_size} of {expected} bytes")
            tmp.replace(dest)
            return
        except OSError as e:
            if t == tries - 1:
                raise SystemExit(f"download failed after {tries} tries: {url} ({e})")
            time.sleep(3 * (t + 1))


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=here / "data" / "raw" / "coco")
    ap.add_argument("--people", type=int, default=8000)
    ap.add_argument("--empty", type=int, default=1000)
    ap.add_argument("--val-people", type=int, default=500)
    ap.add_argument("--val-empty", type=int, default=100)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ann_zip = a.out / "annotations_trainval2017.zip"
    print("   COCO labels (~250 MB)", flush=True)
    fetch(ANN_URL, ann_zip)
    with zipfile.ZipFile(ann_zip) as z:
        plan = {
            "train": pick(json.load(io.BytesIO(z.read("annotations/instances_train2017.json"))), a.people, a.empty),
            "val": pick(json.load(io.BytesIO(z.read("annotations/instances_val2017.json"))), a.val_people, a.val_empty),
        }

    for split, items in plan.items():
        folder = a.out / ("train" if split == "train" else "valid")
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        for name, text in items:
            (folder / "labels" / (Path(name).stem + ".txt")).write_text(text)
        done = 0

        def one(item):
            fetch(IMG_URL.format(split=split, name=item[0]), folder / "images" / item[0])

        with ThreadPoolExecutor(a.threads) as pool:
            for _ in pool.map(one, items):
                done += 1
                if done % 500 == 0 or done == len(items):
                    print(f"   COCO {split}: {done}/{len(items)} photos", flush=True)

    (a.out / "done.txt").write_text(json.dumps({k: len(v) for k, v in plan.items()}))
    ann_zip.unlink()  # 250 MB not needed any more
    print("   COCO ready", flush=True)


if __name__ == "__main__":
    main()
