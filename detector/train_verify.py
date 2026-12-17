"""Fine-tune the laptop's second opinion (ground_station --verify) on drone-style pictures from make_verify_set.py.

    python detector/train_verify.py                    # YOLO11m, 320 px, 0.9 h on the Apple GPU
    python detector/train_verify.py --hours 0.05       # quick check
YOLO11m won the 17 Dec comparison on the camera's own pictures (17 of 37 people at 25%, no false alarm; YOLO11n 7,
our first AFO+COCO model 6). Mosaic is off: the laptop always sees one cut-out, never four stitched together.
Writes runs/<name>/ and copies best.pt to data/models/<name>.pt (too big for git; published as a release asset).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data" / "verify-crops" / "verify.yaml")
    ap.add_argument("--model", default=str(HERE / "data" / "models" / "yolo11m.pt"))
    ap.add_argument("--hours", type=float, default=0.9)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--name", default="verify_yolo11m")
    a = ap.parse_args()
    YOLO(a.model).train(data=str(a.data), imgsz=320, epochs=100, time=a.hours, patience=100, batch=a.batch,
                        workers=a.workers, device=a.device, project=str(HERE / "runs"), name=a.name, exist_ok=True,
                        single_cls=True, mosaic=0.0, scale=0.25, translate=0.05, degrees=5, fliplr=0.5, flipud=0.0,
                        hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, erasing=0.0, seed=0, plots=True)
    best = HERE / "runs" / a.name / "weights" / "best.pt"
    dest = HERE / "data" / "models" / f"{a.name}.pt"
    shutil.copy(best, dest)
    print("TRAINED", dest)


if __name__ == "__main__":
    main()
