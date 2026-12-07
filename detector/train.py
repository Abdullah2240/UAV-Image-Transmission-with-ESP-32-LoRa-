"""Fine-tune a nano YOLO person detector on aerial SAR data (prepared by prepare_dataset.py).

Usage:
  python train.py                          # YOLO11n, 640 px, 100 epochs, auto device
  python train.py --model yolov8n.pt --imgsz 640 --epochs 50 --device cpu
  python train.py --export                 # after training: export best.pt to ONNX for ESP-DL / ESP-PPQ
Laptop CPU training is very slow; use a GPU machine or Google Colab (same command).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data" / "sar" / "sar.yaml")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="cpu, 0, ... (default: auto)")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    run_dir = HERE / "runs"
    if a.export:
        best = sorted(run_dir.glob("*/weights/best.pt"))[-1]
        path = YOLO(best).export(format="onnx", imgsz=a.imgsz, opset=13, simplify=True)
        print("exported", path)
        return
    model = YOLO(a.model)
    model.train(data=str(a.data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device,
                project=str(run_dir), name="sar_" + Path(a.model).stem, single_cls=True,
                mosaic=1.0, scale=0.5, fliplr=0.5, flipud=0.5, degrees=10, patience=20)
    metrics = model.val()
    print(f"mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}  P {metrics.box.mp:.3f}  R {metrics.box.mr:.3f}")


if __name__ == "__main__":
    main()
