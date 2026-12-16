"""Fine-tune a nano YOLO person detector on aerial SAR data (built by build_dataset.py) and save the results.

Usage:
  python train.py                          # YOLO11n, 640 px, 100 epochs, batch 32, GPU 0 if present
  python train.py --epochs 3 --batch 8     # quick smoke test
  python train.py --export                 # after training: export best.pt to ONNX
Results (small files, meant to be committed): detector/results/<name>/
  best.pt, metrics.json (overall + per dataset), crops.json (drone-picture recall), results.csv, plots
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def no_pinned_memory() -> None:
    """Loads batches without pinned memory. On the Windows lab PC pinning crashed the first epoch with
    "CUDA error: resource already mapped" in the pin-memory thread; without it training is barely slower."""
    import ultralytics.data.build as build
    import ultralytics.models.yolo.detect.train as detect_train

    original = build.build_dataloader

    def build_dataloader(*args, **kwargs):
        kwargs["pin_memory"] = False
        return original(*args, **kwargs)

    build.build_dataloader = build_dataloader
    detect_train.build_dataloader = build_dataloader


def per_source_val(model, data_dir: Path, imgsz: int) -> dict:
    """Validates on each source's val images separately (HERIDAL / SARD numbers comparable with papers; COCO = people close to the camera)."""
    out = {}
    val_dir = data_dir / "images" / "val"
    for source in ("heridal", "sard", "afo", "coco"):
        imgs = sorted(p for p in val_dir.iterdir() if p.name.startswith(source + "_"))
        if not imgs:
            continue
        lst = data_dir / f"val_{source}.txt"
        lst.write_text("".join(f"{p.resolve().as_posix()}\n" for p in imgs))
        yaml = data_dir / f"val_{source}.yaml"
        yaml.write_text(f"path: {data_dir.resolve().as_posix()}\ntrain: images/train\nval: {lst.name}\n"
                        "names:\n  0: person\n")
        m = model.val(data=str(yaml), imgsz=imgsz, single_cls=True, plots=False, verbose=False)
        out[source] = {"images": len(imgs), "mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4),
                       "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data" / "sar")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None, help="0 (GPU), cpu, ... (default: auto)")
    ap.add_argument("--name", default=None, help="results folder name (default: sar_<model>)")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--cache", choices=["no", "disk", "ram"], default="no",
                    help="disk: keep decoded photos next to the originals so loading without worker processes stays fast")
    ap.add_argument("--pin-memory", choices=["auto", "on", "off"], default="auto",
                    help="auto = off on Windows (pinning crashed there), on elsewhere")
    a = ap.parse_args()
    name = a.name or "sar_" + Path(a.model).stem
    run_dir, res_dir = HERE / "runs", HERE / "results" / name
    if a.export:
        path = YOLO(res_dir / "best.pt").export(format="onnx", imgsz=a.imgsz, opset=13, simplify=True)
        print("exported", path)
        return

    if a.pin_memory == "off" or (a.pin_memory == "auto" and sys.platform == "win32"):
        no_pinned_memory()
    model = YOLO(a.model)
    model.train(data=str(a.data / "sar.yaml"), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device,
                workers=a.workers, cache=False if a.cache == "no" else a.cache, project=str(run_dir), name=name, exist_ok=True, single_cls=True,
                mosaic=1.0, scale=0.5, fliplr=0.5, flipud=0.5, degrees=10, patience=20, seed=0)
    train_dir = run_dir / name
    best = YOLO(train_dir / "weights" / "best.pt")
    overall = best.val(data=str(a.data / "sar.yaml"), imgsz=a.imgsz, single_cls=True)

    res_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(train_dir / "weights" / "best.pt", res_dir / "best.pt")
    for f in ("results.csv", "results.png", "PR_curve.png", "BoxPR_curve.png", "confusion_matrix.png"):
        if (train_dir / f).exists():
            shutil.copy(train_dir / f, res_dir / f)
    summary = json.loads((a.data / "summary.json").read_text()) if (a.data / "summary.json").exists() else {}
    metrics = {
        "model": a.model, "imgsz": a.imgsz, "epochs": a.epochs, "batch": a.batch, "dataset": summary,
        "overall": {"mAP50": round(float(overall.box.map50), 4), "mAP50_95": round(float(overall.box.map), 4),
                    "precision": round(float(overall.box.mp), 4), "recall": round(float(overall.box.mr), 4)},
        "per_dataset": per_source_val(best, a.data, a.imgsz),
        "published_reference": {"YOLOv8n_SARD_mAP50": 0.868, "YOLOv8n_HERIDAL_mAP50": "0.629-0.705"},
    }
    (res_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["overall"], indent=2), json.dumps(metrics["per_dataset"], indent=2))

    subprocess.run([sys.executable, str(HERE / "eval_crops.py"), "--weights", str(res_dir / "best.pt"),
                    "--data", str(a.data), "--out", str(res_dir / "crops.json")], check=False)
    print(f"results saved in {res_dir}")


if __name__ == "__main__":
    main()
