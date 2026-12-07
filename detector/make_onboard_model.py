"""Train the small on-drone person detector (ESPDet-Pico, int8) on our aerial SAR tiles and install it into the
firmware. Wraps Espressif's esp-detection pipeline (train -> ONNX -> ESP-PPQ quantisation -> ESP-DL component).

Steps (see train_onboard.md):
  1. python prepare_dataset.py ...            (our YOLO-format tiles in data/sar)
  2. git clone https://github.com/espressif/esp-detection  and install its requirements (Python 3.8 env)
  3. python make_onboard_model.py --espdet <path to esp-detection> [--size 224 224] [--target esp32s3]
     -> trains, quantises, and copies the generated component to firmware/components/sarperson_detect
  4. pio run -e sender_freenove_s3_sarmodel -t upload
"""
from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRMWARE = HERE.parent / "firmware"
CLASS = "sarperson"


def make_calibration_set(images: Path, out: Path, n: int = 200, seed: int = 0) -> int:
    """Copies n random training tiles: ESP-PPQ uses them to choose int8 ranges (no labels needed)."""
    out.mkdir(parents=True, exist_ok=True)
    pics = sorted(p for p in images.glob("*.jpg"))
    random.Random(seed).shuffle(pics)
    for p in pics[:n]:
        shutil.copy(p, out / p.name)
    return min(n, len(pics))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--espdet", type=Path, required=True, help="path to a clone of espressif/esp-detection")
    ap.add_argument("--data", type=Path, default=HERE / "data" / "sar")
    ap.add_argument("--size", type=int, nargs=2, default=[224, 224], metavar=("H", "W"))
    ap.add_argument("--target", default="esp32s3", choices=["esp32s3", "esp32p4"])
    ap.add_argument("--pretrained", default="None")
    a = ap.parse_args()

    yaml = (a.data / "sar.yaml").resolve()
    if not yaml.exists():
        sys.exit(f"{yaml} not found: run prepare_dataset.py first")
    calib = (a.data / "calib").resolve()
    n = make_calibration_set(a.data / "images" / "train", calib)
    print(f"calibration set: {n} tiles in {calib}")
    sample = next(calib.glob("*.jpg"))
    shutil.copy(sample, a.espdet / "sar_sample.jpg")

    h, w = a.size
    espdl = f"espdet_pico_{h}_{w}_{CLASS}.espdl"
    cmd = [sys.executable, "espdet_run.py", "--class_name", CLASS, "--pretrained_path", a.pretrained,
           "--dataset", str(yaml), "--size", str(h), str(w), "--target", a.target,
           "--calib_data", str(calib), "--espdl", espdl, "--img", "sar_sample.jpg"]
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=a.espdet, check=True)

    generated = a.espdet / "esp-dl" / "models" / f"{CLASS}_detect"
    dest = FIRMWARE / "components" / f"{CLASS}_detect"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(generated, dest)
    print(f"installed {generated} -> {dest}\nnext: cd firmware && pio run -e sender_freenove_s3_sarmodel -t upload")


if __name__ == "__main__":
    main()
