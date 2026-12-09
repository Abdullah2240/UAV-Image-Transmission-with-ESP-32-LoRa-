#!/usr/bin/env bash
# OPTIONAL model B: ESPDet-Pico for an ESP32-S3 camera board (Espressif esp-detection, AGPL-3.0).
# Only useful once an ESP32-S3 board is available. Needs detector/data/sar from get_data.sh.
# esp-detection documents Python 3.8, but RTX 50-series GPUs need a newer PyTorch, so this uses Python 3.11:
# if its scripts fail on 3.11, run with DEVICE=cpu (slower) or ask for help.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
[ -d .esp-detection ] || git clone -q https://github.com/espressif/esp-detection .esp-detection
python3 -m venv .venv-espdet
source .venv-espdet/bin/activate
pip install -q --upgrade pip
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -q -r .esp-detection/requirements.txt || echo "some esp-detection requirements failed: check the output above"
cd detector
python make_onboard_model.py --espdet "$ROOT/.esp-detection" --size 224 224 --target esp32s3
cd ..
git add -f firmware/components/sarperson_detect
git commit -m "model: ESPDet-Pico person detector for ESP32-S3 trained on $(hostname)" && git pull --rebase -q && git push
