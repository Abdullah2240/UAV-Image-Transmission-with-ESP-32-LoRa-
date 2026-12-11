#!/usr/bin/env bash
# Model A: YOLO11n person detector for the ground station. ~1-3 h on an RTX 5060.
#   bash lab/train_ground.sh            full run (100 epochs)
#   EPOCHS=3 bash lab/train_ground.sh   quick check that everything works
#   PUSH=0 ...                          train without pushing the results
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv-lab/bin/activate
cd detector
python train.py --device 0 --epochs "${EPOCHS:-100}" --batch "${BATCH:-32}" --name "${NAME:-sar_yolo11n}"
cd ..
if [ "${PUSH:-1}" = 1 ]; then bash lab/push_results.sh "${NAME:-sar_yolo11n}"; fi
