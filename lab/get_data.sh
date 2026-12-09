#!/usr/bin/env bash
# Downloads HERIDAL + AFO (+ SARD if SARD_URL is set) into detector/data/raw and builds the YOLO dataset.
#   SARD_URL="https://app.roboflow.com/ds/....?key=...." bash lab/get_data.sh
# (SARD_URL is the Roboflow "YOLOv8" export link: keep it private, never commit it.)
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv-lab/bin/activate
RAW=detector/data/raw
mkdir -p "$RAW"
df -h . | tail -1 | awk '{print "free disk: " $4}'

echo "== HERIDAL (8.3 GB, Zenodo, CC BY 3.0)"
if [ ! -d "$RAW/heridal" ]; then
  wget -c -q --show-progress -O "$RAW/heridal.zip" "https://zenodo.org/records/5662351/files/heridal_keras_retinanet_voc.zip?download=1"
  unzip -q "$RAW/heridal.zip" -d "$RAW/heridal" && rm "$RAW/heridal.zip"
fi

echo "== AFO (people in water, Hugging Face, CC BY-NC-SA 3.0)"
if [ ! -f "$RAW/afo/samples.json" ]; then
  python -c "from huggingface_hub import snapshot_download as d; d('Voxel51/AFO-Aerial_Floating_Objects', repo_type='dataset', local_dir='$RAW/afo')"
fi

echo "== SARD (Roboflow export)"
if [ -n "${SARD_URL:-}" ] && [ ! -d "$RAW/sard" ]; then
  wget -q --show-progress -O "$RAW/sard.zip" "$SARD_URL"
  unzip -q "$RAW/sard.zip" -d "$RAW/sard" && rm "$RAW/sard.zip"
elif [ ! -d "$RAW/sard" ]; then
  echo "   skipped: set SARD_URL to include SARD (see lab/README.md)"
fi

echo "== Building the training set"
cd detector && python build_dataset.py
echo "Data ready. Next: bash lab/train_ground.sh"
