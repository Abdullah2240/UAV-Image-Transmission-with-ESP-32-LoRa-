#!/usr/bin/env bash
# Whole training run on a Mac with Apple silicon (M1/M2/M3...): setup, data, training on the Apple GPU, upload.
#   PREPARE_ONLY=1 bash lab/run_mac.sh  setup + all data, then stop before training (MACBOOK-GUIDE.md)
#   bash lab/run_mac.sh                 full run (EPOCHS=30 by default: about 8-11 h on an M3 Pro)
#   EPOCHS=1 NAME=smoke bash lab/run_mac.sh   one round after the data is ready, to check it works (no upload)
#   SARD_URL="<roboflow link>" bash lab/run_mac.sh   also use SARD
# Needs: macOS on Apple silicon, Python 3.12 (python.org or `brew install python@3.12`), git, ~50 GB free.
# Keep the Mac plugged in and awake: the script runs under `caffeinate`. Safe to rerun: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
LOG="$ROOT/lab/mac-run.log"
EPOCHS=${EPOCHS:-30}
BATCH=${BATCH:-16}
WORKERS=${WORKERS:-8}   # picture-loading helpers: the M3 Pro has 11-12 cores
NAME=${NAME:-sar_yolo11n}
export PYTORCH_ENABLE_MPS_FALLBACK=1   # a layer the Apple GPU lacks runs on the CPU instead of stopping the run
exec > >(tee -a "$LOG") 2>&1
stop() { echo "STOP: $*"; exit 1; }
echo "== start $(date)   project: $ROOT   code: $(git log --oneline -1)"

echo "== 0. Checks"
[ "$(uname -s)" = Darwin ] || stop "this script is for macOS"
[ "$(uname -m)" = arm64 ] || stop "needs Apple silicon (M1/M2/M3); this Mac is $(uname -m)"
PY=""
for v in 3.12 3.11 3.13; do command -v "python$v" >/dev/null && { PY="python$v"; break; }; done
[ -n "$PY" ] || stop "Python 3.11-3.13 not found: install 3.12 from python.org (macOS installer) or: brew install python@3.12"
FREE=$(df -g . | awk 'NR==2 {print $4}')
[ "$FREE" -ge 40 ] || stop "need about 50 GB free on this disk, have ${FREE} GB"
[ -n "$(git config user.name)" ] || stop 'git config --global user.name "Abdullah2240"'
[ -n "$(git config user.email)" ] || stop 'git config --global user.email "<your GitHub email>"'
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop "project files were edited on this Mac (the upload would fail): git stash"
git push --dry-run -q || stop "GitHub login failed: sign in (a browser window or token prompt appears on first push)"
echo "   python: $PY, free disk: ${FREE} GB, git: OK"

echo "== 1. Python environment (.venv-mac)"
[ -x .venv-mac/bin/python ] || "$PY" -m venv .venv-mac
VPY="$ROOT/.venv-mac/bin/python"
if ! "$VPY" -c "import torch, ultralytics" 2>/dev/null; then
  "$VPY" -m pip install -q --upgrade pip
  "$VPY" -m pip install -q --retries 50 --timeout 60 torch torchvision ultralytics==8.4.226 pillow numpy huggingface_hub pytest
fi
"$VPY" -c "import torch; ok = torch.backends.mps.is_available(); print('   torch', torch.__version__, '| Apple GPU (MPS):', ok); raise SystemExit(0 if ok else 1)" \
  || stop "PyTorch cannot use the Apple GPU: update macOS (12.3+) and rerun"
"$VPY" -m pytest -q detector/tests

echo "== 2. Data"
RAW=detector/data/raw
mkdir -p "$RAW"
get() {  # url file size: resumes until the whole file is there (the servers cut long downloads)
  while [ ! -f "$2" ] || [ "$(stat -f %z "$2")" -lt "$3" ]; do
    curl -f -L -C - --connect-timeout 30 --speed-limit 20000 --speed-time 30 -o "$2" "$1" || { echo "   cut off, continuing..."; sleep 3; }
  done
}
if [ ! -d "$RAW/heridal" ]; then
  echo "   HERIDAL (8.3 GB, Zenodo, CC BY 3.0)"
  get "https://zenodo.org/records/5662351/files/heridal_keras_retinanet_voc.zip?download=1" "$RAW/heridal.zip" 8311735812
  rm -rf "$RAW/heridal_tmp" && mkdir -p "$RAW/heridal_tmp"
  unzip -q "$RAW/heridal.zip" -d "$RAW/heridal_tmp" && mv "$RAW/heridal_tmp" "$RAW/heridal" && rm "$RAW/heridal.zip"
fi
if [ ! -f "$RAW/afo/samples.json" ]; then
  echo "   AFO (people in water, Hugging Face, CC BY-NC-SA 3.0)"
  for i in 1 2 3 4 5; do
    "$VPY" -c "from huggingface_hub import snapshot_download as d; d('Voxel51/AFO-Aerial_Floating_Objects', repo_type='dataset', local_dir='$RAW/afo')" && break
    echo "   AFO download cut off, try $i of 5"; sleep 20
  done
  [ -f "$RAW/afo/samples.json" ] || stop "AFO download failed 5 times"
fi
if [ -n "${SARD_URL:-}" ] && [ ! -d "$RAW/sard" ]; then
  curl -f -L --retry 5 -o "$RAW/sard.zip" "$SARD_URL" && mkdir -p "$RAW/sard" && unzip -q "$RAW/sard.zip" -d "$RAW/sard" && rm "$RAW/sard.zip"
fi
if [ ! -f "$RAW/coco/done.txt" ]; then
  echo "   COCO people close to the camera (8,000 + 1,000 empty, ~1.5 GB, COCO labels CC BY 4.0)"
  "$VPY" detector/get_coco.py --out "$RAW/coco"
fi
if [ ! -f detector/data/sar/summary.json ] || ! grep -q '"coco"' detector/data/sar/summary.json; then
  echo "   preparing the training set (15-30 min)"
  (cd detector && "$VPY" build_dataset.py)
fi
if [ "${PREPARE_ONLY:-0}" = 1 ]; then
  echo "== DATA READY $(date). Training set (images and people per source):"
  cat detector/data/sar/summary.json
  echo "== stopped before training. Start it with:  bash lab/run_mac.sh"
  exit 0
fi

echo "== 3. Training $NAME: $EPOCHS rounds, batch $BATCH, $WORKERS helpers, Apple GPU   $(date)"
(cd detector && caffeinate -dims "$VPY" train.py --device mps --epochs "$EPOCHS" --batch "$BATCH" --workers "$WORKERS" --name "$NAME")
if [ "$NAME" = smoke ]; then echo "== check passed $(date): now run  bash lab/run_mac.sh"; exit 0; fi

echo "== 4. Upload"
git add -f "detector/results/$NAME"
git commit -m "results: $NAME trained on a Mac ($(sysctl -n machdep.cpu.brand_string))" || echo "nothing new to commit"
git pull --rebase -q && git push
echo "== ALL DONE $(date): results are on GitHub (detector/results/$NAME)"
