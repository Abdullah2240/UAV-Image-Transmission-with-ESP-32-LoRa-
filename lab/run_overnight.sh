#!/usr/bin/env bash
# Unattended part of the lab run: data download + dataset build, then the full training, then push.
# Run AFTER setup_ubuntu.sh and the smoke test have passed, inside tmux:
#   SARD_URL="<roboflow link>" bash lab/run_overnight.sh     (or without SARD_URL)
# Everything is also written to lab/overnight.log. Safe to rerun: finished downloads are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=lab/overnight.log
exec > >(tee -a "$LOG") 2>&1

echo "== start $(date)"
git config user.name >/dev/null || { echo "git user.name not set: git config --global user.name <name>"; exit 1; }
git ls-remote origin >/dev/null || { echo "cannot reach GitHub: run gh auth login first"; exit 1; }

bash lab/get_data.sh
echo "== data ready $(date)"

bash lab/train_ground.sh
echo "== finished $(date): results pushed to GitHub (detector/results/${NAME:-sar_yolo11n})"
