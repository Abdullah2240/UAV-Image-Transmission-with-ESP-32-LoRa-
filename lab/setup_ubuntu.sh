#!/usr/bin/env bash
# One-time setup of the lab PC (Ubuntu + NVIDIA RTX 50-series) for training.
# Run from the repo root:  bash lab/setup_ubuntu.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU"
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found: install the NVIDIA driver first (sudo ubuntu-drivers install), then reboot."; exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$DRV" -lt 570 ]; then
  echo "Driver $DRV is too old for RTX 50-series + CUDA 12.8: install driver 570 or newer, then reboot."; exit 1
fi

echo "== System packages (needs sudo once)"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-pip git wget curl unzip tmux

echo "== Python environment: .venv-lab"
python3 -m venv .venv-lab
source .venv-lab/bin/activate
pip install -q --upgrade pip
# RTX 50-series (Blackwell) needs PyTorch built for CUDA 12.8 or newer
echo "   downloading PyTorch with CUDA (about 3-4 GB): progress below"
pip install --progress-bar on torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -q ultralytics==8.4.226 pillow numpy huggingface_hub pytest

echo "== Check"
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    x = torch.randn(1024, 1024, device="cuda"); print("GPU matmul ok:", float((x @ x).sum()) == float((x @ x).sum()))
else:
    raise SystemExit("CUDA not available to PyTorch: check the driver (570+) and the cu128 wheel.")
PY
python -m pytest -q detector/tests
echo "Setup done. Next: bash lab/get_data.sh"
