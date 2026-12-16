# Training on the lab PC (Ubuntu + RTX 5060)

Everything runs from a clone of this repo. Results (trained model, accuracy numbers, plots: a few MB) are pushed back to GitHub at the end.

| Step | Command | Time |
|---|---|---|
| 1. Get the code | `git clone https://github.com/Abdullah2240/UAV-Image-Transmission-with-ESP-32-LoRa- && cd UAV-Image-Transmission-with-ESP-32-LoRa-` | 1 min |
| 2. Setup (once) | `bash lab/setup_ubuntu.sh` | 5–10 min |
| 3. Data | `SARD_URL="<your Roboflow link>" bash lab/get_data.sh` | 20–60 min (≈ 16 GB download) |
| 4. Quick check | `EPOCHS=3 NAME=smoke bash lab/train_ground.sh` | ≈ 5 min |
| 5. Train model A | `bash lab/train_ground.sh` | ≈ 1–3 h |
| Unattended (instead of 3–5) | `SARD_URL="…" bash lab/run_overnight.sh`: download, train, push; log in `lab/overnight.log` | 2–4 h |
| 6. (Optional) model B | `bash lab/train_espdet.sh` | ≈ 1–2 h, only for an ESP32-S3 board |

**MacBook (Apple silicon):** see [`../MACBOOK-GUIDE.md`](../MACBOOK-GUIDE.md).

**Windows PC:** `powershell -ExecutionPolicy Bypass -File lab\run_windows_auto.ps1` does every step, including upload. Needs 50 GB free on the project's drive, Git, Python 3.12 and NVIDIA driver 570+. It resumes cut-off downloads and reuses a PyTorch already on the PC. Log: `lab\windows-run.log`.

Run long steps inside `tmux` (`sudo apt install tmux`, then `tmux`, run the command, detach with Ctrl+B then D, re-attach with `tmux attach`) so closing the terminal or a network drop does not stop training.

## Before you start

- **NVIDIA driver 570 or newer** (RTX 50-series). Check with `nvidia-smi`. If missing: `sudo ubuntu-drivers install`, reboot.
- **≈ 50 GB free disk**, internet.
- **GitHub login** on the lab PC, so step 5 can push: `sudo apt install gh && gh auth login` (or an HTTPS token). Results are pushed to `main`.
- The setup script installs PyTorch **built for CUDA 12.8**: older builds do not support RTX 50-series GPUs and would silently train on the CPU. The script stops if PyTorch cannot see the GPU.

## Datasets

| Dataset | How it is obtained | Licence | Role |
|---|---|---|---|
| **HERIDAL** | Automatic (Zenodo, 8.3 GB) | CC BY 3.0 | Wilderness search-and-rescue; standard benchmark |
| **AFO** | Automatic (Hugging Face, 1,014 images, 25,354 people) | CC BY-NC-SA 3.0 (non-commercial: fine for coursework) | People in water: flood scenario |
| **SARD** | **Needs a Roboflow link** (below) | CC BY 4.0 (original) | Lying / sitting / injured poses |
| **COCO 2017 (subset)** | Automatic (`detector/get_coco.py`: 8,000 photos with people + 1,000 without) | Labels CC BY 4.0, photos Flickr | People close to the camera, as in the room demo |

### Getting the SARD link (once, 5 minutes)
1. Create a free account at **roboflow.com** and sign in.
2. Open **universe.roboflow.com** and search **"SARD search and rescue"**. Pick a copy of SARD (≈ 1,981 original images; the widely used copy has ≈ 5,755 with augmentation).
3. **Download Dataset** → format **YOLOv8** → **Show download code** → copy the link that looks like `https://app.roboflow.com/ds/xxxx?key=yyyy`.
4. Use it as `SARD_URL="…" bash lab/get_data.sh`. **Do not commit or share the link**: it contains your private key.

Without `SARD_URL`, training runs on HERIDAL + AFO only.

`build_dataset.py` turns all three into one single-class ("person") YOLO set in `detector/data/sar/`: large images are cut into 1024 px tiles (256 px overlap) so small people stay visible; SARD's own train/valid/test split is kept (Roboflow augments the train split only, so augmented copies never leak into validation). A summary of images and people per dataset is written to `detector/data/sar/summary.json`.

## What comes back (`detector/results/sar_yolo11n/`)

| File | Content |
|---|---|
| `best.pt` | Trained YOLO11n model (≈ 6 MB) for `ground_station.py --verify` |
| `metrics.json` | mAP50, mAP50-95, precision, recall: **overall and per dataset**, next to the published YOLOv8n reference (SARD 0.868, HERIDAL 0.629–0.705) |
| `crops.json` | **Drone-picture test**: share of people still detected after being shrunk to 48 / 96 px and compressed exactly like the drone does, plus bytes sent |
| `results.csv`, `*.png` | Training curves, precision-recall curve, confusion matrix |

On the laptop afterwards: `git pull`, then `python ground/ground_station.py --lg01 --verify detector/results/sar_yolo11n/best.pt`.

## If something fails

| Message | Fix |
|---|---|
| `CUDA not available to PyTorch` | Driver older than 570, or a non-cu128 PyTorch: rerun `bash lab/setup_ubuntu.sh` after updating the driver |
| `CUDA out of memory` | `BATCH=16 bash lab/train_ground.sh` |
| `HERIDAL: no .xml annotations` | The zip did not unpack fully: delete `detector/data/raw/heridal*` and rerun `get_data.sh` |
| `SARD: no train/valid/test folders` | The Roboflow export was not in **YOLOv8** format: re-export |
| Push rejected | `git pull --rebase` then `bash lab/push_results.sh sar_yolo11n` |
