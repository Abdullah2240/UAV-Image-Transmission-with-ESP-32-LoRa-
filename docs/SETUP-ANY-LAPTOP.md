# Set up any laptop: pull, install, flash, run the demo

For Windows, Mac or Linux. About 20 minutes plus downloads.

## Which branch

| Where | What is on it |
|---|---|
| **`main`** | **Everything, including 17 Dec:** send rules that say why each picture was sent, YOLO11m as the laptop check, the new one-pass box detector for the camera (optional), this guide. The 17 Dec camera firmware has not run on the boards yet |
| tag `board-tested-16-dec` | The last version run on the boards (11–16 Dec) |

```
git clone https://github.com/Abdullah2240/UAV-Image-Transmission-with-ESP-32-LoRa-.git CSN
cd CSN
```
Already cloned: `git pull`.

**If the new camera firmware misbehaves,** flash the board-tested one and come back afterwards:
```
git checkout board-tested-16-dec -- firmware     then flash the camera as in step 3
git checkout main -- firmware                    back to the latest
```

## 1. Python environment (once)

Python 3.12. The environment lives in `sim/.venv`; it is ignored by git.

| | Windows (PowerShell) | Mac / Linux |
|---|---|---|
| Create | `py -3.12 -m venv sim\.venv` | `python3.12 -m venv sim/.venv` |
| Torch (needed by YOLO) | `sim\.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` | `sim/.venv/bin/pip install torch torchvision` (the Mac build uses the Apple GPU) |
| Everything else | `sim\.venv\Scripts\pip install -r requirements.txt` | `sim/.venv/bin/pip install -r requirements.txt` |
| Check | `sim\.venv\Scripts\python -m pytest protocol/tests sim/tests ground/tests` | `sim/.venv/bin/python -m pytest protocol/tests sim/tests ground/tests` |

Below, `PY` means `sim\.venv\Scripts\python` (Windows) or `sim/.venv/bin/python` (Mac/Linux).

## 2. The laptop's person model (once, 66 MB, not in git)

The gallery double-checks every picture with plain RT-DETR-L at a 38% cutoff (chosen 18 Dec, best of 8 open models on the
camera's own pictures: 28 of 37 people found, 1 of 17 empty pictures called a person; see
`detector/results/laptop_models_18dec.md`).

```
mkdir detector/data/models        (Mac/Linux: mkdir -p detector/data/models)
curl -L -o detector/data/models/rtdetr-l.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt
```
(Windows: write `curl.exe`.) If it is missing, the demo falls back to `yolo11m.pt` (same folder, 10% cutoff, 21 of 37 found),
then to our older model (`detector/results/practice_afo_coco/best.pt`, in git) at a
25% cutoff, which found far fewer of the camera's people.

## 3. Flash the boards (once per firmware change)

`firmware/flash.py` builds and uploads with PlatformIO (installed by requirements.txt). The first build downloads the
board tools (a few hundred MB). Camera and Uno must be the **demo pair** (both 19200 on the wire).

| Board | Plug in | Command |
|---|---|---|
| see the ports | | `PY firmware/flash.py list` |
| ESP32-CAM | on its USB base board, alone | `PY firmware/flash.py camera` (builds `sender_demo_nn`: 0.8–0.9 s per frame; never plain `sender_demo`, which takes about 59 s per frame) |
| Uno + LoRa Shield | by USB, alone | `PY firmware/flash.py uno` |
| LG01-P gateway | LAN cable (step 4), no USB | `PY firmware/flash.py gateway` |

With more than one board plugged in, add `--port`: `COM5` on Windows, `/dev/cu.usbserial-…` or `/dev/cu.usbmodem…` on
a Mac (`flash.py list` shows them). Try the new box detector on the camera with `--env sender_demo_det` (never run on
the board yet; go back with plain `camera`). The gateway asks for its password, or reads `LG01_PASSWORD`.
Only the camera changes between `main` and `dev`; the Uno and gateway programs read the new picture info unchanged.
The gateway's one-time setup (free its serial port) is in `docs/08-lg01-gateway.md`, steps 2–4.

## 4. Connect the gateway

1. Antenna on **before** power, then the 12 V adapter. Wait 2 minutes.
2. LAN cable from the gateway's **LAN** port (not WAN) to the laptop's USB network adapter. The laptop gets an address
   10.130.1.x; the gateway is 10.130.1.1. Or join the gateway's WiFi instead.
3. **If the internet stops** when the cable goes in: the laptop is sending internet traffic to the gateway, which has none.
   - Mac: System Settings → Network → ⋯ → Set Service Order → drag Wi-Fi to the top. Or in Terminal:
     `networksetup -ordernetworkservices "Wi-Fi" "USB 10/100/1000 LAN" "Thunderbolt Bridge"`
     (names from `networksetup -listnetworkserviceorder`).
   - Windows: Control Panel → Network Connections → the USB adapter → IPv4 → Advanced → untick "Automatic metric",
     set 500.
4. Password: never write it into a file in the repo. Type it when asked, or set it for that terminal only:
   `set LG01_PASSWORD=...` (Windows) / `export LG01_PASSWORD=...` (Mac/Linux).

## 5. Run the demo

| | Windows | Mac / Linux |
|---|---|---|
| Live | double-click `demo.bat` | `./demo.sh` |
| Rehearse without hardware | `demo.bat --replay ground\recordings\lab_recording.txt` | `./demo.sh --replay ground/recordings/lab_recording.txt` |

The gallery opens in the browser. Then press RESET on the camera: `HELLO node 1` means the drone is online. The full
script for the audience and the fixes for every message are in `docs/demo-day.md`. Each run is saved under
`ground/out/demo_<date>_<time>/`; `PY ground/read_session_log.py ground/out` prints what a run contained.

The recording `lab_recording.txt` is **not on GitHub** (faces): copy it by USB stick into `ground/recordings/`.
Raw gateway lines without the gallery: `PY ground/lg01_link.py listen`.

## Never put on GitHub

The repo is public. Not: photos or recordings of people (`ground/out`, `ground/recordings`), datasets
(`detector/data`), downloaded models (`*.pt` from Ultralytics), passwords, `.venv` folders, training runs (`runs/`,
`detector/runs`). `.gitignore` already covers these folders; check `git status` before every commit.
