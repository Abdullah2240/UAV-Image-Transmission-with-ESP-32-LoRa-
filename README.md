# UAV Image Transmission with ESP32 + LoRa

Task-aware selective image transmission for flood search-and-rescue. A drone camera (ESP32) detects people, tracks them across frames, and sends over LoRa only what matters: each person's position, and one small compressed picture of them, sent once. A laptop on the ground rebuilds the pictures and logs positions.

Start with `docs/system-architecture.html` (open in a browser) and `docs/00-index.md`.

**Training the person detector:** on a MacBook (Apple silicon), follow [`MACBOOK-GUIDE.md`](MACBOOK-GUIDE.md); on a lab PC (Ubuntu or Windows + RTX GPU), [`lab/README.md`](lab/README.md).

**Demo:** double-click `demo.bat` (checks the gateway and Uno, receives over LoRa, opens a live picture gallery). Rehearse without hardware: `demo.bat --replay ground\recordings\lab_recording.txt`. Setup, script and troubleshooting: [`docs/demo-day.md`](docs/demo-day.md).

**Wiring:** every board, pin and connection is in the wiring map: [`docs/wiring-map.pdf`](docs/wiring-map.pdf) (printable) or [`docs/wiring-map.html`](docs/wiring-map.html) (open in a browser). Check it before connecting anything.

## Layout

| Folder | Contents |
|---|---|
| `docs/` | Research pack (sources, compression benchmark, related work, simulation design and results, build plan) and the system architecture document |
| `protocol/` | Packet format (`SPEC.md`), serial line format (`LINE.md`), Python and C encoders |
| `firmware/` | PlatformIO project: ESP32 drone sender and ground receiver, Arduino Uno / Dragino LG01 LoRa firmware |
| `ground/` | Laptop ground station: rebuilds pictures, logs detections, optional YOLO check |
| `sim/` | Simulation, LoRa airtime model, codecs and compression benchmark |
| `detector/` | Dataset preparation and training scripts for the person detectors |

## Hardware in use

ESP32-CAM (AI-Thinker), Arduino Uno + Dragino LoRa Shield v1.4, Dragino LG01-P gateway, all at 433 MHz.

## Quick start

**New laptop or the demo?** Follow [docs/SETUP-ANY-LAPTOP.md](docs/SETUP-ANY-LAPTOP.md) (Windows, Mac, Linux: install, flash, run). Latest progress: [docs/13-progress-17-dec.md](docs/13-progress-17-dec.md).

```
python -m venv sim/.venv
sim/.venv/Scripts/pip install -r requirements.txt
sim/.venv/Scripts/python -m pytest protocol/tests sim/tests ground/tests detector/tests

cd firmware
../sim/.venv/Scripts/pio run -e sender_ai_thinker_wired     # ESP32-CAM, wired test
../sim/.venv/Scripts/pio run -e uno_receiver                # Uno + LoRa Shield
```

Wiring: [`docs/wiring-map.pdf`](docs/wiring-map.pdf). Flashing: `firmware/README.md`.
