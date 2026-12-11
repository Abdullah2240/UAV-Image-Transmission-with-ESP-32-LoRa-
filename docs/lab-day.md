# Lab day: full setup, start to finish

Goal: finish the prototype, collect the report numbers, and get the trained model. Do the parts in order.
Wiring details for every pin are in [wiring-map.html](wiring-map.html).

## 0. Bring

| Item | Why |
|---|---|
| ESP32-CAM + its USB base (ESP32-CAM-MB) | Camera; the base is needed to flash it |
| Arduino Uno with the LoRa Shield on top + its USB cable | Drone-side radio |
| LG01-P gateway + its 12 V adapter | Ground-side receiver |
| Both antennas | Never power a radio without its antenna |
| LAN cable + USB-C network adapter | Gateway to laptop (or use the gateway's WiFi) |
| Jumper wires (male-female and female-female) | Camera to shield |
| 1 kΩ and 2 kΩ resistor | Protects camera pin IO15 from the Uno's 5 V signal |
| **Separate 5 V supply for the camera**: phone charger or power bank + a USB cable you can cut (or a USB breakout board) | The camera on the Uno's USB power made the laptop's USB ports drop out |
| Power bank with 2 USB ports | Distance test without the laptop |
| ESP32 DevKit (optional) | Reads the camera's own messages if something goes wrong |
| Multimeter (optional) | Checks 5 V / 3.3 V |
| Laptop with this repo | Flashing and receiving |
| Roboflow SARD link (optional) | Third training dataset |

## 1. Start training first (lab PC, about 20 min to start, then 1–3 h by itself)

Needs: Ubuntu, NVIDIA driver 570+ (`nvidia-smi`), 50 GB free, internet, GitHub login (`gh auth login`).

```bash
sudo apt install -y tmux git
tmux                                   # detach: Ctrl+B then D, return: tmux attach
git clone https://github.com/Abdullah2240/UAV-Image-Transmission-with-ESP-32-LoRa-
cd UAV-Image-Transmission-with-ESP-32-LoRa-
bash lab/setup_ubuntu.sh                                # checks GPU, installs, asks sudo password once
SARD_URL="<Roboflow link>" bash lab/run_overnight.sh    # or without SARD_URL; download + train + push
```

`run_overnight.sh` needs no input once started: it downloads the data, trains, and pushes the results. Its output is also saved in `lab/overnight.log`. For a 5-minute check before the long run: `bash lab/get_data.sh && EPOCHS=3 NAME=smoke PUSH=0 bash lab/train_ground.sh`.

Datasets: HERIDAL (wilderness SAR), AFO (people in water), SARD (lying/sitting/injured). Full guide and fixes: [../lab/README.md](../lab/README.md).

## 2. Flash the camera (5 min)

1. Camera onto its USB base, base USB into the laptop.
2. Find the port: Device Manager → Ports → "USB-SERIAL CH340 (COMx)".
3. Flash (replace COMx):

```powershell
cd "C:\Users\Hp\semester 5\Embedded Systems\CSN\firmware"
..\sim\.venv\Scripts\pio run -e sender_ai_thinker_modem_tflm -t upload --upload-port COMx
```

Use `sender_ai_thinker_modem_tflm_cool` instead if the camera runs hot (checks 2 frames/s instead of 4).

4. Check it started:

```powershell
..\sim\.venv\Scripts\pio device monitor -p COMx -b 115200 --rts 0 --dtr 0
```

Expect `== sender (drone) ==`, `camera: ok`, `radio: 0`, `person model: ok`. Ctrl+C to exit. Unplug, take the camera off the base.

The Uno (`uno_modem`) and the gateway (`lg01_receiver`) are already flashed: nothing to do on them.

## 3. Wire the drone side (15 min, everything unplugged)

Shield stays on the Uno. Antenna on the shield.

| # | From | To | Note |
|---|---|---|---|
| 1 | Charger **+5V** (red wire of the cut USB cable) | Camera **5V** | Camera has its own power now |
| 2 | Charger **GND** (black wire) | Camera **GND** | |
| 3 | Camera **GND** (other GND pin) | Shield **GND** | Common ground: the data wires need it |
| 4 | Camera **IO14** | Shield **D4** | Camera → Uno data |
| 5 | Shield **D5** → 1 kΩ → Camera **IO15** | | Uno → camera data |
| 6 | Joint of 1 kΩ and IO15 → 2 kΩ → **GND** | | Drops 5 V to 3.3 V |

Do **not** connect the Uno's 5V to the camera any more. Leave IO0, 3V3 and VCC unconnected.
A cut USB cable: red = +5 V, black = GND (white/green = data, not used). Check with a multimeter before connecting: about 5 V, red positive.

Before powering: antennas on both radios; IO14/IO15 are next to each other, double-check; GNDs joined.

## 4. Ground side (5 min)

1. Gateway: antenna on, 12 V adapter in, wait 1 minute.
2. LAN cable: gateway **LAN** port → USB-C network adapter → laptop. (Or laptop joins WiFi `dragino-1b4e44` and no cable.)
3. Check: `ping 10.130.1.1` answers.

## 5. Full run (20 min)

1. Plug in: Uno USB → laptop (port shows as CH340 COMx), camera charger → wall.
2. Start the receiver (keep it running for the whole test, do not restart between tries):

```powershell
cd "C:\Users\Hp\semester 5\Embedded Systems\CSN\ground"
..\sim\.venv\Scripts\python ground_station.py --lg01
```

Within 5 s: `[node] STAT radio 0 ...` (gateway alive).

3. Press RESET on the camera → `HELLO node 1 ...` appears.
4. Person walks into view, faces the camera, holds 30 s → `DETECT ...` then `ROI ... (complete)`. Pictures land in `ground\out\` (`*_x4.png` = enlarged).
5. Repeat: walk out for 5 s, walk back in (new person track = new picture). Try near (1.5 m), far (3–4 m), left, right.
6. Ctrl+C to stop. Keep `ground\out\` (session.log, detections.csv, rois.csv, pictures) for the report.

## 6. Distance test (30 min, report material)

Drone side on the power bank: Uno USB → power bank port 1, camera supply → power bank port 2. Laptop stays at the gateway with the receiver running.

At each spot: person in front of the camera, wait for a DETECT/ROI, note the time.

| Spot | Distance | RSSI (dBm) | SNR (dB) | Picture complete? |
|---|---|---|---|---|
| Same table | 1 m | | | |
| Across the room | ~10 m | | | |
| Corridor / next room | ~30 m | | | |
| Other floor / outside | 50 m+ | | | |

RSSI and SNR are printed on every DETECT line and stored in `ground\out\detections.csv`.

## 7. Wireless gateway (10 min, optional)

Unplug the LAN cable, laptop joins WiFi `dragino-1b4e44` (password: ask the team; not stored in the repo), run the same receiver command. No internet while connected.

## 8. Training results (10 min, once the lab PC has pushed)

```powershell
cd "C:\Users\Hp\semester 5\Embedded Systems\CSN"
git pull
cd ground
..\sim\.venv\Scripts\python ground_station.py --lg01 --verify ..\detector\results\sar_yolo11n\best.pt
```

Each received picture gets a second opinion from the trained model (filters wrong detections like a chair).
Accuracy numbers: `detector/results/sar_yolo11n/metrics.json` and `crops.json`.

## 9. Wrap-up (15 min)

- Change the gateway login password (factory default is still set).
- Commit and push: test pictures/logs worth keeping, filled-in distance table, training results.

## If something goes wrong

| Symptom | Likely cause | Fix |
|---|---|---|
| No `[node] STAT` lines | Gateway not reachable | `ping 10.130.1.1`; LAN cable in the gateway's **LAN** port; adapter plugged in |
| STAT lines but no HELLO after RESET | Camera → Uno wire | IO14 → D4, common GND; camera powered (5 V at its 5V pin) |
| HELLO but never DETECT | Not recognised | Face the camera, good light, whole body in view, try 3 m |
| Laptop loses the Uno and the network adapter at once | USB power dip | Camera must be on its own supply (step 3) |
| Camera hot | Normal for this board, but unplug if too hot to touch | Flash the `_cool` build; air around the board |
| `bad packet ... -111 dBm` | Someone else's LoRa signal nearby | Harmless, ignore |
| Picture shows an object, not a person | The small camera model was wrong | Use `--verify` with the trained model |
