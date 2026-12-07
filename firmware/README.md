# Firmware — drone sender and ground receiver

One PlatformIO project, two programs:

| Program | Folder | Job |
|---|---|---|
| sender (drone) | `src/sender/` | Camera → person detector → ground positions → **tracker + send-once policy** (`lib/sar_policy`) → DETECT metadata, ROI once per person (≈ 48 px person, 32×32 JPEG tiles, header stripped), ACK + resend of missing tiles, LOST. ROI quality follows the SNR the ground reports |
| receiver (ground) | `src/receiver/` | LoRa → USB serial (`PKT <rssi> <snr> <hex>` lines) and answers ACK requests with the tile bitmap + RSSI/SNR |

Shared: `include/board_config.h` (pins, radio settings), `lib/lora_link/` (RadioLib wrapper), `lib/sar_policy/` (tracker + policy, C++ port of `sim/policy.py`), `../protocol/packets.h` (packet format).

Detector (YOLO itself is too slow on the ESP32; see `detector/train_onboard.md`):

| Env | Detector on the board |
|---|---|
| `sender_*` (default, all boards incl. AI-Thinker) | Colour-contrast candidate finder (`lib/vision`, no neural network). Candidates need 3 of 5 frames; run the ground station with `--verify` so YOLO checks every picture |
| `sender_freenove_s3_espdl` | Espressif's ESP-DL pedestrian model on 4 tiles per frame (street-level training, placeholder) |
| `sender_freenove_s3_sarmodel` | Our aerial ESPDet-Pico model on 4 tiles, after `detector/make_onboard_model.py` |
| add `-DUSE_STUB_DETECTOR` to any env | Fixed centre box, for radio-link tests |

The `_espdl` / `_sarmodel` envs use the community pioarduino platform (ESP-IDF 5.x) and are experimental.

PC tests of the C++ parts (packets + policy, compared byte for byte with the Python versions): `..\sim\.venv\Scripts\python -m pytest test_host`.

## 1. Pick board and radio

- Board = PlatformIO env: `sender_freenove_s3`, `sender_xiao_s3`, `sender_ai_thinker` (and the same `receiver_*`).
- Radio chip: edit the top of `include/board_config.h` (`RADIO_SX1262` default, or `RADIO_SX1276` / `RADIO_SX1278`).
- **LoRa pins in `board_config.h` are suggestions.** Wire the module to them or change them to your wiring.
- Both nodes must use the same frequency, SF, bandwidth and sync word (all in `board_config.h`).

## 2. Wiring (SX1262 module → ESP32-S3, Freenove defaults)

| Module pin | ESP32-S3 GPIO |
|---|---|
| VCC | 3.3 V (never 5 V) |
| GND | GND |
| SCK | 21 |
| MISO | 14 |
| MOSI | 47 |
| NSS / CS | 41 |
| RESET | 42 |
| DIO1 | 2 |
| BUSY | 1 |

**Attach the antenna before powering the radio.** Transmitting without an antenna can damage the module.

## 3. Build, flash, watch

```
cd firmware
pio run -e sender_freenove_s3 -t upload      # drone board
pio run -e receiver_freenove_s3 -t upload    # ground board
pio device monitor -b 115200                 # see either board's log
```
`pio` is installed in `sim/.venv` (`..\sim\.venv\Scripts\pio`).

## 4. Run the ground station on the PC

```
cd ground
..\sim\.venv\Scripts\python ground_station.py --port COM5    # the receiver's port
..\sim\.venv\Scripts\python ground_station.py --port COM5 --verify ..\sim\yolo11n.pt   # + YOLO second opinion on each image
```
Rebuilt person images appear in `ground/out/roi_t*_r*.png` (and a 4× enlarged copy); detections in `ground/out/detections.csv`; every raw line in `ground/out/session.log` (replay with `--replay`).

## 5. What "working" looks like (phase 1 test)

1. The sender prints `camera: ok`, `radio: 0 (0 = ok)`. When a person is confirmed: `TX DETECT`, `TX HDR` (first time only), `TX ROI_INFO`, `TX TILE`…, `ACK seq=…`, `ROI n complete`. After that, only `TX DETECT` updates every 6 frames (the picture is not resent) until the person leaves view (`TX LOST`).
2. The receiver prints `PKT …` lines and `ACK …`.
3. The ground station prints `DETECT … at E… N… m`, `HDR cached`, `ROI … complete`, and saves the picture of whatever is in the centre of the camera view.

With the default colour finder, a brightly dressed person on a plain background (grass, floor, water) is found after 3 of 5 frames. With `-DUSE_STUB_DETECTOR` a "person" is always in the centre, which is the simplest radio-link test.

## Known limits

- On-board detector: colour finder by default (finds colourful things, not only people: the ground YOLO check filters); neural model only on ESP32-S3 (`_espdl`, `_sarmodel`).
- Spreading factor stays fixed on air: the drone logs the recommended SF from each ACK, but switching SF needs both nodes to change together (not implemented yet). ROI quality does adapt.
- Detection and radio run in one loop: while an ROI is being sent (≈ 1–3 s), no new frames are processed. Moving the radio to the second core is the next improvement.
- Position assumes 30 m altitude, camera pointing down and image top = north, and a placeholder origin (`HOME_LAT/LON` in `src/sender/pose.h`) until a GPS is wired.
- The header cache assumes the ESP32 JPEG encoder writes the same header for every 32×32 tile at one quality. If the ground station shows garbled tiles, this is the first thing to check (send `HDR` before every ROI as a test).
